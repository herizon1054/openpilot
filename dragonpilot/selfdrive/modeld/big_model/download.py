"""
dp - download a big model by its SHA-256.

comma keeps the objects in a Hugging Face bucket, read by hash, and in Git LFS servers. Which one has a model depends on
its age, so each is asked in turn. The endpoints and the LFS request follow jetlink.registry.lfs (MIT, by Zeph Leggett).

Hugging Face limits the speed per connection, so the file is fetched in pieces over several. Finished pieces are recorded
next to the file: a download that stops, also because the car starts, continues where it was.
"""
import concurrent.futures
import hashlib
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from dragonpilot.selfdrive.modeld.big_model import store

BUCKET = "https://huggingface.co/buckets/commaai/openpilot-lfs"
LFS_ENDPOINTS = (
  "https://huggingface.co/commaai/openpilot_driving_models.git/info/lfs",
  "https://huggingface.co/commaai/openpilot-lfs.git/info/lfs",
  "https://gitlab.com/commaai/openpilot-lfs.git/info/lfs",
)
LFS_MEDIA_TYPE = "application/vnd.git-lfs+json"
TIMEOUT = 30.0
PIECE = 16 << 20
BLOCK = 256 << 10
CONNECTIONS = 6
ATTEMPTS = 4
FREE_RESERVE = 1 << 30

Progress = Callable[[int, int], None]


class Cancelled(Exception):
  pass


def _headers(**extra) -> dict:
  return {"User-Agent": "dragonpilot", "Accept-Encoding": "identity", **extra}


def resolve(oid: str, size: int) -> list[str]:
  """Every address that serves the object, in the order to try them."""
  found = []
  url = f"{BUCKET}/resolve/sha256/{oid}"
  try:
    with urllib.request.urlopen(urllib.request.Request(url, headers=_headers(Range="bytes=0-0")), timeout=TIMEOUT) as response:
      response.read(1)
    found.append(url)
  except (OSError, ValueError):
    pass
  body = json.dumps({"operation": "download", "transfers": ["basic"], "objects": [{"oid": oid, "size": size}]}).encode()
  for endpoint in LFS_ENDPOINTS:
    request = urllib.request.Request(f"{endpoint}/objects/batch", data=body, headers=_headers(**{"Accept": LFS_MEDIA_TYPE, "Content-Type": LFS_MEDIA_TYPE}))
    try:
      with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        objects = json.loads(response.read()).get("objects") or []
      href = objects[0]["actions"]["download"]["href"]
      if objects[0]["oid"] == oid and href.startswith("https://"):
        found.append(href)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
      continue
  return found


def _fetch_piece(url: str, part: Path, start: int, end: int, cancel: threading.Event, add: Callable[[int], None]) -> None:
  for attempt in range(ATTEMPTS):
    written = 0
    try:
      request = urllib.request.Request(url, headers=_headers(Range=f"bytes={start}-{end - 1}"))
      with urllib.request.urlopen(request, timeout=TIMEOUT) as response, open(part, "r+b") as f:
        if response.status != 206:
          raise OSError(f"no partial content (HTTP {response.status})")
        f.seek(start)
        while written < end - start:
          if cancel.is_set():
            raise Cancelled
          block = response.read(min(BLOCK, end - start - written))
          if not block:
            raise OSError("connection closed early")
          f.write(block)
          written += len(block)
          add(len(block))
        f.flush()
        os.fsync(f.fileno())  # before the piece is recorded as done
      return
    except OSError as e:  # HTTPError included
      add(-written)
      if attempt == ATTEMPTS - 1 or (isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404)):
        raise
      if cancel.wait(2 ** attempt):
        raise Cancelled from None


def _load_done(state: Path, part: Path, layout: dict, pieces: int) -> set[int]:
  saved = store.read_json(state)
  if all(saved.get(k) == v for k, v in layout.items()) and part.is_file() and part.stat().st_size == layout["size"]:
    return {i for i in saved.get("done", []) if isinstance(i, int) and 0 <= i < pieces}
  part.parent.mkdir(parents=True, exist_ok=True)
  with open(part, "wb") as f:
    f.truncate(layout["size"])
  return set()


def sha256(path: Path, cancel: threading.Event | None = None) -> str:
  digest = hashlib.sha256()
  with open(path, "rb") as f:
    while block := f.read(4 << 20):
      if cancel is not None and cancel.is_set():
        raise Cancelled
      digest.update(block)
  return digest.hexdigest()


def download(oid: str, size: int, dest: Path, progress: Progress, cancel: threading.Event, address: str = "") -> None:
  part, state = dest.with_name(dest.name + ".part"), dest.with_name(dest.name + ".part.json")
  ranges = [(start, min(start + PIECE, size)) for start in range(0, size, PIECE)]
  layout = {"oid": oid, "size": size, "piece": PIECE}
  done = _load_done(state, part, layout, len(ranges))

  missing = sum(end - start for i, (start, end) in enumerate(ranges) if i not in done)
  if shutil.disk_usage(part.parent).free < missing + FREE_RESERVE:
    raise OSError(f"not enough space: {(missing + FREE_RESERVE) / 1e9:.1f} GB needed")

  lock, have = threading.Lock(), size - missing

  def add(n: int) -> None:
    nonlocal have
    with lock:
      have += n

  error: Exception | None = None
  for url in ([address] if address else resolve(oid, size)) if missing else [None]:
    if url is None:
      break
    stop = threading.Event()  # this address only: one failed piece ends its others
    with concurrent.futures.ThreadPoolExecutor(CONNECTIONS) as pool:
      jobs = {pool.submit(_fetch_piece, url, part, *ranges[i], stop, add): i for i in range(len(ranges)) if i not in done}
      pending, error = set(jobs), None
      while pending:
        finished, pending = concurrent.futures.wait(pending, timeout=0.5)
        for job in finished:
          if job.cancelled():
            continue
          if (e := job.exception()) is None:
            done.add(jobs[job])
          elif not isinstance(e, Cancelled):
            error = error or e
        if finished:
          store.write_json(state, {**layout, "done": sorted(done)})
        progress(max(0, have), size)
        if (cancel.is_set() or error is not None) and not stop.is_set():
          stop.set()
          for job in pending:
            job.cancel()
    if cancel.is_set():
      raise Cancelled
    if len(done) == len(ranges):
      break
  if len(done) != len(ranges):
    raise error or OSError("no server has this model")

  if sha256(part, cancel) != oid:
    part.unlink(missing_ok=True)
    state.unlink(missing_ok=True)
    raise OSError("the download is damaged (SHA-256 differs), start it again")
  os.replace(part, dest)
  state.unlink(missing_ok=True)


def wait_speed(samples: list[tuple[float, int]], have: int) -> float:
  """Bytes per second over the last ten seconds."""
  now = time.monotonic()
  samples.append((now, have))
  while len(samples) > 2 and now - samples[0][0] > 10:
    samples.pop(0)
  (t0, b0), (t1, b1) = samples[0], samples[-1]
  return max(0.0, (b1 - b0) / (t1 - t0)) if t1 > t0 else 0.0

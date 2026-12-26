#!/usr/bin/env python3
"""
dp - big_modeld: downloads, compiles and deletes the big driving models while the car is parked.

manager runs it offroad only and stops it when the car starts; a download then continues, and a compile starts over, the
next time it is parked. The UI and dashy write one request at a time to dp_dev_big_model_request (request()), and
read dp_dev_big_model_status (snapshot()).

Compiling needs the eGPU connected and powered, as the compiled model is run and checked on it. A model whose compile was
asked for without one waits, and starts by itself once the eGPU is there.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from dragonpilot.selfdrive.modeld.big_model import catalog, compile_env, download, egpu, store

ACTIONS = ("refresh", "download", "compile", "select", "delete", "cancel")
REFRESH_INTERVAL = 6 * 3600.
REFRESH_RETRY = 60.
STATUS_INTERVAL = 1.0
COMPILE_TIMEOUT = 3 * 3600.  # one core of the comma
PCIE_WAIT = 15.
POWER_RETRY = 60.
COMPILE_SPACE = 2.2  # the pickle, and its weights once more while it is written


def request(params: Params, action: str, model_id: str = "") -> None:
  """Asks big_modeld for something. Selecting only writes the choice, so it also works while it is busy."""
  if action not in ACTIONS or (model_id and not store.valid_id(model_id)):
    raise ValueError(f"invalid request {action} {model_id}")
  if action == "select":
    if model_id:
      params.put(store.SELECTED_PARAM, model_id, block=True)
    else:
      params.remove(store.SELECTED_PARAM)
    return
  params.put(store.REQUEST_PARAM, {"action": action, "id": model_id}, block=True)


def actions(state: str, alpamayo: bool, on_disk: bool) -> list[str]:
  """The buttons a model gets, in order."""
  if state in ("starting", "downloading", "verifying", "compiling", "installing"):
    return ["cancel"]
  if state == "ready":
    return ["select", "delete"] if alpamayo else ["select", "recompile", "delete"]
  if state in ("downloaded", "waiting_egpu", "stale"):
    return ["compile", "delete"]
  return ["resume" if on_disk else "download"] + (["delete"] if on_disk else [])


def snapshot(params: Params) -> dict:
  """The list as the UI and dashy show it."""
  status = params.get(store.STATUS_PARAM) or {}
  selected = store.selected(params)
  job = status.get("job") or {}
  rows = []
  for model in catalog.models():
    if job.get("id") == model.id:
      state = job.get("state", "")
    elif store.compiled(model.id):
      state = "ready"
    elif store.downloaded(model.id):
      state = "stale" if store.stale(model.id) else "waiting_egpu" if model.id in status.get("waiting", []) else "downloaded"
    elif (store.model_dir(model.id) / "model.onnx.part.json").is_file() or (model.alpamayo and store.on_disk(model.id)):
      state = "partial"
    else:
      state = "none"
    row = {"id": model.id, "name": model.name, "size": model.size, "date": model.date, "preview": model.preview,
           "recommended": model.recommended, "alpamayo": model.alpamayo, "state": state, "selected": model.id == selected,
           "on_disk": store.on_disk(model.id), "error": status.get("errors", {}).get(model.id, ""),
           "run_ms": store.compiled_info(model.id).get("run_ms")}
    if job.get("id") == model.id:
      row |= {k: job[k] for k in ("progress", "speed", "text") if k in job}
    row["builtin"] = store.builtin(model.id)
    row["actions"] = ["select"] if row["builtin"] else actions(state, model.alpamayo, row["on_disk"])
    rows.append(row)
  return {"models": rows, "selected": selected or "", "offroad": params.get_bool("IsOffroad"), "egpu": bool(status.get("egpu")), "powered": status.get("powered", True),
          "busy": bool(job), "waiting": bool(status.get("waiting")), "list_error": status.get("list_error", "")}


class BigModeld:
  def __init__(self, params: Params | None = None):
    self.params = params or Params()
    self.cancel = threading.Event()
    self.stopping = False
    self.worker: threading.Thread | None = None
    self.job: dict = {}
    self.errors: dict[str, str] = {}
    self.waiting: set[str] = set()
    self.list_error = ""
    self.next_refresh = 0.
    self.egpu = False
    self.powered = True  # False: the last compile found the eGPU without power
    self.next_power_check = 0.
    self.child: subprocess.Popen | None = None
    self.published: dict | None = None
    self.published_time = 0.

  # --- status ---
  def publish(self, force: bool = False) -> None:
    status = {"job": dict(self.job), "errors": dict(self.errors), "waiting": sorted(self.waiting), "egpu": self.egpu, "powered": self.powered, "list_error": self.list_error}
    now = time.monotonic()
    if status != self.published and (force or now - self.published_time >= STATUS_INTERVAL):
      self.params.put(store.STATUS_PARAM, status, block=True)
      self.published, self.published_time = status, now

  # --- jobs, on the worker thread ---
  def _run(self, model: catalog.BigModel, compile_only: bool) -> None:
    try:
      if model.alpamayo:
        self._install_alpamayo(model)
        return
      if not store.downloaded(model.id):
        if compile_only:
          raise FileNotFoundError("download it first")
        self._download(model)
      if self._egpu_ready() and self._pcie_ready(model):
        self.waiting.discard(model.id)
        self._compile(model)
      else:
        self.waiting.add(model.id)
        self._save_info(model, compile_when_connected=True)
    except download.Cancelled:
      self._save_info(model, compile_when_connected=False)
    except Exception as e:
      if not self.cancel.is_set():
        cloudlog.exception(f"big_modeld: {model.id}")
        self.errors[model.id] = str(e)[:300] or type(e).__name__
      self._save_info(model, compile_when_connected=False)
    finally:
      self.job = {}

  def _save_info(self, model: catalog.BigModel, **extra) -> None:
    if model.alpamayo:
      return
    path = store.model_dir(model.id) / "model.json"
    if path.parent.is_dir() and not self.stopping:  # stopped by the car starting: a waiting compile stays wanted
      # the name too, so the model still has one if the index drops it
      store.write_json(path, {**store.read_json(path), "name": model.name, "size": model.size, "date": model.date, "input_values": model.input_values, **extra})

  def _download(self, model: catalog.BigModel) -> None:
    self.job = {"id": model.id, "state": "downloading", "progress": 0}
    store.model_dir(model.id).mkdir(parents=True, exist_ok=True)
    self._save_info(model)
    samples: list[tuple[float, int]] = []

    def progress(have: int, size: int) -> None:
      state = "downloading" if have < size else "verifying"
      self.job = {"id": model.id, "state": state, "progress": int(100 * have / size), "speed": round(download.wait_speed(samples, have) / 1e6, 1)}
    download.download(model.id, model.size, store.onnx_path(model.id), progress, self.cancel)

  def _compile(self, model: catalog.BigModel) -> None:
    folder = store.model_dir(model.id)
    self.job = {"id": model.id, "state": "compiling", "text": "prepare"}
    (folder / "compiled.json").unlink(missing_ok=True)
    store.pkl_path(model.id).unlink(missing_ok=True)
    output = folder / "model.pkl.tmp"
    output.unlink(missing_ok=True)
    if shutil.disk_usage(folder).free < COMPILE_SPACE * model.size:
      raise OSError(f"not enough space: {COMPILE_SPACE * model.size / 1e9:.1f} GB needed")
    env = compile_env.environment(self.cancel)
    command = [sys.executable, str(Path(__file__).with_name("compile_model.py")), str(store.onnx_path(model.id)), str(output),
               "--input-values", json.dumps(model.input_values)]
    lines = self._child(command, env, folder, folder / "compile.log", "compiling", model.id, COMPILE_TIMEOUT)
    error = next((line.removeprefix("ERROR ") for line in lines if line.startswith("ERROR ")), None)
    if error is not None or "STAGE done" not in lines or not output.is_file():
      raise RuntimeError(error or f"compiling failed: {self._last_error(lines)}")
    run_ms = next((float(line.removeprefix("TIME ")) for line in lines if line.startswith("TIME ")), None)
    os.replace(output, store.pkl_path(model.id))
    store.write_json(folder / "compiled.json", {
      "version": store.ARTIFACT_VERSION, "tinygrad": store.tinygrad_id(), "size": store.pkl_path(model.id).stat().st_size,
      "input_values": model.input_values, "run_ms": run_ms})
    self._save_info(model, compile_when_connected=False)
    cloudlog.warning(f"big_modeld: compiled {model.name}, {run_ms} ms per run")

  @staticmethod
  def _last_error(lines: list[str]) -> str:
    return next((line.strip() for line in reversed(lines) if line.strip() and not line.startswith(("STAGE", "TIME", " "))), "no output, see compile.log")

  def _install_alpamayo(self, model: catalog.BigModel) -> None:
    from openpilot.selfdrive.alpamayo import install
    self.job = {"id": model.id, "state": "installing", "text": "prepare"}
    if shutil.disk_usage(store.root().parent).free < 1.5 * model.size:
      raise OSError(f"not enough space: {1.5 * model.size / 1e9:.1f} GB needed")
    install.ROOT.mkdir(parents=True, exist_ok=True)
    install.STATUS.unlink(missing_ok=True)

    def progress() -> None:
      status = store.read_json(install.STATUS)
      job = {"id": model.id, "state": "installing", "text": str(status.get("text", "prepare"))[:80]}
      if status.get("total"):
        job["progress"] = int(100 * status.get("received", 0) / status["total"])
      self.job = job
    lines = self._child([sys.executable, "-m", "openpilot.selfdrive.alpamayo.install", model.id], dict(os.environ), Path(BASEDIR), install.ROOT / "install.log",
                        "installing", model.id, 3 * 3600., progress)
    if not store.alpamayo_installed(model.id):
      raise RuntimeError(store.read_json(install.STATUS).get("text") or self._last_error(lines))

  def _child(self, command: list[str], env: dict, cwd: Path, log: Path, state: str, model_id: str, timeout: float, progress=None) -> list[str]:
    """Runs a command in its own process group and returns its output. Cancelled ends the whole group."""
    end = time.monotonic() + timeout
    with open(log, "w") as f:
      self.child = subprocess.Popen(command, env=env, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
      try:
        while self.child.poll() is None:
          if self.cancel.wait(0.5):
            raise download.Cancelled
          if time.monotonic() > end:
            raise TimeoutError(f"stopped after {timeout / 60:.0f} minutes")
          if progress is not None:
            progress()
          else:
            stages = [line[6:].strip() for line in _lines(log) if line.startswith("STAGE ")]
            self.job = {"id": model_id, "state": state, "text": stages[-1] if stages else "prepare"}
      finally:
        self.kill_child()
    return _lines(log)

  def kill_child(self) -> None:
    child = self.child
    if child is None:
      return
    try:
      os.killpg(child.pid, signal.SIGKILL)  # compilers it started as well: the eGPU has to be free when modeld starts
    except (ProcessLookupError, PermissionError):
      pass
    child.wait()
    self.child = None

  # --- main thread ---
  @staticmethod
  def _egpu_ready() -> bool:
    from openpilot.selfdrive.modeld.helpers import chestnut_present
    return chestnut_present()

  def _pcie_ready(self, model: catalog.BigModel) -> bool:
    """The bridge is on USB before the GPU works. Without its 12 V the compile waits, as without an eGPU."""
    self.job = {"id": model.id, "state": "compiling", "text": "power"}
    self.powered = egpu.wait_for_pcie(PCIE_WAIT, self.cancel.is_set)
    if self.cancel.is_set():
      raise download.Cancelled
    self.next_power_check = time.monotonic() + POWER_RETRY
    return self.powered

  def busy(self) -> bool:
    return self.worker is not None and self.worker.is_alive()

  def start(self, model_id: str, compile_only: bool = False) -> None:
    model = catalog.find(model_id)
    if model is None or self.busy():
      return
    if not compile_only and self.waiting - {model_id}:
      return  # one at a time: the last download has to be compiled (or deleted) first
    self.errors.pop(model_id, None)
    self.cancel.clear()
    self.job = {"id": model_id, "state": "starting"}
    self.worker = threading.Thread(target=self._run, args=(model, compile_only), daemon=True)
    self.worker.start()

  def stop_job(self) -> None:
    self.cancel.set()
    self.kill_child()
    if self.worker is not None:
      self.worker.join(timeout=10)

  def delete(self, model_id: str) -> None:
    if self.job.get("id") == model_id:
      self.stop_job()
    if store.selected(self.params) == model_id:
      self.params.remove(store.SELECTED_PARAM)
    self.waiting.discard(model_id)
    self.errors.pop(model_id, None)
    folder = store.model_dir(model_id)
    if model_id in store.ALPAMAYO_IDS:
      from openpilot.selfdrive.alpamayo import edge_c4
      edge_c4.path(model_id).unlink(missing_ok=True)
      if any(store.on_disk(m) for m in store.ALPAMAYO_IDS):
        return  # the other one still needs the shared base
    if folder.is_dir():
      (folder / "compiled.json").unlink(missing_ok=True)  # first: a delete the car interrupts must not leave a model that looks ready
      (folder / "installed").unlink(missing_ok=True)
      shutil.rmtree(folder)

  def handle_request(self) -> None:
    message = self.params.get(store.REQUEST_PARAM)
    if not isinstance(message, dict):
      return
    self.params.remove(store.REQUEST_PARAM)
    action, model_id = message.get("action"), message.get("id")
    if action == "refresh":
      self.next_refresh = 0.
    elif action == "cancel":
      self.stop_job()
    elif store.valid_id(model_id):
      if action == "download":
        self.start(model_id)
      elif action == "compile":
        self.start(model_id, compile_only=True)
      elif action == "delete":
        self.delete(model_id)

  def refresh(self) -> None:
    now = time.monotonic()
    if now < self.next_refresh or self.busy():
      return
    try:
      catalog.refresh()
      self.list_error, self.next_refresh = "", now + REFRESH_INTERVAL
    except Exception as e:  # offline: the last list stays
      self.list_error, self.next_refresh = str(e)[:200], now + REFRESH_RETRY

  def compile_waiting(self) -> None:
    """A compile that was wanted before the eGPU was connected, or before this openpilot brought another tinygrad."""
    if self.busy() or not self.egpu or (not self.powered and time.monotonic() < self.next_power_check):
      return
    selected = store.selected(self.params)
    for path in sorted(store.root().glob("*/model.json")):
      model_id = path.parent.name
      if not store.valid_id(model_id) or model_id in self.errors or store.compiled(model_id) or not store.downloaded(model_id):
        continue
      if store.read_json(path).get("compile_when_connected") or (model_id == selected and store.stale(model_id)):
        self.start(model_id, compile_only=True)
        return

  def update(self) -> None:
    self.egpu = self._egpu_ready()
    if not self.egpu:
      self.powered = True  # nothing is known about the next one
      if self.job or self.waiting or store.selected(self.params):
        egpu.use_port_as_host()
    self.handle_request()
    self.refresh()
    self.compile_waiting()
    self.publish()


def _lines(path: Path) -> list[str]:
  try:
    with open(path, errors="replace") as f:
      return f.read().replace("\r", "\n").splitlines()
  except OSError:
    return []


def clean_up() -> None:
  """Leftovers of a compile the car interrupted."""
  if store.root().is_dir():
    for path in store.root().glob("*/model.pkl.tmp"):
      path.unlink(missing_ok=True)


def main() -> None:
  daemon = BigModeld()
  exit_event = threading.Event()

  def stop(*_) -> None:
    # manager waits 5 s before SIGKILL. Kill the compiler here: it holds the eGPU that modeld opens next
    daemon.stopping = True
    daemon.cancel.set()
    exit_event.set()
    child = daemon.child
    if child is not None:
      try:
        os.killpg(child.pid, signal.SIGKILL)
      except (ProcessLookupError, PermissionError):
        pass
  signal.signal(signal.SIGINT, stop)
  signal.signal(signal.SIGTERM, stop)

  clean_up()
  waiting = {p.parent.name for p in store.root().glob("*/model.json") if store.read_json(p).get("compile_when_connected")} if store.root().is_dir() else set()
  daemon.waiting = {m for m in waiting if store.valid_id(m) and store.downloaded(m) and not store.compiled(m)}
  while not exit_event.wait(0.5):
    try:
      daemon.update()
    except Exception:
      cloudlog.error(f"big_modeld: {traceback.format_exc()}")
      exit_event.wait(5)
  if daemon.worker is not None:
    daemon.worker.join(timeout=3)


if __name__ == "__main__":
  main()

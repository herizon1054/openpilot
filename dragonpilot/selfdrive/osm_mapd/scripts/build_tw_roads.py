#!/usr/bin/env python3
import gzip
import hashlib
import math
import os
import struct
import time

ROAD_CLASSES = ['motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street',
                'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link']
CLASS_OF = {c: i for i, c in enumerate(ROAD_CLASSES)}
MAGIC = b'TWRD'
VERSION = 1
HEADER = struct.Struct('<4sHHIIIIIIIII')
CENTER = struct.Struct('<iiBBBx')
LINK = struct.Struct('<II')
WAY = struct.Struct('<IHBBbBxxII')
POINT = struct.Struct('<iiB')
GRID = struct.Struct('<II')
NO_STR = 0xFFFFFFFF
CELL_M = 100.
KX = 111320. * math.cos(math.radians(23.5))
KY = 110540.
LON0, LAT0 = 119.0, 21.5

K_SIGNAL, K_CROSSING, K_JUNCTION = 1, 2, 3
CENTER_MERGE_M = 25.        # 這個距離內的路口節點合併成一個中心
LINK_SIGNAL_M = 40.         # 號誌點對應到這個距離內最近的路口中心
LINK_JUNCTION_M = 25.
F_FWD, F_BWD = 4, 8
F_RAIL = 16                 # 鐵路平交道
W_ONEWAY, W_ONEWAY_REV, W_BRIDGE, W_TUNNEL = 1, 2, 4, 8


def log(*a):
  print(*a, flush=True)


def cell_of(lat, lon):
  return int((lat - LAT0) * KY // CELL_M) * 8192 + int((lon - LON0) * KX // CELL_M)


def xy(lat, lon):
  return (lon - LON0) * KX, (lat - LAT0) * KY


def maxspeed_of(tags):
  v = (tags.get('maxspeed') or '').strip()
  if not v:
    return 0
  try:
    n = int(float(v.split()[0].split(';')[0]))
    if 'mph' in v:
      n = round(n * 1.609)
    return n if 0 < n < 255 else 0
  except ValueError:
    return 0


def road_identity(tags):
  return tags.get('name') or tags.get('ref') or f"_{tags.get('highway')}"


def signal_point_kind(tags):
  hw, cr = tags.get('highway'), tags.get('crossing')
  if hw == 'traffic_signals':
    k = K_CROSSING if cr == 'traffic_signals' else K_SIGNAL
  elif hw == 'crossing' and (cr == 'traffic_signals' or tags.get('crossing:signals') == 'yes'):
    k = K_CROSSING
  else:
    return 0
  d = tags.get('traffic_signals:direction') or tags.get('direction')
  return k | (F_FWD if d == 'forward' else F_BWD if d == 'backward' else 0)


def build_roads(pbf, out_dir, osm_unix):
  import osmium

  # 1. 號誌節點（不需要座標）
  class Sig(osmium.SimpleHandler):
    def __init__(self):
      super().__init__()
      self.sig = {}

    def node(self, n):
      k = signal_point_kind(n.tags)
      if n.tags.get('railway') == 'level_crossing':
        k |= F_RAIL
      if k:
        self.sig[n.id] = k

  t = time.time()
  hs = Sig()
  hs.apply_file(pbf)
  log(f'道路：號誌節點 {len(hs.sig)} 個（{time.time() - t:.0f} 秒）')

  # 2. 路口候選：被兩條以上收錄道路用到的節點，記下每個節點的道路識別與路臂數
  seen, multi = set(), set()

  class Use(osmium.SimpleHandler):
    def way(self, w):
      if w.tags.get('highway') not in CLASS_OF:
        return
      for nd in w.nodes:
        r = nd.ref
        if r in seen:
          multi.add(r)
        else:
          seen.add(r)

  t = time.time()
  Use().apply_file(pbf)
  seen.clear()
  log(f'道路：共用節點 {len(multi)} 個（{time.time() - t:.0f} 秒）')
  jn = {}  # node -> [第一條路識別, 有不同的路, 路臂數]

  class Junc(osmium.SimpleHandler):
    def way(self, w):
      if w.tags.get('highway') not in CLASS_OF:
        return
      ident = road_identity(w.tags)
      nodes = w.nodes
      n = len(nodes)
      closed = n > 2 and nodes[0].ref == nodes[n - 1].ref
      for i in range(n):
        r = nodes[i].ref
        if r not in multi or (closed and i == n - 1):
          continue
        arms = 1 if (i == 0 or i == n - 1) and not closed else 2
        e = jn.get(r)
        if e is None:
          jn[r] = [ident, False, arms]
        else:
          if ident != e[0]:
            e[1] = True
          e[2] += arms

  t = time.time()
  Junc().apply_file(pbf)
  junction = {r: e[2] for r, e in jn.items() if e[1] and e[2] >= 3}   # node -> 路臂數
  multi.clear()
  jn.clear()
  log(f'道路：路口 {len(junction)} 個節點（{time.time() - t:.0f} 秒）')

  # 3. 道路線形（需要座標）
  ways, pts, strings, sidx, jpos = [], [], [], {}, {}

  def sid(s):
    if not s:
      return NO_STR
    i = sidx.get(s)
    if i is None:
      i = sidx[s] = len(strings)
      strings.append(s)
    return i

  class Ways(osmium.SimpleHandler):
    def way(self, w):
      tg = w.tags
      cls = CLASS_OF.get(tg.get('highway'))
      if cls is None:
        return
      coords = []
      for nd in w.nodes:
        if not nd.location.valid():
          continue
        r = nd.ref
        k = hs.sig.get(r, 0)
        if r in junction:
          jpos[r] = (nd.location.lat, nd.location.lon)
          if not k & 3:
            k |= K_JUNCTION
        coords.append((nd.location.lat, nd.location.lon, k))
      if len(coords) < 2:
        return
      ow = tg.get('oneway')
      f = W_ONEWAY if ow in ('yes', 'true', '1') or (ow is None and (tg.get('junction') == 'roundabout' or cls in (0, 8)))\
        else W_ONEWAY_REV if ow == '-1' else 0
      if tg.get('bridge') not in (None, 'no'):
        f |= W_BRIDGE
      if tg.get('tunnel') not in (None, 'no'):
        f |= W_TUNNEL
      try:
        layer = max(-5, min(5, int(tg.get('layer') or 0)))
      except ValueError:
        layer = 0
      # 太長的路拆成 60000 點以內（n_points 是 u16）
      for s in range(0, len(coords) - 1, 60000):
        part = coords[s:s + 60001]
        ways.append((len(pts), len(part), cls, f, layer, maxspeed_of(tg), sid(tg.get('name')), sid(tg.get('ref'))))
        pts.extend(part)

  t = time.time()
  Ways().apply_file(pbf, locations=True, idx='sparse_mem_array')
  log(f'道路：{len(ways)} 條、{len(pts)} 點（{time.time() - t:.0f} 秒）')

  # 4. 路口中心
  centers, links = make_centers(jpos, junction, pts)
  log(f'道路：路口節點 {len(jpos)} 個 → 路口中心 {len(centers)} 個（有號誌 {sum(1 for c in centers if c[3] & 1)}）、'
      f'對應 {len(links)} 點')

  # 5. 空間索引：每個線段經過的 100 m 格子
  grid = []
  for first, n, *_ in ways:
    for i in range(first, first + n - 1):
      (la1, lo1, _), (la2, lo2, _) = pts[i], pts[i + 1]
      x1, y1 = xy(la1, lo1)
      x2, y2 = xy(la2, lo2)
      steps = max(1, int(math.hypot(x2 - x1, y2 - y1) / (CELL_M / 2)))
      cells = set()
      for k in range(steps + 1):
        a = k / steps
        cells.add(cell_of(la1 + (la2 - la1) * a, lo1 + (lo2 - lo1) * a))
      for c in cells:
        grid.append((c, i))
  grid.sort()
  log(f'道路：索引 {len(grid)} 筆')

  raw = bytearray()
  sb = [s.encode('utf-8') for s in strings]
  raw += HEADER.pack(MAGIC, VERSION, 0, len(ways), len(pts), len(strings), sum(len(b) for b in sb), len(grid),
                     len(centers), len(links), int(time.time()), osm_unix)
  for w in ways:
    raw += WAY.pack(*w)
  for la, lo, k in pts:
    raw += POINT.pack(round(la * 1e7), round(lo * 1e7), k)
  off = 0
  for b in sb:
    raw += struct.pack('<I', off)
    off += len(b)
  raw += struct.pack('<I', off)
  for b in sb:
    raw += b
  for c, s in grid:
    raw += GRID.pack(c, s)
  for la, lo, n, f, arms in centers:
    raw += CENTER.pack(round(la * 1e7), round(lo * 1e7), min(n, 255), f, min(arms, 255))
  for pi, ci in links:
    raw += LINK.pack(pi, ci)
  path = os.path.join(out_dir, 'tw_roads.bin.gz')
  data = gzip.compress(bytes(raw), 9, mtime=0)
  with open(path, 'wb') as f:
    f.write(data)
  n_sig = sum(1 for p in pts if p[2] & 3 in (K_SIGNAL, K_CROSSING))
  n_jct = sum(1 for p in pts if p[2] & 3 == K_JUNCTION)
  n_rail = sum(1 for p in pts if p[2] & F_RAIL)
  log(f'道路：{path}（{len(data) / 1e6:.1f} MB，解壓 {len(raw) / 1e6:.1f} MB）、道路上的號誌點 {n_sig}、路口點 {n_jct}、平交道 {n_rail}')
  return {'file': 'tw_roads.bin.gz', 'format': VERSION, 'ways': len(ways), 'points': len(pts), 'signals': n_sig,
          'junctions': n_jct, 'level_crossings': n_rail, 'centers': len(centers), 'signal_centers': sum(1 for c in centers if c[3] & 1), 'size': len(data), 'raw_size': len(raw), 'sha256': hashlib.sha256(data).hexdigest()}


def make_centers(jpos, arms_of, pts):
  """路口節點 25 m 內合併成中心；號誌點 / 路口點對應最近的中心 → (centers[(lat, lon, n, flags, arms)], links[(point, center)])"""
  cell = CENTER_MERGE_M
  grid, acc = {}, []
  for r in sorted(jpos):                         # 固定順序，輸出可重現
    la, lo = jpos[r]
    x, y = xy(la, lo)
    gx, gy = int(x // cell), int(y // cell)
    hit = None
    for dy in (-1, 0, 1):
      for dx in (-1, 0, 1):
        for idx in grid.get((gx + dx, gy + dy), ()):
          c = acc[idx]
          if math.hypot(x - c[0] / c[2], y - c[1] / c[2]) < CENTER_MERGE_M:
            hit = idx
            break
        if hit is not None:
          break
      if hit is not None:
        break
    if hit is None:
      grid.setdefault((gx, gy), []).append(len(acc))
      acc.append([x, y, 1, arms_of[r]])
    else:
      c = acc[hit]
      c[0] += x; c[1] += y; c[2] += 1; c[3] += arms_of[r]
  cxy = [(c[0] / c[2], c[1] / c[2]) for c in acc]
  cg = {}
  for i, (x, y) in enumerate(cxy):
    cg.setdefault((int(x // LINK_SIGNAL_M), int(y // LINK_SIGNAL_M)), []).append(i)
  flags = [0] * len(acc)
  links = []
  for pi, (la, lo, f) in enumerate(pts):
    k = f & 3
    if not k:
      continue
    lim = LINK_JUNCTION_M if k == K_JUNCTION else LINK_SIGNAL_M
    x, y = xy(la, lo)
    gx, gy = int(x // LINK_SIGNAL_M), int(y // LINK_SIGNAL_M)
    best, bd = None, lim
    for dy in (-1, 0, 1):
      for dx in (-1, 0, 1):
        for i in cg.get((gx + dx, gy + dy), ()):
          d = math.hypot(x - cxy[i][0], y - cxy[i][1])
          if d <= bd:
            best, bd = i, d
    if best is not None:
      links.append((pi, best))
      if k == K_SIGNAL:
        flags[best] |= 1
      elif k == K_CROSSING:
        flags[best] |= 2
  centers = [(LAT0 + y / KY, LON0 + x / KX, c[2], flags[i], c[3]) for i, ((x, y), c) in enumerate(zip(cxy, acc))]
  return centers, links


def read_roads(path):
  """自我檢查 / 測試用：讀回 tw_roads.bin.gz → (header, ways, pts, strings, grid)"""
  raw = gzip.decompress(open(path, 'rb').read())
  h = HEADER.unpack_from(raw, 0)
  assert h[0] == MAGIC and h[1] == VERSION
  nw, npt, ns, nsb, ng, nc, nl = h[3:10]
  o = HEADER.size
  ways = [WAY.unpack_from(raw, o + i * WAY.size) for i in range(nw)]
  o += nw * WAY.size
  pts = [POINT.unpack_from(raw, o + i * POINT.size) for i in range(npt)]
  o += npt * POINT.size
  offs = struct.unpack_from(f'<{ns + 1}I', raw, o)
  o += (ns + 1) * 4
  strs = [raw[o + offs[i]:o + offs[i + 1]].decode('utf-8') for i in range(ns)]
  o += nsb
  grid = [GRID.unpack_from(raw, o + i * GRID.size) for i in range(ng)]
  o += ng * GRID.size
  centers = [CENTER.unpack_from(raw, o + i * CENTER.size) for i in range(nc)]
  o += nc * CENTER.size
  links = [LINK.unpack_from(raw, o + i * LINK.size) for i in range(nl)]
  assert o + nl * LINK.size == len(raw)
  return h, ways, pts, strs, grid, centers, links


# ---------------------------------------------------------------------------------------------
def main(argv=None):
  import argparse
  ap = argparse.ArgumentParser(description='產生 tw_roads.bin.gz（osm_mapd TWRD 圖資）')
  ap.add_argument('--pbf', required=True, help='taiwan-latest.osm.pbf')
  ap.add_argument('--out', default='out')
  a = ap.parse_args(argv)
  os.makedirs(a.out, exist_ok=True)
  r = build_roads(a.pbf, a.out, int(os.path.getmtime(a.pbf)))
  log(r)
  return 0


if __name__ == '__main__':
  raise SystemExit(main())

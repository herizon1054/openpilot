# -*- coding: utf-8 -*-
"""
警政署「測速執法設置點」(NPA_TD1.csv) 解析與清洗

輸出每筆設置點的結構化資料：
  - heading_deg : 受拍攝車流的「行進方位角」(0=北 90=東)，可能多個；空 = 雙向/未知
  - bidir       : 是否雙向
  - dest_text   : 只寫「往XX方向」無法換成方位的，保留原文（交給 OSM 吸附後的道路方向 + 覆寫檔處理）
  - limit / limit_by_heading : 速限；「南向60北向70」這類分向速限會拆開
  - section     : 區間測速
  - redlight    : 兼闖紅燈
  - flags       : 資料品質旗標（座標出界、與同分局點位離群、重複座標…）

純 Python，不依賴第三方套件（Windows 11 / GitHub Actions / comma 都能跑）。
"""
import csv
import hashlib
import math
import re
import statistics
from collections import defaultdict

# 台澎金馬大致範圍（含金門 118.1E、東引不在資料內）
TW_BBOX = (21.85, 26.45, 118.10, 122.10)  # lat_min, lat_max, lon_min, lon_max

CARDINAL = {
  "北": 0.0, "東北": 45.0, "東": 90.0, "東南": 135.0,
  "南": 180.0, "西南": 225.0, "西": 270.0, "西北": 315.0,
}
_CARD_RE = "(東北|東南|西北|西南|東|西|南|北)"

FULLWIDTH = str.maketrans({"（": "(", "）": ")", "　": " ", "ｋ": "k", "ｍ": "m", "Ｋ": "K", "Ｍ": "M"})


def norm(s):
  return (s or "").translate(FULLWIDTH).strip()


def haversine_m(lat1, lon1, lat2, lon2):
  r = 6371008.8
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dp, dl = p2 - p1, math.radians(lon2 - lon1)
  a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
  return 2 * r * math.asin(math.sqrt(a))


def stable_id(address, direct, lat, lon):
  key = f"{address}|{direct}|{lat:.5f}|{lon:.5f}".encode("utf-8")
  return int(hashlib.sha1(key).hexdigest()[:8], 16)


def parse_direction(direct, address=""):
  """回傳 dict(headings, bidir, dest_text, limit_by_heading, section, redlight, axis)"""
  d = norm(direct)
  a = norm(address)
  out = dict(headings=[], bidir=False, dest_text="", limit_by_heading={},
             section=("區間" in d or "區間" in a), redlight=("闖紅燈" in d), axis=None)

  # 1) 分向速限：南向60北向70
  per = re.findall(_CARD_RE + r"向(\d{2,3})", d)
  if per:
    for c, lim in per:
      out["headings"].append(CARDINAL[c])
      out["limit_by_heading"][CARDINAL[c]] = int(lim)
    out["bidir"] = len(per) > 1
    return out

  core = re.sub(r"\(.*?\)", "", d).strip()  # 去掉 (區間測速)(超速闖紅燈)…

  # 2) 雙向類（括號內寫「(雙向)」也算，例：東往西(雙向)）
  if re.search(r"雙向|相向|多向|南北向|東西向|^南北$|^東西$|北南雙向", d) and not re.search(_CARD_RE + r"向\d", d) or \
     ("南向北" in d and "北向南" in d):
    out["bidir"] = True
    if re.search(r"南北|北南", d):
      out["axis"] = 0.0
    elif "東西" in d:
      out["axis"] = 90.0
    return out

  # 3) 「X向Y」「X往Y」「由X向Y」→ 行進方向 = Y
  m = re.search(_CARD_RE + r"(?:向|往)" + _CARD_RE, core)
  if m:
    out["headings"].append(CARDINAL[m.group(2)])
    return out

  # 4) 南下 / 北上
  if "南下" in core:
    out["headings"].append(180.0)
    return out
  if "北上" in core:
    out["headings"].append(0.0)
    return out

  # 5) 往X / X向 / X行（單一方位）
  m = re.search(r"往" + _CARD_RE + r"(?:上|下)?(?:方向)?$", core) or \
      re.fullmatch(_CARD_RE + r"(?:向|行|往)(?:車道)?", core)
  if m:
    out["headings"].append(CARDINAL[m.group(1)])
    return out

  # 6) 單向但沒寫方向、或「往大溪方向」這種地名 → 從地址補（國道/快速道路常把方向寫在地址）
  m = re.search(r"(南向|北向|東向|西向|南下|北上|東行|西行|往東|往西|往南|往北)", a)
  if m:
    t = m.group(1)
    c = t.replace("向", "").replace("往", "").replace("下", "").replace("上", "").replace("行", "")
    if t == "南下":
      c = "南"
    elif t == "北上":
      c = "北"
    out["headings"].append(CARDINAL[c])
    return out

  if "雙向" in a:
    out["bidir"] = True
    return out

  out["dest_text"] = core  # 例：往大溪方向、單向、往下山
  return out


def load_npa_csv(path):
  rows = []
  with open(path, encoding="utf-8-sig", newline="") as f:
    for i, r in enumerate(csv.DictReader(f), start=2):  # 行號對應原檔
      if r.get("CityName") == "設置縣市":  # 第二行中文表頭
        continue
      try:
        lat, lon = float(r["Latitude"]), float(r["Longitude"])
      except (TypeError, ValueError):
        lat = lon = float("nan")
      addr = norm(r["Address"])
      direct = norm(r["direct"])
      try:
        limit = int(float(r["limit"]))
      except (TypeError, ValueError):
        limit = 0
      p = parse_direction(direct, addr)
      rec = dict(
        line=i, city=norm(r["CityName"]), region=norm(r["RegionName"]), address=addr,
        dept=norm(r["DeptNm"]), branch=norm(r["BranchNm"]), lat=lat, lon=lon,
        direct=direct, limit=limit, flags=[], **p,
      )
      rec["freeway"] = rec["city"].startswith("國道") or bool(re.search(r"國道|快速(公|道)路|台6[1-8]線|台7[2-8]線|台8[2-8]線|高架|五楊", addr))
      rec["truck_limit"] = 80 if "大貨車速限80" in addr else 0
      rec["id"] = stable_id(addr, direct, lat, lon)
      rows.append(rec)
  return rows


def flag_anomalies(rows, branch_outlier_km=25.0, region_outlier_km=18.0):
  # 出界
  for r in rows:
    la, lo = r["lat"], r["lon"]
    if not (TW_BBOX[0] <= la <= TW_BBOX[1] and TW_BBOX[2] <= lo <= TW_BBOX[3]):
      r["flags"].append("座標超出台灣範圍")

  # 與同分局其他點位離群（國道/港警/保二不比，轄區本來就大）
  def outlier(groups, thr_km, label):
    for g in groups.values():
      if len(g) < 3:
        continue
      mla = statistics.median(x["lat"] for x in g)
      mlo = statistics.median(x["lon"] for x in g)
      for r in g:
        dkm = haversine_m(r["lat"], r["lon"], mla, mlo) / 1000
        if dkm > thr_km:
          r["flags"].append(f"離同{label}中位點{dkm:.0f}km")

  local = [r for r in rows if not r["city"].startswith("國道") and "保二" not in r["dept"] and "港警" not in r["dept"]]
  g_branch, g_region = defaultdict(list), defaultdict(list)
  for r in local:
    if r["branch"]:
      g_branch[(r["city"], r["branch"])].append(r)
    reg = r["region"].replace(r["city"], "").replace("福建省", "")
    if reg:
      g_region[(r["city"], reg)].append(r)
  outlier(g_branch, branch_outlier_km, "分局")
  outlier(g_region, region_outlier_km, "鄉鎮")

  # 國道：同一國道同一方向，里程與座標順序應單調；這裡先做簡單檢查：里程相近卻相距很遠
  fw = defaultdict(list)
  for r in rows:
    m = re.match(r"(國道\S+?號|國道3甲)(南|北|東|西)向([\d.]+)公里", r["address"].replace("國道三甲", "國道3甲"))
    if m:
      fw[m.group(1)].append((float(m.group(3)), r))
  def km_ok(a, b):
    dk = abs(a[0] - b[0]) * 1000
    dd = haversine_m(a[1]["lat"], a[1]["lon"], b[1]["lat"], b[1]["lon"])
    return dd <= dk * 1.6 + 2500  # 直線距離不可能比里程差大太多
  for lst in fw.values():
    lst.sort(key=lambda x: x[0])
    n = len(lst)
    for i in range(n):
      nb = [lst[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n]
      bad = sum(not km_ok(lst[i], x) for x in nb)
      if nb and bad >= max(2, len(nb) - 1):  # 跟大多數鄰居都對不上 → 這點有問題
        lst[i][1]["flags"].append("國道里程與座標不符")

  # 重複座標但地址不同
  seen = defaultdict(list)
  for r in rows:
    seen[(round(r["lat"], 5), round(r["lon"], 5))].append(r)
  for lst in seen.values():
    if len({x["address"] for x in lst}) > 1:
      for r in lst:
        r["flags"].append("與其他地址座標完全相同")

  for r in rows:
    if r["dest_text"]:
      r["flags"].append("方向為地名需人工/OSM判定")
    if r["section"]:
      r["flags"].append("區間測速僅單一座標")
  return rows

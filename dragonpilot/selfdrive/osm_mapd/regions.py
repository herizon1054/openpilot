"""圖資地區清單。繁體中文只顯示台灣、簡體中文只顯示中國大陸各省，其他語言兩邊都顯示。

每個地區一個參數（dp_osm_region_<id>，見 dragonpilot/settings/min-feat.lon.osm-e2e.py）：
開 = 下載並保持更新，關 = 刪除。裝置設定頁和 dashy 都只改這個參數，下載 / 刪除由 osm_data.py 執行。
"""
TAIWAN = "tw"
CHINA = ("beijing", "tianjin", "hebei", "shanxi", "inner-mongolia", "liaoning", "jilin", "heilongjiang", "shanghai", "jiangsu",
         "zhejiang", "anhui", "fujian", "jiangxi", "shandong", "henan", "hubei", "hunan", "guangdong", "guangxi", "hainan",
         "chongqing", "sichuan", "guizhou", "yunnan", "tibet", "shaanxi", "gansu", "qinghai", "ningxia", "xinjiang")
ALL = (TAIWAN, *CHINA)


def param_of(region: str) -> str:
  return "dp_osm_region_" + region.replace("-", "_")


def name_of(region: str) -> str:
  """英文名稱，也是翻譯的 msgid"""
  return region.replace("-", " ").title() if region != TAIWAN else "Taiwan"


def visible(language: str) -> tuple[str, ...]:
  if language == "zh-CHT":
    return (TAIWAN,)
  if language == "zh-CHS":
    return CHINA
  return ALL

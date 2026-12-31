"""dp - 動態 E2E（OSM）的程式掛掉時，只是少了「要求 e2e」，不能擋接合。"""

OSM_PROCS = frozenset(("osm_mapd", "gps_ins_fuser"))


def without_osm_procs(not_running: set[str]) -> set[str]:
  return not_running - OSM_PROCS

# TWRD 測試地圖

- `gen_test_osm.py`：與 opview tools/osm_signals/gen_test_osm.py 相同的合成地圖（中山路 / 民生路 / 市民高架道路 / 側車道 / 分隔道路 / 平交道）
- `tw_roads.bin.gz`：`python3 gen_test_osm.py && python3 ../../scripts/build_tw_roads.py --pbf t.osm --out .`
- `tw_roads_ground.bin.gz`：合成 DTM（地形 H = 10 + 0.01·ΔE + 0.02·ΔN，原點 121.49E 25.04N 的 TM2 座標）經
  `scripts/build_tw_ground.py` 取樣

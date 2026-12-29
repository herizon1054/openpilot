// Package matcher 單元測試：驗證 roadPath 5m 緊鄰點合併、前後至少 3 控制點補足、
// 向心 Catmull-Rom (alpha=0.5) 解析曲率精度與消除 30~50m 提前洩漏。
// Author: Candy
package matcher

import (
	"math"
	"testing"

	"github.com/Candy0707/osm_mapd/internal/types"
)

func rpOffsetLatLon(originLat, originLon, northM, eastM float64) (float64, float64) {
	const metersPerDeg = 111320.0
	lat := originLat + northM/metersPerDeg
	lon := originLon + eastM/(metersPerDeg*math.Cos(originLat*math.Pi/180.0))
	return lat, lon
}

func TestRoadPathMerge5mAndMin3Points(t *testing.T) {
	const oLat, oLon = 22.7250, 120.3050

	// 車後：每 2m 放一點直到 -20m，驗證 5m 合併後仍保留至少 3 點且相鄰間距 >= 5m
	var back []pathSample
	for d := -24.0; d <= -2.0; d += 2.0 {
		lat, lon := rpOffsetLatLon(oLat, oLon, d, 0)
		back = append(back, pathSample{lat: lat, lon: lon, distM: d, bearing: 0})
	}
	// 車前：模擬高速長直路，節點相距 150m（300m 內只有 2 點，應自動往後補滿第 3 點 450m）
	fwd := []pathSample{{lat: oLat, lon: oLon, distM: 0, bearing: 0}}
	for _, d := range []float64{150, 300, 450, 600} {
		lat, lon := rpOffsetLatLon(oLat, oLon, d, 0)
		fwd = append(fwd, pathSample{lat: lat, lon: lon, distM: d, bearing: 0})
	}

	ctrl := selectRoadPathControlPoints(back, fwd)
	backCnt, fwdCnt := 0, 0
	for _, p := range ctrl {
		if p.s < 0 {
			backCnt++
		} else if p.s > 0 {
			fwdCnt++
		}
	}
	if backCnt < 3 {
		t.Fatalf("車後合併後應至少有 3 個控制點，實際 %d", backCnt)
	}
	if fwdCnt < 3 {
		t.Fatalf("車前不足 3 點應自動往後補滿 3 點，實際 %d", fwdCnt)
	}
	for i := 1; i < len(ctrl); i++ {
		gap := ctrl[i].s - ctrl[i-1].s
		if gap < roadPathMergeM-1e-6 {
			t.Fatalf("控制點間距不應小於 5m：ctrl[%d].s=%.2f, ctrl[%d].s=%.2f", i-1, ctrl[i-1].s, i, ctrl[i].s)
		}
	}
}

func TestRoadPathCatmullRomCircleCurvature(t *testing.T) {
	const oLat, oLon = 22.7250, 120.3050
	const R = 50.0 // 預期左轉曲率 +0.020 (1/m)

	var back []pathSample
	for _, s := range []float64{-30, -20, -10} {
		north := R * math.Sin(s/R)
		east := -R * (1 - math.Cos(s/R)) // 向西彎 = 朝北行駛之左轉
		lat, lon := rpOffsetLatLon(oLat, oLon, north, east)
		back = append(back, pathSample{lat: lat, lon: lon, distM: s, bearing: 0})
	}
	fwd := []pathSample{{lat: oLat, lon: oLon, distM: 0, bearing: 0}}
	for s := 10.0; s <= 120.0; s += 10.0 {
		north := R * math.Sin(s/R)
		east := -R * (1 - math.Cos(s/R))
		lat, lon := rpOffsetLatLon(oLat, oLon, north, east)
		fwd = append(fwd, pathSample{lat: lat, lon: lon, distM: s, bearing: 0})
	}

	eng := &Engine{}
	var out types.LiveMapDataSP
	eng.computeRoadPath(back, fwd, 15.0, &out)

	if !out.RoadPath.Valid || len(out.RoadPath.X) < 10 {
		t.Fatalf("預期輸出有效 roadPath，實際 len=%d", len(out.RoadPath.X))
	}
	// 檢查中段 (x 約 20..40m) 解析曲率應接近 +0.020 (左正)
	checked := 0
	for i, x := range out.RoadPath.X {
		if x >= 15.0 && x <= 35.0 {
			checked++
			c := float64(out.RoadPath.C[i])
			if math.Abs(c-0.020) > 0.0025 {
				t.Fatalf("R=50m 左彎曲率誤差過大：x=%.1f, got c=%.5f, want ~+0.020", x, c)
			}
		}
	}
	if checked == 0 {
		t.Fatalf("未在 15..35m 區間找到樣本點")
	}
}

func TestRoadPathNoEarlyCurvatureLeakage(t *testing.T) {
	const oLat, oLon = 22.7250, 120.3050
	const R = 50.0

	// 直路 -30m..100m，於 100m 處開始左轉 R=50m
	var back []pathSample
	for _, s := range []float64{-30, -20, -10} {
		lat, lon := rpOffsetLatLon(oLat, oLon, s, 0)
		back = append(back, pathSample{lat: lat, lon: lon, distM: s, bearing: 0})
	}
	fwd := []pathSample{{lat: oLat, lon: oLon, distM: 0, bearing: 0}}
	for s := 20.0; s <= 100.0; s += 20.0 {
		lat, lon := rpOffsetLatLon(oLat, oLon, s, 0)
		fwd = append(fwd, pathSample{lat: lat, lon: lon, distM: s, bearing: 0})
	}
	for ds := 10.0; ds <= 80.0; ds += 10.0 {
		north := 100.0 + R*math.Sin(ds/R)
		east := -R * (1 - math.Cos(ds/R))
		lat, lon := rpOffsetLatLon(oLat, oLon, north, east)
		fwd = append(fwd, pathSample{lat: lat, lon: lon, distM: 100.0 + ds, bearing: 0})
	}

	eng := &Engine{}
	var out types.LiveMapDataSP
	eng.computeRoadPath(back, fwd, 30.0, &out)

	// 舊大弦長會在 50~70m 就嚴重洩漏曲率；改用向心 Catmull-Rom 後，x <= 70m 應保持為 0
	for i, x := range out.RoadPath.X {
		if x >= 0 && x <= 70.0 {
			if math.Abs(float64(out.RoadPath.C[i])) > 0.0005 {
				t.Fatalf("直路段 x=%.1fm 不應提早洩漏曲率：got c=%.5f", x, out.RoadPath.C[i])
			}
		}
	}
}

func TestRoadPathUsesGPSBearingNotNoisySegBearing(t *testing.T) {
	const oLat, oLon = 22.7250, 120.3050

	// 真實道路朝正北 (0°)，但 fwd[0].bearing 模擬短線段量化誤差歪掉 +11°
	var back []pathSample
	for _, s := range []float64{-20, -10} {
		lat, lon := rpOffsetLatLon(oLat, oLon, s, 0)
		back = append(back, pathSample{lat: lat, lon: lon, distM: s, bearing: 0})
	}
	fwd := []pathSample{{lat: oLat, lon: oLon, distM: 0, bearing: 11.0}}
	for _, s := range []float64{20, 60, 100, 150} {
		lat, lon := rpOffsetLatLon(oLat, oLon, s, 0)
		fwd = append(fwd, pathSample{lat: lat, lon: lon, distM: s, bearing: 0})
	}

	eng := &Engine{}
	out := types.LiveMapDataSP{
		LastGPSSpeed:      25.0,
		LastGPSBearingDeg: 0.0,
	}
	eng.computeRoadPath(back, fwd, 25.0, &out)
	if !out.RoadPath.Valid || len(out.RoadPath.X) == 0 {
		t.Fatalf("預期輸出有效 roadPath")
	}
	for i, x := range out.RoadPath.X {
		if x >= 90.0 && x <= 110.0 && math.Abs(float64(out.RoadPath.Y[i])) > 0.2 {
			t.Fatalf("應採用平滑 GPS 航向而非歪掉的線段角：x=%.1f, y=%.2f", x, out.RoadPath.Y[i])
		}
	}
}

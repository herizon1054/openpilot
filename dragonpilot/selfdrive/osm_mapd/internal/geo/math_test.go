// Package geo 單元測試：驗證距離、方位角、投影與 Menger 曲率計算精度。
// Author: Candy
package geo

import (
	"math"
	"testing"
)

func TestHaversineAndBearing(t *testing.T) {
	// 高雄楠梓往北移動約 0.001 度緯度，距離應接近 111.2 公尺，方位角接近 0 度
	d := HaversineDistanceM(22.7280, 120.3000, 22.7290, 120.3000)
	if math.Abs(d-111.2) > 1.0 {
		t.Fatalf("預期距離約 111.2m，實際得到 %.2fm", d)
	}
	b := BearingDeg(22.7280, 120.3000, 22.7290, 120.3000)
	if AngleDiffDeg(b, 0.0) > 0.5 {
		t.Fatalf("預期方位角接近 0 度，實際得到 %.2f", b)
	}
}

func TestSignedMengerCurvature(t *testing.T) {
	// 測試半徑 R = 100m 的左轉圓弧（正曲率 0.01 1/m）
	// 以 (22.70, 120.30) 為圓心南方 100m 的切點起算：
	// P1 在西偏南、P2 在正南、P3 在東偏南 -> 往東行進時向左彎
	refLat, refLon := 22.7000, 120.3000
	cosLat := math.Cos(refLat * degToRad)
	toLatLon := func(x, y float64) (float64, float64) {
		lat := refLat + (y/EarthRadiusM)*radToDeg
		lon := refLon + (x/(EarthRadiusM*cosLat))*radToDeg
		return lat, lon
	}
	R := 100.0
	// 沿圓心 (0, R) 取角度 -10°, 0°, +10°（對應逆時針左彎）
	p1Lat, p1Lon := toLatLon(R*math.Sin(-10*degToRad), R*(1-math.Cos(-10*degToRad)))
	p2Lat, p2Lon := toLatLon(0, 0)
	p3Lat, p3Lon := toLatLon(R*math.Sin(10*degToRad), R*(1-math.Cos(10*degToRad)))

	k := SignedMengerCurvature(p1Lat, p1Lon, p2Lat, p2Lon, p3Lat, p3Lon)
	if math.Abs(float64(k)-0.01) > 0.0005 {
		t.Fatalf("預期左彎曲率約 +0.01 (1/m)，實際得到 %.5f", k)
	}

	// 反向點序應為右彎（負曲率 -0.01 1/m）
	kRight := SignedMengerCurvature(p3Lat, p3Lon, p2Lat, p2Lon, p1Lat, p1Lon)
	if math.Abs(float64(kRight)+0.01) > 0.0005 {
		t.Fatalf("預期右彎曲率約 -0.01 (1/m)，實際得到 %.5f", kRight)
	}
}

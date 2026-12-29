// Package geo 提供車載地圖引擎專用的球面距離、點線投影、航向角差與道路曲率運算。
// 針對車機低資源需求，全部採用純數學無配置 (zero-allocation) 運算。
// Author: Candy
package geo

import "math"

const (
	// EarthRadiusM WGS84 平均地球半徑（公尺）。
	EarthRadiusM = 6371008.8
	degToRad     = math.Pi / 180.0
	radToDeg     = 180.0 / math.Pi
)

// HaversineDistanceM 計算兩個 WGS84 經緯度座標之間的大圓距離（公尺）。
func HaversineDistanceM(lat1, lon1, lat2, lon2 float64) float64 {
	dLat := (lat2 - lat1) * degToRad
	dLon := (lon2 - lon1) * degToRad
	radLat1 := lat1 * degToRad
	radLat2 := lat2 * degToRad

	sinDLat := math.Sin(dLat * 0.5)
	sinDLon := math.Sin(dLon * 0.5)
	a := sinDLat*sinDLat + math.Cos(radLat1)*math.Cos(radLat2)*sinDLon*sinDLon
	if a > 1.0 {
		a = 1.0
	}
	return 2.0 * EarthRadiusM * math.Asin(math.Sqrt(a))
}

// BearingDeg 計算從點 1 指向點 2 的初始方位角（0..360 度，0=正北，順時針）。
func BearingDeg(lat1, lon1, lat2, lon2 float64) float64 {
	radLat1 := lat1 * degToRad
	radLat2 := lat2 * degToRad
	dLon := (lon2 - lon1) * degToRad

	y := math.Sin(dLon) * math.Cos(radLat2)
	x := math.Cos(radLat1)*math.Sin(radLat2) - math.Sin(radLat1)*math.Cos(radLat2)*math.Cos(dLon)
	brng := math.Atan2(y, x) * radToDeg
	return math.Mod(brng+360.0, 360.0)
}

// AngleDiffDeg 計算兩個方位角之間的最小無號夾角（0..180 度）。
func AngleDiffDeg(a, b float64) float64 {
	diff := math.Mod(math.Abs(a-b), 360.0)
	if diff > 180.0 {
		diff = 360.0 - diff
	}
	return diff
}

// LocalXY 將目標經緯度相對於參考原點 (refLat, refLon) 轉為局部切平面座標 (x=東向公尺, y=北向公尺)。
// 在數公里範圍內精度極高且比球面幾何快上數倍。
func LocalXY(refLat, refLon, lat, lon float64) (x, y float64) {
	cosLat := math.Cos(refLat * degToRad)
	x = (lon - refLon) * degToRad * EarthRadiusM * cosLat
	y = (lat - refLat) * degToRad * EarthRadiusM
	return x, y
}

// ProjectPointToSegmentM 將點 P 投影至線段 AB 上，回傳：
// - distM: 點 P 到線段 AB 的最短垂直/端點距離（公尺）
// - t: 投影點在線段上的歸一化參數 [0, 1]
// - segLenM: 線段 AB 總長度（公尺）
func ProjectPointToSegmentM(pLat, pLon, aLat, aLon, bLat, bLon float64) (distM, t, segLenM float64) {
	px, py := LocalXY(aLat, aLon, pLat, pLon)
	bx, by := LocalXY(aLat, aLon, bLat, bLon)

	segLenSq := bx*bx + by*by
	if segLenSq < 1e-9 {
		return math.Hypot(px, py), 0.0, 0.0
	}
	segLenM = math.Sqrt(segLenSq)
	t = (px*bx + py*by) / segLenSq
	if t < 0.0 {
		t = 0.0
	} else if t > 1.0 {
		t = 1.0
	}
	projX := t * bx
	projY := t * by
	distM = math.Hypot(px-projX, py-projY)
	return distM, t, segLenM
}

// SignedMengerCurvature 計算連續三個地理點 (P1 -> P2 -> P3) 在 P2 處的有號 Menger 曲率 (1/m)。
// 符號慣例與 openpilot 一致：正值表示向左轉彎（逆時針），負值表示向右轉彎（順時針）。
// 若三點共線或間距過小（< 0.5 m），回傳 0。
func SignedMengerCurvature(lat1, lon1, lat2, lon2, lat3, lon3 float64) float32 {
	x1, y1 := LocalXY(lat2, lon2, lat1, lon1)
	x3, y3 := LocalXY(lat2, lon2, lat3, lon3)
	// P2 為局部原點 (0, 0)
	a := math.Hypot(x1, y1)          // |P1 - P2|
	b := math.Hypot(x3, y3)          // |P3 - P2|
	c := math.Hypot(x3-x1, y3-y1)    // |P3 - P1|
	if a < 0.5 || b < 0.5 || c < 0.5 {
		return 0
	}
	// 向量 v1 = P2 - P1 = (-x1, -y1)，向量 v2 = P3 - P2 = (x3, y3)
	// 二維外積 cross = v1_x * v2_y - v1_y * v2_x > 0 代表左轉（逆時針）
	cross := (-x1)*y3 - (-y1)*x3
	// Menger 曲率公式：k = 2 * cross / (a * b * c)
	k := (2.0 * cross) / (a * b * c)
	// 夾限避免 GPS 雜訊或極端銳角節點造成數值爆表（半徑最小約 5 公尺 -> k=0.2）
	if k > 0.2 {
		k = 0.2
	} else if k < -0.2 {
		k = -0.2
	}
	return float32(k)
}

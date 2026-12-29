// Package matcher — 高架／平面即時判別（單幀立即解除歧義，已取消連續 3 票延遲）：
// 結合內政部 20m DTM 地面高程與 CandyPilot GpsLocationIns 慣導融合資訊：
//  1. 內政部 DTM 直接高度差：h = gps.Altitude - groundM（不做平面 GPS 偏差校正，並受 verticalAccuracy 精度把關）
//     - h > ElevatedM (5.0 m) → 立即判定高架
//     - |h| < GroundM (2.5 m) → 立即判定平面
//  2. 匝道爬升／下降輔助（當無 DTM 或高度差落於 2.5~5.0 m 灰色地帶時）：
//     - 運用 deltaAlt15s（過去 15 秒相對海拔變化）搭配 roadGradePct / pitchDeg 立即辨識上／下高架匝道。
//  3. 僅用於解除上下重疊歧義（Ambiguous），不推翻道路連續性。
// Author: Candy
package matcher

import (
	"math"

	"github.com/Candy0707/osm_mapd/internal/types"
)

const (
	ElevatedM      = 5.0  // 高架道路通常高出地面 6～15 m
	GroundM        = 2.5  // 平面道路容許高度差範圍
	MaxVertAccM    = 8.0  // 垂直精度門檻：超過此值代表 GPS 高度不可靠，不採信單純高度差
	MaxPosErrM     = 25.0 // 2D 慣導與 GPS 誤差門檻：過大時不強制切層
	RampDeltaAltM  = 4.5  // 過去 15 秒海拔變化達 ±4.5 m 即視為明顯上／下高架匝道
	RampSoftAltM   = 3.0  // 過去 15 秒海拔變化達 ±3.0 m 且搭配明確坡度／俯仰角
	RampGradePct   = 2.0  // 搭配輔助判別的道路坡度門檻 (%)
	RampPitchDeg   = 1.5  // 搭配輔助判別的車體俯仰角門檻 (deg)
)

type heightState struct{}

// groundAt 計算匹配線段上投影點的內政部 DTM 地面高程（兩端節點皆有有效高程才內插）。
func groundAt(w *types.Way, seg int, t float64) (float64, bool) {
	if w == nil || seg < 0 || seg+1 >= len(w.Nodes) {
		return 0, false
	}
	a, b := w.Nodes[seg], w.Nodes[seg+1]
	if !a.GroundOK || !b.GroundOK {
		return 0, false
	}
	return float64(a.Ground) + (float64(b.Ground)-float64(a.Ground))*t, true
}

// heightAbove 直接計算「GPS 海拔 − DTM 地面高程」(m)，不做一般平面道路偏差校正。
func (h *heightState) heightAbove(gps types.GPSLocationIns, m MatchResult) (float64, bool) {
	if gps.Altitude == 0 || math.IsNaN(gps.Altitude) || math.IsInf(gps.Altitude, 0) {
		return 0, false
	}
	g, ok := groundAt(m.Way, m.SegIndex, m.SegT)
	if !ok {
		return 0, false
	}
	return gps.Altitude - g, true
}

// decideUpper 綜合 DTM 高度差、verticalAccuracy、deltaAlt15s、roadGradePct 與 pitchDeg 單幀立即判別高架或平面。
// 回傳 (wantUpper, decided)。
func (h *heightState) decideUpper(gps types.GPSLocationIns, best MatchResult) (bool, bool) {
	// 若 2D 誤差過大，避免在定位飄移時錯誤切層
	if gps.PositionError >= 0 && gps.PositionError > MaxPosErrM {
		return false, false
	}

	// 1. 優先使用內政部 DTM 直接高度差（垂直精度需在可信範圍內，0 代表未填寫則放行）
	vertTrusted := gps.VerticalAccuracy <= 0 || gps.VerticalAccuracy <= MaxVertAccM
	if vertTrusted {
		if hh, ok := h.heightAbove(gps, best); ok {
			if hh > ElevatedM {
				return true, true
			}
			if math.Abs(hh) < GroundM {
				return false, true
			}
		}
	}

	// 2. 次要依據：過去 15 秒海拔變化（deltaAlt15s）與道路坡度（roadGradePct）／俯仰角（pitchDeg）
	//    在無 DTM 覆蓋或高度差落於 2.5~5.0 m 灰色地帶時，立即識別上／下高架匝道
	if gps.DeltaAlt15s >= RampDeltaAltM ||
		(gps.DeltaAlt15s >= RampSoftAltM && (gps.RoadGradePct >= RampGradePct || gps.PitchDeg >= RampPitchDeg)) {
		return true, true
	}
	if gps.DeltaAlt15s <= -RampDeltaAltM ||
		(gps.DeltaAlt15s <= -RampSoftAltM && (gps.RoadGradePct <= -RampGradePct || gps.PitchDeg <= -RampPitchDeg)) {
		return false, true
	}

	return false, false
}

// resolve 在上下重疊且無法依連續性決定（Ambiguous）時，單幀立即解除歧義（無 3 票延遲）。
func (h *heightState) resolve(gps types.GPSLocationIns, best MatchResult) (MatchResult, bool) {
	wantUpper, ok := h.decideUpper(gps, best)
	if !ok {
		return best, false
	}

	pick := MatchResult{}
	all := append([]MatchResult{best}, best.Alts...)
	for _, c := range all {
		up := c.Way.Level() > 0
		if up == wantUpper && (!pick.Matched || c.Score < pick.Score) {
			pick = c
		}
	}
	if !pick.Matched {
		return best, false
	}
	var rest []MatchResult
	for _, c := range all {
		if c.Way.ID != pick.Way.ID {
			c.Alts = nil
			rest = append(rest, c)
		}
	}
	pick.Alts = nil
	pick.Ambiguous = false
	pick.Stacked = len(rest)
	pick.Adjacent = best.Adjacent
	return pick, true
}

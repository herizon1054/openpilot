// dp1.0_crazy 新增（Candy 原版沒有這個檔）：給 comma 端「動態 E2E（OSM）」用的前方目標。
//
// 為什麼不直接用 trafficLightAhead：
//  1. trafficLightAhead 只有距離、沒有節點 ID，過號誌時分不出「同一個」還是「下一個」。
//  2. 上下重疊分不出哪一層時只算最近的那條路；這裡每一層都找，由 comma 端決定要不要採用（>= 70 km/h 不採用）。
//  3. 沒有平交道，也沒有「沒標號誌的路口」（中國大陸的 OSM 多半沒標號誌，需要這個）。
//  4. 沒看號誌方向（OSM traffic_signals:direction），對向專用的號誌也會算。
//
// 規則和 opview osm_roads.dart aheadList / _kindAt 相同：只算「在路徑節點上」的號誌，不用路旁 15 m 投影。
package matcher

import (
	"sort"
	"strings"

	"github.com/Candy0707/osm_mapd/internal/tile"
	"github.com/Candy0707/osm_mapd/internal/types"
)

const (
	e2eLookaheadM = 320.0 // 比 comma 端最遠的進入距離（300 m）多一點
	e2eMaxTargets = 4
)

// fillE2E 找出前方 e2eLookaheadM 內的號誌 / 平交道（近到遠），上下重疊未解時含其他高度層。
func (e *Engine) fillE2E(match MatchResult, tiles []*tile.RoadTile, bestSamples []pathSample, out *types.LiveMapDataSP) {
	out.E2E = types.E2EAhead{Matched: true, Highway: match.Way.Highway}
	seen := map[int64]bool{}
	collectE2E(bestSamples, tiles, seen, &out.E2E.Targets)
	if match.Ambiguous {
		for _, alt := range match.Alts {
			var scratch types.LiveMapDataSP // traceUpcomingPath 會寫入速限，不能動到正式輸出
			collectE2E(e.traceUpcomingPath(alt, tiles, &scratch), tiles, seen, &out.E2E.Targets)
		}
	}
	sort.SliceStable(out.E2E.Targets, func(i, j int) bool { return out.E2E.Targets[i].Distance < out.E2E.Targets[j].Distance })
}

func collectE2E(samples []pathSample, tiles []*tile.RoadTile, seen map[int64]bool, dst *[]types.E2ETarget) {
	n := map[bool]int{} // 號誌類、沒標號誌的路口分開算上限，路口很密時才不會把號誌擠掉
	for i, s := range samples {
		if s.distM > e2eLookaheadM {
			return
		}
		if s.nodeID == 0 || seen[s.nodeID] {
			continue
		}
		kind := e2eKindAt(samples, i, tiles)
		if kind == "" || n[kind == "junction"] >= e2eMaxTargets {
			continue
		}
		seen[s.nodeID] = true
		n[kind == "junction"]++
		*dst = append(*dst, types.E2ETarget{ID: s.nodeID, Distance: float32(s.distM), Kind: kind})
	}
}

// e2eKindAt 回傳 "signal" / "rail" / "junction" / ""。號誌有標方向時，只算和行進方向相符的。
func e2eKindAt(samples []pathSample, i int, tiles []*tile.RoadTile) string {
	for _, t := range tiles {
		feat, ok := t.FeatureMap[samples[i].nodeID]
		if !ok {
			continue
		}
		switch feat.Kind {
		case types.FeatureLevelCrossing:
			return "rail"
		case types.FeatureTrafficSignal:
			if directionOK(samples, i, feat, t) {
				return "signal"
			}
		}
	}
	for _, t := range tiles {
		if _, ok := t.Junctions[samples[i].nodeID]; ok {
			// 高速公路 / 國道上的「路口」是匯入匯出，不算
			if w := t.WayByID[samples[i].wayID]; w == nil || !strings.HasPrefix(w.Highway, "motorway") {
				return "junction"
			}
		}
	}
	return ""
}

func directionOK(samples []pathSample, i int, feat types.NodeFeature, t *tile.RoadTile) bool {
	if feat.Direction != "forward" && feat.Direction != "backward" {
		return true
	}
	if len(feat.WayIDs) == 0 {
		return true
	}
	// 方向是相對於標註它的那條路的節點順序；路徑不在那條路上就無法判斷 → 照樣算（寧可多切 E2E）
	w := t.WayByID[feat.WayIDs[0]]
	if w == nil || w.ID != samples[i].wayID {
		return true
	}
	at := nodeIndex(w, samples[i].nodeID)
	if at < 0 {
		return true
	}
	fwd := false
	switch {
	case i+1 < len(samples) && samples[i+1].wayID == w.ID && nodeIndex(w, samples[i+1].nodeID) >= 0:
		fwd = nodeIndex(w, samples[i+1].nodeID) > at
	case i > 0 && samples[i-1].wayID == w.ID && nodeIndex(w, samples[i-1].nodeID) >= 0:
		fwd = nodeIndex(w, samples[i-1].nodeID) < at
	default:
		return true
	}
	return fwd == (feat.Direction == "forward")
}

func nodeIndex(w *types.Way, id int64) int {
	if id == 0 {
		return -1
	}
	for i := range w.Nodes {
		if w.Nodes[i].ID == id {
			return i
		}
	}
	return -1
}

func e2eCamera(c *types.SpeedCamera, distM float64, wayID int64, tiles []*tile.RoadTile) *types.E2ECamera {
	out := &types.E2ECamera{ID: c.ID, Distance: float32(distM), LimitKph: c.SpeedLimitMPS * 3.6}
	if c.Type == types.CameraTypeAverage {
		out.SectionM = c.SectionLenM
	}
	for _, t := range tiles {
		if w := t.WayByID[wayID]; w != nil {
			if out.LimitKph <= 0 && !w.MaxSpeedEstimated {
				out.LimitKph = w.MaxSpeedMPS * 3.6
			}
			out.Fast = strings.HasPrefix(w.Highway, "motorway") || strings.HasPrefix(w.Highway, "trunk")
			break
		}
	}
	return out
}

// camWays：前方路徑上算得到這支測速點的道路。一般只有它綁定的那條；
// 沒標方向的（台灣資料約 47%）兩個方向都要算，分隔道路的另一側車道（同名或同編號、同等級、同高度層的單行道）也算，
// 否則只有離測速點較近的那一側會警示。
func camWays(cam *types.SpeedCamera, bound int64, onPath map[int64]bool, tiles []*tile.RoadTile) map[int64]bool {
	out := make(map[int64]bool, 2)
	if onPath[bound] {
		out[bound] = true
	}
	if cam.BearingDeg >= 0 {
		return out
	}
	b := wayByID(tiles, bound)
	if b == nil || b.Oneway == 0 {
		return out
	}
	for id := range onPath {
		w := wayByID(tiles, id)
		if w == nil || id == bound || w.Oneway == 0 || w.Highway != b.Highway || w.Level() != b.Level() {
			continue
		}
		if (w.Name != "" && w.Name == b.Name) || (w.Ref != "" && w.Ref == b.Ref) {
			out[id] = true
		}
	}
	return out
}

func wayByID(tiles []*tile.RoadTile, id int64) *types.Way {
	for _, t := range tiles {
		if w := t.WayByID[id]; w != nil {
			return w
		}
	}
	return nil
}

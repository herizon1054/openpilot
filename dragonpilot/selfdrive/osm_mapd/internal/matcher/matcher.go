// Package matcher 實作即時道路匹配引擎（GPS 投影 + 航向濾波 + 遲滯防抖 + 上下重疊與高程即時判別）
// 以及前方 1200 公尺路網展開（下一個速限、曲率、紅綠燈、停止牌、測速照相、即時路況）。
// Author: Candy
package matcher

import (
	"math"
	"time"

	"github.com/Candy0707/osm_mapd/internal/geo"
	"github.com/Candy0707/osm_mapd/internal/tile"
	"github.com/Candy0707/osm_mapd/internal/types"
)

const (
	// MaxMatchDistM 最大允許道路匹配橫向誤差（公尺）。
	MaxMatchDistM = 35.0
	// MaxHeadingDiffDeg 最大允許航向夾角差（度）。
	MaxHeadingDiffDeg = 65.0
	// BBoxMarginDeg 候選道路 BBox 粗篩緩衝（約 45 公尺）。
	BBoxMarginDeg = 0.00045
	// StackRadiusM / StackHeadingDeg 上下重疊判斷：30 m 內、行進方向差 < 30°、高度層不同。
	StackRadiusM    = 30.0
	StackHeadingDeg = 30.0
)

// MatchResult 代表單一幀 gpsLocationIns 在離線圖磚中的最佳匹配狀態。
type MatchResult struct {
	Matched      bool
	Tile         *tile.RoadTile
	Way          *types.Way
	SegIndex     int     // 車輛落於 Nodes[SegIndex] -> Nodes[SegIndex+1] 線段上
	SegT         float64 // 投影點於該線段之歸一化比例 [0, 1]
	Forward      bool    // true=沿節點遞增方向行駛, false=沿節點遞減方向行駛
	LateralDistM float64 // 車輛至道路中心線橫向距離 (m)
	HeadingDiff  float64 // 車輛航向與路段方向夾角 (deg)
	Score        float64 // 綜合評分（越低越好）
	TravelBrg    float64 // 依 Forward 換算的行進方位角 (deg)

	// 上下重疊與平行相鄰道路狀態
	Ambiguous bool          // 上下重疊、又沒有可信的上一次比對 → 尚未分出在哪一層
	Stacked   int           // 上下重疊候選數（不含自身）
	Adjacent  int           // 相鄰平行道路數（同高度層、端點不相連，例如側車道）
	Alts      []MatchResult // Ambiguous 時其他高度層的候選道路
}

// Source 抽象圖資來源：可為 0.25° JSON 圖磚（tile.Loader）或 TWRD 單檔 mmap（twrd.Source）。
type Source interface {
	GetSurroundingTiles(lat, lon float64) []*tile.RoadTile
	GetSurroundingCameras(lat, lon float64) []types.SpeedCamera
}

// Engine 封裝具狀態遲滯（Hysteresis）與重疊層判斷的即時道路匹配器與前方展開器。
type Engine struct {
	loader            Source
	lastWayID         int64
	lastNodes         map[int64]struct{} // 上一次比對道路的所有節點 ID（判斷相連）
	lastWayFor        int64
	lastTrusted       bool      // 上一次比對可信（非 Ambiguous）
	lastMatchAt       time.Time // 上一次有效匹配時間（逾 10 秒無定位重置連續性信任）
	height            heightState
	HeightResolved    bool // 本幀是否靠內政部 DTM / 慣導高度資訊解除重疊歧義
	lookaheadDistM    float64
	camBind           map[string]camBinding // 測速照相吸附道路快取
}

// NewEngine 建立道路匹配引擎。
func NewEngine(loader Source) *Engine {
	return &Engine{
		loader:         loader,
		lookaheadDistM: 1200.0,
	}
}

// SetSource 更換圖資來源（例如更新器下載到 TWRD 單檔後從 JSON 圖磚無縫切換過去）。
func (e *Engine) SetSource(src Source) {
	e.loader = src
	e.camBind = nil
}

// Match 依據當前 gpsLocationIns 在周遭圖磚中找出最可能的道路與行進方向。
func (e *Engine) Match(gps types.GPSLocationIns) (MatchResult, []*tile.RoadTile) {
	tiles := e.loader.GetSurroundingTiles(gps.Latitude, gps.Longitude)
	if len(tiles) == 0 {
		e.lastTrusted = false
		return MatchResult{Matched: false}, nil
	}

	// 每條 Way 只保留評分最好的線段
	perWay := make(map[int64]MatchResult, 16)
	// 低速（< 1.5 m/s）時 GPS 航向可能飄移，降低航向權重
	headingWeight := 0.45
	if gps.Speed < 1.5 {
		headingWeight = 0.08
	}

	for _, t := range tiles {
		for i := range t.Ways {
			w := &t.Ways[i]
			if len(w.Nodes) < 2 || !w.BBox.Contains(gps.Latitude, gps.Longitude, BBoxMarginDeg) {
				continue
			}

			// 尋找此 Way 上最近的線段
			for s := 0; s < len(w.Nodes)-1; s++ {
				n1 := w.Nodes[s]
				n2 := w.Nodes[s+1]
				distM, segT, _ := geo.ProjectPointToSegmentM(gps.Latitude, gps.Longitude, n1.Lat, n1.Lon, n2.Lat, n2.Lon)
				if distM > MaxMatchDistM {
					continue
				}

				segBearing := geo.BearingDeg(n1.Lat, n1.Lon, n2.Lat, n2.Lon)
				diffFwd := geo.AngleDiffDeg(float64(gps.BearingDeg), segBearing)
				diffBwd := geo.AngleDiffDeg(float64(gps.BearingDeg), math.Mod(segBearing+180.0, 360.0))

				var forward bool
				var headingDiff float64
				switch w.Oneway {
				case 1:
					// 正向單行道
					forward = true
					headingDiff = diffFwd
				case -1:
					// 逆向單行道
					forward = false
					headingDiff = diffBwd
				default:
					// 雙向道路：取夾角較小之方向
					if diffFwd <= diffBwd {
						forward = true
						headingDiff = diffFwd
					} else {
						forward = false
						headingDiff = diffBwd
					}
				}

				// 正常行駛時濾除航向明顯相反的路段（如對向車道或垂直交叉路口）
				if gps.Speed >= 2.0 && headingDiff > MaxHeadingDiffDeg {
					continue
				}

				// 綜合評分：橫向距離 + 航向誤差 - 連續路段遲滯加分（避免高架/平面跳動）
				// 若投影已超過該路終點（夾在端點上），不再給予遲滯加分以免黏住上一條路
				score := distM + headingWeight*headingDiff
				pastEnd := (forward && s == len(w.Nodes)-2 && segT >= 0.999) || (!forward && s == 0 && segT <= 0.001)
				if w.ID == e.lastWayID && !pastEnd {
					score -= 6.0
				}

				travel := segBearing
				if !forward {
					travel = math.Mod(segBearing+180.0, 360.0)
				}

				if prev, ok := perWay[w.ID]; !ok || score < prev.Score {
					perWay[w.ID] = MatchResult{
						Matched:      true,
						Tile:         t,
						Way:          w,
						SegIndex:     s,
						SegT:         segT,
						Forward:      forward,
						LateralDistM: distM,
						HeadingDiff:  headingDiff,
						Score:        score,
						TravelBrg:    travel,
					}
				}
			}
		}
	}

	// 若定位斷訊超過 10 秒（優先採用 GpsLocationIns.gpsDropoutSec，並輔以時間戳檢查），重置連續性信任
	now := time.Now()
	if gps.GpsDropoutSec > 10.0 || (!e.lastMatchAt.IsZero() && now.Sub(e.lastMatchAt) > 10*time.Second) {
		e.lastTrusted = false
	}
	e.lastMatchAt = now

	best := MatchResult{Matched: false, Score: math.MaxFloat64}
	for _, c := range perWay {
		if c.Score < best.Score || (c.Score == best.Score && best.Matched && c.Way.ID < best.Way.ID) {
			best = c
		}
	}
	if !best.Matched {
		e.lastTrusted = false
		return best, tiles
	}

	// 上下重疊（高架／國道在上、平面道路在下）：
	// 優先依道路連續性判斷（上一次可信且同一條路或共用節點相連）；否則標記 Ambiguous 並將其他層存入 Alts。
	var stacked []MatchResult
	for _, c := range perWay {
		if c.Way.ID != best.Way.ID && c.LateralDistM <= StackRadiusM &&
			geo.AngleDiffDeg(c.TravelBrg, best.TravelBrg) < StackHeadingDeg && c.Way.Level() != best.Way.Level() {
			stacked = append(stacked, c)
		}
	}
	if len(stacked) > 0 && best.LateralDistM <= StackRadiusM {
		var cont []MatchResult
		if e.lastTrusted {
			for _, c := range append([]MatchResult{best}, stacked...) {
				if c.Way.ID == e.lastWayID || e.connectedToLast(c.Way) {
					cont = append(cont, c)
				}
			}
		}
		if len(cont) > 0 {
			nb := cont[0]
			for _, c := range cont[1:] {
				if c.Score < nb.Score {
					nb = c
				}
			}
			if nb.Way.ID != best.Way.ID {
				rest := []MatchResult{best}
				for _, c := range stacked {
					if c.Way.ID != nb.Way.ID {
						rest = append(rest, c)
					}
				}
				stacked = rest
				best = nb
			}
		} else {
			best.Ambiguous = true
			best.Alts = stacked
		}
		best.Stacked = len(stacked)
	}

	// 若仍為 Ambiguous，單幀即時結合「內政部 DTM 高度差」與「GpsLocationIns 匝道高度變化／坡度」解除歧義
	e.HeightResolved = false
	if best.Ambiguous {
		if pick, ok := e.height.resolve(gps, best); ok {
			best = pick
			e.HeightResolved = true
		}
	}

	// 計算同層相鄰平行道路數（30 m 內、行進方向差 < 30°、同高度層、端點不相連，如側車道）
	for _, c := range perWay {
		if c.Way.ID == best.Way.ID || c.LateralDistM > StackRadiusM || c.Way.Level() != best.Way.Level() ||
			geo.AngleDiffDeg(c.TravelBrg, best.TravelBrg) >= StackHeadingDeg || endsConnected(c.Way, best.Way) {
			continue
		}
		best.Adjacent++
	}

	e.lastWayID = best.Way.ID
	if e.lastNodes == nil || e.lastWayFor != best.Way.ID {
		e.lastNodes = make(map[int64]struct{}, len(best.Way.Nodes))
		for _, n := range best.Way.Nodes {
			if n.ID != 0 {
				e.lastNodes[n.ID] = struct{}{}
			}
		}
		e.lastWayFor = best.Way.ID
	}
	e.lastTrusted = !best.Ambiguous
	return best, tiles
}

func endsConnected(a, b *types.Way) bool {
	if len(a.Nodes) == 0 || len(b.Nodes) == 0 {
		return false
	}
	a0, a1 := a.Nodes[0].ID, a.Nodes[len(a.Nodes)-1].ID
	b0, b1 := b.Nodes[0].ID, b.Nodes[len(b.Nodes)-1].ID
	return a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1
}

// connectedToLast 判斷候選道路是否與上一次比對道路共用任一節點（支援 T 字路口中間節點相連）。
func (e *Engine) connectedToLast(w *types.Way) bool {
	for _, n := range w.Nodes {
		if _, ok := e.lastNodes[n.ID]; ok && n.ID != 0 {
			return true
		}
	}
	return false
}

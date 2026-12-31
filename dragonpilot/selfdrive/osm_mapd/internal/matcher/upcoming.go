// Package matcher — 前方路網展開引擎：沿行進方向展開前方 1200m 路段（並向後追溯 20m 供曲率弦長計算），
// 計算下一個速限、曲率（後 10m～前 100m 最大曲率與距離）與過彎建議車速、
// 前方紅綠燈、停止牌、測速照相（字串類型）、即時路況事件、獨立 CMS 看板與獨立 VD 車流。
// Author: Candy
package matcher

import (
	"math"
	"strings"

	"github.com/Candy0707/osm_mapd/internal/geo"
	"github.com/Candy0707/osm_mapd/internal/tile"
	"github.com/Candy0707/osm_mapd/internal/types"
)

// pathSample 表示展開路徑上的單一幾何取樣點，供紅綠燈/測速/路況/CMS/VD 對齊用。
type pathSample struct {
	lat       float64
	lon       float64
	distM     float64 // 負值表示車身後方距離，正值表示前方距離
	bearing   float64
	curvature float32
	nodeID    int64
	wayID     int64
}

// Evaluate 執行完整單幀評估（相容舊呼叫端，僅傳入路況事件列表）。
func (e *Engine) Evaluate(gps types.GPSLocationIns, incidents []types.TrafficIncident) types.LiveMapDataSP {
	return e.EvaluateWithTraffic(gps, types.TrafficSnapshot{Incidents: incidents})
}

// EvaluateWithTraffic 執行完整單幀評估，整合即時路況事件、獨立 CMS 看板與獨立 VD 車流，輸出 LiveMapDataSP。
func (e *Engine) EvaluateWithTraffic(gps types.GPSLocationIns, snap types.TrafficSnapshot) types.LiveMapDataSP {
	out := types.LiveMapDataSP{
		LastGPSLatitude:           gps.Latitude,
		LastGPSLongitude:          gps.Longitude,
		LastGPSSpeed:              gps.Speed,
		LastGPSBearingDeg:         gps.BearingDeg,
		LastGPSAccuracy:           gps.HorizontalAccuracy,
		LastGPSBearingAccuracyDeg: gps.BearingAccuracyDeg,
		DataType:                  1, // 1=offline
	}
	if len(snap.Incidents) > 0 || len(snap.CMS) > 0 || len(snap.VD) > 0 {
		out.DataType = 2 // 2=online (含即時路況 / CMS / VD)
	}

	match, tiles := e.Match(gps)
	if !match.Matched {
		return out
	}

	// 1. 填入當前道路基本資訊（路名、編號、當前速限、重疊狀態與 DTM 高度觀測值）
	out.RoadName = match.Way.Name
	out.Ref = match.Way.Ref
	out.MapMatchAmbiguous = match.Ambiguous
	out.StackedRoads = uint8(match.Stacked)
	out.AdjacentRoads = uint8(match.Adjacent)
	if h, ok := e.height.heightAbove(gps, match); ok {
		out.HeightAboveGnd = float32(h)
		out.HeightValid = true
	}
	if match.Way.MaxSpeedMPS > 0 {
		out.SpeedLimitValid = true
		out.SpeedLimit = match.Way.MaxSpeedMPS
	}

	// 2. 沿著匹配道路與相連的後續路段往前方展開至 lookaheadDistM (1200m)，並向後追溯至少 10m 且補足 3 個控制點
	backSamples := e.traceBackwardPath(match, tiles, roadPathBackM, roadPathMinBackPts)
	samples := e.traceUpcomingPath(match, tiles, &out)

	// 3. 計算道路幾何與曲率陣列 roadPath（原始節點 5m 合併 + 向心 Catmull-Rom 平滑曲線與解析曲率，車體座標系）
	e.computeRoadPath(backSamples, samples, gps.Speed, &out)

	// 4. 檢查前方紅綠燈與停止牌（比對節點 ID 與線段投影鄰近座標）
	e.findUpcomingNodeFeatures(samples, tiles, &out)
	e.fillE2E(match, tiles, samples, &out) // dp1.0_crazy 新增：動態 E2E（OSM）目標
	fillE2ECurves(match, samples, float64(gps.Speed), &out)

	// 5. 檢查前方測速照相（綁定道路 + 線段投影 + 行進方向過濾，輸出中文字串類型）
	cameras := e.loader.GetSurroundingCameras(gps.Latitude, gps.Longitude)
	e.findUpcomingSpeedCamera(samples, cameras, tiles, &out)

	// 6. 檢查前方即時路況事件（支援座標投影與 1min_incident 無座標之道路編號+方向比對）
	if len(snap.Incidents) > 0 {
		e.findUpcomingTrafficIncident(samples, snap.Incidents, match.Way, float64(gps.BearingDeg), &out)
	}

	// 7. 檢查前方獨立 CMS 資訊可變標誌（含 RoadDirection 方向過濾）
	if len(snap.CMS) > 0 {
		e.findUpcomingCMS(samples, snap.CMS, match.Way, &out)
	}

	// 8. 檢查前方獨立 VD 車流偵測器（含 Bearing/BiDirectional 方向過濾，全系統統一輸出 vdAhead.speedMps）
	if len(snap.VD) > 0 {
		e.findUpcomingVD(samples, snap.VD, match.Way, &out)
	}

	return out
}

// traceBackwardPath 從目前投影點沿反方向追溯至少 backDistM 公尺，且至少收集 minPoints 個相距 ≥5m 的控制點（含最多 4 段上游接續道路），
// 回傳依 distM 遞增（由負至接近 0）排列的後方路徑點，供向心 Catmull-Rom 樣條計算起點切線與曲率。
func (e *Engine) traceBackwardPath(match MatchResult, tiles []*tile.RoadTile, backDistM float64, minPoints int) []pathSample {
	curWay := match.Way
	if len(curWay.Nodes) < 2 {
		return nil
	}
	visited := map[int64]bool{curWay.ID: true}

	nA := curWay.Nodes[match.SegIndex]
	nB := curWay.Nodes[match.SegIndex+1]
	prevLat := nA.Lat + match.SegT*(nB.Lat-nA.Lat)
	prevLon := nA.Lon + match.SegT*(nB.Lon-nA.Lon)

	// 反方向步進：若車身正向行駛則往 SegIndex 遞減；逆向行駛則往 SegIndex+1 遞增
	var nextIdx, step int
	if match.Forward {
		nextIdx = match.SegIndex
		step = -1
	} else {
		nextIdx = match.SegIndex + 1
		step = 1
	}

	rev := make([]pathSample, 0, 12)
	cumBack := 0.0
	lastMergedBack := 0.0
	mergedCount := 0
	var backBearing float64
	if nextIdx >= 0 && nextIdx < len(curWay.Nodes) {
		backBearing = geo.BearingDeg(prevLat, prevLon, curWay.Nodes[nextIdx].Lat, curWay.Nodes[nextIdx].Lon)
	}

	for hop := 0; hop < 4 && (cumBack < backDistM || mergedCount < minPoints); hop++ {
		for idx := nextIdx; idx >= 0 && idx < len(curWay.Nodes); idx += step {
			nd := curWay.Nodes[idx]
			d := geo.HaversineDistanceM(prevLat, prevLon, nd.Lat, nd.Lon)
			if d > 0.2 {
				backBearing = geo.BearingDeg(prevLat, prevLon, nd.Lat, nd.Lon)
				cumBack += d
				if cumBack-lastMergedBack >= roadPathMergeM {
					lastMergedBack = cumBack
					mergedCount++
				}
				rev = append(rev, pathSample{
					lat:    nd.Lat,
					lon:    nd.Lon,
					distM:  -cumBack,
					nodeID: nd.ID,
					wayID:  curWay.ID,
				})
				prevLat, prevLon = nd.Lat, nd.Lon
			}
			if cumBack >= backDistM && mergedCount >= minPoints {
				break
			}
		}
		if cumBack >= backDistM && mergedCount >= minPoints {
			break
		}
		// 尋找上游相連道路（往反方向延伸，不限制單行道正向）
		var endNode types.Node
		if step < 0 {
			endNode = curWay.Nodes[0]
		} else {
			endNode = curWay.Nodes[len(curWay.Nodes)-1]
		}
		prevWay, prevStep, joinIdx := findPrevConnectedWay(endNode.ID, backBearing, curWay, visited, tiles)
		if prevWay == nil {
			break
		}
		visited[prevWay.ID] = true
		curWay = prevWay
		step = prevStep
		nextIdx = joinIdx + step
	}

	// 反轉為 distM 由小到大（例如 -22m -> -10m -> -3m）
	for i, j := 0, len(rev)-1; i < j; i, j = i+1, j-1 {
		rev[i], rev[j] = rev[j], rev[i]
	}
	return rev
}

// findPrevConnectedWay 往車身反方向尋找上游相連道路（僅用於後方 20m 幾何曲率追溯）。
func findPrevConnectedWay(
	endNodeID int64,
	backBearing float64,
	curWay *types.Way,
	visited map[int64]bool,
	tiles []*tile.RoadTile,
) (*types.Way, int, int) {
	if endNodeID == 0 {
		return nil, 0, 0
	}
	var bestWay *types.Way
	bestStep := 0
	bestIdx := 0
	bestPenalty := math.MaxFloat64

	for _, t := range tiles {
		for _, cw := range t.NodeToWays[endNodeID] {
			if visited[cw.ID] || len(cw.Nodes) < 2 {
				continue
			}
			for idx, nd := range cw.Nodes {
				if nd.ID != endNodeID {
					continue
				}
				// 往 idx+1 反推（代表車輛原本是從 idx+1 -> idx 開進來的）
				if idx+1 < len(cw.Nodes) && cw.Oneway != 1 {
					outBrng := geo.BearingDeg(nd.Lat, nd.Lon, cw.Nodes[idx+1].Lat, cw.Nodes[idx+1].Lon)
					turnAngle := geo.AngleDiffDeg(backBearing, outBrng)
					if turnAngle < 75.0 {
						p := turnAngle
						if cw.Name != "" && cw.Name == curWay.Name {
							p -= 20.0
						}
						if p < bestPenalty {
							bestPenalty = p
							bestWay = cw
							bestStep = 1
							bestIdx = idx
						}
					}
				}
				// 往 idx-1 反推（代表車輛原本是從 idx-1 -> idx 開進來的）
				if idx-1 >= 0 && cw.Oneway != -1 {
					outBrng := geo.BearingDeg(nd.Lat, nd.Lon, cw.Nodes[idx-1].Lat, cw.Nodes[idx-1].Lon)
					turnAngle := geo.AngleDiffDeg(backBearing, outBrng)
					if turnAngle < 75.0 {
						p := turnAngle
						if cw.Name != "" && cw.Name == curWay.Name {
							p -= 20.0
						}
						if p < bestPenalty {
							bestPenalty = p
							bestWay = cw
							bestStep = -1
							bestIdx = idx
						}
					}
				}
			}
		}
	}
	return bestWay, bestStep, bestIdx
}

// traceUpcomingPath 沿當前 Way 並串接後續相連 Way 展開前方路徑，同時尋找「下一個速限」。
func (e *Engine) traceUpcomingPath(match MatchResult, tiles []*tile.RoadTile, out *types.LiveMapDataSP) []pathSample {
	samples := make([]pathSample, 0, 64)
	visitedWays := map[int64]bool{match.Way.ID: true}

	curWay := match.Way
	forward := match.Forward
	cumDist := 0.0

	// 計算目前投影點在當前線段的起點座標
	nA := curWay.Nodes[match.SegIndex]
	nB := curWay.Nodes[match.SegIndex+1]
	projLat := nA.Lat + match.SegT*(nB.Lat-nA.Lat)
	projLon := nA.Lon + match.SegT*(nB.Lon-nA.Lon)

	// 決定當前線段的下一個節點索引
	var nextIdx int
	var step int
	if forward {
		nextIdx = match.SegIndex + 1
		step = 1
	} else {
		nextIdx = match.SegIndex
		step = -1
	}

	prevLat, prevLon := projLat, projLon
	// 以當前完整線段端點計算起始方向角，避免 SegT 趨近 1.0 時 (proj -> nextIdx) 退化導致單幀旋轉跳動
	var segBearing float64
	if forward {
		segBearing = geo.BearingDeg(nA.Lat, nA.Lon, nB.Lat, nB.Lon)
	} else {
		segBearing = geo.BearingDeg(nB.Lat, nB.Lon, nA.Lat, nA.Lon)
	}

	// 起始樣本（距離 = 0m）
	startCurv := curWay.Nodes[nextIdx].Curvature
	if !forward {
		startCurv = -startCurv
	}
	samples = append(samples, pathSample{
		lat:       projLat,
		lon:       projLon,
		distM:     0,
		bearing:   segBearing,
		curvature: startCurv,
		nodeID:    0,
		wayID:     curWay.ID,
	})

	// 最多串接 24 段連續 Way，避免極端碎路段無限迴圈（dp1.0_crazy：12 → 24，彎道要看 700 m，國道橋段常切成幾十 m 一段）
	for hop := 0; hop < 24 && cumDist < e.lookaheadDistM; hop++ {
		for idx := nextIdx; idx >= 0 && idx < len(curWay.Nodes); idx += step {
			nd := curWay.Nodes[idx]
			d := geo.HaversineDistanceM(prevLat, prevLon, nd.Lat, nd.Lon)
			if d > 0.2 {
				segBearing = geo.BearingDeg(prevLat, prevLon, nd.Lat, nd.Lon)
				cumDist += d
			}
			curv := nd.Curvature
			if !forward {
				curv = -curv
			}
			samples = append(samples, pathSample{
				lat:       nd.Lat,
				lon:       nd.Lon,
				distM:     cumDist,
				bearing:   segBearing,
				curvature: curv,
				nodeID:    nd.ID,
				wayID:     curWay.ID,
			})
			prevLat, prevLon = nd.Lat, nd.Lon
			if cumDist >= e.lookaheadDistM {
				break
			}
		}

		if cumDist >= e.lookaheadDistM {
			break
		}

		// 抵達當前 Way 端點，透過共用 NodeID 尋找最平滑的下一條接續道路及其交會節點索引
		endNode := curWay.Nodes[len(curWay.Nodes)-1]
		if !forward {
			endNode = curWay.Nodes[0]
		}
		nextWay, nextFwd, joinIdx := findNextConnectedWay(endNode.ID, segBearing, curWay, visitedWays, tiles)
		if nextWay == nil {
			break
		}
		visitedWays[nextWay.ID] = true

		// 檢查是否出現「下一個速限」變化
		if !out.SpeedLimitAheadValid && nextWay.MaxSpeedMPS > 0 &&
			(!out.SpeedLimitValid || math.Abs(float64(nextWay.MaxSpeedMPS-out.SpeedLimit)) > 0.5) {
			out.SpeedLimitAheadValid = true
			out.SpeedLimitAhead = nextWay.MaxSpeedMPS
			out.SpeedLimitAheadDistance = float32(cumDist)
		}

		// 從交會節點 joinIdx 往行進方向繼續展開（修正 T 字路口從中間節點接續時跳回起點倒退的問題）
		curWay = nextWay
		forward = nextFwd
		if forward {
			step = 1
		} else {
			step = -1
		}
		nextIdx = joinIdx + step
	}

	return samples
}

// findNextConnectedWay 在所有已載入圖磚中尋找與 endNodeID 相連、方向最直且符合單行道規則的下一段路，
// 並同時回傳交會節點在該路上的索引 bestIdx，避免 T 字路口展開時倒退回端點。
func findNextConnectedWay(
	endNodeID int64,
	inBearing float64,
	curWay *types.Way,
	visited map[int64]bool,
	tiles []*tile.RoadTile,
) (*types.Way, bool, int) {
	if endNodeID == 0 {
		return nil, true, 0
	}
	var bestWay *types.Way
	bestFwd := true
	bestIdx := 0
	bestPenalty := math.MaxFloat64

	for _, t := range tiles {
		cands := t.NodeToWays[endNodeID]
		for _, cw := range cands {
			if visited[cw.ID] || len(cw.Nodes) < 2 {
				continue
			}
			for idx, nd := range cw.Nodes {
				if nd.ID != endNodeID {
					continue
				}
				// 嘗試往正向 (idx -> idx+1)
				if idx+1 < len(cw.Nodes) && cw.Oneway != -1 {
					outBrng := geo.BearingDeg(nd.Lat, nd.Lon, cw.Nodes[idx+1].Lat, cw.Nodes[idx+1].Lon)
					turnAngle := geo.AngleDiffDeg(inBearing, outBrng)
					if turnAngle < 75.0 {
						p := turnAngle
						if cw.Name != "" && cw.Name == curWay.Name {
							p -= 20.0
						}
						if cw.Highway == curWay.Highway {
							p -= 10.0
						}
						if p < bestPenalty {
							bestPenalty = p
							bestWay = cw
							bestFwd = true
							bestIdx = idx
						}
					}
				}
				// 嘗試往逆向 (idx -> idx-1)
				if idx-1 >= 0 && cw.Oneway != 1 {
					outBrng := geo.BearingDeg(nd.Lat, nd.Lon, cw.Nodes[idx-1].Lat, cw.Nodes[idx-1].Lon)
					turnAngle := geo.AngleDiffDeg(inBearing, outBrng)
					if turnAngle < 75.0 {
						p := turnAngle
						if cw.Name != "" && cw.Name == curWay.Name {
							p -= 20.0
						}
						if cw.Highway == curWay.Highway {
							p -= 10.0
						}
						if p < bestPenalty {
							bestPenalty = p
							bestWay = cw
							bestFwd = false
							bestIdx = idx
						}
					}
				}
			}
		}
	}
	return bestWay, bestFwd, bestIdx
}

// roadPath 樣條擬合與曲率計算參數：
//   - 車後收集至少 10m（不足往後補足 3 個合併後控制點）
//   - 車前收集 300m 內所有節點（不足往前補足 3 個合併後控制點，防高速長直路無點）
//   - 相鄰 < 5m 緊鄰節點合併，避免 OSM 路口/號誌密集點造成樣條震盪
//   - 以向心 Catmull-Rom (alpha=0.5) 擬合平滑曲線並以解析一/二階導數直接計算曲率，無大弦長提早 30~50m 洩漏
const (
	roadPathBackM       = 10.0  // 車後涵蓋距離 (m)
	roadPathFwdM        = 300.0 // 車前涵蓋距離 (m)
	roadPathMinBackPts  = 3     // 車後最少控制點數
	roadPathMinFwdPts   = 3     // 車前最少控制點數
	roadPathMergeM      = 5.0   // 緊鄰節點合併門檻 (m)
	roadPathNearDistM   = 30.0  // 近處加密取樣範圍 (m)，確保 UI 貼齊畫面底部
	roadPathNearStepM   = 3.0   // 近處取樣間距 (m)
	roadPathFarStepM    = 8.0   // 遠處取樣間距 (m)
	roadPathMaxCurv     = 0.2   // 曲率夾限 (1/m，對應最小半徑 5m)
)

type carXY struct {
	x float64 // 車頭前方為正 (m)
	y float64 // 車身右側為正 (m，同 openpilot modelV2.position)
	s float64 // 沿路有號弧長 (m，車後為負、車身為 0、車前為正)
}

// selectRoadPathControlPoints 以車身投影點 (s=0) 為錨點，
// 分別向後取 >=10m（不足補滿 3 點）與向前取 300m 內（不足補滿 3 點）之原始 OSM 節點，並合併相距 <5m 的緊鄰點。
func selectRoadPathControlPoints(backSamples, fwdSamples []pathSample) []carXY {
	if len(fwdSamples) < 2 {
		return nil
	}
	return selectRoadPathControlPointsWithHeading(backSamples, fwdSamples, fwdSamples[0].bearing)
}

func selectRoadPathControlPointsWithHeading(backSamples, fwdSamples []pathSample, headingDeg float64) []carXY {
	if len(fwdSamples) < 2 {
		return nil
	}
	originLat := fwdSamples[0].lat
	originLon := fwdSamples[0].lon
	headRad := headingDeg * math.Pi / 180.0
	sinH := math.Sin(headRad)
	cosH := math.Cos(headRad)
	cosLat := math.Cos(originLat * math.Pi / 180.0)
	const metersPerDeg = 111320.0

	toCarXY := func(lat, lon, distM float64) carXY {
		northM := (lat - originLat) * metersPerDeg
		eastM := (lon - originLon) * metersPerDeg * cosLat
		return carXY{
			x: eastM*sinH + northM*cosH,
			y: eastM*cosH - northM*sinH,
			s: distM,
		}
	}

	// 1. 向後挑選控制點（從最靠近車身往車後掃描，合併 <5m 緊鄰點）
	backCtrl := make([]carXY, 0, 8)
	lastBackDist := 0.0
	for i := len(backSamples) - 1; i >= 0; i-- {
		p := backSamples[i]
		absD := -p.distM
		if absD-lastBackDist < roadPathMergeM {
			continue
		}
		backCtrl = append(backCtrl, toCarXY(p.lat, p.lon, p.distM))
		lastBackDist = absD
		if absD >= roadPathBackM && len(backCtrl) >= roadPathMinBackPts {
			break
		}
	}
	// 反轉為由遠到近（s 由小到大）
	for i, j := 0, len(backCtrl)-1; i < j; i, j = i+1, j-1 {
		backCtrl[i], backCtrl[j] = backCtrl[j], backCtrl[i]
	}

	// 2. 向前挑選控制點（300m 內全部收集，不足 3 點自動往後補足，合併 <5m 緊鄰點）
	fwdCtrl := make([]carXY, 0, 32)
	lastFwdDist := 0.0
	for i := 1; i < len(fwdSamples); i++ {
		p := fwdSamples[i]
		if p.distM-lastFwdDist < roadPathMergeM {
			continue
		}
		fwdCtrl = append(fwdCtrl, toCarXY(p.lat, p.lon, p.distM))
		lastFwdDist = p.distM
		if p.distM >= roadPathFwdM && len(fwdCtrl) >= roadPathMinFwdPts {
			break
		}
	}
	// 若道路極短（全部都在 5m 內），至少保留最末點避免無法建構路徑
	if len(fwdCtrl) == 0 {
		last := fwdSamples[len(fwdSamples)-1]
		if last.distM > 0.5 {
			fwdCtrl = append(fwdCtrl, toCarXY(last.lat, last.lon, last.distM))
		}
	}
	if len(fwdCtrl) == 0 {
		return nil
	}

	ctrl := make([]carXY, 0, len(backCtrl)+1+len(fwdCtrl))
	ctrl = append(ctrl, backCtrl...)
	ctrl = append(ctrl, carXY{x: 0, y: 0, s: 0})
	ctrl = append(ctrl, fwdCtrl...)
	return ctrl
}

// evalCentripetalCatmullRom 計算向心 Catmull-Rom (alpha=0.5) 樣條段 [p1, p2] 在參數 u∈[0,1] 處之位置與解析有號曲率。
// 曲率符號與 openpilot 一致：左轉為正 (+)、右轉為負 (-)（因車體座標系為 x 前正、y 右正）。
func evalCentripetalCatmullRom(p0, p1, p2, p3 carXY, u float64) (x, y, k float64) {
	distAlpha := func(a, b carXY) float64 {
		d := math.Hypot(b.x-a.x, b.y-a.y)
		if d < 1e-6 {
			d = 1e-6
		}
		return math.Sqrt(d) // alpha = 0.5
	}

	t0 := 0.0
	t1 := t0 + distAlpha(p0, p1)
	t2 := t1 + distAlpha(p1, p2)
	t3 := t2 + distAlpha(p2, p3)
	t := t1 + u*(t2-t1)

	inv10 := 1.0 / (t1 - t0)
	inv21 := 1.0 / (t2 - t1)
	inv32 := 1.0 / (t3 - t2)
	inv20 := 1.0 / (t2 - t0)
	inv31 := 1.0 / (t3 - t1)

	w10 := (t - t0) * inv10
	a1x := p0.x*(1-w10) + p1.x*w10
	a1y := p0.y*(1-w10) + p1.y*w10
	a1px := (p1.x - p0.x) * inv10
	a1py := (p1.y - p0.y) * inv10

	w21 := (t - t1) * inv21
	a2x := p1.x*(1-w21) + p2.x*w21
	a2y := p1.y*(1-w21) + p2.y*w21
	a2px := (p2.x - p1.x) * inv21
	a2py := (p2.y - p1.y) * inv21

	w32 := (t - t2) * inv32
	a3x := p2.x*(1-w32) + p3.x*w32
	a3y := p2.y*(1-w32) + p3.y*w32
	a3px := (p3.x - p2.x) * inv32
	a3py := (p3.y - p2.y) * inv32

	w20 := (t - t0) * inv20
	b1x := a1x*(1-w20) + a2x*w20
	b1y := a1y*(1-w20) + a2y*w20
	b1px := (a2x-a1x)*inv20 + (1-w20)*a1px + w20*a2px
	b1py := (a2y-a1y)*inv20 + (1-w20)*a1py + w20*a2py
	b1ppx := 2.0 * (a2px - a1px) * inv20
	b1ppy := 2.0 * (a2py - a1py) * inv20

	w31 := (t - t1) * inv31
	b2x := a2x*(1-w31) + a3x*w31
	b2y := a2y*(1-w31) + a3y*w31
	b2px := (a3x-a2x)*inv31 + (1-w31)*a2px + w31*a3px
	b2py := (a3y-a2y)*inv31 + (1-w31)*a2py + w31*a3py
	b2ppx := 2.0 * (a3px - a2px) * inv31
	b2ppy := 2.0 * (a3py - a2py) * inv31

	cx := b1x*(1-w21) + b2x*w21
	cy := b1y*(1-w21) + b2y*w21
	cpx := (b2x-b1x)*inv21 + (1-w21)*b1px + w21*b2px
	cpy := (b2y-b1y)*inv21 + (1-w21)*b1py + w21*b2py
	cppx := 2.0*(b2px-b1px)*inv21 + (1-w21)*b1ppx + w21*b2ppx
	cppy := 2.0*(b2py-b1py)*inv21 + (1-w21)*b1ppy + w21*b2ppy

	speedSq := cpx*cpx + cpy*cpy
	if speedSq < 1e-12 {
		return cx, cy, 0.0
	}
	k = -(cpx*cppy - cpy*cppx) / (speedSq * math.Sqrt(speedSq))
	if k > roadPathMaxCurv {
		k = roadPathMaxCurv
	} else if k < -roadPathMaxCurv {
		k = -roadPathMaxCurv
	}
	return cx, cy, k
}

// computeRoadPath 依車後 >=10m（至少 3 點）與車前 300m（至少 3 點）合併 5m 後之原始節點，
// 以向心 Catmull-Rom (alpha=0.5) 擬合平滑曲線並輸出車體座標系之 (x, y, c, t)：
//   - x: 車體縱向位置 (m，車頭為正)
//   - y: 車體橫向位置 (m，車右為正，同 openpilot modelV2.position)
//   - c: 有號解析曲率 (1/m，左正右負)
//   - t: 預估到達時間 (s = 沿路弧長 / 車速；靜止時沿用速限或預設 10 m/s)
func (e *Engine) computeRoadPath(backSamples, fwdSamples []pathSample, speedMPS float32, out *types.LiveMapDataSP) {
	if len(fwdSamples) < 2 {
		return
	}
	headingDeg := fwdSamples[0].bearing
	if speedMPS >= 0.5 && out.LastGPSSpeed >= 0.5 {
		gpsBrng := float64(out.LastGPSBearingDeg)
		if !math.IsNaN(gpsBrng) && geo.AngleDiffDeg(gpsBrng, fwdSamples[0].bearing) <= 60.0 {
			headingDeg = gpsBrng
		}
	}
	ctrl := selectRoadPathControlPointsWithHeading(backSamples, fwdSamples, headingDeg)
	n := len(ctrl)
	if n < 2 {
		return
	}

	v := float64(speedMPS)
	if v < 0.5 {
		if out.SpeedLimitValid && out.SpeedLimit > 0.5 {
			v = float64(out.SpeedLimit)
		} else {
			v = 10.0
		}
	}

	getCtrl := func(idx int) carXY {
		if idx < 0 {
			if n >= 3 {
				return carXY{
					x: 3*ctrl[0].x - 3*ctrl[1].x + ctrl[2].x,
					y: 3*ctrl[0].y - 3*ctrl[1].y + ctrl[2].y,
					s: 2*ctrl[0].s - ctrl[1].s,
				}
			}
			return carXY{x: 2*ctrl[0].x - ctrl[1].x, y: 2*ctrl[0].y - ctrl[1].y, s: 2*ctrl[0].s - ctrl[1].s}
		}
		if idx >= n {
			if n >= 3 {
				return carXY{
					x: 3*ctrl[n-1].x - 3*ctrl[n-2].x + ctrl[n-3].x,
					y: 3*ctrl[n-1].y - 3*ctrl[n-2].y + ctrl[n-3].y,
					s: 2*ctrl[n-1].s - ctrl[n-2].s,
				}
			}
			return carXY{x: 2*ctrl[n-1].x - ctrl[n-2].x, y: 2*ctrl[n-1].y - ctrl[n-2].y, s: 2*ctrl[n-1].s - ctrl[n-2].s}
		}
		return ctrl[idx]
	}

	xs := make([]float32, 0, 64)
	ys := make([]float32, 0, 64)
	cs := make([]float64, 0, 64)
	ts := make([]float32, 0, 64)

	for i := 0; i < n-1; i++ {
		p0 := getCtrl(i - 1)
		p1 := ctrl[i]
		p2 := ctrl[i+1]
		p3 := getCtrl(i + 2)

		// 僅輸出車後 -10m 至車前 300m 區間（外側控制點仍保留供樣條切線計算）
		if p2.s < -roadPathBackM {
			continue
		}
		if p1.s > roadPathFwdM {
			break
		}

		segLen := math.Hypot(p2.x-p1.x, p2.y-p1.y)
		stepM := roadPathFarStepM
		if p1.s < roadPathNearDistM {
			stepM = roadPathNearStepM
		}
		steps := int(math.Ceil(segLen / stepM))
		if steps < 1 {
			steps = 1
		}

		startStep := 0
		if len(xs) > 0 {
			startStep = 1 // 避免相鄰樣條段接點重複
		}
		for j := startStep; j <= steps; j++ {
			u := float64(j) / float64(steps)
			s := p1.s + u*(p2.s-p1.s)
			if s < -roadPathBackM {
				continue
			}
			if s > roadPathFwdM && len(xs) > 0 {
				break
			}
			x, y, k := evalCentripetalCatmullRom(p0, p1, p2, p3, u)
			xs = append(xs, float32(x))
			ys = append(ys, float32(y))
			cs = append(cs, k)
			ts = append(ts, float32(s/v))
		}
	}

	if len(xs) == 0 {
		return
	}

	// 輕量 3 點 [0.25, 0.5, 0.25] 濾除 Catmull-Rom C1 節點處之單點微跳階，不造成長距離提前洩漏
	csOut := make([]float32, len(cs))
	for i := range cs {
		if i > 0 && i < len(cs)-1 {
			csOut[i] = float32(0.25*cs[i-1] + 0.5*cs[i] + 0.25*cs[i+1])
		} else {
			csOut[i] = float32(cs[i])
		}
	}

	out.RoadPath = types.RoadPath{
		Valid: true,
		X:     xs,
		Y:     ys,
		C:     csOut,
		T:     ts,
	}
}

// findUpcomingNodeFeatures 在展開路徑上偵測前方最近的紅綠燈與停止牌。
func (e *Engine) findUpcomingNodeFeatures(samples []pathSample, tiles []*tile.RoadTile, out *types.LiveMapDataSP) {
	for _, s := range samples {
		if s.distM < 3.0 || s.nodeID == 0 {
			continue
		}
		for _, t := range tiles {
			if feat, ok := t.FeatureMap[s.nodeID]; ok {
				if feat.Kind == types.FeatureTrafficSignal && !out.TrafficLightAheadValid {
					out.TrafficLightAheadValid = true
					out.TrafficLightAheadDistance = float32(s.distM)
				} else if feat.Kind == types.FeatureStopSign && !out.StopSignAheadValid {
					out.StopSignAheadValid = true
					out.StopSignAheadDistance = float32(s.distM)
				}
			}
		}
		if out.TrafficLightAheadValid && out.StopSignAheadValid {
			return
		}
	}

	if len(samples) < 2 {
		return
	}

	bestTLDist := math.MaxFloat64
	bestStopDist := math.MaxFloat64

	for _, t := range tiles {
		for _, feat := range t.Features {
			if feat.Kind == types.FeatureTrafficSignal && out.TrafficLightAheadValid {
				continue
			}
			if feat.Kind == types.FeatureStopSign && out.StopSignAheadValid {
				continue
			}
			for j := 1; j < len(samples); j++ {
				sA := samples[j-1]
				sB := samples[j]
				if sA.distM > 600.0 {
					break
				}
				latDist, segT, segLen := geo.ProjectPointToSegmentM(feat.Lat, feat.Lon, sA.lat, sA.lon, sB.lat, sB.lon)
				if latDist > 15.0 {
					continue
				}
				alongDist := sA.distM + segT*segLen
				if alongDist < 3.0 || alongDist > 600.0 {
					continue
				}
				if feat.Kind == types.FeatureTrafficSignal && alongDist < bestTLDist {
					bestTLDist = alongDist
				} else if feat.Kind == types.FeatureStopSign && alongDist < bestStopDist {
					bestStopDist = alongDist
				}
			}
		}
	}

	if !out.TrafficLightAheadValid && bestTLDist < math.MaxFloat64 {
		out.TrafficLightAheadValid = true
		out.TrafficLightAheadDistance = float32(bestTLDist)
	}
	if !out.StopSignAheadValid && bestStopDist < math.MaxFloat64 {
		out.StopSignAheadValid = true
		out.StopSignAheadDistance = float32(bestStopDist)
	}
}

// camBinding 記錄測速照相吸附到的 OSM Way ID（首次遇到時計算並快取）。
type camBinding struct {
	wayID int64
	ok    bool
}

const camBindRadiusM = 40.0

// isUpperRoad 優先依道路高度層（Layer/Bridge）判斷是否為高架／國道／快速道路，
// 並以道路等級與路名作為舊版 JSON 圖磚之備援。
func isUpperRoad(w *types.Way) bool {
	if w.Level() > 0 {
		return true
	}
	if w.Highway == "motorway" || w.Highway == "motorway_link" || w.Highway == "trunk" || w.Highway == "trunk_link" {
		return true
	}
	return strings.Contains(w.Name, "高架") || strings.Contains(w.Name, "國道") || strings.Contains(w.Name, "快速")
}

// bindCamera 將測速照相點吸附至 40m 內最合適的道路（綜合橫向距離、方向相容性與高架／平面地址提示），
// 避免行駛於高架道路時誤報下方平面道路的測速點。
func bindCamera(cam *types.SpeedCamera, tiles []*tile.RoadTile) camBinding {
	hint := cam.RoadHint
	wantUpper := strings.Contains(hint, "國道") || strings.Contains(hint, "橋上") || strings.Contains(hint, "快速") ||
		(strings.Contains(hint, "高架") && !strings.Contains(hint, "高架下") && !strings.Contains(hint, "高架橋下"))
	wantGround := strings.Contains(hint, "高架下") || strings.Contains(hint, "高架橋下") || strings.Contains(hint, "平面") ||
		strings.Contains(hint, "地下道")

	bestScore := math.MaxFloat64
	var best camBinding

	for _, t := range tiles {
		for i := range t.Ways {
			w := &t.Ways[i]
			if len(w.Nodes) < 2 || !w.BBox.Contains(cam.Lat, cam.Lon, 0.0005) {
				continue
			}
			for s := 0; s < len(w.Nodes)-1; s++ {
				a, b := w.Nodes[s], w.Nodes[s+1]
				d, _, _ := geo.ProjectPointToSegmentM(cam.Lat, cam.Lon, a.Lat, a.Lon, b.Lat, b.Lon)
				if d > camBindRadiusM {
					continue
				}
				score := d
				if cam.BearingDeg >= 0 {
					sb := geo.BearingDeg(a.Lat, a.Lon, b.Lat, b.Lon)
					var dev float64
					switch w.Oneway {
					case 1:
						dev = geo.AngleDiffDeg(sb, float64(cam.BearingDeg))
					case -1:
						dev = geo.AngleDiffDeg(math.Mod(sb+180.0, 360.0), float64(cam.BearingDeg))
					default:
						dev = math.Min(
							geo.AngleDiffDeg(sb, float64(cam.BearingDeg)),
							geo.AngleDiffDeg(math.Mod(sb+180.0, 360.0), float64(cam.BearingDeg)),
						)
					}
					if dev > 90.0 {
						score += 60.0
					} else if dev > 60.0 {
						score += 15.0
					}
				}
				upper := isUpperRoad(w)
				if wantUpper && !upper {
					score += 20.0
				}
				if wantGround && upper {
					score += 40.0
				}
				if w.Name != "" && strings.Contains(hint, w.Name) {
					score -= 10.0
				}
				if score < bestScore {
					bestScore = score
					best = camBinding{wayID: w.ID, ok: true}
				}
			}
		}
	}
	return best
}

// findUpcomingSpeedCamera 在展開路徑前方 1000m 內比對最近、方向相符且「綁定道路位於展開路徑上」的測速照相點。
func (e *Engine) findUpcomingSpeedCamera(samples []pathSample, cameras []types.SpeedCamera, tiles []*tile.RoadTile, out *types.LiveMapDataSP) {
	if len(samples) < 2 {
		return
	}
	if e.camBind == nil {
		e.camBind = make(map[string]camBinding)
	}

	onPath := make(map[int64]bool, 8)
	for _, s := range samples {
		if s.distM <= 1000.0 && s.wayID != 0 {
			onPath[s.wayID] = true
		}
	}

	bestDist := math.MaxFloat64
	bestWay := int64(0)
	var bestCam *types.SpeedCamera

	for i := range cameras {
		cam := &cameras[i]
		bd, ok := e.camBind[cam.ID]
		if !ok {
			bd = bindCamera(cam, tiles)
			if bd.ok {
				e.camBind[cam.ID] = bd
			}
		}
		if !bd.ok {
			continue
		}
		ways := camWays(cam, bd.wayID, onPath, tiles) // dp1.0_crazy：沒標方向的，對向車道也算
		if len(ways) == 0 {
			continue
		}

		for j := 1; j < len(samples); j++ {
			sA := samples[j-1]
			sB := samples[j]
			if sA.distM > 1000.0 || sA.distM >= bestDist {
				break
			}
			if !ways[sA.wayID] && !ways[sB.wayID] {
				continue
			}
			latDist, segT, segLen := geo.ProjectPointToSegmentM(cam.Lat, cam.Lon, sA.lat, sA.lon, sB.lat, sB.lon)
			if latDist > 28.0 {
				continue
			}
			alongDist := sA.distM + segT*segLen
			if alongDist < 5.0 || alongDist > 1000.0 || alongDist >= bestDist {
				continue
			}
			segBearing := geo.BearingDeg(sA.lat, sA.lon, sB.lat, sB.lon)
			if cam.BearingDeg >= 0 && geo.AngleDiffDeg(segBearing, float64(cam.BearingDeg)) > 65.0 {
				continue
			}
			bestDist = alongDist
			bestCam = cam
			bestWay = sA.wayID
			if !ways[bestWay] {
				bestWay = sB.wayID
			}
		}
	}

	if bestCam != nil {
		out.SpeedCameraAheadValid = true
		out.SpeedCameraAheadDistance = float32(bestDist)
		out.SpeedCameraAheadSpeedLimit = bestCam.SpeedLimitMPS
		out.SpeedCameraAheadType = bestCam.Type.String()
		out.E2E.Camera = e2eCamera(bestCam, bestDist, bestWay, tiles) // dp1.0_crazy
	}
}

// cardinalToBearing 將 MOTC 2.0 方位碼（N/NE/E/SE/S/SW/W/NW 或中文 北/東/南/西）轉為航向角（度）。
func cardinalToBearing(dir string) (float64, bool) {
	d := strings.ToUpper(strings.TrimSpace(dir))
	switch d {
	case "N", "NB", "北", "北向", "北上":
		return 0, true
	case "NE", "東北", "東北向":
		return 45, true
	case "E", "EB", "東", "東向", "東行":
		return 90, true
	case "SE", "東南", "東南向":
		return 135, true
	case "S", "SB", "南", "南向", "南下":
		return 180, true
	case "SW", "西南", "西南向":
		return 225, true
	case "W", "WB", "西", "西向", "西行":
		return 270, true
	case "NW", "西北", "西北向":
		return 315, true
	default:
		return 0, false
	}
}

// matches1968RoadAndDirection 判斷 1min_incident_data_1968.xml 事件的 freewayId/expresswayId/directionId 是否符合目前行駛道路與航向。
func matches1968RoadAndDirection(inc *types.TrafficIncident, curWay *types.Way, headingDeg float64) bool {
	if curWay == nil {
		return false
	}
	// 先檢查方向相容性（1=東, 2=西, 3=南, 4=北, 5=橫向國道, 6=縱向國道）
	switch inc.DirectionID {
	case 1: // 東
		if geo.AngleDiffDeg(headingDeg, 90) > 75 {
			return false
		}
	case 2: // 西
		if geo.AngleDiffDeg(headingDeg, 270) > 75 {
			return false
		}
	case 3: // 南
		if geo.AngleDiffDeg(headingDeg, 180) > 75 {
			return false
		}
	case 4: // 北
		if geo.AngleDiffDeg(headingDeg, 0) > 75 {
			return false
		}
	case 5: // 橫向（東/西）
		if geo.AngleDiffDeg(headingDeg, 90) > 75 && geo.AngleDiffDeg(headingDeg, 270) > 75 {
			return false
		}
	case 6: // 縱向（南/北）
		if geo.AngleDiffDeg(headingDeg, 0) > 75 && geo.AngleDiffDeg(headingDeg, 180) > 75 {
			return false
		}
	}

	ref := strings.ToUpper(strings.TrimSpace(curWay.Ref))
	name := strings.TrimSpace(curWay.Name)
	combined := ref + " " + name

	if inc.FreewayID != "" {
		switch inc.FreewayID {
		case "N1H":
			return strings.Contains(combined, "高架") && (strings.Contains(combined, "國1") || strings.Contains(combined, "國道1") || ref == "1")
		case "N3K":
			return strings.Contains(name, "港西")
		case "N3A":
			return strings.Contains(combined, "3甲") || strings.Contains(combined, "國道3甲") || strings.Contains(combined, "國三甲")
		case "N3N":
			return strings.Contains(name, "南港聯絡道")
		default:
			fw := inc.FreewayID
			return ref == fw || ref == "國"+fw || ref == "國道"+fw ||
				strings.Contains(name, "國道"+fw+"號") || strings.Contains(name, "國道"+fw)
		}
	}
	if inc.ExpresswayID != "" {
		exp := inc.ExpresswayID
		return ref == exp || ref == "台"+exp || ref == "臺"+exp ||
			strings.Contains(name, "台"+exp) || strings.Contains(name, "臺"+exp)
	}
	return false
}

// extractIncidentBearing 從路況事件的 DirectionID、RoadName 或 Description 萃取明確單一方向航向（雙向或不確定回傳 false）。
func extractIncidentBearing(inc *types.TrafficIncident) (float64, bool) {
	switch inc.DirectionID {
	case 1:
		return 90, true
	case 2:
		return 270, true
	case 3:
		return 180, true
	case 4:
		return 0, true
	}
	text := inc.RoadName + " " + inc.Description
	if strings.Contains(text, "雙向") {
		return 0, false
	}
	var matched []float64
	if strings.Contains(text, "北上") || strings.Contains(text, "北向") || strings.Contains(text, "往北") {
		matched = append(matched, 0)
	}
	if strings.Contains(text, "南下") || strings.Contains(text, "南向") || strings.Contains(text, "往南") {
		matched = append(matched, 180)
	}
	if strings.Contains(text, "東向") || strings.Contains(text, "東行") || strings.Contains(text, "往東") {
		matched = append(matched, 90)
	}
	if strings.Contains(text, "西向") || strings.Contains(text, "西行") || strings.Contains(text, "往西") {
		matched = append(matched, 270)
	}
	if len(matched) == 1 {
		return matched[0], true
	}
	return 0, false
}

const (
	trafficMaxLatDistM    = 45.0
	incidentMaxLookaheadM = 1200.0
	cmsVDMaxLookaheadM    = 1500.0
)

// isHighGradeWay 判斷目前行駛道路是否屬於國道、快速道路或其匝道。
func isHighGradeWay(w *types.Way) bool {
	if w == nil {
		return false
	}
	switch w.Highway {
	case "motorway", "motorway_link", "trunk", "trunk_link":
		return true
	default:
		return false
	}
}

// isFreewayOrExpresswayIncident 判斷即時路況事件是否屬於國道／快速公路事件。
func isFreewayOrExpresswayIncident(inc *types.TrafficIncident) bool {
	if inc == nil {
		return false
	}
	if inc.Source == "tw_freeway_1968" || inc.Source == "tw_freeway_1968_1min" {
		return true
	}
	if inc.FreewayID != "" || inc.ExpresswayID != "" {
		return true
	}
	return strings.Contains(inc.RoadName, "國道") ||
		strings.Contains(inc.RoadName, "快速公路") ||
		strings.Contains(inc.RoadName, "快速道路")
}

// allowIncidentOnWay 檢查有座標的路況事件是否允許匹配至目前道路（避免國道事件誤報至平行／橋下平面道路）。
func allowIncidentOnWay(inc *types.TrafficIncident, curWay *types.Way, headingDeg float64) bool {
	if !isFreewayOrExpresswayIncident(inc) {
		return true
	}
	if curWay == nil || !isHighGradeWay(curWay) {
		return false
	}
	// 主線且具備明確國道/快速公路編號時，進一步核對道路編號與方向，避免相鄰國道互相干擾
	if (inc.FreewayID != "" || inc.ExpresswayID != "") &&
		!strings.HasSuffix(curWay.Highway, "_link") {
		return matches1968RoadAndDirection(inc, curWay, headingDeg)
	}
	return true
}

// allowSensorOnWay 檢查 CMS/VD 設備是否允許匹配至目前道路（避免國道設備誤報至平面道路）。
func allowSensorOnWay(roadClass int, roadName string, curWay *types.Way) bool {
	if roadClass == 0 || roadClass == 1 ||
		strings.Contains(roadName, "國道") ||
		strings.Contains(roadName, "快速公路") ||
		strings.Contains(roadName, "快速道路") {
		return curWay != nil && isHighGradeWay(curWay)
	}
	return true
}

// findUpcomingTrafficIncident 比對前方 1200m 內的公開即時路況事件（支援道路等級／編號過濾、45m 橫向投影、對向過濾與 1min_incident 無座標備援）。
func (e *Engine) findUpcomingTrafficIncident(
	samples []pathSample,
	incidents []types.TrafficIncident,
	curWay *types.Way,
	headingDeg float64,
	out *types.LiveMapDataSP,
) {
	if len(samples) < 2 {
		return
	}
	bestDist := math.MaxFloat64
	var bestInc *types.TrafficIncident

	for i := range incidents {
		inc := &incidents[i]
		// 若仍無經緯度（里程樁索引尚未建立或無對應區間），略過以免整條國道持續誤亮
		if inc.Lat == 0 && inc.Lon == 0 {
			continue
		}
		if !allowIncidentOnWay(inc, curWay, headingDeg) {
			continue
		}
		dirBrng, hasDir := extractIncidentBearing(inc)

		for j := 1; j < len(samples); j++ {
			sA := samples[j-1]
			sB := samples[j]
			if sA.distM > incidentMaxLookaheadM || sA.distM >= bestDist {
				break
			}
			latDist, segT, segLen := geo.ProjectPointToSegmentM(inc.Lat, inc.Lon, sA.lat, sA.lon, sB.lat, sB.lon)
			if latDist > trafficMaxLatDistM {
				continue
			}
			alongDist := sA.distM + segT*segLen
			if alongDist < 0 || alongDist > incidentMaxLookaheadM || alongDist >= bestDist {
				continue
			}
			if hasDir {
				segBrng := geo.BearingDeg(sA.lat, sA.lon, sB.lat, sB.lon)
				if geo.AngleDiffDeg(segBrng, dirBrng) > 75.0 {
					continue
				}
			}
			bestDist = alongDist
			bestInc = inc
		}
	}

	if bestInc != nil {
		out.TrafficIncidentAheadValid = true
		out.TrafficIncidentAheadDistance = float32(bestDist)
		out.TrafficIncidentAheadType = bestInc.Category
		out.TrafficIncidentAheadDescription = bestInc.Description
	}
}

// findUpcomingCMS 比對前方 1500m 內最近的同向 CMS 資訊可變標誌（含道路等級與 45m 橫向距離過濾），獨立寫入 LiveMapDataSP.CMS* 欄位。
func (e *Engine) findUpcomingCMS(samples []pathSample, cmsList []types.CMSMessage, curWay *types.Way, out *types.LiveMapDataSP) {
	if len(samples) < 2 {
		return
	}
	bestDist := math.MaxFloat64
	var bestCMS *types.CMSMessage

	for i := range cmsList {
		cms := &cmsList[i]
		if cms.Lat == 0 && cms.Lon == 0 {
			continue
		}
		if !allowSensorOnWay(cms.RoadClass, cms.RoadName, curWay) {
			continue
		}
		dirBrng, hasDir := cardinalToBearing(cms.RoadDirection)

		for j := 1; j < len(samples); j++ {
			sA := samples[j-1]
			sB := samples[j]
			if sA.distM > cmsVDMaxLookaheadM || sA.distM >= bestDist {
				break
			}
			latDist, segT, segLen := geo.ProjectPointToSegmentM(cms.Lat, cms.Lon, sA.lat, sA.lon, sB.lat, sB.lon)
			if latDist > trafficMaxLatDistM {
				continue
			}
			alongDist := sA.distM + segT*segLen
			if alongDist < 0 || alongDist > cmsVDMaxLookaheadM || alongDist >= bestDist {
				continue
			}
			if hasDir {
				segBrng := geo.BearingDeg(sA.lat, sA.lon, sB.lat, sB.lon)
				if geo.AngleDiffDeg(segBrng, dirBrng) > 75.0 {
					continue
				}
			}
			bestDist = alongDist
			bestCMS = cms
		}
	}

	if bestCMS != nil {
		out.CMSValid = true
		out.CMSDistance = float32(bestDist)
		out.CMSType = bestCMS.TypeLabel
		out.CMSText = bestCMS.Text
	}
}

// findUpcomingVD 比對前方 1500m 內最近的同向 VD 車輛偵測器（優先主線 DetectionType==1，含道路等級與 45m 橫向距離過濾），獨立寫入 LiveMapDataSP.VD* 欄位。
func (e *Engine) findUpcomingVD(samples []pathSample, vdList []types.VDReading, curWay *types.Way, out *types.LiveMapDataSP) {
	if len(samples) < 2 {
		return
	}
	bestScore := math.MaxFloat64
	bestDist := 0.0
	var bestVD *types.VDReading

	for i := range vdList {
		vd := &vdList[i]
		if vd.Lat == 0 && vd.Lon == 0 {
			continue
		}
		if !allowSensorOnWay(vd.RoadClass, vd.RoadName, curWay) {
			continue
		}
		dirBrng, hasDir := cardinalToBearing(vd.Bearing)
		if !hasDir {
			dirBrng, hasDir = cardinalToBearing(vd.RoadDirection)
		}

		for j := 1; j < len(samples); j++ {
			sA := samples[j-1]
			sB := samples[j]
			if sA.distM > cmsVDMaxLookaheadM {
				break
			}
			latDist, segT, segLen := geo.ProjectPointToSegmentM(vd.Lat, vd.Lon, sA.lat, sA.lon, sB.lat, sB.lon)
			if latDist > trafficMaxLatDistM {
				continue
			}
			alongDist := sA.distM + segT*segLen
			if alongDist < 0 || alongDist > cmsVDMaxLookaheadM {
				continue
			}
			if !vd.BiDirectional && hasDir {
				segBrng := geo.BearingDeg(sA.lat, sA.lon, sB.lat, sB.lon)
				if geo.AngleDiffDeg(segBrng, dirBrng) > 75.0 {
					continue
				}
			}
			// 優先主線偵測器（DetectionType==1），匝道（2）加距離懲罰避免搶主線車速
			score := alongDist
			if vd.DetectionType == 2 {
				score += 250.0
			}
			if score < bestScore {
				bestScore = score
				bestDist = alongDist
				bestVD = vd
			}
		}
	}

	if bestVD != nil {
		out.VDValid = true
		out.VDDistance = float32(bestDist)
		out.VDSpeedMPS = bestVD.SpeedMPS
		out.VDOccupancy = bestVD.Occupancy
		out.VDRoadClosed = bestVD.RoadClosed
	}
}

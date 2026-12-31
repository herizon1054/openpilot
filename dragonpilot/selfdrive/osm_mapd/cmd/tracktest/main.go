// tracktest — CandyPilot osm_mapd 標準離線 GPS 軌跡測試工具。
// 支援 GPX / CSV / JSON 軌跡檔案回放（模擬 gpsLocationIns 輸入流），
// 逐幀輸出道路名稱、當前速限、下一個速限、曲率、紅綠燈、停止牌與測速照相偵測結果，
// 並支援透過 --expect JSON 檔執行自動化回歸斷言驗證（CI 可直接呼叫）。
// Author: Candy
package main

import (
	"encoding/csv"
	"encoding/json"
	"encoding/xml"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/Candy0707/osm_mapd/internal/geo"
	"github.com/Candy0707/osm_mapd/internal/matcher"
	"github.com/Candy0707/osm_mapd/internal/tile"
	"github.com/Candy0707/osm_mapd/internal/types"
)

// Expectation 定義自動化回歸測試的預期條件。
type Expectation struct {
	MustSeeRoads        []string `json:"must_see_roads"`
	MinTrafficLightHits int      `json:"min_traffic_light_hits"`
	MinStopSignHits     int      `json:"min_stop_sign_hits"`
	MinSpeedCameraHits  int      `json:"min_speed_camera_hits"`
	MinNextSpeedLimits  int      `json:"min_next_speed_limits"`
	MinCurvatureEvents  int      `json:"min_curvature_events"`
}

func main() {
	tilesDir := flag.String("tiles", "./testdata", "離線圖磚目錄（roads）")
	camerasDir := flag.String("cameras", "", "獨立測速照相圖磚目錄（留空則與 tiles 相同）")
	trackPath := flag.String("track", "./testdata/sample_track_kaohsiung.csv", "GPS 軌跡檔案（支援 .csv / .gpx / .json）")
	expectPath := flag.String("expect", "", "選填：自動化斷言預期結果 JSON 檔")
	outJSON := flag.String("out", "", "選填：將逐幀輸出存成 JSON 報告")
	flag.Parse()

	camDir := *camerasDir
	if camDir == "" {
		camDir = *tilesDir
	}

	points, err := loadTrack(*trackPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[tracktest] 讀取軌跡失敗: %v\n", err)
		os.Exit(1)
	}
	if len(points) == 0 {
		fmt.Fprintf(os.Stderr, "[tracktest] 軌跡無任何有效 GPS 點\n")
		os.Exit(1)
	}

	loader := tile.NewLoader(*tilesDir, camDir, 9)
	engine := matcher.NewEngine(loader)

	results := make([]types.LiveMapDataSP, 0, len(points))
	seenRoads := make(map[string]bool)
	tlHits, stopHits, camHits, nextLimitHits, turnHits := 0, 0, 0, 0, 0

	fmt.Printf("=== CandyPilot osm_mapd 離線 GPS 軌跡回放測試 (共 %d 幀) ===\n", len(points))
	fmt.Printf("%-4s | %-14s | %-7s | %-12s | %-9s | %-8s | %-8s | %-11s\n",
		"幀", "路名", "速限kmh", "下個速限", "彎道kmh", "紅綠燈m", "停止牌m", "測速照相")
	fmt.Println(strings.Repeat("-", 96))

	for i, gps := range points {
		res := engine.Evaluate(gps, nil)
		results = append(results, res)

		if res.RoadName != "" {
			seenRoads[res.RoadName] = true
		}
		if res.TrafficLightAheadValid {
			tlHits++
		}
		if res.StopSignAheadValid {
			stopHits++
		}
		if res.SpeedCameraAheadValid {
			camHits++
		}
		if res.SpeedLimitAheadValid {
			nextLimitHits++
		}
		maxK := float32(0)
		maxKX := float32(0)
		if res.RoadPath.Valid {
			for idx, kv := range res.RoadPath.C {
				if math.Abs(float64(kv)) > math.Abs(float64(maxK)) {
					maxK = kv
					if idx < len(res.RoadPath.X) {
						maxKX = res.RoadPath.X[idx]
					}
				}
			}
		}
		if math.Abs(float64(maxK)) > 0.0025 {
			turnHits++
		}

		nextStr := "-"
		if res.SpeedLimitAheadValid {
			nextStr = fmt.Sprintf("%.0f@%.0fm", res.SpeedLimitAhead*3.6, res.SpeedLimitAheadDistance)
		}
		turnStr := "-"
		if math.Abs(float64(maxK)) > 0.0025 {
			turnStr = fmt.Sprintf("k=%.4f@%.0fm", maxK, maxKX)
		}
		tlStr := "-"
		if res.TrafficLightAheadValid {
			tlStr = fmt.Sprintf("%.0f", res.TrafficLightAheadDistance)
		}
		stopStr := "-"
		if res.StopSignAheadValid {
			stopStr = fmt.Sprintf("%.0f", res.StopSignAheadDistance)
		}
		camStr := "-"
		if res.SpeedCameraAheadValid {
			camStr = fmt.Sprintf("%.0f@%.0fm", res.SpeedCameraAheadSpeedLimit*3.6, res.SpeedCameraAheadDistance)
		}

		fmt.Printf("%-4d | %-14s | %-7.0f | %-12s | %-9s | %-8s | %-8s | %-11s\n",
			i, res.RoadName, res.SpeedLimit*3.6, nextStr, turnStr, tlStr, stopStr, camStr)
	}

	if *outJSON != "" {
		raw, _ := json.MarshalIndent(results, "", "  ")
		_ = os.WriteFile(*outJSON, raw, 0o644)
	}

	if *expectPath != "" {
		if err := verifyExpectation(*expectPath, seenRoads, tlHits, stopHits, camHits, nextLimitHits, turnHits); err != nil {
			fmt.Fprintf(os.Stderr, "\n[FAIL] 斷言驗證失敗: %v\n", err)
			os.Exit(2)
		}
		fmt.Printf("\n[PASS] 所有回歸斷言通過！（紅綠燈:%d 停止牌:%d 測速:%d 下個速限:%d 彎道:%d）\n",
			tlHits, stopHits, camHits, nextLimitHits, turnHits)
	}
}

func verifyExpectation(path string, seenRoads map[string]bool, tl, stop, cam, nextLim, turn int) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var exp Expectation
	if err := json.Unmarshal(raw, &exp); err != nil {
		return err
	}
	for _, r := range exp.MustSeeRoads {
		if !seenRoads[r] {
			return fmt.Errorf("未匹配到預期道路: %s", r)
		}
	}
	if tl < exp.MinTrafficLightHits {
		return fmt.Errorf("紅綠燈命中次數不足: got=%d want>=%d", tl, exp.MinTrafficLightHits)
	}
	if stop < exp.MinStopSignHits {
		return fmt.Errorf("停止牌命中次數不足: got=%d want>=%d", stop, exp.MinStopSignHits)
	}
	if cam < exp.MinSpeedCameraHits {
		return fmt.Errorf("測速照相命中次數不足: got=%d want>=%d", cam, exp.MinSpeedCameraHits)
	}
	if nextLim < exp.MinNextSpeedLimits {
		return fmt.Errorf("下一個速限命中次數不足: got=%d want>=%d", nextLim, exp.MinNextSpeedLimits)
	}
	if turn < exp.MinCurvatureEvents {
		return fmt.Errorf("顯著曲率事件不足: got=%d want>=%d", turn, exp.MinCurvatureEvents)
	}
	return nil
}

func loadTrack(path string) ([]types.GPSLocationIns, error) {
	ext := strings.ToLower(filepath.Ext(path))
	switch ext {
	case ".csv":
		return loadCSVTrack(path)
	case ".gpx":
		return loadGPXTrack(path)
	case ".json":
		return loadJSONTrack(path)
	default:
		return nil, fmt.Errorf("不支援的軌跡格式: %s（請使用 .csv / .gpx / .json）", ext)
	}
}

func loadCSVTrack(path string) ([]types.GPSLocationIns, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	r := csv.NewReader(f)
	header, err := r.Read()
	if err != nil {
		return nil, err
	}
	col := make(map[string]int, len(header))
	for i, h := range header {
		col[strings.ToLower(strings.TrimSpace(h))] = i
	}

	var pts []types.GPSLocationIns
	for {
		row, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		lat, _ := strconv.ParseFloat(row[col["lat"]], 64)
		lon, _ := strconv.ParseFloat(row[col["lon"]], 64)
		spd := 10.0
		if idx, ok := col["speed_mps"]; ok && idx < len(row) {
			spd, _ = strconv.ParseFloat(row[idx], 64)
		}
		brng := -1.0
		if idx, ok := col["bearing_deg"]; ok && idx < len(row) {
			brng, _ = strconv.ParseFloat(row[idx], 64)
		}
		pts = append(pts, types.GPSLocationIns{
			Latitude:            lat,
			Longitude:           lon,
			Speed:               float32(spd),
			BearingDeg:          float32(brng),
			HorizontalAccuracy:  2.0,
			HasFix:              true,
		})
	}
	fillMissingBearings(pts)
	return pts, nil
}

type gpxDoc struct {
	TrkPts []struct {
		Lat float64 `xml:"lat,attr"`
		Lon float64 `xml:"lon,attr"`
	} `xml:"trk>trkseg>trkpt"`
}

func loadGPXTrack(path string) ([]types.GPSLocationIns, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var doc gpxDoc
	if err := xml.Unmarshal(raw, &doc); err != nil {
		return nil, err
	}
	pts := make([]types.GPSLocationIns, 0, len(doc.TrkPts))
	for _, p := range doc.TrkPts {
		pts = append(pts, types.GPSLocationIns{
			Latitude:            p.Lat,
			Longitude:           p.Lon,
			Speed:               12.0,
			BearingDeg:          -1,
			HorizontalAccuracy:  3.0,
			HasFix:              true,
		})
	}
	fillMissingBearings(pts)
	return pts, nil
}

func loadJSONTrack(path string) ([]types.GPSLocationIns, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var pts []types.GPSLocationIns
	if err := json.Unmarshal(raw, &pts); err != nil {
		return nil, err
	}
	fillMissingBearings(pts)
	return pts, nil
}

// fillMissingBearings 若 GPX 或 CSV 未提供航向角，依相鄰兩點自動計算方位角。
func fillMissingBearings(pts []types.GPSLocationIns) {
	for i := range pts {
		if pts[i].BearingDeg >= 0 && !math.IsNaN(float64(pts[i].BearingDeg)) {
			continue
		}
		if i+1 < len(pts) {
			pts[i].BearingDeg = float32(geo.BearingDeg(pts[i].Latitude, pts[i].Longitude, pts[i+1].Latitude, pts[i+1].Longitude))
		} else if i > 0 {
			pts[i].BearingDeg = pts[i-1].BearingDeg
		}
	}
}

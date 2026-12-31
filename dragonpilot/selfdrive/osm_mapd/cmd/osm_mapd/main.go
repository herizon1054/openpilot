// osm_mapd — CandyPilot 專用超輕量級 Go 離線地圖、測速照相與免金鑰即時路況守護程式。
// 訂閱 gpsLocationIns，輸出沿用並擴充 sunnypilot 規格的 liveMapDataSP。
// 原生相容 sunnypilot osm.py Params（OsmLocationName/OsmStateName/OsmDownloadedDate/OsmDbUpdatesCheck/Mapd_ClearCache/MapdVersion/OSMDownloadProgress）。
// Author: Candy
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/Candy0707/osm_mapd/internal/ipc"
	"github.com/Candy0707/osm_mapd/internal/matcher"
	"github.com/Candy0707/osm_mapd/internal/tile"
	"github.com/Candy0707/osm_mapd/internal/traffic"
	"github.com/Candy0707/osm_mapd/internal/twrd"
	"github.com/Candy0707/osm_mapd/internal/types"
	"github.com/Candy0707/osm_mapd/internal/updater"
)

// Version 於編譯時期由 Makefile ldflags 注入。
var Version = "dev"

// 幀頻調度常數（以 gpsLocationIns 10 Hz 為基準）：
const (
	idleTimeoutFrames      uint64 = 5    // IPC 讀取 500ms 逾時折算 5 幀（無 GPS／室內連 Wi-Fi 待機同樣推進排程）
	preloadEveryFrames     uint64 = 10   // 每 10 幀（約 1 秒）檢查 TWRD 視窗重建或鄰近圖磚預載
	paramCheckEveryFrames  uint64 = 10   // 每 10 幀（約 1 秒）檢查 UI 控制參數（Mapd_ClearCache / OsmDbUpdatesCheck / OsmLocationName）
	statusEveryFrames      uint64 = 50   // 每 50 幀（約 5 秒）寫入 Params 狀態
	trafficEveryFrames     uint64 = 200  // 每 200 幀（約 20 秒）輪詢 1 個免金鑰路況來源（5 來源完整一輪約 100 秒）
	firstUpdateDelayFrames uint64 = 50   // 啟動後第 50 幀（約 5 秒）執行首次更新排程檢查
	retryUpdateFrames      uint64 = 600  // 離線或尚無道路圖資時，每 600 幀（約 60 秒）重試同步
	updateIntervalSec      int64  = 1800 // 每 30 分鐘（1800 秒）比對 OsmDownloadedDate 掃描一次遠端是否有更新檔
)

// regionEntry 用於自動依首次 GPS 座標或原生 UI 國家碼對應全球分區 ID。
type regionEntry struct {
	ID      string     `json:"id"`
	BBox    [4]float64 `json:"bbox"` // [minLat, minLon, maxLat, maxLon]
	Enabled bool       `json:"enabled"`
}

type regionConfig struct {
	Regions []regionEntry `json:"regions"`
}

// preloader 統一抽象 TWRD 視窗預載與 JSON 圖磚鄰格預載。
type preloader interface {
	StepPreload(lat, lon float64)
}

func main() {
	dataDir := flag.String("data-dir", "/data/osm_mapd", "離線圖資與測速點根目錄")
	paramsDir := flag.String("params-dir", "", "openpilot Params 目錄（留空自動偵測）")
	socketPath := flag.String("socket", ipc.DefaultBridgeSocketPath, "與 CandyPilot cereal 橋接之 Unix Socket 路徑")
	regionsFile := flag.String("regions-config", "config/regions.json", "全球分區設定檔路徑")
	noUpdate := flag.Bool("no-update", false, "dp1.0_crazy：不自己下載圖資（由 osm_data.py 管理下載 / 更新 / 刪除），只偵測檔案變動後重新載入")
	checkConfig := flag.Bool("check-config", false, "僅驗證設定與目錄權限後結束")
	flag.Parse()

	log.Printf("[osm_mapd] 啟動 CandyPilot osm_mapd (version=%s, author=Candy, mode=single-thread-framed)", Version)

	params := ipc.NewParams(*paramsDir)
	regions := loadRegions(*regionsFile)
	githubRepo := params.Get("OsmMapdGithubRepo", "Candy0707/osm_mapd")
	liveTrafficOn := params.GetBool("OsmMapdLiveTrafficEnabled", false) // dp1.0_crazy：預設關（原版開），這裡用不到、省流量

	// 取得目前執行檔修改時間供 UI 顯示更新時間
	var binUpdatedUnix int64
	if exePath, err := os.Executable(); err == nil {
		if info, err := os.Stat(exePath); err == nil {
			binUpdatedUnix = info.ModTime().Unix()
		}
	}

	// 寫入原生 MapdVersion 供 sunnypilot osm.py UI 顯示版本號
	_ = params.Put("MapdVersion", "osm_mapd "+Version)

	// 依原生 OsmLocationName / OsmStateName 與 OsmMapdRegion 解析初始區域
	regionID, autoRegionMode := resolveRegionFromParams(params, regions)

	roadDir := filepath.Join(*dataDir, "roads")
	groundDir := filepath.Join(*dataDir, "ground")
	camDir := filepath.Join(*dataDir, "cameras")
	stagingDir := filepath.Join(*dataDir, "staging")
	_ = os.MkdirAll(roadDir, 0o755)
	_ = os.MkdirAll(groundDir, 0o755)
	_ = os.MkdirAll(camDir, 0o755)

	if *checkConfig {
		fmt.Printf("OK: version=%s dataDir=%s paramsDir=%s repo=%s region=%s auto=%v liveTraffic=%v\n",
			Version, *dataDir, params.BaseDir, githubRepo, regionID, autoRegionMode, liveTrafficOn)
		return
	}

	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	// 1. 初始化圖資來源：若已有台灣 TWRD 單檔（tw_roads.bin.gz）則優先以 mmap 啟用，否則使用 0.25° JSON 圖磚
	twrdPath := filepath.Join(roadDir, "tw_roads.bin.gz")
	tileLoader := tile.NewLoader(roadDir, camDir, 9)
	var twrdSrc *twrd.Source
	var activeSrc matcher.Source = tileLoader
	var activePreloader preloader = tileLoader
	sourceKind := "tiles"

	if src, err := twrd.NewSource(twrdPath, camDir); err == nil {
		twrdSrc = src
		activeSrc = src
		activePreloader = src
		sourceKind = "twrd"
	}
	defer func() {
		if twrdSrc != nil {
			_ = twrdSrc.Close()
		}
	}()

	// dp1.0_crazy：中國大陸各省 .opj。包在最外層，其他地方照原本的方式換 activeSrc
	cnSrc := twrd.NewPackSource(filepath.Join(*dataDir, "cn"))
	cnSrc.Rescan()
	setSource := func(e *matcher.Engine, src matcher.Source) {
		e.SetSource(cnSrc.Over(src))
	}
	engine := matcher.NewEngine(cnSrc.Over(activeSrc))

	// 2. 初始化免金鑰公開即時路況管理器（無獨立執行緒，由主迴圈依幀頻輪詢）
	var trafficMgr *traffic.Manager
	if liveTrafficOn {
		trafficMgr = traffic.NewManager()
	}

	// 3. 初始化 GitHub Releases 自動更新器（於同步完成回呼中直接重載或熱切換至 TWRD / JSON 圖磚）
	upd := updater.NewUpdater(githubRepo, *dataDir, func() {
		if _, err := os.Stat(twrdPath); err == nil {
			if twrdSrc != nil {
				twrdSrc.Reload()
			} else if src, err := twrd.NewSource(twrdPath, camDir); err == nil {
				twrdSrc = src
				activePreloader = src
				sourceKind = "twrd"
				setSource(engine, src)
				log.Printf("[osm_mapd] 偵測到新版 TWRD 單檔圖資，已熱切換為 mmap 模式")
			}
			return
		}
		if twrdSrc != nil {
			_ = twrdSrc.Close()
			twrdSrc = nil
			activePreloader = tileLoader
			sourceKind = "tiles"
			setSource(engine, tileLoader)
		}
		tileLoader.Invalidate()
	})

	// 4. 建立與 CandyPilot cereal (gpsLocationIns -> liveMapDataSP) 的無鎖短逾時 Socket 橋接
	bus, err := ipc.NewUnixSocketBus(*socketPath)
	if err != nil {
		log.Fatalf("[osm_mapd] 啟動 IPC 橋接失敗: %v", err)
	}
	defer bus.Close()
	log.Printf("[osm_mapd] 等待 CandyPilot cereal 橋接連線 (%s)...", *socketPath)

	gpsRegionChecked := !autoRegionMode
	var frame uint64
	var lastParamCheckFrame uint64
	nextUpdateFrame := firstUpdateDelayFrames
	forceSync := false

	writeStatus := func(out types.LiveMapDataSP, incidentCount int) {
		statusBytes, _ := json.Marshal(map[string]any{
			"version":                 Version,
			"binary_updated_unix_sec": binUpdatedUnix,
			"region":                  regionID,
			"source":                  sourceKind,
			"road_name":               out.RoadName,
			"speed_limit_mps":         out.SpeedLimit,
			"live_incidents":          incidentCount,
			"height_above_ground":     out.HeightAboveGnd,
			"height_valid":            out.HeightValid,
			"frame":                   frame,
			"updated_unix_sec":        time.Now().Unix(),
		})
		_ = params.Put("OsmMapdLastStatus", string(statusBytes))
	}

	// 啟動即寫入一次初始狀態，讓 UI 在未定位前也能取得版本與更新時間
	writeStatus(types.LiveMapDataSP{}, 0)

	// 定期檢查原生 sunnypilot UI 參數（清除快取、手動檢查更新、區域選擇變更）
	checkNativeParams := func() {
		if frame < lastParamCheckFrame+paramCheckEveryFrames && lastParamCheckFrame != 0 {
			return
		}
		lastParamCheckFrame = frame

		// 1. 處理原生 DELETE 按鈕（Mapd_ClearCache）
		if params.GetBool("Mapd_ClearCache", false) {
			log.Printf("[osm_mapd] 收到 Mapd_ClearCache，清除本機離線圖資、高程與測速快取...")
			if twrdSrc != nil {
				_ = twrdSrc.Close()
				twrdSrc = nil
				activePreloader = tileLoader
				sourceKind = "tiles"
				setSource(engine, tileLoader)
			}
			clearDirContents(roadDir)
			clearDirContents(groundDir)
			clearDirContents(camDir)
			clearDirContents(stagingDir)
			tileLoader.Invalidate()
			_ = params.Put("OsmDownloadedDate", "0.0")
			_ = params.Remove("OSMDownloadProgress")
			_ = params.Put("Mapd_ClearCache", "0")
			nextUpdateFrame = frame + retryUpdateFrames
			writeStatus(types.LiveMapDataSP{}, 0)
		}

		// 2. 偵測 UI 區域變更（OsmLocationName / OsmStateName / OsmMapdRegion）
		newRegion, newAuto := resolveRegionFromParams(params, regions)
		if !newAuto && newRegion != "" && newRegion != regionID {
			log.Printf("[osm_mapd] 偵測到 UI 區域變更: %s -> %s", regionID, newRegion)
			regionID = newRegion
			autoRegionMode = false
			gpsRegionChecked = true
		} else if newAuto && !autoRegionMode {
			autoRegionMode = true
			gpsRegionChecked = false
		}

		// 3. 處理原生 CHECK / Start Download 按鈕（OsmDbUpdatesCheck）
		if params.GetBool("OsmDbUpdatesCheck", false) {
			forceSync = true
		}
	}

	// 統一更新排程：以 OsmDownloadedDate（持久化 Unix 時間戳）實作每 30 分鐘掃描一次更新，
	// 並支援 OsmDbUpdatesCheck 立即觸發（含單項 .check_kind）與 OSMDownloadProgress 原生進度回報。
	// dp1.0_crazy：圖資檔案有變動（下載完成 / 刪除）就重新載入
	dataSig := dataSignature(*dataDir)
	lastDataCheck := uint64(0)
	maybeSyncUpdate := func(out types.LiveMapDataSP, incidentCount int) {
		if *noUpdate {
			if frame >= lastDataCheck+paramCheckEveryFrames*2 {
				lastDataCheck = frame
				if sig := dataSignature(*dataDir); sig != dataSig {
					dataSig = sig
					log.Printf("[osm_mapd] 圖資檔案有變動，重新載入")
					upd.OnUpdated()
					cnSrc.Rescan()
					// 換檔後道路 ID 會變，重設來源讓「測速點屬於哪條路」的快取一起清掉
					if twrdSrc != nil {
						setSource(engine, twrdSrc)
					} else {
						setSource(engine, tileLoader)
					}
				}
			}
			return
		}
		checkNativeParams()
		if regionID == "" {
			return
		}

		hasTiles := hasRoadTiles(*dataDir)
		nowUnix := time.Now().Unix()
		lastCheckedUnix := int64(params.GetFloat("OsmDownloadedDate", 0.0))
		dueByInterval := (nowUnix - lastCheckedUnix) >= updateIntervalSec

		shouldSync := forceSync || (frame >= nextUpdateFrame && (!hasTiles || dueByInterval))
		if !shouldSync {
			return
		}

		manualCheck := params.GetBool("OsmDbUpdatesCheck", false)
		forceSync = false

		// 若 UI 觸發單一套件檢查（roads / ground / cameras），僅同步該套件
		checkKindPath := filepath.Join(*dataDir, ".check_kind")
		targetKind := ""
		if manualCheck {
			if rawKind, err := os.ReadFile(checkKindPath); err == nil {
				targetKind = strings.ToLower(strings.TrimSpace(string(rawKind)))
				_ = os.Remove(checkKindPath)
			}
		}

		reportProgress := func(done, total int) {
			_ = params.Put("OSMDownloadProgress", fmt.Sprintf(`{"total_files":%d,"downloaded_files":%d}`, total, done))
		}

		var syncErr error
		if targetKind == "roads" || targetKind == "ground" || targetKind == "cameras" {
			syncErr = upd.SyncKind(ctx, regionID, targetKind, reportProgress)
		} else {
			syncErr = upd.SyncRegionWithProgress(ctx, regionID, reportProgress)
		}
		if syncErr == nil {
			_ = params.Put("OsmDownloadedDate", fmt.Sprintf("%d.0", time.Now().Unix()))
		}
		_ = params.Remove("OSMDownloadProgress")
		if manualCheck {
			_ = params.Put("OsmDbUpdatesCheck", "0")
		}

		writeStatus(out, incidentCount)
		if syncErr == nil && hasRoadTiles(*dataDir) {
			// 成功完成本次掃描，下一次改由 OsmDownloadedDate + 30 分鐘門檻控制
			nextUpdateFrame = frame + statusEveryFrames
		} else {
			// 離線或尚無圖資，約 60 秒後重試
			nextUpdateFrame = frame + retryUpdateFrames
		}
	}

	// 5. 單執行緒主迴圈：以幀為統一時脈，無 GPS 時亦透過 500ms 逾時推進更新排程
	for {
		if ctx.Err() != nil {
			log.Printf("[osm_mapd] 收到終止訊號，安全關閉。")
			return
		}

		gps, err := bus.ReadGPS()
		if err != nil {
			if ctx.Err() != nil {
				log.Printf("[osm_mapd] 收到終止訊號，安全關閉。")
				return
			}
			if errors.Is(err, ipc.ErrTimeout) {
				frame += idleTimeoutFrames
				maybeSyncUpdate(types.LiveMapDataSP{}, 0)
				continue
			}
			time.Sleep(100 * time.Millisecond)
			continue
		}

		// 若無有效定位，仍回傳空結構以維持 Socket 請求/回應配對，同時推進更新排程
		if !gps.HasFix {
			_ = bus.PublishLiveMapDataSP(types.LiveMapDataSP{})
			frame++
			maybeSyncUpdate(types.LiveMapDataSP{}, 0)
			continue
		}

		frame++

		// 若為全球自動分區模式，於首次取得有效 gpsLocationIns 時核對所在區域；若跨區立即觸發同步
		if !gpsRegionChecked {
			gpsRegionChecked = true
			if autoReg := detectRegion(regions, gps.Latitude, gps.Longitude); autoReg != "" && autoReg != regionID {
				log.Printf("[osm_mapd] 依 gpsLocationIns 切換自動偵測區域: %s -> %s", regionID, autoReg)
				regionID = autoReg
				forceSync = true
			}
		}

		var trafficSnap types.TrafficSnapshot
		if trafficMgr != nil {
			trafficSnap = trafficMgr.SnapshotBundle()
		}
		liveCount := len(trafficSnap.Incidents) + len(trafficSnap.CMS) + len(trafficSnap.VD)

		// 即時執行道路匹配與前方 1200m 路網展開（含獨立 CMS / VD），並立即回傳 liveMapDataSP（最低延遲）
		out := engine.EvaluateWithTraffic(gps, trafficSnap)
		if err := bus.PublishLiveMapDataSP(out); err != nil {
			log.Printf("[osm_mapd] 發佈 liveMapDataSP 失敗: %v", err)
		}

		// --- 以下為統一幀頻調度任務（皆在主迴圈依序執行，零背景執行緒、零鎖） ---

		// A. 每 10 幀（約 1 秒）：TWRD 視窗預先重建（> 800m）或 JSON 鄰格預載
		if frame%preloadEveryFrames == 0 && activePreloader != nil {
			activePreloader.StepPreload(gps.Latitude, gps.Longitude)
		}

		// B. 每 50 幀（約 5 秒）：寫入狀態供 CandyPilot UI 顯示
		if frame%statusEveryFrames == 0 {
			writeStatus(out, liveCount)
		}

		// C. 每 200 幀（約 20 秒）：輪詢 1 個免金鑰即時路況來源（5 來源完整輪詢週期約 100 秒）
		if trafficMgr != nil && frame%trafficEveryFrames == 10 {
			trafficMgr.Step(ctx)
		}

		// D. 依 OsmDownloadedDate 每 30 分鐘掃描更新（離線或無圖資每 60 秒重試；OsmDbUpdatesCheck 立即執行）
		maybeSyncUpdate(out, liveCount)
	}
}

// mapLocationToRegionID 將原生 OsmLocationName（ISO-2 國碼或直接分區 ID）與 OsmStateName 對應至對齊原版 OSM 的分區 ID（TW/JP/KR/US-CA/DE/AU）。
func mapLocationToRegionID(loc, state string, regions []regionEntry) string {
	locTrim := strings.TrimSpace(loc)
	if locTrim == "" || strings.EqualFold(locTrim, "auto") {
		return ""
	}
	// 1. 優先相容舊版階層 ID（asia/taiwan -> TW）
	legacyMap := map[string]string{
		"asia/taiwan":                "TW",
		"asia/japan":                 "JP",
		"asia/south-korea":           "KR",
		"north-america/us-california": "US-CA",
		"europe/germany":             "DE",
		"australia-oceania/australia": "AU",
	}
	if mapped, ok := legacyMap[strings.ToLower(locTrim)]; ok {
		return mapped
	}
	// 2. 直接比對 config/regions.json ID（如 TW、JP、US-CA）
	for _, r := range regions {
		if strings.EqualFold(r.ID, locTrim) {
			return r.ID
		}
	}
	// 3. 對應 sunnypilot 原生 ISO-2 國家代碼 + 美國州別代碼
	code := strings.ToUpper(locTrim)
	st := strings.ToUpper(strings.TrimSpace(state))
	switch code {
	case "TW", "JP", "KR", "DE", "AU":
		return code
	case "US":
		if st != "" && st != "ALL" {
			if st == "CA" || st == "CALIFORNIA" {
				return "US-CA"
			}
			cand := "US-" + st
			for _, r := range regions {
				if strings.EqualFold(r.ID, cand) {
					return r.ID
				}
			}
		}
		return "US-CA"
	}
	return ""
}

// resolveRegionFromParams 依優先序解析目標圖資區域：
// 1. 原生 OsmLocationName (+ OsmStateName)
// 2. 自訂 OsmMapdRegion（非 auto 時）
// 3. auto 模式：優先沿用上次 OsmMapdLastStatus 記錄之區域，否則預設 TW（收到 GPS 後自動校準）
func resolveRegionFromParams(params *ipc.Params, regions []regionEntry) (string, bool) {
	if mapped := mapLocationToRegionID(params.Get("OsmLocationName", ""), params.Get("OsmStateName", "All"), regions); mapped != "" {
		return mapped, false
	}
	regionParam := strings.TrimSpace(params.Get("OsmMapdRegion", "auto"))
	if regionParam != "" && !strings.EqualFold(regionParam, "auto") {
		if mapped := mapLocationToRegionID(regionParam, "", regions); mapped != "" {
			return mapped, false
		}
		return regionParam, false
	}
	last := loadLastRegion(params)
	if last == "" {
		last = "TW"
	} else if mapped := mapLocationToRegionID(last, "", regions); mapped != "" {
		last = mapped
	}
	return last, true
}

func clearDirContents(dir string) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	for _, entry := range entries {
		_ = os.RemoveAll(filepath.Join(dir, entry.Name()))
	}
}

func loadLastRegion(params *ipc.Params) string {
	raw := params.Get("OsmMapdLastStatus", "")
	if raw == "" {
		return ""
	}
	var st struct {
		Region string `json:"region"`
	}
	if err := json.Unmarshal([]byte(raw), &st); err != nil {
		return ""
	}
	return st.Region
}

// dataSignature dp1.0_crazy：圖資檔案的名稱、大小、時間；有變就代表換過檔。
func dataSignature(dataDir string) string {
	files := []string{filepath.Join(dataDir, "roads", "tw_roads.bin.gz"), filepath.Join(dataDir, "ground", "tw_roads_ground.bin.gz"),
		filepath.Join(dataDir, "cameras", ".sha256")}
	packs, _ := filepath.Glob(filepath.Join(dataDir, "cn", "*.opj"))
	var sb strings.Builder
	for _, f := range append(files, packs...) {
		if st, err := os.Stat(f); err == nil {
			fmt.Fprintf(&sb, "%s|%d|%d\n", f, st.Size(), st.ModTime().UnixNano())
		}
	}
	return sb.String()
}

func hasRoadTiles(dataDir string) bool {
	if _, err := os.Stat(filepath.Join(dataDir, "roads", "tw_roads.bin.gz")); err == nil {
		return true
	}
	matches, err := filepath.Glob(filepath.Join(dataDir, "roads", "*.json*"))
	return err == nil && len(matches) > 0
}

func loadRegions(path string) []regionEntry {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var cfg regionConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil
	}
	return cfg.Regions
}

func detectRegion(regions []regionEntry, lat, lon float64) string {
	for _, r := range regions {
		if !r.Enabled {
			continue
		}
		if lat >= r.BBox[0] && lon >= r.BBox[1] && lat <= r.BBox[2] && lon <= r.BBox[3] {
			return r.ID
		}
	}
	return "TW"
}
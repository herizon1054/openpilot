// Package tile 實作低記憶體 LRU 圖磚載入器，僅常駐車輛周遭圖磚，
// 並支援熱重載（當更新器原子切換新版圖資時無縫刷新快取）。
// 本模組採單執行緒無鎖設計，由主迴圈統一調度並透過 StepPreload 逐幀預載鄰近圖磚。
// Author: Candy
package tile

import (
	"compress/gzip"
	"container/list"
	"encoding/json"
	"io"
	"os"
	"path/filepath"

	"github.com/Candy0707/osm_mapd/internal/types"
)

type cacheEntry struct {
	key  TileKey
	tile *RoadTile
}

// Loader 管理道路圖磚與獨立測速照相圖磚的按需載入與 LRU 快取（單執行緒無鎖）。
type Loader struct {
	roadDir     string
	cameraDir   string
	stepDeg     float64
	maxTiles    int
	lruList     *list.List
	lruMap      map[TileKey]*list.Element
	cameraCache map[TileKey][]types.SpeedCamera
}

// NewLoader 建立一個低記憶體圖磚載入器（maxTiles 預設為 9，即車輛周遭 3x3 網格）。
func NewLoader(roadDir, cameraDir string, maxTiles int) *Loader {
	if maxTiles <= 0 {
		maxTiles = 9
	}
	return &Loader{
		roadDir:     roadDir,
		cameraDir:   cameraDir,
		stepDeg:     DefaultTileStepDeg,
		maxTiles:    maxTiles,
		lruList:     list.New(),
		lruMap:      make(map[TileKey]*list.Element, maxTiles),
		cameraCache: make(map[TileKey][]types.SpeedCamera, maxTiles),
	}
}

// Invalidate 清空所有快取（於更新器完成原子替換新版圖資或測速點時呼叫）。
func (l *Loader) Invalidate() {
	l.lruList.Init()
	l.lruMap = make(map[TileKey]*list.Element, l.maxTiles)
	l.cameraCache = make(map[TileKey][]types.SpeedCamera, l.maxTiles)
}

// surroundingKeys 依座標與邊界緩衝度數，計算需要載入的圖磚鍵集合。
func (l *Loader) surroundingKeys(lat, lon, borderMargin float64) []TileKey {
	center := KeyForCoord(lat, lon, l.stepDeg)
	dLats := []float64{0}
	dLons := []float64{0}
	if lat-center.LatBucket < borderMargin {
		dLats = append(dLats, -l.stepDeg)
	}
	if (center.LatBucket+l.stepDeg)-lat < borderMargin {
		dLats = append(dLats, l.stepDeg)
	}
	if lon-center.LonBucket < borderMargin {
		dLons = append(dLons, -l.stepDeg)
	}
	if (center.LonBucket+l.stepDeg)-lon < borderMargin {
		dLons = append(dLons, l.stepDeg)
	}

	keys := make([]TileKey, 0, len(dLats)*len(dLons))
	for _, dl := range dLats {
		for _, dn := range dLons {
			keys = append(keys, KeyForCoord(center.LatBucket+dl+0.001, center.LonBucket+dn+0.001, l.stepDeg))
		}
	}
	return keys
}

// GetSurroundingTiles 取得指定座標所在格及其 1 格鄰域（最多 4~9 張，視距離邊界而定）的可用圖磚。
func (l *Loader) GetSurroundingTiles(lat, lon float64) []*RoadTile {
	// 僅在接近邊界（0.03 度 ≈ 3.3 km）時才額外載入相鄰圖磚，極大化省記憶體
	const borderMargin = 0.03
	keys := l.surroundingKeys(lat, lon, borderMargin)
	tiles := make([]*RoadTile, 0, len(keys))
	for _, k := range keys {
		if t := l.getRoadTile(k); t != nil {
			tiles = append(tiles, t)
		}
	}
	return tiles
}

// StepPreload 由主迴圈幀調度器定頻呼叫：若車輛接近 0.05°（約 5.5 km）邊界且鄰近圖磚尚未快取，
// 每次最多預載 1 張鄰近道路圖磚，將磁碟讀取分散到不同幀，避免跨格瞬間卡頓且不需額外執行緒。
func (l *Loader) StepPreload(lat, lon float64) {
	if l.roadDir == "" {
		return
	}
	const prefetchMargin = 0.05
	for _, k := range l.surroundingKeys(lat, lon, prefetchMargin) {
		if _, ok := l.lruMap[k]; ok {
			continue
		}
		_ = l.getRoadTile(k)
		return
	}
}

// CamerasNear 僅依座標網格讀取測速照相圖磚（供 TWRD 單檔模式使用，不觸發 JSON 道路圖磚讀取）。
func (l *Loader) CamerasNear(lat, lon float64) []types.SpeedCamera {
	if l.cameraDir == "" {
		return nil
	}
	const borderMargin = 0.03
	keys := l.surroundingKeys(lat, lon, borderMargin)
	var result []types.SpeedCamera
	seen := make(map[string]struct{})
	for _, k := range keys {
		for _, c := range l.getCameraTile(k) {
			if _, ok := seen[c.ID]; !ok {
				seen[c.ID] = struct{}{}
				result = append(result, c)
			}
		}
	}
	return result
}

// GetSurroundingCameras 取得指定座標周遭的所有測速照相點（合併每日獨立測速圖磚與道路圖磚內嵌測速點）。
func (l *Loader) GetSurroundingCameras(lat, lon float64) []types.SpeedCamera {
	tiles := l.GetSurroundingTiles(lat, lon)
	var result []types.SpeedCamera
	seen := make(map[string]struct{})

	for _, t := range tiles {
		k := TileKey{LatBucket: t.LatBucket, LonBucket: t.LonBucket}
		// 優先加入每日獨立更新的測速圖磚
		for _, c := range l.getCameraTile(k) {
			if _, ok := seen[c.ID]; !ok {
				seen[c.ID] = struct{}{}
				result = append(result, c)
			}
		}
		// 合併圖磚內嵌測速點（供離線測試或無獨立測速包時使用）
		for _, c := range t.Cameras {
			if _, ok := seen[c.ID]; !ok {
				seen[c.ID] = struct{}{}
				result = append(result, c)
			}
		}
	}
	return result
}

func (l *Loader) getRoadTile(k TileKey) *RoadTile {
	if elem, ok := l.lruMap[k]; ok {
		l.lruList.MoveToFront(elem)
		return elem.Value.(*cacheEntry).tile
	}

	loaded := l.loadRoadTileFromDisk(k)
	if loaded == nil {
		return nil
	}

	elem := l.lruList.PushFront(&cacheEntry{key: k, tile: loaded})
	l.lruMap[k] = elem
	if l.lruList.Len() > l.maxTiles {
		oldest := l.lruList.Back()
		if oldest != nil {
			l.lruList.Remove(oldest)
			delete(l.lruMap, oldest.Value.(*cacheEntry).key)
		}
	}
	return loaded
}

func (l *Loader) loadRoadTileFromDisk(k TileKey) *RoadTile {
	if l.roadDir == "" {
		return nil
	}
	// 依序嘗試：標準 .json.gz、標準 .json、測試範例 sample_tile_*.json
	candidates := []struct {
		path string
		gz   bool
	}{
		{filepath.Join(l.roadDir, k.RoadFilename(true)), true},
		{filepath.Join(l.roadDir, k.RoadFilename(false)), false},
		{filepath.Join(l.roadDir, "sample_"+k.RoadFilename(false)), false},
	}

	for _, c := range candidates {
		f, err := os.Open(c.path)
		if err != nil {
			continue
		}
		var reader io.Reader = f
		var gzr *gzip.Reader
		if c.gz {
			gzr, err = gzip.NewReader(f)
			if err != nil {
				_ = f.Close()
				continue
			}
			reader = gzr
		}

		var rt RoadTile
		decErr := json.NewDecoder(reader).Decode(&rt)
		if gzr != nil {
			_ = gzr.Close()
		}
		_ = f.Close()
		if decErr != nil {
			continue
		}
		rt.BuildIndexes()
		return &rt
	}
	return nil
}

func (l *Loader) getCameraTile(k TileKey) []types.SpeedCamera {
	if l.cameraDir == "" {
		return nil
	}
	if cams, ok := l.cameraCache[k]; ok {
		return cams
	}

	var loaded []types.SpeedCamera
	candidates := []struct {
		path string
		gz   bool
	}{
		{filepath.Join(l.cameraDir, k.CameraFilename(true)), true},
		{filepath.Join(l.cameraDir, k.CameraFilename(false)), false},
	}
	for _, c := range candidates {
		f, err := os.Open(c.path)
		if err != nil {
			continue
		}
		var reader io.Reader = f
		var gzr *gzip.Reader
		if c.gz {
			gzr, err = gzip.NewReader(f)
			if err != nil {
				_ = f.Close()
				continue
			}
			reader = gzr
		}
		var ct CameraTile
		decErr := json.NewDecoder(reader).Decode(&ct)
		if gzr != nil {
			_ = gzr.Close()
		}
		_ = f.Close()
		if decErr == nil {
			loaded = ct.Cameras
			break
		}
	}

	l.cameraCache[k] = loaded
	return loaded
}

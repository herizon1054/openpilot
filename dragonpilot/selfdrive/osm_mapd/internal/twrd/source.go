// Package twrd — 單執行緒幀調度版 TWRD 圖資來源（零背景執行緒、零 Mutex 鎖，避免鎖死）。
// Author: Candy
package twrd

import (
	"log"
	"math"

	"github.com/Candy0707/osm_mapd/internal/tile"
	"github.com/Candy0707/osm_mapd/internal/types"
)

// Source 以 TWRD 單檔提供 matcher 需要的圖磚（車輛周圍一張「視窗」圖磚）與測速點。
//
// 視窗半徑 WindowM（預設 2500 m，大於 matcher 往前展開的 1200 m）：
// - 正常情況由主迴圈依幀頻呼叫 StepPreload(lat, lon)：當車輛離視窗中心超過 RebuildM（800 m）時，
//   同步重建視窗（約 3~13 ms，無鎖、無獨立執行緒）。
// - 若尚未建立視窗或瞬移超過 WindowM - 1300 m，GetSurroundingTiles 會即時重建以確保前方 1200 m 完整。
type Source struct {
	path     string
	cams     *tile.Loader // 只用來讀測速圖磚（cameras/ 目錄，格式不變）
	WindowM  float64
	RebuildM float64

	f    *File
	cur  *tile.RoadTile
	cLat float64
	cLon float64
}

// NewSource 開啟 roads/tw_roads.bin.gz；cameraDir 為原本的測速圖磚目錄。
func NewSource(path, cameraDir string) (*Source, error) {
	f, err := Open(path)
	if err != nil {
		return nil, err
	}
	log.Printf("[twrd] 載入 %s（地面高程：%v）", path, f.HasGround())
	return &Source{
		path:     path,
		f:        f,
		cams:     tile.NewLoader("", cameraDir, 9),
		WindowM:  2500,
		RebuildM: 800,
	}, nil
}

// NewSourceFromFile 測試用：直接用已開啟的 File。
func NewSourceFromFile(f *File, cameraDir string) *Source {
	return &Source{
		f:        f,
		cams:     tile.NewLoader("", cameraDir, 9),
		WindowM:  2500,
		RebuildM: 800,
	}
}

func distM(lat1, lon1, lat2, lon2 float64) float64 {
	dy := (lat2 - lat1) * 110540
	dx := (lon2 - lon1) * 111320 * math.Cos((lat1+lat2)/2*math.Pi/180)
	return math.Hypot(dx, dy)
}

// GetSurroundingTiles 回傳目前視窗（若尚未建立或超過安全半徑則即時重建）。
func (s *Source) GetSurroundingTiles(lat, lon float64) []*tile.RoadTile {
	if s.f == nil {
		return nil
	}
	if s.cur == nil || distM(s.cLat, s.cLon, lat, lon) > s.WindowM-1300 {
		s.cur = s.f.Window(lat, lon, s.WindowM)
		s.cLat, s.cLon = lat, lon
	}
	return []*tile.RoadTile{s.cur}
}

// StepPreload 由主迴圈幀調度器定頻呼叫：車輛離視窗中心超過 RebuildM（預設 800 m）時提前重建視窗，
// 避免接近邊界才重建造成突發延遲。單執行緒執行，無需任何鎖。
func (s *Source) StepPreload(lat, lon float64) {
	if s.f == nil {
		return
	}
	if s.cur == nil || distM(s.cLat, s.cLon, lat, lon) > s.RebuildM {
		s.cur = s.f.Window(lat, lon, s.WindowM)
		s.cLat, s.cLon = lat, lon
	}
}

// GetSurroundingCameras 取得座標周遭測速照相點（測速圖磚格式不變）。
func (s *Source) GetSurroundingCameras(lat, lon float64) []types.SpeedCamera {
	return s.cams.CamerasNear(lat, lon)
}

// HasGround 回報目前載入的 TWRD 圖資是否包含內政部 DTM 地面高程。
func (s *Source) HasGround() bool {
	return s.f != nil && s.f.HasGround()
}

// Reload 更新器換新圖資後呼叫：重新開檔、清空視窗並立即安全釋放舊 mmap（因無背景執行緒存取）。
func (s *Source) Reload() {
	if s.path == "" {
		return
	}
	nf, err := Open(s.path)
	if err != nil {
		log.Printf("[twrd] 重新載入失敗：%v", err)
		return
	}
	old := s.f
	s.f, s.cur = nf, nil
	s.cams.Invalidate()
	if old != nil {
		_ = old.Close()
	}
	log.Printf("[twrd] 重新載入完成 %s（地面高程：%v）", s.path, nf.HasGround())
}

// Invalidate 同 Reload（符合 tile.Loader 的介面名稱）。
func (s *Source) Invalidate() { s.Reload() }

// Close 釋放底層 mmap 資源。
func (s *Source) Close() error {
	if s.f != nil {
		err := s.f.Close()
		s.f = nil
		s.cur = nil
		return err
	}
	return nil
}

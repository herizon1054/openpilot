// Package tile 定義全球分區切片的 0.25° x 0.25° 空間網格圖磚格式與索引鍵。
// Author: Candy
package tile

import (
	"fmt"
	"math"

	"github.com/Candy0707/osm_mapd/internal/types"
)

// DefaultTileStepDeg 預設網格解析度：0.25 度（約 25~27 公里一格）。
const DefaultTileStepDeg = 0.25

// TileKey 代表一張空間網格圖磚的唯一座標鍵。
type TileKey struct {
	LatBucket float64
	LonBucket float64
}

// KeyForCoord 計算指定經緯度所屬的網格鍵（向下對齊至 step 的倍數）。
func KeyForCoord(lat, lon, step float64) TileKey {
	if step <= 0 {
		step = DefaultTileStepDeg
	}
	latB := math.Floor(lat/step) * step
	lonB := math.Floor(lon/step) * step
	// 消除浮點數微誤差（保留兩位小數）
	latB = math.Round(latB*100.0) / 100.0
	lonB = math.Round(lonB*100.0) / 100.0
	return TileKey{LatBucket: latB, LonBucket: lonB}
}

// RoadFilename 回傳該網格對應的道路圖磚檔名（支援 .json.gz 與 .json 雙格式）。
func (k TileKey) RoadFilename(gz bool) string {
	if gz {
		return fmt.Sprintf("tile_%.2f_%.2f.json.gz", k.LatBucket, k.LonBucket)
	}
	return fmt.Sprintf("tile_%.2f_%.2f.json", k.LatBucket, k.LonBucket)
}

// CameraFilename 回傳該網格對應的測速照相圖磚檔名。
func (k TileKey) CameraFilename(gz bool) string {
	if gz {
		return fmt.Sprintf("cam_%.2f_%.2f.json.gz", k.LatBucket, k.LonBucket)
	}
	return fmt.Sprintf("cam_%.2f_%.2f.json", k.LatBucket, k.LonBucket)
}

// RoadTile 是一張離線 OSM 網格圖磚的完整結構（每週由 GitHub Actions 產出）。
type RoadTile struct {
	SchemaVersion int                 `json:"schema_version"`
	RegionID      string              `json:"region_id"`
	GeneratedAt   string              `json:"generated_at"`
	LatBucket     float64             `json:"lat_bucket"`
	LonBucket     float64             `json:"lon_bucket"`
	StepDeg       float64             `json:"step_deg"`
	Ways          []types.Way         `json:"ways"`
	Features      []types.NodeFeature `json:"features"`
	// 測試或合併模式下可直接在圖磚內嵌測速照相（獨立每日圖磚存在時會再疊加）
	Cameras []types.SpeedCamera `json:"cameras,omitempty"`

	// --- 以下為載入記憶體後建立的 O(1) 查詢索引（不序列化至磁碟） ---
	NodeToWays map[int64][]*types.Way      `json:"-"` // NodeID -> 經過此節點的道路列表（用於跨路段展開）
	WayByID    map[int64]*types.Way        `json:"-"` // WayID -> Way 指標
	FeatureMap map[int64]types.NodeFeature `json:"-"` // NodeID -> 紅綠燈/停止牌
	Junctions  map[int64]struct{}          `json:"-"` // dp1.0_crazy：沒標號誌的路口（只有 TWRD 有）
}

// CameraTile 是一張獨立每日更新的測速照相網格圖磚（每日由 GitHub Actions 產出）。
type CameraTile struct {
	SchemaVersion int                 `json:"schema_version"`
	GeneratedAt   string              `json:"generated_at"`
	LatBucket     float64             `json:"lat_bucket"`
	LonBucket     float64             `json:"lon_bucket"`
	Cameras       []types.SpeedCamera `json:"cameras"`
}

// BuildIndexes 為剛載入記憶體的 RoadTile 建立節點連通索引與特徵查表。
func (rt *RoadTile) BuildIndexes() {
	rt.NodeToWays = make(map[int64][]*types.Way, len(rt.Ways)*2)
	rt.WayByID = make(map[int64]*types.Way, len(rt.Ways))
	rt.FeatureMap = make(map[int64]types.NodeFeature, len(rt.Features))

	for i := range rt.Ways {
		w := &rt.Ways[i]
		rt.WayByID[w.ID] = w
		// 若圖磚缺少預計算 BBox，於載入時自動補算
		if w.BBox.MaxLat == 0 && w.BBox.MinLat == 0 && len(w.Nodes) > 0 {
			w.BBox = computeBBox(w.Nodes)
		}
		for _, n := range w.Nodes {
			if n.ID != 0 {
				rt.NodeToWays[n.ID] = append(rt.NodeToWays[n.ID], w)
			}
		}
	}
	for _, f := range rt.Features {
		if f.NodeID != 0 {
			rt.FeatureMap[f.NodeID] = f
		}
	}
}

func computeBBox(nodes []types.Node) types.BBox {
	bb := types.BBox{
		MinLat: nodes[0].Lat, MaxLat: nodes[0].Lat,
		MinLon: nodes[0].Lon, MaxLon: nodes[0].Lon,
	}
	for _, n := range nodes[1:] {
		if n.Lat < bb.MinLat {
			bb.MinLat = n.Lat
		}
		if n.Lat > bb.MaxLat {
			bb.MaxLat = n.Lat
		}
		if n.Lon < bb.MinLon {
			bb.MinLon = n.Lon
		}
		if n.Lon > bb.MaxLon {
			bb.MaxLon = n.Lon
		}
	}
	return bb
}

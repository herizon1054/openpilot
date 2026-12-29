// Package tile 單元測試：驗證網格鍵對齊與圖磚載入索引建立。
// Author: Candy
package tile

import (
	"path/filepath"
	"testing"
)

func TestKeyForCoord(t *testing.T) {
	k := KeyForCoord(22.7285, 120.3125, DefaultTileStepDeg)
	if k.LatBucket != 22.50 || k.LonBucket != 120.25 {
		t.Fatalf("預期網格鍵為 (22.50, 120.25)，實際為 (%.2f, %.2f)", k.LatBucket, k.LonBucket)
	}
	if got := k.RoadFilename(true); got != "tile_22.50_120.25.json.gz" {
		t.Fatalf("預期檔名 tile_22.50_120.25.json.gz，實際為 %s", got)
	}
}

func TestLoaderSampleTile(t *testing.T) {
	testdataDir := filepath.Join("..", "..", "testdata")
	loader := NewLoader(testdataDir, testdataDir, 4)
	tiles := loader.GetSurroundingTiles(22.7250, 120.3200)
	if len(tiles) == 0 {
		t.Fatalf("應載入 testdata 內的高雄範例圖磚")
	}
	if len(tiles[0].Ways) == 0 {
		t.Fatalf("範例圖磚不應為空")
	}
}

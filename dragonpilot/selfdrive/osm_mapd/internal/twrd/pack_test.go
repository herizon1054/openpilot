// dp1.0_crazy 新增
package twrd

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"hash/crc32"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/Candy0707/osm_mapd/internal/tile"
	"github.com/Candy0707/osm_mapd/internal/types"
)

// 往北的一條路，3 個點，中間那點 flag
func v2Raw(lat, lon float64, flag byte) []byte {
	olat, olon := lat-0.05, lon-0.05
	kx := 111320.0 * math.Cos(olat*math.Pi/180)
	var b bytes.Buffer
	w := func(v any) { _ = binary.Write(&b, binary.LittleEndian, v) }
	type seg struct{ cell, seg uint32 }
	var grid []seg
	pts := []float64{lat, lat + 0.001, lat + 0.002}
	for s := 0; s < 2; s++ {
		seen := map[uint32]bool{}
		for i := 0; i <= 10; i++ {
			la := pts[s] + (pts[s+1]-pts[s])*float64(i)/10
			c := uint32(int((la-olat)*ky/cellM)*8192 + int((lon-olon)*kx/cellM))
			if !seen[c] {
				seen[c] = true
				grid = append(grid, seg{c, uint32(s)})
			}
		}
	}
	b.WriteString("TWRD")
	w([]uint16{2, 0})
	w([]uint32{1, 3, 1, 6, uint32(len(grid)), 0, 0, 1, 1})
	w([]int32{int32(math.Round(olat * 1e7)), int32(math.Round(olon * 1e7))})
	w(uint32(0))
	w(uint16(3))
	w([]uint8{3, 0, 0, 50})
	w(uint16(0))
	w([]uint32{0, noStr})
	for i, la := range pts {
		w([]int32{int32(math.Round(la * 1e7)), int32(math.Round(lon * 1e7))})
		if i == 1 {
			w(flag)
		} else {
			w(uint8(0))
		}
	}
	w([]uint32{0, 6})
	b.WriteString("路一")
	w(grid)
	return b.Bytes()
}

func writePack(t *testing.T, path string, iy, ix int16, raw []byte, crcXor uint32) {
	t.Helper()
	var gz bytes.Buffer
	zw := gzip.NewWriter(&gz)
	_, _ = zw.Write(raw)
	_ = zw.Close()
	var b bytes.Buffer
	b.WriteString("OPJR")
	_ = binary.Write(&b, binary.LittleEndian, []uint16{1, 2})
	_ = binary.Write(&b, binary.LittleEndian, []uint32{1, 1, 1, 0})
	_ = binary.Write(&b, binary.LittleEndian, []int16{iy, ix})
	_ = binary.Write(&b, binary.LittleEndian, []uint32{44, uint32(gz.Len()), uint32(len(raw)), crc32.ChecksumIEEE(raw) ^ crcXor})
	b.Write(gz.Bytes())
	if err := os.WriteFile(path, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

type baseSrc struct{ calls int }

func (b *baseSrc) GetSurroundingTiles(_, _ float64) []*tile.RoadTile      { b.calls++; return nil }
func (b *baseSrc) GetSurroundingCameras(_, _ float64) []types.SpeedCamera { return nil }

func TestPackSource(t *testing.T) {
	dir := t.TempDir()
	base := &baseSrc{}
	s := NewPackSource(dir).Over(base)
	s.Rescan()
	lat, lon := 39.9, 116.4 // 格子 iy=79 ix=232
	if s.GetSurroundingTiles(lat, lon); base.calls != 1 {
		t.Fatal("沒有省份檔時要用底下那層")
	}
	p := filepath.Join(dir, "beijing.opj")
	writePack(t, p, 79, 232, v2Raw(lat, lon, 3), 0)
	s.Rescan()
	ts := s.GetSurroundingTiles(lat, lon)
	if len(ts) != 1 || len(ts[0].Ways) != 1 || ts[0].Ways[0].Name != "路一" || len(ts[0].Junctions) != 1 || len(ts[0].Features) != 0 {
		t.Fatalf("%+v", ts)
	}
	if s.GetSurroundingTiles(25.03, 121.56); base.calls != 2 {
		t.Fatal("台灣要用底下那層")
	}
	_ = os.Remove(p)
	s.Rescan()
	if s.GetSurroundingTiles(lat, lon); base.calls != 3 {
		t.Fatal("刪除後不能再用舊資料")
	}
	writePack(t, p, 79, 232, v2Raw(lat, lon, 1), 1)
	s.Rescan()
	if s.GetSurroundingTiles(lat, lon); base.calls != 4 {
		t.Fatal("檢查碼不符要當成沒有資料")
	}
}

func TestKinmenMatsuUseTaiwanData(t *testing.T) {
	for _, c := range [][2]float64{{24.44, 118.33}, {26.16, 119.95}, {23.57, 119.58}, {25.03, 121.56}} {
		if !inTaiwan(c[0], c[1]) {
			t.Fatal(c)
		}
	}
	for _, c := range [][2]float64{{24.48, 118.09}, {26.08, 119.30}, {25.43, 119.01}, {24.51, 117.65}} { // 廈門、福州、莆田、漳州
		if inTaiwan(c[0], c[1]) {
			t.Fatal(c)
		}
	}
}

// TWRD 讀取器＋matcher 單元測試：完全於記憶體內建置合成 TWRD 與 TWGH 地面高程二進位資料，
// 不在倉庫內建任何 tw_roads.bin.gz 或 tw_roads_ground.bin.gz 檔案（實機由 GitHub Releases 下載）。
package twrd

import (
	"bytes"
	"encoding/binary"
	"math"
	"sort"
	"testing"

	"github.com/Candy0707/osm_mapd/internal/matcher"
	"github.com/Candy0707/osm_mapd/internal/types"
)

const tLat0, tLon0 = 25.05, 121.50

var tKX = 111320 * math.Cos(tLat0*math.Pi/180)

func ll(x, y float64) (float64, float64) { return tLat0 + y/110540, tLon0 + x/tKX }

type synPt struct {
	x, y float64
	flag byte
}

type synWay struct {
	name    string
	cls     uint8
	flags   uint8
	layer   int8
	maxKph  uint8
	pts     []synPt
}

// buildSyntheticFile 在記憶體內組裝合法的 TWRD v1 二進位資料，並選擇性掛載合成 DTM 地面高程（海拔 10.0m）。
func buildSyntheticFile(t *testing.T, withGround bool) *File {
	t.Helper()
	ways := []synWay{
		{
			name: "中山路", cls: 2, flags: 0, layer: 0, maxKph: 50,
			pts: []synPt{
				{0, 0, 0}, {400, 0, 1}, {800, 0, 1},
			},
		},
		{
			name: "市民高架道路", cls: 1, flags: 1 | 4, layer: 1, maxKph: 70, // oneway=1, bridge=true
			pts: []synPt{
				{0, 2, 0}, {400, 2, 0}, {800, 2, 0},
			},
		},
		{
			name: "民生路", cls: 3, flags: 0, layer: 0, maxKph: 50,
			pts: []synPt{
				{400, -200, 0}, {400, 0, 1}, {400, 200, 0},
			},
		},
		{
			name: "中山路側車道", cls: 5, flags: 1, layer: 0, maxKph: 40,
			pts: []synPt{
				{0, 22, 0}, {400, 22, 0}, {800, 22, 0},
			},
		},
	}

	var strTable []byte
	strOffsets := []uint32{0}
	strIdx := map[string]uint32{}
	addStr := func(s string) uint32 {
		if s == "" {
			return noStr
		}
		if idx, ok := strIdx[s]; ok {
			return idx
		}
		idx := uint32(len(strIdx))
		strIdx[s] = idx
		strTable = append(strTable, []byte(s)...)
		strOffsets = append(strOffsets, uint32(len(strTable)))
		return idx
	}

	type gridRec struct {
		cell uint32
		seg  uint32
	}
	var wayBuf, ptBuf bytes.Buffer
	var grid []gridRec
	ptCount := 0

	for _, w := range ways {
		nameI := addStr(w.name)
		first := uint32(ptCount)
		_ = binary.Write(&wayBuf, binary.LittleEndian, first)
		_ = binary.Write(&wayBuf, binary.LittleEndian, uint16(len(w.pts)))
		wayBuf.WriteByte(w.cls)
		wayBuf.WriteByte(w.flags)
		wayBuf.WriteByte(byte(w.layer))
		wayBuf.WriteByte(w.maxKph)
		_ = binary.Write(&wayBuf, binary.LittleEndian, uint16(0))
		_ = binary.Write(&wayBuf, binary.LittleEndian, nameI)
		_ = binary.Write(&wayBuf, binary.LittleEndian, uint32(noStr))

		for i, p := range w.pts {
			la, lo := ll(p.x, p.y)
			_ = binary.Write(&ptBuf, binary.LittleEndian, int32(math.Round(la*1e7)))
			_ = binary.Write(&ptBuf, binary.LittleEndian, int32(math.Round(lo*1e7)))
			ptBuf.WriteByte(p.flag)
			if i+1 < len(w.pts) {
				cx, cy := cellOf(la, lo)
				grid = append(grid, gridRec{cell: uint32(cy*8192 + cx), seg: uint32(ptCount)})
			}
			ptCount++
		}
	}

	sort.Slice(grid, func(i, j int) bool { return grid[i].cell < grid[j].cell })

	var buf bytes.Buffer
	buf.WriteString("TWRD")
	_ = binary.Write(&buf, binary.LittleEndian, uint16(1))
	_ = binary.Write(&buf, binary.LittleEndian, uint16(0))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(len(ways)))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ptCount))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(len(strIdx)))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(len(strTable)))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(len(grid)))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(0)) // centers
	_ = binary.Write(&buf, binary.LittleEndian, uint32(0)) // links
	_ = binary.Write(&buf, binary.LittleEndian, uint32(0)) // built
	_ = binary.Write(&buf, binary.LittleEndian, uint32(0)) // osm
	buf.Write(wayBuf.Bytes())
	buf.Write(ptBuf.Bytes())
	for _, off := range strOffsets {
		_ = binary.Write(&buf, binary.LittleEndian, off)
	}
	buf.Write(strTable)
	for _, g := range grid {
		_ = binary.Write(&buf, binary.LittleEndian, g.cell)
		_ = binary.Write(&buf, binary.LittleEndian, g.seg)
	}

	f, err := Parse(buf.Bytes())
	if err != nil {
		t.Fatalf("Parse synthetic TWRD 失敗: %v", err)
	}
	if withGround {
		gnd := make([]byte, 2*ptCount)
		for i := 0; i < ptCount; i++ {
			// 地面高程 10.0 m（單位 0.1 m → 100）
			binary.LittleEndian.PutUint16(gnd[2*i:], uint16(int16(100)))
		}
		f.ground = gnd
	}
	return f
}

func eval(e *matcher.Engine, x, y, brg, v float64) types.LiveMapDataSP {
	la, lo := ll(x, y)
	return e.Evaluate(types.GPSLocationIns{
		Latitude:   la,
		Longitude:  lo,
		Speed:      float32(v),
		BearingDeg: float32(brg),
		HasFix:     true,
	}, nil)
}

func TestTwrdParseAndWindow(t *testing.T) {
	f := buildSyntheticFile(t, false)
	la, lo := ll(400, 0)
	w := f.Window(la, lo, 2500)
	names := map[string]bool{}
	for _, x := range w.Ways {
		names[x.Name] = true
		if x.Name == "市民高架道路" && (!x.Bridge || x.Level() != 1 || x.Oneway != 1 || math.Abs(float64(x.MaxSpeedMPS)*3.6-70) > 0.1) {
			t.Fatalf("高架欄位錯誤：%+v", x)
		}
	}
	for _, n := range []string{"中山路", "民生路", "市民高架道路", "中山路側車道"} {
		if !names[n] {
			t.Fatalf("視窗缺 %s", n)
		}
	}
}

func TestTwrdStackedAndContinuity(t *testing.T) {
	src := NewSourceFromFile(buildSyntheticFile(t, false), "")
	la, lo := ll(100, 1)
	src.StepPreload(la, lo)
	e := matcher.NewEngine(src)
	out := eval(e, 100, 1, 90, 12)
	if !out.MapMatchAmbiguous || out.StackedRoads == 0 {
		t.Fatalf("無高程且剛啟動於重疊處應為 ambiguous：%+v", out)
	}

	// 從民生路轉進中山路（與民生路共用節點相連）→ 可信且不為 ambiguous，並偵測側車道
	e2 := matcher.NewEngine(NewSourceFromFile(buildSyntheticFile(t, false), ""))
	eval(e2, 400, -150, 0, 10)
	out = eval(e2, 400, -60, 0, 10)
	if out.RoadName != "民生路" || out.MapMatchAmbiguous {
		t.Fatalf("民生路：%s amb=%v", out.RoadName, out.MapMatchAmbiguous)
	}
	out = eval(e2, 410, 0, 90, 10)
	if out.RoadName != "中山路" || out.MapMatchAmbiguous {
		t.Fatalf("轉進中山路應可信：%s amb=%v", out.RoadName, out.MapMatchAmbiguous)
	}
	if out.AdjacentRoads == 0 {
		t.Fatalf("中山路旁 22 m 的側車道應算相鄰平行道路")
	}
}

// 驗證單幀即時解除上下重疊歧義（取消 3 票延遲）：
// 1. 有 DTM 地面高程時，首幀直接以 GPS 海拔 − 地面高程判定高架／平面。
// 2. 無 DTM 時，首幀直接以 GpsLocationIns.deltaAlt15s（過去 15 秒海拔變化）判別上／下高架匝道。
func TestTwrdImmediateHeightAndRampResolve(t *testing.T) {
	// 1. DTM 直接高度差（單幀立即判定，不需連續 3 票）
	for _, tc := range []struct {
		above float64
		want  string
	}{{7.0, "市民高架道路"}, {0.3, "中山路"}} {
		e := matcher.NewEngine(NewSourceFromFile(buildSyntheticFile(t, true), ""))
		la, lo := ll(100, 1)
		out := e.Evaluate(types.GPSLocationIns{
			Latitude:         la,
			Longitude:        lo,
			Altitude:         10.0 + tc.above,
			Speed:            12,
			BearingDeg:       90,
			VerticalAccuracy: 3.0,
			HasFix:           true,
		}, nil)
		if out.MapMatchAmbiguous || out.RoadName != tc.want || !out.HeightValid {
			t.Fatalf("DTM 單幀判別失敗 (above=%.1f)：road=%s amb=%v h=%.1f(%v)",
				tc.above, out.RoadName, out.MapMatchAmbiguous, out.HeightAboveGnd, out.HeightValid)
		}
	}

	// 2. 無 DTM 時以 deltaAlt15s + roadGradePct 單幀判別上／下高架匝道
	for _, tc := range []struct {
		deltaAlt float32
		gradePct float32
		want     string
	}{{5.5, 3.5, "市民高架道路"}, {-5.5, -3.5, "中山路"}} {
		e := matcher.NewEngine(NewSourceFromFile(buildSyntheticFile(t, false), ""))
		la, lo := ll(100, 1)
		out := e.Evaluate(types.GPSLocationIns{
			Latitude:     la,
			Longitude:    lo,
			Speed:        12,
			BearingDeg:   90,
			DeltaAlt15s:  tc.deltaAlt,
			RoadGradePct: tc.gradePct,
			HasFix:       true,
		}, nil)
		if out.MapMatchAmbiguous || out.RoadName != tc.want {
			t.Fatalf("deltaAlt15s 單幀判別失敗 (delta=%.1f)：road=%s amb=%v",
				tc.deltaAlt, out.RoadName, out.MapMatchAmbiguous)
		}
	}
}

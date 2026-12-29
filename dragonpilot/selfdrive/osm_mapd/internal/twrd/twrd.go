// Package twrd 讀取 tw_roads.bin.gz（scripts/build_tw_roads.py 產生的 'TWRD' 二進位格式），
// 轉成 osm_mapd 既有的 tile.RoadTile，讓 matcher 無縫共用。
//
// 特色：0.25° JSON 圖磚單張解碼 0.4～0.7 s、一張 ~20 MB heap；TWRD 全台單檔、100 m 格子索引，
// 解壓後放磁碟並 mmap（Linux），僅將車輛周圍「視窗」（預設半徑 2.5 km）內的道路轉成 Way。
// 本模組採單執行緒無鎖設計，完全由主迴圈統一調度。
//
// 格式（little-endian，詳見 scripts/build_tw_roads.py 檔頭）：
//
//	header 44 B：'TWRD' u16 ver=1 u16 pad, ways u32, points u32, strings u32, string_bytes u32, grid u32, centers u32, links u32,
//	             built u32, osm u32
//	ways   20 B：first u32, n u16, class u8, flags u8(bit0 oneway, bit1 oneway=-1, bit2 bridge, bit3 tunnel), layer i8,
//	             maxspeed u8(km/h, 0=沒標), pad u16, name u32, ref u32
//	points  9 B：lat×1e7 i32, lon×1e7 i32, flag u8（bit0-1 1=號誌 2=行人穿越號誌 3=路口；bit2 forward；bit3 backward；bit4 平交道）
//	strings：offset u32 ×(n+1) + UTF-8 bytes
//	grid    8 B：cell u32, segment u32（cell = cy×8192+cx，100 m 一格，原點 21.5N 119.0E），依 cell 排序
//	centers 12 B, links 8 B（路口中心；osm_mapd 目前沒用到）
package twrd

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"

	"github.com/Candy0707/osm_mapd/internal/tile"
	"github.com/Candy0707/osm_mapd/internal/types"
)

const (
	headerSize = 44
	headerSizeV2 = 52 // dp1.0_crazy：多了原點緯度、經度
	waySize    = 20
	ptSize     = 9
	gridSize   = 8
	centerSize = 12
	linkSize   = 8
	noStr      = 0xFFFFFFFF
	cellM      = 100.0
	lat0       = 21.5
	lon0       = 119.0
	ky         = 110540.0
)

var kxGrid = 111320.0 * math.Cos(23.5*math.Pi/180)

// ClassNames 與 build_tw_roads.py ROAD_CLASSES 相同順序。
var ClassNames = []string{"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
	"living_street", "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}

// 沒標 maxspeed 時的推估速限（km/h），與 scripts/build_osm_tiles.py DEFAULT_SPEED_KMH 相同。
var defaultKph = map[string]float32{"motorway": 100, "motorway_link": 50, "trunk": 80, "trunk_link": 40, "primary": 60,
	"primary_link": 40, "secondary": 50, "secondary_link": 35, "tertiary": 40, "tertiary_link": 30, "unclassified": 40,
	"residential": 30, "living_street": 20}

// NoGround 地面高程未知。
const NoGround = math.MinInt16

// File 一份已開啟的 TWRD 資料（單執行緒主迴圈擁有，無鎖設計）。
type File struct {
	b                                 []byte
	nWays, nPts, nStr, nGrid          int
	oWays, oPts, oStrOff, oStr, oGrid int
	Built, OsmTime                    uint32
	ground                            []byte // 與點索引對齊的 int16（0.1 m），沒有 = nil
	closer                            func() error
	// dp1.0_crazy：TWRD 第 2 版（中國大陸）把格子原點寫在檔頭；idBase 讓不同檔案的道路 ID 不重複
	lat0, lon0, kx float64
	idBase         int64
	strCache                          map[uint32]string
}

func u32(b []byte, o int) uint32 { return binary.LittleEndian.Uint32(b[o:]) }
func u16(b []byte, o int) uint16 { return binary.LittleEndian.Uint16(b[o:]) }

// Parse 解析解壓後的位元組（測試用；正式用 Open）。
func Parse(b []byte) (*File, error) {
	if len(b) < headerSize || !bytes.Equal(b[:4], []byte("TWRD")) {
		return nil, errors.New("不是 TWRD 檔")
	}
	f := &File{b: b, strCache: map[uint32]string{}, lat0: lat0, lon0: lon0, kx: kxGrid}
	hdr := headerSize
	switch ver := u16(b, 4); {
	case ver == 1:
	case ver == 2 && len(b) >= headerSizeV2:
		hdr = headerSizeV2
		f.lat0, f.lon0 = float64(int32(u32(b, 44)))/1e7, float64(int32(u32(b, 48)))/1e7
		f.kx = 111320.0 * math.Cos(f.lat0*math.Pi/180)
	default:
		return nil, fmt.Errorf("TWRD 版本 %d 不支援", ver)
	}
	nw, npt, ns, nsb, ng, nc, nl := int(u32(b, 8)), int(u32(b, 12)), int(u32(b, 16)), int(u32(b, 20)), int(u32(b, 24)), int(u32(b, 28)), int(u32(b, 32))
	f.nWays, f.nPts, f.nStr, f.nGrid = nw, npt, ns, ng
	f.oWays = hdr
	f.oPts = f.oWays + nw*waySize
	f.oStrOff = f.oPts + npt*ptSize
	f.oStr = f.oStrOff + (ns+1)*4
	f.oGrid = f.oStr + nsb
	oCtr := f.oGrid + ng*gridSize
	oLink := oCtr + nc*centerSize
	if oLink+nl*linkSize != len(b) {
		return nil, errors.New("TWRD 長度不符")
	}
	f.Built, f.OsmTime = u32(b, 36), u32(b, 40)
	return f, nil
}

// Open 開啟 tw_roads.bin.gz：第一次解壓到同目錄的 tw_roads.<sha8>.bin，之後直接 mmap。
// 同目錄有 tw_roads_ground.bin.gz（scripts/build_tw_ground.py 產生）就一併載入地面高程。
func Open(gzPath string) (*File, error) {
	raw, err := os.ReadFile(gzPath)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(raw)
	binPath := filepath.Join(filepath.Dir(gzPath), "tw_roads."+hex.EncodeToString(sum[:4])+".bin")
	if _, err := os.Stat(binPath); err != nil {
		zr, err := gzip.NewReader(bytes.NewReader(raw))
		if err != nil {
			return nil, err
		}
		tmp := binPath + ".tmp"
		out, err := os.Create(tmp)
		if err != nil {
			_ = zr.Close()
			return nil, err
		}
		if _, err := io.Copy(out, zr); err != nil {
			_ = zr.Close()
			_ = out.Close()
			_ = os.Remove(tmp)
			return nil, err
		}
		_ = zr.Close()
		_ = out.Close()
		if err := os.Rename(tmp, binPath); err != nil {
			return nil, err
		}
		// 清掉舊版本解壓檔
		old, _ := filepath.Glob(filepath.Join(filepath.Dir(gzPath), "tw_roads.*.bin"))
		for _, o := range old {
			if o != binPath {
				_ = os.Remove(o)
			}
		}
	}
	raw = nil
	b, closer, err := mapFile(binPath)
	if err != nil {
		return nil, err
	}
	f, err := Parse(b)
	if err != nil {
		_ = closer()
		return nil, err
	}
	f.closer = closer
	for _, gp := range []string{
		filepath.Join(filepath.Dir(filepath.Dir(gzPath)), "ground", "tw_roads_ground.bin.gz"),
		filepath.Join(filepath.Dir(gzPath), "tw_roads_ground.bin.gz"),
	} {
		if g, err := loadGround(gp, f); err == nil {
			f.ground = g
			break
		}
	}
	return f, nil
}

// Close 釋放 mmap。
func (f *File) Close() error {
	if f.closer != nil {
		return f.closer()
	}
	return nil
}

// HasGround 是否有地面高程。
func (f *File) HasGround() bool { return f.ground != nil }

// loadGround 讀 tw_roads_ground.bin.gz：'TWGH' u16 ver=1 u16 pad u32 points u32 roads_sha32 + int16 × points（0.1 m，-32768 = 未知）
func loadGround(path string, f *File) ([]byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	zr, err := gzip.NewReader(bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	b, err := io.ReadAll(zr)
	_ = zr.Close()
	if err != nil {
		return nil, err
	}
	if len(b) < 16 || !bytes.Equal(b[:4], []byte("TWGH")) || int(u32(b, 8)) != f.nPts || len(b) != 16+2*f.nPts {
		return nil, errors.New("地面高程檔與道路檔不對應")
	}
	return b[16:], nil
}

// ---------------------------------------------------------------- 欄位
func (f *File) wayFirst(w int) int  { return int(u32(f.b, f.oWays+w*waySize)) }
func (f *File) wayN(w int) int      { return int(u16(f.b, f.oWays+w*waySize+4)) }
func (f *File) wayClass(w int) int  { return int(f.b[f.oWays+w*waySize+6]) }
func (f *File) wayFlags(w int) byte { return f.b[f.oWays+w*waySize+7] }
func (f *File) wayLayer(w int) int8 { return int8(f.b[f.oWays+w*waySize+8]) }
func (f *File) wayMaxKph(w int) int { return int(f.b[f.oWays+w*waySize+9]) }
func (f *File) wayStr(w, k int) uint32 {
	return u32(f.b, f.oWays+w*waySize+12+k*4)
}
func (f *File) latE7(i int) int32 { return int32(u32(f.b, f.oPts+i*ptSize)) }
func (f *File) lonE7(i int) int32 { return int32(u32(f.b, f.oPts+i*ptSize+4)) }
func (f *File) ptFlag(i int) byte { return f.b[f.oPts+i*ptSize+8] }

// Ground 點 i 的地面高程（m）；沒有 → ok=false。
func (f *File) Ground(i int) (float32, bool) {
	if f.ground == nil || i < 0 || i >= f.nPts {
		return 0, false
	}
	v := int16(binary.LittleEndian.Uint16(f.ground[2*i:]))
	if v == NoGround {
		return 0, false
	}
	return float32(v) / 10, true
}

func (f *File) str(i uint32) string {
	if i == noStr || int(i) >= f.nStr {
		return ""
	}
	if s, ok := f.strCache[i]; ok {
		return s
	}
	a := int(u32(f.b, f.oStrOff+int(i)*4))
	b := int(u32(f.b, f.oStrOff+int(i+1)*4))
	s := string(f.b[f.oStr+a : f.oStr+b])
	f.strCache[i] = s
	return s
}

// wayOf 點所在的道路（ways 依 first 遞增 → 二分搜尋）。
func (f *File) wayOf(p int) int {
	return sort.Search(f.nWays, func(w int) bool { return f.wayFirst(w) > p }) - 1
}

func cellOf(lat, lon float64) (int, int) {
	return int(math.Floor((lon - lon0) * kxGrid / cellM)), int(math.Floor((lat - lat0) * ky / cellM))
}

func (f *File) cellOf(lat, lon float64) (int, int) {
	return int(math.Floor((lon - f.lon0) * f.kx / cellM)), int(math.Floor((lat - f.lat0) * ky / cellM))
}

// segsInRadius 半徑 radiusM 內格子裡的線段起點索引。
func (f *File) segsInRadius(lat, lon, radiusM float64) map[int]struct{} {
	cx, cy := f.cellOf(lat, lon)
	r := int(math.Ceil(radiusM / cellM))
	out := map[int]struct{}{}
	for dy := -r; dy <= r; dy++ {
		if cy+dy < 0 {
			continue
		}
		// dp1.0_crazy：欄號夾在 0..8191，視窗超出檔案邊緣時才不會繞到上下一列
		lo := (cy+dy)*8192 + max(cx-r, 0)
		hi := (cy+dy)*8192 + min(cx+r, 8191)
		if hi < 0 {
			continue
		}
		if lo < 0 {
			lo = 0
		}
		i := sort.Search(f.nGrid, func(k int) bool { return int(u32(f.b, f.oGrid+k*gridSize)) >= lo })
		for ; i < f.nGrid; i++ {
			c := int(u32(f.b, f.oGrid+i*gridSize))
			if c > hi {
				break
			}
			out[int(u32(f.b, f.oGrid+i*gridSize+4))] = struct{}{}
		}
	}
	return out
}

// NodeID 由座標產生的節點 ID（座標相同 = 同一個節點）。
func NodeID(latE7, lonE7 int32) int64 { return int64(latE7)<<32 | int64(uint32(lonE7)) }

// WayAt 第 w 條道路轉成 types.Way（ID = w+1）。
func (f *File) WayAt(w int) types.Way {
	first, n := f.wayFirst(w), f.wayN(w)
	cls := f.wayClass(w)
	hw := "unclassified"
	if cls < len(ClassNames) {
		hw = ClassNames[cls]
	}
	fl := f.wayFlags(w)
	way := types.Way{ID: f.idBase + int64(w) + 1, Name: f.str(f.wayStr(w, 0)), Ref: f.str(f.wayStr(w, 1)), Highway: hw,
		Layer: f.wayLayer(w), Bridge: fl&4 != 0, Tunnel: fl&8 != 0}
	if way.Name == "" {
		way.Name = way.Ref
	}
	switch {
	case fl&1 != 0:
		way.Oneway = 1
	case fl&2 != 0:
		way.Oneway = -1
	}
	if k := f.wayMaxKph(w); k > 0 {
		way.MaxSpeedMPS = float32(k) / 3.6
	} else {
		way.MaxSpeedMPS = defaultKph[hw] / 3.6
		way.MaxSpeedEstimated = true
	}
	way.Nodes = make([]types.Node, n)
	for i := 0; i < n; i++ {
		p := first + i
		la, lo := f.latE7(p), f.lonE7(p)
		nd := types.Node{ID: NodeID(la, lo), Lat: float64(la) / 1e7, Lon: float64(lo) / 1e7, Pt: int32(p) + 1}
		if g, ok := f.Ground(p); ok {
			nd.Ground, nd.GroundOK = g, true
		}
		way.Nodes[i] = nd
	}
	return way
}

// Window 半徑 radiusM 內所有道路（整條收錄）轉成一張 RoadTile，號誌 / 平交道轉成 Features。
func (f *File) Window(lat, lon, radiusM float64) *tile.RoadTile {
	segs := f.segsInRadius(lat, lon, radiusM)
	wset := map[int]struct{}{}
	for s := range segs {
		wset[f.wayOf(s)] = struct{}{}
	}
	ws := make([]int, 0, len(wset))
	for w := range wset {
		ws = append(ws, w)
	}
	sort.Ints(ws)
	rt := &tile.RoadTile{SchemaVersion: 1, RegionID: "asia/taiwan(twrd)", LatBucket: lat, LonBucket: lon}
	seenFeat := map[int64]bool{}
	rt.Junctions = map[int64]struct{}{} // dp1.0_crazy
	for _, w := range ws {
		way := f.WayAt(w)
		first := f.wayFirst(w)
		for i, nd := range way.Nodes {
			fl := f.ptFlag(first + i)
			kind := fl & 3
			if kind == 3 {
				rt.Junctions[nd.ID] = struct{}{} // dp1.0_crazy：沒標號誌的路口（不放 Features，免得每幀多做投影）
			}
			var k types.FeatureKind
			switch {
			case kind == 1 || kind == 2:
				k = types.FeatureTrafficSignal
			case fl&16 != 0:
				k = types.FeatureLevelCrossing
			default:
				continue
			}
			if seenFeat[nd.ID] {
				continue
			}
			seenFeat[nd.ID] = true
			dir := ""
			if fl&4 != 0 {
				dir = "forward"
			} else if fl&8 != 0 {
				dir = "backward"
			}
			rt.Features = append(rt.Features, types.NodeFeature{NodeID: nd.ID, Kind: k, Lat: nd.Lat, Lon: nd.Lon,
				Direction: dir, WayIDs: []int64{way.ID}})
		}
		rt.Ways = append(rt.Ways, way)
	}
	rt.BuildIndexes()
	return rt
}

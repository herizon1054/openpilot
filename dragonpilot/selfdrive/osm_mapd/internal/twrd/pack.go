// dp1.0_crazy 新增：中國大陸各省的道路檔（.opj，herizon1054/opview-osm 的 cn-roads，格式見該 repo 的 build_cn_roads.py）。
// 一個省一個檔，裡面是 0.5 度一格的 TWRD 第 2 版；只把車子所在的那一格放進記憶體（解壓後最大約 14 MB）。
// 坐標是 WGS-84，和車機 GPS 相同。換格規則和 opview road_tiles.dart 相同。
package twrd

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"io"
	"log"
	"math"
	"os"
	"path/filepath"
	"sort"

	"github.com/Candy0707/osm_mapd/internal/tile"
	"github.com/Candy0707/osm_mapd/internal/types"
)

const (
	packHeader     = 24
	packEntry      = 20
	packMaxRaw     = 128 << 20
	switchOutsideM = 60.0 // 走出目前這格超過這麼多才換（沿格線開時不會來回換）；每格四周多 2 公里
)

type packTile struct{ off, size, raw, crc uint32 }

type pack struct {
	path   string
	perDeg int
	osm    uint32
	tiles  map[[2]int]packTile
}

func openPack(path string) (*pack, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	h := make([]byte, packHeader)
	if _, err := io.ReadFull(f, h); err != nil {
		return nil, err
	}
	n := int64(u32(h, 8))
	p := &pack{path: path, perDeg: int(u16(h, 6)), osm: u32(h, 16), tiles: map[[2]int]packTile{}}
	if !bytes.Equal(h[:4], []byte("OPJR")) || u16(h, 4) != 1 || p.perDeg < 1 || p.perDeg > 100 || n == 0 || packHeader+n*packEntry > st.Size() {
		return nil, errors.New("不是 .opj 檔或版本不支援")
	}
	idx := make([]byte, n*packEntry)
	if _, err := io.ReadFull(f, idx); err != nil {
		return nil, err
	}
	for i := 0; i < int(n); i++ {
		e := idx[i*packEntry:]
		t := packTile{u32(e, 4), u32(e, 8), u32(e, 12), u32(e, 16)}
		if int64(t.off)+int64(t.size) > st.Size() || t.raw > packMaxRaw {
			return nil, errors.New(".opj 檔不完整")
		}
		p.tiles[[2]int{int(int16(binary.LittleEndian.Uint16(e))), int(int16(binary.LittleEndian.Uint16(e[2:])))}] = t
	}
	return p, nil
}

func (p *pack) load(k [2]int) (*File, error) {
	t := p.tiles[k]
	f, err := os.Open(p.path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	zr, err := gzip.NewReader(io.NewSectionReader(f, int64(t.off), int64(t.size)))
	if err != nil {
		return nil, err
	}
	raw := make([]byte, t.raw)
	if _, err := io.ReadFull(zr, raw); err != nil {
		return nil, err
	}
	if crc32.ChecksumIEEE(raw) != t.crc {
		return nil, errors.New("CRC 不符")
	}
	return Parse(raw)
}

// PackSource 依位置載入各省 .opj 的一格。單執行緒使用。
type PackSource struct {
	dir   string
	base  source
	packs []*pack

	cur    *Source
	curP   *pack
	curK   [2]int
	bad    map[string]bool
	nextID int64
}

type source interface {
	GetSurroundingTiles(lat, lon float64) []*tile.RoadTile
	GetSurroundingCameras(lat, lon float64) []types.SpeedCamera
}

// NewPackSource dir 內的 *.opj；沒有檔案時完全照底下那層（台灣）。
func NewPackSource(dir string) *PackSource { return &PackSource{dir: dir} }

// Over 設定底下那層來源（台灣 TWRD / JSON 圖磚）並回傳自己。
func (s *PackSource) Over(base source) *PackSource {
	s.base = base
	return s
}

// Rescan 重讀資料夾（下載完成 / 刪除後呼叫）。
func (s *PackSource) Rescan() {
	s.packs, s.cur, s.curP, s.bad = nil, nil, nil, map[string]bool{}
	files, _ := filepath.Glob(filepath.Join(s.dir, "*.opj"))
	for _, f := range files {
		p, err := openPack(f)
		if err != nil {
			log.Printf("[opj] %s 不能用：%v", f, err)
			continue
		}
		s.packs = append(s.packs, p)
	}
	// 省界的格子兩邊的檔案都有：用日期新的
	sort.SliceStable(s.packs, func(i, j int) bool { return s.packs[i].osm > s.packs[j].osm })
	log.Printf("[opj] %d 個省份檔", len(s.packs))
}

func outsideM(p *pack, k [2]int, lat, lon float64) float64 {
	over := func(v float64, i int) float64 {
		a, b := float64(i)/float64(p.perDeg), float64(i+1)/float64(p.perDeg)
		return math.Max(0, math.Max(a-v, v-b))
	}
	return math.Hypot(over(lat, k[0])*ky, over(lon, k[1])*111320*math.Cos(lat*math.Pi/180))
}

// inTaiwan 台灣本島＋澎湖、金門、馬祖。福建的格子也會蓋到金門、馬祖，那裡要用台灣的資料。
func inTaiwan(lat, lon float64) bool {
	in := func(s, w, n, e float64) bool { return lat >= s && lat <= n && lon >= w && lon <= e }
	return in(21.8, 119.3, 25.4, 122.1) || in(24.36, 118.2, 24.54, 118.52) || in(25.93, 119.88, 26.42, 120.55)
}

func (s *PackSource) pick(lat, lon float64) *Source {
	if len(s.packs) == 0 || inTaiwan(lat, lon) {
		return nil
	}
	if s.cur != nil && outsideM(s.curP, s.curK, lat, lon) <= switchOutsideM {
		return s.cur
	}
	for _, p := range s.packs {
		k := [2]int{int(math.Floor(lat * float64(p.perDeg))), int(math.Floor(lon * float64(p.perDeg)))}
		if _, ok := p.tiles[k]; !ok {
			continue
		}
		key := p.path + "|" + string(rune(k[0]+1000)) + string(rune(k[1]+1000))
		if s.bad[key] {
			continue
		}
		f, err := p.load(k)
		if err != nil {
			log.Printf("[opj] %s %v 讀取失敗：%v", p.path, k, err)
			s.bad[key] = true
			continue
		}
		s.nextID++
		f.idBase = s.nextID << 32
		s.cur, s.curP, s.curK = NewSourceFromFile(f, ""), p, k
		log.Printf("[opj] 換到 %s %v（%d 條路）", filepath.Base(p.path), k, f.nWays)
		return s.cur
	}
	s.cur, s.curP = nil, nil
	return nil
}

// GetSurroundingTiles 中國大陸用省份檔，其他地方用底下那層。
func (s *PackSource) GetSurroundingTiles(lat, lon float64) []*tile.RoadTile {
	if c := s.pick(lat, lon); c != nil {
		return c.GetSurroundingTiles(lat, lon)
	}
	return s.base.GetSurroundingTiles(lat, lon)
}

// GetSurroundingCameras 省份檔沒有測速點。
func (s *PackSource) GetSurroundingCameras(lat, lon float64) []types.SpeedCamera {
	return s.base.GetSurroundingCameras(lat, lon)
}

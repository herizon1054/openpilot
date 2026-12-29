// Package traffic — 交通部高速公路局 MOTC 2.0 Section.xml + SectionShape.xml 折線里程座標索引。
// 兩份靜態檔每日更新一次（UpdateInterval=86400），啟動時下載並快取 24 小時：
//   - Section.xml: SectionID → RoadName / RoadID / RoadDirection / StartKM / EndKM
//   - SectionShape.xml: SectionID → WKT LINESTRING(lon lat, ...)
// 依真實道路折線的累積弧長內插無座標 1min_incident 事件的 from_milepost，彎道不切西瓜；
// 涵蓋全台國道主線與高架，若遇省道快速公路或少數缺幾何路段則由 Manager 自動退回 CMS/VD 里程樁備援。
// Author: Candy
package traffic

import (
	"context"
	"encoding/xml"
	"fmt"
	"math"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/Candy0707/osm_mapd/internal/geo"
)

const (
	// DefaultTISVSectionURL 高公局路段基本資料（每日更新一次）。
	DefaultTISVSectionURL = "https://tisvcloud.freeway.gov.tw/history/motc20/Section.xml"
	// DefaultTISVSectionShapeURL 高公局路段幾何折線資料（每日更新一次，約 1.3 MB）。
	DefaultTISVSectionShapeURL = "https://tisvcloud.freeway.gov.tw/history/motc20/SectionShape.xml"

	defaultSectionRefreshInterval = 24 * time.Hour
	maxSectionTinyGapM            = 300.0  // 相鄰路段微小四捨五入縫隙（300 m 內直接貼齊）
	maxSectionEndpointSnapM       = 2000.0 // 找不到 CMS/VD 備援時的最後端點貼齊上限（2 km）
)

type sectionGeoPoint struct {
	lat float64
	lon float64
}

type tisvSectionMeta struct {
	sectionID string
	roadID    string
	roadName  string
	roadDir   string
	startM    float64
	endM      float64
}

type sectionPolyline struct {
	sectionID string
	startM    float64 // StartKM（公尺）；南/東向遞增、北/西向遞減
	endM      float64 // EndKM（公尺）
	minM      float64
	maxM      float64
	pts       []sectionGeoPoint
	cumM      []float64 // 各頂點沿折線之累積弧長（公尺），cumM[0] == 0
	totalLenM float64
}

// sectionIndex 儲存以「道路鍵值 + 方向」分組、依里程排序的路段真實折線索引。
type sectionIndex struct {
	byRoadDir map[string][]sectionPolyline // key: "<roadKey>|<dir>"
	byRoad    map[string][]sectionPolyline // key: "<roadKey>"（不分方向備援）
}

type tisvSectionDoc struct {
	UpdateTime     string `xml:"UpdateTime"`
	UpdateInterval int    `xml:"UpdateInterval"`
	Sections       []struct {
		SectionID     string `xml:"SectionID"`
		RoadID        string `xml:"RoadID"`
		RoadName      string `xml:"RoadName"`
		RoadDirection string `xml:"RoadDirection"`
		SectionMile   struct {
			StartKM string `xml:"StartKM"`
			EndKM   string `xml:"EndKM"`
		} `xml:"SectionMile"`
	} `xml:"Sections>Section"`
}

type tisvSectionShapeDoc struct {
	UpdateTime     string `xml:"UpdateTime"`
	UpdateInterval int    `xml:"UpdateInterval"`
	SectionShapes  []struct {
		SectionID string `xml:"SectionID"`
		Geometry  string `xml:"Geometry"`
	} `xml:"SectionShapes>SectionShape"`
}

// TISVSectionProvider 負責每日抓取並快取 Section.xml 與 SectionShape.xml，建立折線里程索引。
type TISVSectionProvider struct {
	SectionEndpoint string
	ShapeEndpoint   string
	RefreshInterval time.Duration

	sections        []tisvSectionMeta
	sectionsFetched time.Time
	shapes          map[string][]sectionGeoPoint
	shapesFetched   time.Time
	index           *sectionIndex
	indexBuiltAt    time.Time
}

// NewTISVSectionProvider 建立預設的高公局路段折線里程來源（每 24 小時更新一次）。
func NewTISVSectionProvider() *TISVSectionProvider {
	return &TISVSectionProvider{
		SectionEndpoint: DefaultTISVSectionURL,
		ShapeEndpoint:   DefaultTISVSectionShapeURL,
		RefreshInterval: defaultSectionRefreshInterval,
	}
}

func (p *TISVSectionProvider) Name() string {
	return "tw_freeway_sections"
}

func (p *TISVSectionProvider) refreshInterval() time.Duration {
	if p.RefreshInterval > 0 {
		return p.RefreshInterval
	}
	return defaultSectionRefreshInterval
}

// FetchSectionIndex 取得有效快取或每日重新下載 Section.xml + SectionShape.xml 並建置索引。
// 兩份檔案獨立快取：若第一份成功、第二份逾時，下一次輪詢僅補抓尚未成功的檔案。
func (p *TISVSectionProvider) FetchSectionIndex(ctx context.Context, client *http.Client) (*sectionIndex, error) {
	ttl := p.refreshInterval()
	if p.index != nil && time.Since(p.indexBuiltAt) < ttl {
		return p.index, nil
	}

	if len(p.sections) == 0 || time.Since(p.sectionsFetched) >= ttl {
		secs, err := fetchTISVSections(ctx, client, p.SectionEndpoint)
		if err != nil {
			if p.index != nil {
				return p.index, nil
			}
			return nil, fmt.Errorf("Section.xml: %w", err)
		}
		p.sections = secs
		p.sectionsFetched = time.Now()
	}

	if len(p.shapes) == 0 || time.Since(p.shapesFetched) >= ttl {
		shMap, err := fetchTISVSectionShapes(ctx, client, p.ShapeEndpoint)
		if err != nil {
			if p.index != nil {
				return p.index, nil
			}
			return nil, fmt.Errorf("SectionShape.xml: %w", err)
		}
		p.shapes = shMap
		p.shapesFetched = time.Now()
	}

	p.index = buildSectionIndex(p.sections, p.shapes)
	p.indexBuiltAt = time.Now()
	return p.index, nil
}

func fetchTISVSections(ctx context.Context, client *http.Client, endpoint string) ([]tisvSectionMeta, error) {
	rc, err := openXMLReader(ctx, client, endpoint)
	if err != nil {
		return nil, err
	}
	defer rc.Close()

	var doc tisvSectionDoc
	if err := xml.NewDecoder(rc).Decode(&doc); err != nil {
		return nil, err
	}

	out := make([]tisvSectionMeta, 0, len(doc.Sections))
	for _, s := range doc.Sections {
		sid := strings.TrimSpace(s.SectionID)
		if sid == "" {
			continue
		}
		sm, okS := parseLocationMileM(s.SectionMile.StartKM)
		em, okE := parseLocationMileM(s.SectionMile.EndKM)
		if !okS || !okE || math.Abs(em-sm) < 1.0 {
			continue
		}
		out = append(out, tisvSectionMeta{
			sectionID: sid,
			roadID:    strings.TrimSpace(s.RoadID),
			roadName:  strings.TrimSpace(s.RoadName),
			roadDir:   strings.ToUpper(strings.TrimSpace(s.RoadDirection)),
			startM:    sm,
			endM:      em,
		})
	}
	return out, nil
}

func fetchTISVSectionShapes(ctx context.Context, client *http.Client, endpoint string) (map[string][]sectionGeoPoint, error) {
	rc, err := openXMLReader(ctx, client, endpoint)
	if err != nil {
		return nil, err
	}
	defer rc.Close()

	var doc tisvSectionShapeDoc
	if err := xml.NewDecoder(rc).Decode(&doc); err != nil {
		return nil, err
	}

	out := make(map[string][]sectionGeoPoint, len(doc.SectionShapes))
	for _, sh := range doc.SectionShapes {
		sid := strings.TrimSpace(sh.SectionID)
		if sid == "" {
			continue
		}
		pts := parseWKTLineString(sh.Geometry)
		if len(pts) < 2 {
			continue
		}
		out[sid] = pts
	}
	return out, nil
}

// parseWKTLineString 解析 WKT LINESTRING(lon1 lat1, lon2 lat2, ...) 或 MULTILINESTRING((...))。
// WKT 座標順序為「經度在前、緯度在後」，會過濾非台灣範圍之異常點。
func parseWKTLineString(wkt string) []sectionGeoPoint {
	start := strings.IndexByte(wkt, '(')
	end := strings.LastIndexByte(wkt, ')')
	if start < 0 || end <= start+1 {
		return nil
	}
	inner := wkt[start+1 : end]
	parts := strings.Split(inner, ",")
	pts := make([]sectionGeoPoint, 0, len(parts))
	for _, raw := range parts {
		cleaned := strings.Trim(raw, " ()\t\r\n")
		if cleaned == "" {
			continue
		}
		fields := strings.Fields(cleaned)
		if len(fields) < 2 {
			continue
		}
		lon, errLon := strconv.ParseFloat(fields[0], 64)
		lat, errLat := strconv.ParseFloat(fields[1], 64)
		if errLon != nil || errLat != nil || !isValidTaiwanCoord(lat, lon) {
			continue
		}
		pts = append(pts, sectionGeoPoint{lat: lat, lon: lon})
	}
	return pts
}

func normalizeRoadKeyFromSection(roadID, roadName string) string {
	if rk := normalizeRoadKeyFromName(roadName); rk != "" {
		return rk
	}
	switch strings.ToUpper(strings.TrimSpace(roadID)) {
	case "000010":
		return "FW:1"
	case "00001A":
		return "FW:N1H"
	case "000020":
		return "FW:2"
	case "000021":
		return "FW:N2A"
	case "000030":
		return "FW:3"
	case "000031":
		return "FW:N3A"
	case "000040":
		return "FW:4"
	case "000050":
		return "FW:5"
	case "000060":
		return "FW:6"
	case "000080":
		return "FW:8"
	case "000100":
		return "FW:10"
	default:
		return ""
	}
}

func buildSectionIndex(sections []tisvSectionMeta, shapes map[string][]sectionGeoPoint) *sectionIndex {
	idx := &sectionIndex{
		byRoadDir: make(map[string][]sectionPolyline),
		byRoad:    make(map[string][]sectionPolyline),
	}
	for _, s := range sections {
		pts, ok := shapes[s.sectionID]
		if !ok || len(pts) < 2 {
			continue
		}
		rk := normalizeRoadKeyFromSection(s.roadID, s.roadName)
		if rk == "" {
			continue
		}
		cum := make([]float64, len(pts))
		for i := 1; i < len(pts); i++ {
			cum[i] = cum[i-1] + geo.HaversineDistanceM(pts[i-1].lat, pts[i-1].lon, pts[i].lat, pts[i].lon)
		}
		totalLen := cum[len(cum)-1]
		if totalLen < 1.0 {
			continue
		}
		minM, maxM := s.startM, s.endM
		if minM > maxM {
			minM, maxM = maxM, minM
		}
		sp := sectionPolyline{
			sectionID: s.sectionID,
			startM:    s.startM,
			endM:      s.endM,
			minM:      minM,
			maxM:      maxM,
			pts:       pts,
			cumM:      cum,
			totalLenM: totalLen,
		}
		idx.byRoad[rk] = append(idx.byRoad[rk], sp)
		if d := normalizeDirCode(s.roadDir); d != "" {
			idx.byRoadDir[rk+"|"+d] = append(idx.byRoadDir[rk+"|"+d], sp)
		}
	}

	sortMap := func(m map[string][]sectionPolyline) {
		for k, list := range m {
			sort.Slice(list, func(i, j int) bool {
				if list[i].minM != list[j].minM {
					return list[i].minM < list[j].minM
				}
				return list[i].maxM < list[j].maxM
			})
			m[k] = list
		}
	}
	sortMap(idx.byRoadDir)
	sortMap(idx.byRoad)
	return idx
}

// Resolve 依道路編號、方向與里程 (m)，沿真實 SectionShape 折線內插 WGS84 經緯度。
// maxGapM 控制當里程落在相鄰路段縫隙或端點之外時，允許貼齊最近端點的最大距離（公尺）。
func (idx *sectionIndex) Resolve(freewayID, expresswayID string, dirID int, mileM float64, maxGapM float64) (lat, lon float64, ok bool) {
	if idx == nil || mileM < 0 {
		return 0, 0, false
	}
	rk := roadKeyFromIDs(freewayID, expresswayID)
	if rk == "" {
		return 0, 0, false
	}
	if d := dirCodeFromID(dirID); d != "" {
		if lat, lon, ok := resolveSectionList(idx.byRoadDir[rk+"|"+d], mileM, maxGapM); ok {
			return lat, lon, true
		}
	}
	return resolveSectionList(idx.byRoad[rk], mileM, maxGapM)
}

func resolveSectionList(secs []sectionPolyline, mileM float64, maxGapM float64) (lat, lon float64, ok bool) {
	n := len(secs)
	if n == 0 {
		return 0, 0, false
	}
	// 找出最後一個 minM <= mileM 的路段
	pos := sort.Search(n, func(i int) bool {
		return secs[i].minM > mileM
	})
	if pos > 0 {
		cand := &secs[pos-1]
		if mileM >= cand.minM && mileM <= cand.maxM {
			return cand.interpolate(mileM)
		}
	}

	if maxGapM <= 0 {
		return 0, 0, false
	}
	// 檢查前後相鄰路段是否落在允許縫隙 / 端點距離內
	bestDist := math.MaxFloat64
	bestIdx := -1
	for _, idx := range []int{pos - 1, pos} {
		if idx < 0 || idx >= n {
			continue
		}
		var d float64
		if mileM < secs[idx].minM {
			d = secs[idx].minM - mileM
		} else if mileM > secs[idx].maxM {
			d = mileM - secs[idx].maxM
		}
		if d < bestDist {
			bestDist = d
			bestIdx = idx
		}
	}
	if bestIdx >= 0 && bestDist <= maxGapM {
		return secs[bestIdx].interpolate(mileM)
	}
	return 0, 0, false
}

// interpolate 依 mileM 在 [startM, endM] 的比例（自動支援南/東向遞增與北/西向遞減），
// 沿折線累積弧長進行分段線性內插，確保座標貼合彎道路線。
func (sp *sectionPolyline) interpolate(mileM float64) (lat, lon float64, ok bool) {
	if len(sp.pts) < 2 || sp.totalLenM <= 0 {
		return 0, 0, false
	}
	span := sp.endM - sp.startM
	if math.Abs(span) < 1e-6 {
		return sp.pts[0].lat, sp.pts[0].lon, true
	}
	frac := (mileM - sp.startM) / span
	if frac <= 0 {
		return sp.pts[0].lat, sp.pts[0].lon, true
	}
	if frac >= 1 {
		last := sp.pts[len(sp.pts)-1]
		return last.lat, last.lon, true
	}

	targetDist := frac * sp.totalLenM
	idx := sort.Search(len(sp.cumM), func(i int) bool {
		return sp.cumM[i] >= targetDist
	})
	if idx <= 0 {
		return sp.pts[0].lat, sp.pts[0].lon, true
	}
	if idx >= len(sp.pts) {
		last := sp.pts[len(sp.pts)-1]
		return last.lat, last.lon, true
	}
	segLen := sp.cumM[idx] - sp.cumM[idx-1]
	t := 0.0
	if segLen > 1e-9 {
		t = (targetDist - sp.cumM[idx-1]) / segLen
	}
	a, b := sp.pts[idx-1], sp.pts[idx]
	return a.lat + (b.lat-a.lat)*t, a.lon + (b.lon-a.lon)*t, true
}

// Package traffic — 國道／快速公路里程樁座標索引。
// 直接從已快取的高公局 CMS.xml / VD.xml 公開資料建立「道路 + 方向 → 排序里程樁座標」索引，
// 做為 Section.xml + SectionShape.xml 折線索引的備援（涵蓋省道快速公路及少數缺幾何路段），
// 供 1min_incident_data_1968.xml 無經緯度但具備 from_milepost 的事件線性內插真實 (lat, lon)，
// 免除額外網路請求與寫死對照表，避免無座標事件沿整條國道誤亮。
// Author: Candy
package traffic

import (
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/Candy0707/osm_mapd/internal/types"
)

const (
	maxMilepostGapM      = 15000.0 // 兩支相鄰里程樁最大允許內插間距 (15 km)
	maxMilepostEndpointM = 2000.0  // 超過最首/最末支里程樁但仍在 2 km 內時直接貼齊端點
)

type milepostPoint struct {
	mileM float64
	lat   float64
	lon   float64
}

type milepostIndex struct {
	byRoadDir map[string][]milepostPoint // key: "<roadKey>|<dir>"
	byRoad    map[string][]milepostPoint // key: "<roadKey>"（不分方向備援）
}

func newMilepostIndex(cmsList []types.CMSMessage, vdList []types.VDReading) *milepostIndex {
	idx := &milepostIndex{
		byRoadDir: make(map[string][]milepostPoint),
		byRoad:    make(map[string][]milepostPoint),
	}
	add := func(roadName, dir string, locMile string, lat, lon float64) {
		if !isValidTaiwanCoord(lat, lon) {
			return
		}
		mileM, ok := parseLocationMileM(locMile)
		if !ok || mileM <= 0 {
			return
		}
		rk := normalizeRoadKeyFromName(roadName)
		if rk == "" {
			return
		}
		pt := milepostPoint{mileM: mileM, lat: lat, lon: lon}
		idx.byRoad[rk] = append(idx.byRoad[rk], pt)
		d := normalizeDirCode(dir)
		if d != "" {
			idx.byRoadDir[rk+"|"+d] = append(idx.byRoadDir[rk+"|"+d], pt)
		}
	}

	for i := range cmsList {
		c := &cmsList[i]
		add(c.RoadName, c.RoadDirection, c.LocationMile, c.Lat, c.Lon)
	}
	for i := range vdList {
		v := &vdList[i]
		add(v.RoadName, v.RoadDirection, v.LocationMile, v.Lat, v.Lon)
	}

	sortAndDedup := func(m map[string][]milepostPoint) {
		for k, pts := range m {
			sort.Slice(pts, func(i, j int) bool {
				return pts[i].mileM < pts[j].mileM
			})
			dedup := pts[:0]
			for _, pt := range pts {
				if len(dedup) == 0 || math.Abs(pt.mileM-dedup[len(dedup)-1].mileM) >= 1.0 {
					dedup = append(dedup, pt)
				}
			}
			m[k] = dedup
		}
	}
	sortAndDedup(idx.byRoadDir)
	sortAndDedup(idx.byRoad)
	return idx
}

// parseLocationMileM 解析高公局 LocationMile / StartKM / EndKM 字串為公尺數（支援 "91K+590"、"091K+050"、"91.5K"、"91590"）。
func parseLocationMileM(raw string) (float64, bool) {
	s := strings.ToUpper(strings.TrimSpace(raw))
	if s == "" {
		return 0, false
	}
	if kIdx := strings.IndexByte(s, 'K'); kIdx >= 0 {
		kmStr := strings.TrimSpace(s[:kIdx])
		rest := strings.TrimSpace(s[kIdx+1:])
		rest = strings.TrimPrefix(rest, "+")
		km, err := strconv.ParseFloat(kmStr, 64)
		if err != nil || km < 0 {
			return 0, false
		}
		m := 0.0
		if rest != "" {
			// 若 K 後方含純數字公尺（如 590），直接累加；否則略過多餘尾字
			end := 0
			for end < len(rest) && ((rest[end] >= '0' && rest[end] <= '9') || rest[end] == '.') {
				end++
			}
			if end > 0 {
				mv, err := strconv.ParseFloat(rest[:end], 64)
				if err == nil && mv >= 0 {
					m = mv
				}
			}
		}
		return km*1000.0 + m, true
	}
	val, err := strconv.ParseFloat(s, 64)
	if err != nil || val < 0 {
		return 0, false
	}
	return val, true
}

func normalizeDirCode(dir string) string {
	switch strings.ToUpper(strings.TrimSpace(dir)) {
	case "E", "東", "東向":
		return "E"
	case "W", "西", "西向":
		return "W"
	case "S", "南", "南向":
		return "S"
	case "N", "北", "北向":
		return "N"
	default:
		return ""
	}
}

func dirCodeFromID(dirID int) string {
	switch dirID {
	case 1:
		return "E"
	case 2:
		return "W"
	case 3:
		return "S"
	case 4:
		return "N"
	default:
		return ""
	}
}

func roadKeyFromIDs(freewayID, expresswayID string) string {
	fw := strings.ToUpper(strings.TrimSpace(freewayID))
	if fw != "" && fw != "0" {
		return "FW:" + fw
	}
	exp := strings.TrimSpace(expresswayID)
	if exp != "" && exp != "0" {
		return "EXP:" + exp
	}
	return ""
}

// normalizeRoadKeyFromName 將高公局 Section/CMS/VD 的 RoadName（例如「國道1號」、「國道1號汐止五股高架道路」、「國道2甲」、「台61線」）轉為統一鍵值。
func normalizeRoadKeyFromName(name string) string {
	s := strings.ToUpper(strings.TrimSpace(name))
	if s == "" {
		return ""
	}
	if strings.Contains(s, "高架") && (strings.Contains(s, "國道1") || strings.Contains(s, "國1")) {
		return "FW:N1H"
	}
	if strings.Contains(s, "港西") {
		return "FW:N3K"
	}
	if strings.Contains(s, "國道2號甲") || strings.Contains(s, "國道2甲") || strings.Contains(s, "國二甲") {
		return "FW:N2A"
	}
	if strings.Contains(s, "國道3號甲") || strings.Contains(s, "國道3甲") || strings.Contains(s, "國三甲") {
		return "FW:N3A"
	}
	if strings.Contains(s, "南港聯絡道") {
		return "FW:N3N"
	}
	if idx := strings.Index(s, "國道"); idx >= 0 {
		rest := s[idx+len("國道"):]
		num := leadingDigits(rest)
		if num != "" {
			return "FW:" + num
		}
	}
	if idx := strings.Index(s, "國"); idx >= 0 {
		rest := s[idx+len("國"):]
		num := leadingDigits(rest)
		if num != "" {
			return "FW:" + num
		}
	}
	for _, prefix := range []string{"台", "臺"} {
		if idx := strings.Index(s, prefix); idx >= 0 {
			rest := s[idx+len(prefix):]
			num := leadingDigits(rest)
			if num != "" {
				return "EXP:" + num
			}
		}
	}
	return ""
}

func leadingDigits(s string) string {
	i := 0
	for i < len(s) && s[i] >= '0' && s[i] <= '9' {
		i++
	}
	return s[:i]
}

// Resolve 依道路編號與方向，將里程 (m) 內插轉換為 WGS84 經緯度。
func (idx *milepostIndex) Resolve(freewayID, expresswayID string, dirID int, mileM float64) (lat, lon float64, ok bool) {
	if idx == nil || mileM <= 0 {
		return 0, 0, false
	}
	rk := roadKeyFromIDs(freewayID, expresswayID)
	if rk == "" {
		return 0, 0, false
	}
	if d := dirCodeFromID(dirID); d != "" {
		if lat, lon, ok := interpMilepost(idx.byRoadDir[rk+"|"+d], mileM); ok {
			return lat, lon, true
		}
	}
	return interpMilepost(idx.byRoad[rk], mileM)
}

func interpMilepost(pts []milepostPoint, mileM float64) (lat, lon float64, ok bool) {
	n := len(pts)
	if n == 0 {
		return 0, 0, false
	}
	if mileM <= pts[0].mileM {
		if pts[0].mileM-mileM <= maxMilepostEndpointM {
			return pts[0].lat, pts[0].lon, true
		}
		return 0, 0, false
	}
	if mileM >= pts[n-1].mileM {
		if mileM-pts[n-1].mileM <= maxMilepostEndpointM {
			return pts[n-1].lat, pts[n-1].lon, true
		}
		return 0, 0, false
	}
	pos := sort.Search(n, func(i int) bool {
		return pts[i].mileM >= mileM
	})
	if pos < n && math.Abs(pts[pos].mileM-mileM) < 1.0 {
		return pts[pos].lat, pts[pos].lon, true
	}
	if pos <= 0 || pos >= n {
		return 0, 0, false
	}
	a, b := pts[pos-1], pts[pos]
	span := b.mileM - a.mileM
	if span <= 0 || span > maxMilepostGapM {
		return 0, 0, false
	}
	t := (mileM - a.mileM) / span
	return a.lat + (b.lat-a.lat)*t, a.lon + (b.lon-a.lon)*t, true
}

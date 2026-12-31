// Package traffic 單元測試：驗證國道／快速公路里程樁解析、SectionShape 折線內插、24h 快取與 Manager.Snapshot() 自動補座標。
// Author: Candy
package traffic

import (
	"context"
	"math"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Candy0707/osm_mapd/internal/types"
)

func TestParseLocationMileM(t *testing.T) {
	cases := []struct {
		raw  string
		want float64
		ok   bool
	}{
		{"91K+590", 91590, true},
		{"091K+050", 91050, true},
		{"91.5K", 91500, true},
		{"91590", 91590, true},
		{"0K+000", 0, true},
		{"", 0, false},
		{"abc", 0, false},
	}
	for _, tc := range cases {
		got, ok := parseLocationMileM(tc.raw)
		if ok != tc.ok {
			t.Fatalf("parseLocationMileM(%q) ok=%v, want %v", tc.raw, ok, tc.ok)
		}
		if ok && math.Abs(got-tc.want) > 0.5 {
			t.Fatalf("parseLocationMileM(%q) got=%.1f, want %.1f", tc.raw, got, tc.want)
		}
	}
}

func TestNormalizeRoadKeyFromName(t *testing.T) {
	cases := []struct {
		name string
		want string
	}{
		{"國道1號", "FW:1"},
		{"國道1號高架", "FW:N1H"},
		{"國道1號汐止五股高架道路", "FW:N1H"},
		{"國道2號", "FW:2"},
		{"國道2甲", "FW:N2A"},
		{"國道3號甲", "FW:N3A"},
		{"國道3甲", "FW:N3A"},
		{"港西連外道路", "FW:N3K"},
		{"南港聯絡道", "FW:N3N"},
		{"台61線", "EXP:61"},
		{"臺88線", "EXP:88"},
		{"中正路", ""},
	}
	for _, tc := range cases {
		if got := normalizeRoadKeyFromName(tc.name); got != tc.want {
			t.Fatalf("normalizeRoadKeyFromName(%q)=%q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestParseWKTLineString(t *testing.T) {
	pts := parseWKTLineString("LINESTRING(121.0200 24.8500,121.0150 24.8400,121.0100 24.8300)")
	if len(pts) != 3 {
		t.Fatalf("預期 3 個點，實際 %d", len(pts))
	}
	if math.Abs(pts[0].lat-24.8500) > 1e-6 || math.Abs(pts[0].lon-121.0200) > 1e-6 {
		t.Fatalf("第一點座標錯誤：%+v", pts[0])
	}
	mpts := parseWKTLineString("MULTILINESTRING((121.0200 24.8500,121.0100 24.8300))")
	if len(mpts) != 2 {
		t.Fatalf("MULTILINESTRING 預期 2 個點，實際 %d", len(mpts))
	}
}

func TestSectionPolylineInterpolationAnd24hCache(t *testing.T) {
	// L 型折線：起點 (24.840, 121.010) -> 彎道頂點 (24.830, 121.010) -> 終點 (24.830, 121.020)
	// 兩段長度接近相等，中點 (50%) 應落在彎道頂點附近，不會像兩點直連切西瓜到 (24.835, 121.015)
	const sampleSectionXML = `<?xml version="1.0" encoding="UTF-8"?>
<SectionList xmlns="http://traffic.transportdata.tw/standard/traffic/schema/">
  <UpdateTime>2026-12-24T20:40:38</UpdateTime>
  <UpdateInterval>86400</UpdateInterval>
  <Sections>
    <Section>
      <SectionID>0057</SectionID>
      <RoadID>000010</RoadID>
      <RoadName>國道1號</RoadName>
      <RoadDirection>S</RoadDirection>
      <SectionMile>
        <StartKM>91K+000</StartKM>
        <EndKM>95K+000</EndKM>
      </SectionMile>
    </Section>
    <Section>
      <SectionID>0058</SectionID>
      <RoadID>000010</RoadID>
      <RoadDirection>N</RoadDirection>
      <SectionMile>
        <StartKM>95K+000</StartKM>
        <EndKM>91K+000</EndKM>
      </SectionMile>
    </Section>
  </Sections>
</SectionList>`

	const sampleShapeXML = `<?xml version="1.0" encoding="UTF-8"?>
<SectionShapeList xmlns="http://traffic.transportdata.tw/standard/traffic/schema/">
  <UpdateTime>2026-12-24T20:40:56</UpdateTime>
  <UpdateInterval>86400</UpdateInterval>
  <SectionShapes>
    <SectionShape>
      <SectionID>0057</SectionID>
      <Geometry>LINESTRING(121.0100 24.8400,121.0100 24.8300,121.0200 24.8300)</Geometry>
    </SectionShape>
    <SectionShape>
      <SectionID>0058</SectionID>
      <Geometry>LINESTRING(121.0200 24.8300,121.0100 24.8300,121.0100 24.8400)</Geometry>
    </SectionShape>
  </SectionShapes>
</SectionShapeList>`

	secHits := 0
	shapeHits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/Section.xml":
			secHits++
			w.Write([]byte(sampleSectionXML))
		case "/SectionShape.xml":
			shapeHits++
			w.Write([]byte(sampleShapeXML))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	prov := &TISVSectionProvider{
		SectionEndpoint: srv.URL + "/Section.xml",
		ShapeEndpoint:   srv.URL + "/SectionShape.xml",
		RefreshInterval: 24 * time.Hour,
	}

	idx, err := prov.FetchSectionIndex(context.Background(), srv.Client())
	if err != nil {
		t.Fatalf("FetchSectionIndex 失敗: %v", err)
	}
	// 第二次呼叫應命中 24 小時快取，不重發 HTTP 請求
	if _, err := prov.FetchSectionIndex(context.Background(), srv.Client()); err != nil {
		t.Fatalf("第二次 FetchSectionIndex 失敗: %v", err)
	}
	if secHits != 1 || shapeHits != 1 {
		t.Fatalf("預期各抓取 1 次並命中 24h 快取，實際 secHits=%d, shapeHits=%d", secHits, shapeHits)
	}

	// 南向 93K（剛好在 91K..95K 中點）：應貼近 L 型轉折點 (24.830, 121.010)，而非切西瓜中點 (24.835, 121.015)
	latS, lonS, ok := idx.Resolve("1", "", 3, 93000, maxSectionTinyGapM)
	if !ok {
		t.Fatalf("國1南向 93000m 應成功命中折線")
	}
	if latS > 24.832 || lonS > 121.012 {
		t.Fatalf("南向折線中點應貼近彎道 (24.830, 121.010)，實際 (%.6f, %.6f)", latS, lonS)
	}

	// 北向（StartKM=95K > EndKM=91K 遞減里程）：91K 應對應折線終點 (24.840, 121.010)
	latN, lonN, ok := idx.Resolve("1", "", 4, 91000, maxSectionTinyGapM)
	if !ok {
		t.Fatalf("國1北向 91000m 應成功命中折線")
	}
	if math.Abs(latN-24.8400) > 1e-6 || math.Abs(lonN-121.0100) > 1e-6 {
		t.Fatalf("北向 91K 應對準折線終點 (24.8400, 121.0100)，實際 (%.6f, %.6f)", latN, lonN)
	}
}

func TestMilepostIndexResolveAndSnapshotPriority(t *testing.T) {
	cms := []types.CMSMessage{
		{RoadName: "國道1號", RoadDirection: "S", LocationMile: "90K+000", Lat: 24.8500, Lon: 121.0200},
		{RoadName: "國道1號", RoadDirection: "S", LocationMile: "92K+000", Lat: 24.8300, Lon: 121.0100},
		// 省道快速公路（不在高公局 Section.xml 內，應自動走 CMS/VD 備援）
		{RoadName: "台61線", RoadDirection: "S", LocationMile: "50K+000", Lat: 24.9000, Lon: 120.9500},
		{RoadName: "台61線", RoadDirection: "S", LocationMile: "52K+000", Lat: 24.8800, Lon: 120.9400},
		// 故意放一段間距超過 15km 的資料，驗證不應錯誤內插
		{RoadName: "國道3號", RoadDirection: "N", LocationMile: "10K+000", Lat: 25.0000, Lon: 121.5000},
		{RoadName: "國道3號", RoadDirection: "N", LocationMile: "40K+000", Lat: 24.7500, Lon: 121.2500},
	}
	mpIdx := newMilepostIndex(cms, nil)

	// 建立 SectionShape 折線索引覆蓋國1南向 91K..93K（座標刻意與 CMS 不同，驗證 Manager 優先用折線）
	secIdx := buildSectionIndex(
		[]tisvSectionMeta{
			{sectionID: "0057", roadID: "000010", roadName: "國道1號", roadDir: "S", startM: 91000, endM: 93000},
		},
		map[string][]sectionGeoPoint{
			"0057": {
				{lat: 24.8250, lon: 121.0150},
				{lat: 24.8150, lon: 121.0150},
			},
		},
	)

	// 間距 > 15km 應拒絕內插
	if _, _, ok := mpIdx.Resolve("3", "", 4, 25000); ok {
		t.Fatalf("間距 30km (>15km) 不應強行內插")
	}

	// 驗證 Manager.Snapshot()：國1走 SectionShape 折線、台61走 CMS/VD 備援
	mgr := &Manager{
		byProvider: map[string][]types.TrafficIncident{
			"tw_freeway_1968_1min": {
				{
					ID:           "fw1-inc",
					Source:       "tw_freeway_1968_1min",
					Category:     "機動開放路肩事件",
					RoadName:     "國道1號 南向",
					FreewayID:    "1",
					DirectionID:  3,
					FromMilepost: 92000, // 剛好在 91K..93K 中點 -> (24.8200, 121.0150)
					ExpiresAt:    time.Now().Add(10 * time.Minute),
				},
				{
					ID:           "exp61-inc",
					Source:       "tw_freeway_1968_1min",
					Category:     "散落物",
					RoadName:     "台61線 南向",
					ExpresswayID: "61",
					DirectionID:  3,
					FromMilepost: 51000, // 剛好在 50K..52K 中點 -> (24.8900, 120.9450)
					ExpiresAt:    time.Now().Add(10 * time.Minute),
				},
			},
		},
		sections:  secIdx,
		mileposts: mpIdx,
	}
	snap := mgr.Snapshot()
	if len(snap) != 2 {
		t.Fatalf("預期 2 筆事件，實際 %d", len(snap))
	}
	byID := map[string]types.TrafficIncident{}
	for _, inc := range snap {
		byID[inc.ID] = inc
	}
	fw1 := byID["fw1-inc"]
	if math.Abs(fw1.Lat-24.8200) > 1e-5 || math.Abs(fw1.Lon-121.0150) > 1e-5 {
		t.Fatalf("國1應優先使用 SectionShape 折線座標 (24.8200, 121.0150)，實際 (%.6f, %.6f)", fw1.Lat, fw1.Lon)
	}
	exp61 := byID["exp61-inc"]
	if math.Abs(exp61.Lat-24.8900) > 1e-5 || math.Abs(exp61.Lon-120.9450) > 1e-5 {
		t.Fatalf("台61應自動退回 CMS/VD 里程樁座標 (24.8900, 120.9450)，實際 (%.6f, %.6f)", exp61.Lat, exp61.Lon)
	}
}

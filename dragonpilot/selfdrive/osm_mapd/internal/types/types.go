// Package types 定義 CandyPilot osm_mapd 跨模組共用的核心資料結構。
// Author: Candy
package types

import "time"

// GPSLocationIns 對應 CandyPilot cereal 中的 `gpsLocationIns` 慣導融合定位訊息。
// 完整對應 GpsLocationIns (@0..@18)，提供高精度水平/垂直精度、15 秒海拔變化、坡度與斷訊時間等資訊。
type GPSLocationIns struct {
	HasFix             bool    `json:"has_fix"`              // @0 是否有有效定位解
	GpsOK              bool    `json:"gps_ok"`               // @1 原始 GPS 是否健康
	Fused              bool    `json:"fused"`                // @2 是否已進行慣導融合
	Latitude           float64 `json:"latitude"`             // @3 緯度 (deg, WGS84)
	Longitude          float64 `json:"longitude"`            // @4 經度 (deg, WGS84)
	Altitude           float64 `json:"altitude"`             // @5 海拔高度 (m)
	Speed              float32 `json:"speed"`                // @6 車速 (m/s)
	BearingDeg         float32 `json:"bearing_deg"`          // @7 航向角 (deg, 0=正北, 順時針 0..360)
	PitchDeg           float32 `json:"pitch_deg"`            // @8 車體俯仰角 (deg，正值=上坡)
	HorizontalAccuracy float32 `json:"horizontal_accuracy"`  // @9 水平定位精度 (m)
	VerticalAccuracy   float32 `json:"vertical_accuracy"`    // @10 垂直定位精度 (m)
	BearingAccuracyDeg float32 `json:"bearing_accuracy_deg"` // @11 航向精度 (deg)
	DeltaAlt15s        float32 `json:"delta_alt_15s"`        // @12 過去 15 秒相對海拔變化 (m)，判別高架匝道
	RoadGradePct       float32 `json:"road_grade_pct"`       // @13 估計道路坡度 (%)
	GpsDropoutSec      float32 `json:"gps_dropout_sec"`      // @14 距離上次有效 GPS 的斷訊秒數 (s)
	GpsLatencySec      float32 `json:"gps_latency_sec"`      // @15 線上學習到的接收器延遲 (s)
	WheelSpeedScale    float32 `json:"wheel_speed_scale"`    // @16 線上學習到的輪速比例因子 s_v
	WheelSpeedOffset   float32 `json:"wheel_speed_offset"`   // @17 線上學習到的輪速常數偏移 b_v (m/s)
	PositionError      float32 `json:"position_error"`       // @18 GPS 與慣導預測之間的 2D 誤差 (m，無資料=-1)
}

// Node 表示 OSM 道路幾何上的一個節點，含預計算曲率與選配的內政部 DTM 地面高程（僅記憶體內使用）。
type Node struct {
	ID        int64   `json:"id"`        // OSM Node ID（用於判斷路段接續連通性）
	Lat       float64 `json:"lat"`       // 緯度 (deg)
	Lon       float64 `json:"lon"`       // 經度 (deg)
	Curvature float32 `json:"curvature"` // 有號曲率 (1/m，正值=左彎、負值=右彎)
	Pt        int32   `json:"-"`         // TWRD 內部點索引+1（0=非 TWRD）
	Ground    float32 `json:"-"`         // 內政部 20m DTM 地面高程 (m)
	GroundOK  bool    `json:"-"`         // 該節點是否具備有效 DTM 地面高程
}

// BBox 表示道路或區域的經緯度外接矩形，用於高速粗篩。
type BBox struct {
	MinLat float64 `json:"min_lat"`
	MinLon float64 `json:"min_lon"`
	MaxLat float64 `json:"max_lat"`
	MaxLon float64 `json:"max_lon"`
}

// Contains 判斷指定座標（加上緩衝距離度數 marginDeg）是否落於外接矩形內。
func (b BBox) Contains(lat, lon, marginDeg float64) bool {
	return lat >= b.MinLat-marginDeg && lat <= b.MaxLat+marginDeg &&
		lon >= b.MinLon-marginDeg && lon <= b.MaxLon+marginDeg
}

// Way 表示一條可通行道路（OSM Way）的精簡表示。
type Way struct {
	ID                int64   `json:"id"`                           // OSM Way ID
	Name              string  `json:"name"`                         // 路名（優先 name:zh-Hant / name）
	Ref               string  `json:"ref,omitempty"`                // 道路編號（如 國1、台61）
	Highway           string  `json:"highway"`                      // OSM highway 等級
	MaxSpeedMPS       float32 `json:"maxspeed_mps"`                 // 速限 (m/s)，0 表示未知
	MaxSpeedEstimated bool    `json:"maxspeed_estimated,omitempty"` // 是否為依道路等級推估之速限
	Oneway            int8    `json:"oneway"`                       // 1=正向單行, -1=逆向單行, 0=雙向
	Lanes             uint8   `json:"lanes,omitempty"`              // 車道數
	Layer             int8    `json:"layer,omitempty"`              // OSM layer 高度層（高架>0、地下<0、平面=0）
	Bridge            bool    `json:"bridge,omitempty"`             // 是否為橋梁／高架路段
	Tunnel            bool    `json:"tunnel,omitempty"`             // 是否為隧道／地下道
	BBox              BBox    `json:"bbox"`                         // 預計算外接框
	Nodes             []Node  `json:"nodes"`                        // 依序排列之道路節點
}

// Level 回傳道路的相對高度層（優先使用 OSM Layer；若未標註則 Bridge=1、Tunnel=-1、平面=0）。
func (w *Way) Level() int {
	if w.Layer != 0 {
		return int(w.Layer)
	}
	if w.Bridge {
		return 1
	}
	if w.Tunnel {
		return -1
	}
	return 0
}

// FeatureKind 定義道路節點特徵類型。
type FeatureKind string

const (
	FeatureTrafficSignal FeatureKind = "traffic_signals" // 紅綠燈
	FeatureStopSign      FeatureKind = "stop"            // 停止牌
	FeatureLevelCrossing FeatureKind = "level_crossing"  // 鐵路平交道
)

// NodeFeature 表示紅綠燈、停止牌或平交道等靜態交通管制設施。
type NodeFeature struct {
	NodeID    int64       `json:"node_id"`             // OSM Node ID
	Kind      FeatureKind `json:"kind"`                // 特徵類型（traffic_signals / stop / level_crossing）
	Lat       float64     `json:"lat"`                 // 緯度
	Lon       float64     `json:"lon"`                 // 經度
	Direction string      `json:"direction,omitempty"` // forward / backward / both
	WayIDs    []int64     `json:"way_ids,omitempty"`   // 關聯之 OSM Way ID
}

// CameraType 定義測速照相類型（內部離線圖磚仍維持 uint8 節省空間，輸出至 LiveMapDataSP 時轉為中文字串）。
type CameraType uint8

const (
	CameraTypeUnknown  CameraType = 0 // 未知
	CameraTypeFixed    CameraType = 1 // 固定式測速照相
	CameraTypeAverage  CameraType = 2 // 區間測速
	CameraTypeRedLight CameraType = 3 // 闖紅燈 / 科技執法
)

// String 回傳測速照相類型的顯示名稱（對應 LiveMapDataSP.speedCameraAhead.speedCameraAheadType）。
func (c CameraType) String() string {
	switch c {
	case CameraTypeFixed:
		return "固定測速"
	case CameraTypeAverage:
		return "區間測速"
	case CameraTypeRedLight:
		return "科技執法"
	default:
		return "測速照相"
	}
}

// SpeedCamera 表示一筆經合併去重後的公開測速照相點。
type SpeedCamera struct {
	ID            string     `json:"id"`              // 唯一識別碼
	Lat           float64    `json:"lat"`             // 緯度
	Lon           float64    `json:"lon"`             // 經度
	SpeedLimitMPS float32    `json:"speed_limit_mps"` // 取締速限 (m/s)
	BearingDeg    float32    `json:"bearing_deg"`     // 拍攝方向 (deg, <0 表示雙向或未標註)
	Type          CameraType `json:"type"`            // 測速類型
	Source        string     `json:"source"`          // 資料來源（tw_npa / osm）
	RoadHint      string     `json:"road_hint,omitempty"`
	SectionLenM   float32    `json:"section_len_m,omitempty"` // 區間測速長度 (m)
}

// TrafficIncident 表示一筆免金鑰公開即時路況事件（警廣 / 高公局 1968 LiveEvents & 1min_incident）。
type TrafficIncident struct {
	ID           string    `json:"id"`                      // 事件編號
	Source       string    `json:"source"`                  // 來源（tw_pbs / tw_freeway_1968 / tw_freeway_1968_1min）
	Category     string    `json:"category"`                // 事件類別（事故/施工/壅塞/掉落物/管制）
	RoadName     string    `json:"road_name"`               // 道路名稱（如 國道1號、台62線）
	Description  string    `json:"description"`             // 簡短描述 / inc_location
	FreewayID    string    `json:"freeway_id,omitempty"`    // 國道編號（1~10, N1H, N3K, N3A, N3N）
	ExpresswayID string    `json:"expressway_id,omitempty"` // 快速公路編號（62~88）
	DirectionID  int       `json:"direction_id,omitempty"`  // 行車方向（1=東, 2=西, 3=南, 4=北, 5=橫向, 6=縱向）
	FromMilepost float64   `json:"from_milepost,omitempty"` // 起點里程 (m，無經緯度時由 CMS/VD 里程樁索引內插座標)
	Lat          float64   `json:"lat"`                     // 緯度（0 表示無座標，改以道路編號+方向比對）
	Lon          float64   `json:"lon"`                     // 經度
	UpdatedAt    time.Time `json:"updated_at"`              // 資料更新時間
	ExpiresAt    time.Time `json:"expires_at"`              // 本地 TTL 過期時間（斷網自動失效）
}

// CMSMessage 表示一筆高公局資訊可變標誌（CMS.xml + CMSLive.xml）即時顯示訊息。
type CMSMessage struct {
	ID            string    `json:"id"`
	CMSID         string    `json:"cms_id"`
	Lat           float64   `json:"lat"`
	Lon           float64   `json:"lon"`
	RoadName      string    `json:"road_name"`
	RoadDirection string    `json:"road_direction"` // N / S / E / W / 雙向...
	RoadClass     int       `json:"road_class"`     // 0:國道, 1:快速道路, ...
	LocationMile  string    `json:"location_mile"`
	TypeCode      int       `json:"type_code"` // 1:旅行時間, 2:壅塞, 3:事故, 4:施工, 5:停車, 7:其他
	TypeLabel     string    `json:"type_label"`
	Text          string    `json:"text"`
	Priority      int       `json:"priority"` // 1 最優先
	UpdatedAt     time.Time `json:"updated_at"`
	ExpiresAt     time.Time `json:"expires_at"`
}

// VDReading 表示一筆高公局車輛偵測器（VD.xml + VDLive.xml）即時車流資料。
type VDReading struct {
	ID            string    `json:"id"`
	VDID          string    `json:"vd_id"`
	Lat           float64   `json:"lat"`
	Lon           float64   `json:"lon"`
	Bearing       string    `json:"bearing"`        // N / NE / E / SE / S / SW / W / NW
	RoadDirection string    `json:"road_direction"` // 道路方向
	BiDirectional bool      `json:"bi_directional"` // 0:單向, 1:雙向
	DetectionType int       `json:"detection_type"` // 1:主線, 2:匝道, 3:其他路段, 4:路口
	RoadName      string    `json:"road_name"`
	RoadClass     int       `json:"road_class"`
	LocationMile  string    `json:"location_mile"`
	SpeedMPS      float32   `json:"speed_mps"`   // 平均車速 (m/s)
	Occupancy     float32   `json:"occupancy"`   // 平均佔有率 (%)
	RoadClosed    bool      `json:"road_closed"` // Speed == -1（道路封閉）
	UpdatedAt     time.Time `json:"updated_at"`
	ExpiresAt     time.Time `json:"expires_at"`
}

// TrafficSnapshot 打包即時路況事件、CMS 看板與 VD 車流快照，供單幀匹配使用。
type TrafficSnapshot struct {
	Incidents []TrafficIncident
	CMS       []CMSMessage
	VD        []VDReading
}

// RoadPath 對應 liveMapDataSP.roadPath 結構（沿前方道路每 10m 一格，-10..200m 共 22 格，車體座標系）。
// x=車體縱向位置(m, +前), y=車體橫向位置(m, +左/-右, 同 modelV2), c=有號曲率(1/m, +左/-右), t=預估到達時間(s)。
type RoadPath struct {
	Valid bool      `json:"valid"`
	X     []float32 `json:"x"`
	Y     []float32 `json:"y"`
	C     []float32 `json:"c"`
	T     []float32 `json:"t"`
}

// LiveMapDataSP 對應 CandyPilot cereal 內沿用並擴充的 sunnypilot `liveMapDataSP` 結構。
type LiveMapDataSP struct {
	// --- 上游 sunnypilot 標準欄位 ---
	SpeedLimitValid         bool    `json:"speed_limit_valid"`
	SpeedLimit              float32 `json:"speed_limit"`                // m/s
	SpeedLimitAheadValid    bool    `json:"speed_limit_ahead_valid"`
	SpeedLimitAhead         float32 `json:"speed_limit_ahead"`          // m/s
	SpeedLimitAheadDistance float32 `json:"speed_limit_ahead_distance"` // m

	LastGPSLatitude           float64 `json:"last_gps_latitude"`
	LastGPSLongitude          float64 `json:"last_gps_longitude"`
	LastGPSSpeed              float32 `json:"last_gps_speed"`
	LastGPSBearingDeg         float32 `json:"last_gps_bearing_deg"`
	LastGPSAccuracy           float32 `json:"last_gps_accuracy"`
	LastGPSBearingAccuracyDeg float32 `json:"last_gps_bearing_accuracy_deg"`

	RoadName string `json:"roadName"`
	Ref      string `json:"ref"`
	DataType uint8  `json:"data_type"` // 0=default, 1=offline, 2=online

	// --- CandyPilot 擴充欄位 ---
	TrafficLightAheadValid    bool    `json:"traffic_light_ahead_valid"`
	TrafficLightAheadDistance float32 `json:"traffic_light_ahead_distance"` // m

	StopSignAheadValid    bool    `json:"stop_sign_ahead_valid"`
	StopSignAheadDistance float32 `json:"stop_sign_ahead_distance"` // m

	SpeedCameraAheadValid      bool    `json:"speed_camera_ahead_valid"`
	SpeedCameraAheadDistance   float32 `json:"speed_camera_ahead_distance"`    // m
	SpeedCameraAheadSpeedLimit float32 `json:"speed_camera_ahead_speed_limit"` // m/s
	SpeedCameraAheadType       string  `json:"speed_camera_ahead_type"`        // 固定測速 / 區間測速 / 科技執法 / 測速照相

	TrafficIncidentAheadValid       bool    `json:"traffic_incident_ahead_valid"`
	TrafficIncidentAheadDistance    float32 `json:"traffic_incident_ahead_distance"` // m
	TrafficIncidentAheadType        string  `json:"traffic_incident_ahead_type"`
	TrafficIncidentAheadDescription string  `json:"traffic_incident_ahead_description"`

	// --- 獨立 CMS 路況看板（對應 liveMapDataSP.cmsAhead） ---
	CMSValid    bool    `json:"cms_valid"`
	CMSDistance float32 `json:"cms_distance"` // m
	CMSType     string  `json:"cms_type"`     // 旅行時間 / 壅塞 / 事故 / 施工 / 停車 / 其他
	CMSText     string  `json:"cms_text"`     // 依 Priority 排序之看板文字

	// --- 獨立 VD 車流偵測（對應 liveMapDataSP.vdAhead；全系統統一讀 vdAhead.speedMps） ---
	VDValid      bool    `json:"vd_valid"`
	VDDistance   float32 `json:"vd_distance"`    // m
	VDSpeedMPS   float32 `json:"vd_speed_mps"`   // m/s
	VDOccupancy  float32 `json:"vd_occupancy"`   // %
	VDRoadClosed bool    `json:"vd_road_closed"` // Speed == -1

	// --- 前方道路幾何與曲率陣列（對應 liveMapDataSP.roadPath，每 10m 一格共 22 格：-10..200m） ---
	RoadPath RoadPath `json:"road_path"`

	// --- 道路重疊與內政部 DTM 地面高程觀測欄位 ---
	MapMatchAmbiguous bool    `json:"map_match_ambiguous,omitempty"` // 上下重疊且尚未區分出層級
	StackedRoads      uint8   `json:"stacked_roads,omitempty"`       // 上下重疊候選道路數（不含自身）
	AdjacentRoads     uint8   `json:"adjacent_roads,omitempty"`      // 同層相鄰平行道路數
	HeightAboveGnd    float32 `json:"height_above_ground,omitempty"` // GPS 海拔 − 內政部 DTM 地面高程 (m，未做平面偏差校正)
	HeightValid       bool    `json:"height_valid,omitempty"`        // 本幀是否具備有效 DTM 高度差

	// --- dp1.0_crazy 新增：動態 E2E（OSM）用的前方目標（internal/matcher/e2e_ahead.go） ---
	E2E E2EAhead `json:"e2e"`
}

// E2ETarget dp1.0_crazy 新增：前方一個號誌 / 平交道。
type E2ETarget struct {
	ID       int64   `json:"id"`   // 節點 ID（同一個號誌固定不變）
	Distance float32 `json:"d"`    // 沿路距離 (m)
	Kind     string  `json:"kind"` // signal / rail / junction（沒標號誌的路口）
}

// E2EAhead dp1.0_crazy 新增：Matched=false 表示這一幀沒比對到道路（和「前方沒有號誌」不同）。
type E2EAhead struct {
	Matched bool        `json:"matched"`
	Highway string      `json:"highway"`
	Targets []E2ETarget `json:"targets"`
	Camera  *E2ECamera  `json:"camera,omitempty"`
	Curves  []E2ECurve  `json:"curves,omitempty"`
}

// E2ECurve dp1.0_crazy 新增：前方一個急彎點（半徑 200 m 以內），近到遠。
type E2ECurve struct {
	Distance  float32 `json:"d"` // 沿路距離 (m)
	Curvature float32 `json:"k"` // 有號曲率 (1/m)，正 = 左彎
}

// E2ECamera dp1.0_crazy 新增：前方最近的測速點（speedCameraAhead 沒有 ID、區間長度和道路等級）。
type E2ECamera struct {
	ID       string  `json:"id"`
	Distance float32 `json:"d"`         // 沿路距離 (m)；區間測速 = 到起點
	LimitKph float32 `json:"limit"`     // 測速點速限；沒標時用道路實際標示的 maxspeed，都沒有 = 0
	SectionM float32 `json:"section_m"` // 區間測速長度，定點 = 0
	Fast     bool    `json:"fast"`      // 國道 / 快速道路
}

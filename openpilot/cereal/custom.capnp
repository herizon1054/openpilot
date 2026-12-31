using Cxx = import "/include/c++.capnp";
$Cxx.namespace("cereal");

@0xb526ba661d550a59;

# custom.capnp: a home for empty structs reserved for custom forks
# These structs are guaranteed to remain reserved and empty in mainline
# cereal, so use these if you want custom events in your fork.

# DO rename the structs
# DON'T change the identifier (e.g. @0x81c2f05a394cf4af)

struct ControlsStateExt @0x81c2f05a394cf4af {
  # dp - ALKA: two states, deliberately. alkaActive is "steering right now" and gates the
  # UI path drawing; alkaArmed is "the driver switched ALKA on" and is what soundd chimes
  # for. Chiming on active meant every stop light below dp_lat_alka_min_speed, and every
  # shift to reverse, played the enable/disable pair.
  alkaActive @0 :Bool;
  alkaArmed @1 :Bool;
}

struct CarStateExt @0xaedffd8f31e7b55d {
  # dp - ALKA: lkasOn state from carstate (mirrors panda's lkas_on)
  lkasOn @0 :Bool;
  # dp - Toyota auto brake hold currently holding (from carcontroller via card)
  autoBrakeHoldActive @1 :Bool;
}

struct ModelExt @0xf35cc4560bbf6ec2 {
  leftEdgeDetected @0 :Bool;
  rightEdgeDetected @1 :Bool;
}

struct DashyState @0xda96579883444c35 {
  # Pre-serialized JSON bytes for dashy UI
  # Aggregates all topics needed by dashy into single message
  json @0 :Data;
}

struct LiveGPS @0x80ae746ee2596b11 {
  # Position
  latitude @0 :Float64;                # degrees
  longitude @1 :Float64;               # degrees
  altitude @2 :Float64;                # meters (WGS84)

  # Motion
  speed @3 :Float32;                   # m/s (horizontal speed)
  bearingDeg @4 :Float32;              # degrees (heading)

  # Accuracy
  horizontalAccuracy @5 :Float32;      # meters
  verticalAccuracy @6 :Float32;        # meters

  # Status
  gpsOK @7 :Bool;                      # livePose valid + GPS fresh
  status @8 :Status;

  enum Status {
    uninitialized @0;    # no GPS data yet
    uncalibrated @1;     # has GPS but fusion not ready (raw passthrough)
    valid @2;            # fusion active with calibrated bearing
  }

  # Metadata
  unixTimestampMillis @9 :Int64;
  lastGpsTimestamp @10 :UInt64;        # logMonoTime of last GPS

  # livePose health (for debugging fusion issues)
  livePoseOk @11 :Bool;                # livePose valid and providing orientation/velocity
}

struct LongitudinalPlanExt @0xa5cd762cd951a455 {
  # dp - traffic stop（紅綠燈 / 停止標誌虛擬停止線），plannerd 每個 modelV2 發一次
  trafficStopState @0 :TrafficStopState;
  trafficStopBraking @1 :Bool;     # 停止線已交給 MPC（第三欄）
  trafficLight @2 :TrafficLight;   # 本幀模型軌跡判定（不是號誌辨識）
  obstacleM @3 :Float32;           # 給 MPC 的障礙物距離，-1 = 沒給
  stopDistM @4 :Float32;           # 不受閘門影響的停止線距離，-1 = 無
  reason @5 :Text;                 # 最近一次狀態變化原因（enter / green / gas / lead / entry_too_late ...）
  modelBig @6 :Bool;               # 本幀 modelV2.big
  aheadGrade @7 :Float32;          # 坡頂防護用的前方坡度
  enabled @8 :Bool;                # 功能開關且 op 縱向接合中
  opviewGate @9 :OpviewGate;       # 第三階段：最近一次進場判斷時 opview 路口先驗的結果
  opviewNodeM @10 :Float32;        # 對上的路口距離，-1 = 無
  osmE2e :group {                  # dp - 動態 E2E（OSM，comma 端）
    active @11 :Bool;              # 要求 E2E（號誌、測速照相、彎道任一個）
    targetM @12 :Float32;          # 到目標號誌 / 平交道 / 路口的距離（通過後為負），-1000 = 無
    enterM @13 :Float32;           # 目前車速的進入距離
    kind @14 :Text;                # signal / rail / junction
    reason @15 :Text;              # on / far / none / speed / stacked / no_map / gps / off
    camActive @16 :Bool;           # 測速照相要求 E2E
    camM @17 :Float32;             # 到測速點的距離，-1000 = 無（區間測速通過起點後為負）
    camLimitKph @18 :Float32;
    camReason @19 :Text;           # over / hold / section / far / under / none / passed / off
    camAlert @20 :Bool;            # 顯示「前方測速照相」警示（每支測速點一次）
    camOver @21 :Bool;             # 警示當下超過速限
    curveActive @22 :Bool;         # 彎道要求 E2E
    curveM @23 :Float32;           # 到最急迫的急彎點的距離（只剩維持時 = 維持到哪裡），-1000 = 無
    curveLatG @24 :Float32;        # 照目前車速過那個點的預估側向加速度 (g)，0 = 無
    curveReason @25 :Text;         # over / hold / far / under / none / off
  }

  enum OpviewGate {
    off @0;      # 開關關閉或車速 <= 40 km/h
    stale @1;    # opview 不在線（2 s 沒收到）-> 只靠模型
    match @2;    # opview 說前方有路口，距離對得上 -> 允許進場
    block @3;    # opview 在線但前方沒有對得上的路口 -> 不進場
  }

  enum TrafficStopState {
    cruise @0;
    stopping @1;
    stopped @2;
  }

  enum TrafficLight {
    off @0;
    red @1;
    green @2;
  }
}

struct CustomReserved6 @0xf98d843bfd7004a3 {
}

struct CustomReserved7 @0xb86e6369214c01c8 {
}

# dp - osm_mapd 輸出。ID、@115 和 @0-@13 與 Candy0707/openpilot Candy-OSM 相同，兩邊的 rlog 可以互看。
struct LiveMapDataSP @0xf416ec09499d9d19 {
  speedLimitValid @0 :Bool;
  speedLimit @1 :Float32;                  # 當前道路速限 (m/s)
  speedLimitAheadValid @2 :Bool;
  speedLimitAhead @3 :Float32;             # 下一個速限 (m/s)
  speedLimitAheadDistance @4 :Float32;     # 距離下一個速限之距離 (m)
  roadName @5 :Text;                       # 當前道路名稱
  ref @6 :Text;                            # 道路編號（如 國1、台61）
  roadPath @7 :RoadPath;
  stopSignAhead @8 :StopSignAhead;
  trafficLightAhead @9 :TrafficLightAhead;
  trafficIncidentAhead @10 :TrafficIncidentAhead;
  speedCameraAhead @11 :SpeedCameraAhead;
  cmsAhead @12 :CmsAhead;
  vdAhead @13 :VdAhead;
  e2eAhead @14 :E2eAhead;                  # dp1.0_crazy 新增（Candy-OSM 沒有）：動態 E2E（OSM）用

  struct RoadPath {
    valid @0 :Bool;
    x @1 :List(Float32);   # 車體縱向位置 (m，車頭為正，每 10m 取樣 0..200m 共 21 格)
    y @2 :List(Float32);   # 車體橫向位置 (m，左正右負，與 modelV2 同座標系)
    c @3 :List(Float32);   # 有號曲率 (1/m，左正右負；c[0] 即當前曲率)
    t @4 :List(Float32);   # 預估到達時間 (s；< 0.5 m/s 時以當前速限換算)
  }

  struct StopSignAhead {
    valid @0 :Bool;
    distance @1 :Float32;   # 前方最近停止牌距離 (m)
  }

  struct TrafficLightAhead {
    valid @0 :Bool;
    distance @1 :Float32;   # 前方最近紅綠燈距離 (m)
  }

  struct TrafficIncidentAhead {
    valid @0 :Bool;
    distance @1 :Float32;   # 前方最近即時路況事件距離 (m)
    type @2 :Text;          # 事件類別（如 事故/壅塞/施工/掉落物）
    description @3 :Text;
  }

  struct SpeedCameraAhead {
    valid @0 :Bool;
    distance @1 :Float32;
    speedLimit @2 :Float32;
    type @3 :Text;
  }

  struct CmsAhead {
    valid @0 :Bool;
    distance @1 :Float32;     # 前方距離 (m)
    type @2 :Text;            # 旅行時間 / 壅塞 / 事故 / 施工 / 停車 / 其他
    text @3 :Text;            # CMS 顯示文字（依 Priority 排序）
  }

  struct VdAhead {
    valid @0 :Bool;
    distance @1 :Float32;     # 前方距離 (m)
    speedMps @2 :Float32;     # 平均即時車速 (m/s)
    occupancy @3 :Float32;    # 平均佔有率 (%)
    roadClosed @4 :Bool;      # Speed == -1（道路封閉）
  }

  struct E2eAhead {
    matched @0 :Bool;                # 這一幀有比對到道路（false 和「前方沒有號誌」不同）
    ambiguous @1 :Bool;              # 上下重疊、分不出哪一層（targets 含每一層）
    adjacentRoads @2 :UInt8;         # 同層相鄰平行道路數
    highway @3 :Text;                # OSM 道路等級
    horizontalStd @4 :Float32;       # 這一幀定位的水平標準差 (m)
    fused @5 :Bool;                  # 定位是慣導融合解（false = GPS 原始值）
    targets @6 :List(Target);        # 前方 320 m 內的號誌 / 平交道 / 沒標號誌的路口，近到遠
    camera @7 :Camera;               # 前方最近的測速點（只有台灣資料有）
    curves @8 :List(CurvePoint);     # 前方 700 m 內的急彎點（半徑 200 m 以內），近到遠；ambiguous 時沒有
  }

  struct CurvePoint {
    distance @0 :Float32;            # 沿路距離 (m)
    curvature @1 :Float32;           # 有號曲率 (1/m)，正 = 左彎
  }

  struct Camera {
    id @0 :Text;                     # 空字串 = 沒有
    distance @1 :Float32;            # 沿路距離 (m)；區間測速 = 到起點
    limitKph @2 :Float32;            # 0 = 不知道
    sectionM @3 :Float32;            # 區間測速長度，定點 = 0
    fast @4 :Bool;                   # 國道 / 快速道路
  }

  struct Target {
    id @0 :Int64;                    # 節點 ID，同一個號誌固定不變
    distance @1 :Float32;            # 沿路距離 (m)
    kind @2 :Text;                   # signal / rail / junction（沒標號誌的路口）
  }
}

struct CustomReserved9 @0xa1680744031fdb2d {
}

struct CustomReserved10 @0xcb9fd56c7057593a {
}

# dp - GPS 慣導融合（gps_ins_fuser），欄位和 @137 與 Candy-OSM 相同
struct GpsLocationIns @0xc2243c65e0340384 {
  hasFix @0 :Bool;
  gpsOK @1 :Bool;
  fused @2 :Bool;
  latitude @3 :Float64;
  longitude @4 :Float64;
  altitude @5 :Float64;
  speed @6 :Float32;
  bearingDeg @7 :Float32;
  pitchDeg @8 :Float32;
  horizontalAccuracy @9 :Float32;
  verticalAccuracy @10 :Float32;
  bearingAccuracyDeg @11 :Float32;
  deltaAlt15s @12 :Float32;        # 過去 15 秒相對海拔變化 (m)，判別高架匝道
  roadGradePct @13 :Float32;       # 估計道路坡度 (%)
  gpsDropoutSec @14 :Float32;      # 距離上次有效 GPS 的斷訊秒數
  gpsLatencySec @15 :Float32;      # 線上學習到的接收器延遲 (s)
  wheelSpeedScale @16 :Float32;    # 線上學習到的輪速比例因子 s_v
  wheelSpeedOffset @17 :Float32;   # 線上學習到的輪速常數偏移 b_v (m/s)
  positionError @18 :Float32;      # 最新一次 GPS 與慣導預測之間的實際 2D 誤差距離 (m)，無資料時為 -1
}

struct CustomReserved12 @0x9ccdc8676701b412 {
}

struct CustomReserved13 @0xcd96dafb67a082d0 {
}

struct CustomReserved14 @0xb057204d7deadf3f {
}

struct CustomReserved15 @0xbd443b539493bc68 {
}

struct CustomReserved16 @0xfc6241ed8877b611 {
}

struct CustomReserved17 @0xa30662f84033036c {
}

struct CustomReserved18 @0xc86a3d38d13eb3ef {
}

struct CustomReserved19 @0xa4f1eb3323f5f582 {
}

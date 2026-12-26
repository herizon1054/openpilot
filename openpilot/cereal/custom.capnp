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

# dp - NVIDIA Alpamayo's plan (selfdrive/alpamayo), logged whether it drives or not
struct AlpamayoPlan @0xf98d843bfd7004a3 {
  queryMonoTime @0 :UInt64;   # exposure of the newest camera frame
  readyMonoTime @1 :UInt64;
  slotDeadline @2 :UInt64;
  # future positions in forward/left metres and yaw in left-positive radians, every 100 ms
  x @3 :List(Float32);
  y @4 :List(Float32);
  yaw @5 :List(Float32);
  reasoning @6 :Text;
}

struct CustomReserved7 @0xb86e6369214c01c8 {
}

struct CustomReserved8 @0xf416ec09499d9d19 {
}

struct CustomReserved9 @0xa1680744031fdb2d {
}

struct CustomReserved10 @0xcb9fd56c7057593a {
}

struct CustomReserved11 @0xc2243c65e0340384 {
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

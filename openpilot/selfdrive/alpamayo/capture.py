"""Read-only VisionIPC and service capture. Importing opens no connections."""
import threading
import time

import numpy as np

from openpilot.selfdrive.alpamayo.frontend import Frame, STATE_LIMITS, finite_state

CP_FIELDS = ('rotationalInertiaPerMass', 'wheelbase', 'centerToFront',
             'tireStiffnessFrontPerMass', 'tireStiffnessRearPerMass', 'steerRatio')

# dp - 1928x1208: comma three and 3X (AR0231, OX03C10); 1344x760: comma four and 3X (OS04C10)
CAMERA_SIZES = ((1928, 1208), (1344, 760))
CAMERA_STATES = ('narrowRoadCameraState', 'wideRoadCameraState')
DEVICE_SERVICES = ('deviceState', *CAMERA_STATES)


def copy_vision_buffer(camera, client, buf, clock=time.monotonic_ns):
  received = clock()
  width, height, stride, uv_offset = int(buf.width), int(buf.height), int(buf.stride), int(buf.uv_offset)
  # dp - the worker's lens geometry was made for this session's camera (geometry_for_sensor)
  if (width, height) not in CAMERA_SIZES or stride < width or uv_offset < height*stride:
    raise ValueError(f'No Alpamayo camera geometry for {width}x{height}')
  raw = np.frombuffer(buf.data, dtype=np.uint8)
  if len(raw) < uv_offset+(height//2-1)*stride+width:
    raise ValueError('Truncated VisionIPC NV12 buffer')
  y = np.ndarray((height, width), np.uint8, buffer=raw, strides=(stride, 1))
  uv = np.ndarray((height//2, width), np.uint8, buffer=raw, offset=uv_offset, strides=(stride, 1))
  packed = np.concatenate((y, uv))
  packed.flags.writeable = False
  return Frame(camera, int(client.frame_id), int(client.timestamp_sof), int(client.timestamp_eof), received, clock(), packed, 'nv12')


def state_value(kind, msg):
  if kind == 'carState':
    return {k: float(getattr(msg, k)) for k in ('vEgo', 'steeringAngleDeg', 'aEgo')}, True
  if kind == 'carParams':
    return {k: float(getattr(msg, k)) for k in CP_FIELDS}, True
  if kind == 'vehicleParameters':
    return {k: float(getattr(msg, k)) for k in ('stiffnessFactor', 'steerRatio', 'angleOffsetDeg', 'roll')}, bool(msg.valid and msg.sensorValid)
  if kind == 'extrinsicsCalibration':
    return {k: list(getattr(msg, k)) for k in ('rpyCalib', 'wideFromDeviceEuler')}, str(msg.calStatus) == 'calibrated'
  if kind == 'deviceMotion':
    value = [[float(getattr(msg.orientationNED, a)) for a in 'xyz'], [float(getattr(msg.velocityDevice, a)) for a in 'xyz']]
    return value, bool(msg.inputsOK and msg.sensorsOK and msg.posenetOK and msg.orientationNED.valid and msg.velocityDevice.valid and msg.timestamp > 0)
  if kind == 'navInstruction':
    value = {k: str(getattr(msg, k)) for k in ('maneuverPrimaryText', 'maneuverSecondaryText', 'maneuverType', 'maneuverModifier')}
    return dict(value, maneuverDistance=float(msg.maneuverDistance)), True
  if kind == 'modelV2':
    value = msg.to_dict()
    value.pop('rawPredictions', None)  # Optional binary debug output is not part of the comparison.
    return value, True
  raise ValueError(kind)


class SmallModelOutput:
  """A received modelV2 event, converted to a dict only when it matches a query frame.

  Converting and checking every 20 Hz modelV2 took about 6.6 ms on a little core and held the GIL,
  delaying frame copies and slot selection. Only about 3% of slots find their matched output.
  """
  __slots__ = ('frame_id', 'eof_ns', 'raw')

  def __init__(self, raw, msg):
    self.frame_id, self.eof_ns, self.raw = int(msg.frameId), int(msg.timestampEof), raw

  def decode(self):
    """The recorded dict, or None when it is not finite JSON (the row is then invalid)."""
    from openpilot.cereal import messaging
    value, _ = state_value('modelV2', messaging.log_from_bytes(self.raw).modelV2)
    try:
      return finite_state(value)
    except (ValueError, TypeError):
      return None  # An oversized or non-JSON audit row must not terminate the camera supervisor.


class NativeProducer:
  def __init__(self, store):
    self.store = store
    self.stop = threading.Event()
    self.live_inputs = threading.Event()
    self.threads = []
    self.error = self.health = self.sensor = None

  def guarded(self, work, *args):
    try:
      work(*args)
    except Exception as exc:
      self.error = exc
      self.stop.set()

  def camera(self, camera, stream):
    from msgq.visionipc import VisionIpcClient
    while not self.stop.is_set():
      # camerad restarts with every ignition cycle; a warm supervisor reconnects after frames stop.
      client = VisionIpcClient('camerad', stream, True)
      while not self.stop.is_set() and not client.connect(False):
        self.stop.wait(.1)
      last = time.monotonic()
      while not self.stop.is_set() and time.monotonic()-last < 2.:
        buf = client.recv(100)
        if buf is not None:
          last = time.monotonic()
          self.store.add_frame(copy_vision_buffer(camera, client, buf))

  def states(self):
    from openpilot.cereal import messaging
    # carParams is infrequent. Retain it through warmup without buffering live model and motion history.
    socks = {'carParams': messaging.sub_sock('carParams')}
    while not self.stop.is_set():
      if self.live_inputs.is_set() and 'modelV2' not in socks:
        # Drain every queued message once live: motion history needs consecutive samples.
        socks.update({kind: messaging.sub_sock(kind) for kind in (*STATE_LIMITS, 'modelV2') if kind != 'carParams'})
      for kind, sock in socks.items():
        raws = messaging.drain_sock_raw(sock)
        received = time.monotonic_ns()  # after the drain: no message is stamped later than its receipt
        for raw in raws:
          event = messaging.log_from_bytes(raw)
          msg = getattr(event, kind)
          value, valid = (SmallModelOutput(raw, msg), True) if kind == 'modelV2' else state_value(kind, msg)
          stamp = int(msg.timestamp) if kind == 'deviceMotion' and msg.timestamp > 0 else int(event.logMonoTime)
          # state_value constructs detached Python values. The store can keep them without copying the full modelV2 again.
          self.store.add_state(kind, stamp, received, value, bool(event.valid and valid), owned=True)
      self.stop.wait(.005 if self.live_inputs.is_set() else .05)

  def monitor_health(self):
    from openpilot.cereal import messaging
    sm = messaging.SubMaster(['modelV2', *DEVICE_SERVICES])
    while not self.stop.is_set():
      sm.update(100)
      health = health_snapshot(sm, time.monotonic_ns(), self.sensor)
      if self.sensor is None and health['device_issue'] is None:
        self.sensor = health['sensor']  # both cameras report it, and it cannot change during a drive
      self.health = health

  def _start_thread(self, work, *args):
    thread = threading.Thread(target=self.guarded, args=(work, *args), daemon=True)
    self.threads.append(thread)
    thread.start()

  def start_states(self):
    self._start_thread(self.monitor_health)
    self._start_thread(self.states)

  def start_cameras(self):
    from openpilot.cereal.visionipc import VisionStreamType
    self.live_inputs.set()
    self._start_thread(self.camera, 1, VisionStreamType.VISION_STREAM_WIDE_ROAD)
    self._start_thread(self.camera, 6, VisionStreamType.VISION_STREAM_NARROW_ROAD)

  def close(self):
    self.stop.set()
    for thread in self.threads:
      thread.join(timeout=.5)


# dp - the names of this openpilot's ThermalStatus below the one that stops the drive
THERMAL_OK = ('ok',)


def health_snapshot(sm, now, sensor=None):
  issue = None
  for service in DEVICE_SERVICES:
    if not sm.alive[service] or not sm.valid[service]:
      issue = service + (' missing or stale' if not sm.alive[service] else ' invalid')
      break
  if issue is None:
    device = sm['deviceState']
    if str(device.thermalStatus) not in THERMAL_OK:
      issue = f'deviceState thermalStatus={device.thermalStatus}'
    elif sensor is not None and any(str(sm[service].sensor) != sensor for service in CAMERA_STATES):
      issue = f'camera sensor is not {sensor}'
  return {'time_ns': now, 'device_issue': issue, 'sensor': str(sm[CAMERA_STATES[0]].sensor), 'cadence_issue': next(
            (s + ' frequency out of range' for s in DEVICE_SERVICES if not sm.freq_ok[s]), None),
          'model_alive': sm.alive['modelV2'] and sm.valid['modelV2'], 'model_ns': sm.logMonoTime['modelV2']}


def device_issue(health, now):
  if health is None or not 0 <= now - health['time_ns'] < 500_000_000:
    return 'health monitor missing or stale'
  return health['device_issue']

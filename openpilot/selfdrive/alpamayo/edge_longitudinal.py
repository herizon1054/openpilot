"""Learned longitudinal residual for the C4 dual-camera R2 experiment."""
import numpy as np

MEAN = 0.02902694707164455
STD = 0.6810426736454882
PARAMETERS = 3


def model_input(actions, xyz, speed):
  """Use the current model plan and past poses only. Times are in seconds, acceleration in m/s²."""
  if actions.shape != (64, 2) or xyz.shape != (20, 3) or not np.isfinite(speed):
    raise ValueError('Invalid C4 R2 trajectory input')
  a = actions[:, 0] * STD + MEAN
  speeds = np.linalg.norm(np.diff(xyz[-16:], axis=0), axis=1) * 10
  history = (speeds[-3:].mean() - speeds[-8:-5].mean()) * 2
  longer = (speeds[-3:].mean() - speeds[:3].mean()) / 1.2
  # Require both a stationary history and a weak launch forecast to suppress creep.
  stationary = np.clip((0.12 - max(abs(speed), speeds[-10:].max())) / 0.09, 0, 1)
  hold = stationary * np.clip((0.4 - a[:20].max()) / 0.2, 0, 1)
  cruise = np.clip((speed - 21) * 0.5, 0, 1)
  # Restrict the learned correction to the supervised horizon with a smooth entry and exit.
  t = (np.arange(64, dtype=np.float32) + 0.5) * 0.1
  taper = np.clip(np.minimum(t * 2, (2.0 - t) * 1.5), 0, 1)
  context = [hold, cruise, np.clip(history, -1, 1), np.clip(history - longer, -0.5, 0.5), a[12:16].mean()]
  data = np.concatenate((actions[:, 0], taper, context)).astype(np.float32)
  if not np.isfinite(data).all() or not np.isfinite(actions).all() or not np.isfinite(xyz).all():
    raise ValueError('Non-finite C4 R2 trajectory input')
  return data


def longitudinal(x, weights):
  """Shared Torch training and tinygrad deployment graph. Output is normalized acceleration."""
  raw, taper = x[..., :64], x[..., 64:128]
  hold, cruise, history, change, late = (x[..., i:i+1] for i in range(128, 133))
  damping, rising, falling = (weights[..., i:i+1] for i in range(PARAMETERS))
  a = raw * STD + MEAN
  positive = a.clip(0., 1.)
  correction = rising * change.clip(0., 0.5) + falling * change.clip(-0.5, 0.)
  # Preserve braking and the sign of acceleration. Do not add acceleration during forecast deceleration.
  up = (late * 8.).clip(0., 1.) * ((history + 0.1) * 5.).clip(0., 1.)
  highway = correction.clip(-0.08, 0.) + correction.clip(0., 0.08) * up
  delta = cruise * (positive * 6.).clip(0., 1.) * highway - hold * (positive * damping).clip(0., 0.10)
  return raw + taper * delta * (1. / STD)


def program(out, x, weights, *, binary):
  from tinygrad import dtypes
  from tinygrad.uop.ops import KernelInfo, Ops, UOp
  if any(buf.dtype != dtypes.float32 or buf.numel() != size for buf, size in ((out, 64), (x, 133), (weights, PARAMETERS))):
    raise ValueError('Invalid C4 longitudinal kernel buffers')
  # The compiler emits four outputs per lane with arguments (out, x, weights).
  sink = UOp.sink(out[0].store(x[0].load() + weights[0].load()), UOp.special(1, 'gidx0'), UOp.special(16, 'lidx0'),
                  arg=KernelInfo(name='edge_c4_r2_longitudinal'))
  return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple(sink.toposort())),
                               UOp(Ops.SOURCE, arg='edge_longitudinal.longitudinal'), UOp(Ops.BINARY, arg=binary)))


def native(x, weights, binary):
  from functools import partial
  from tinygrad import Tensor, dtypes
  out = Tensor.empty(64, device=x.device, dtype=dtypes.float32)
  return Tensor.custom_kernel(out, x, weights, fxn=partial(program, binary=binary))[0].realize()


def action_space(runtime, coefficients, binary):
  from alpamayo2_edge.action_space import UnicycleAccelCurvatureCourseActionSpace
  from tinygrad import dtypes
  from openpilot.selfdrive.alpamayo.selected.transport import download, upload
  params = np.frombuffer(coefficients, dtype='<f4').copy()
  if params.shape != (PARAMETERS,) or not np.isfinite(params).all() or not 0 <= params[0] <= 0.9:
    raise ValueError('Invalid C4 longitudinal parameters')
  weights = upload(params, dtypes.float32)
  if download(weights).tobytes() != coefficients:
    raise ValueError('C4 longitudinal parameter readback mismatch')

  class RefinedSpace(UnicycleAccelCurvatureCourseActionSpace):
    def action_to_traj(self, action, traj_history_xyz, traj_history_rot, t0_states=None):
      if t0_states is None or action.shape != (1, 64, 2) or traj_history_xyz.shape != (1, 20, 3):
        raise ValueError('Expected a single C4 trajectory with motion history')
      raw = action[0].numpy()
      inputs = model_input(raw, traj_history_xyz[0].numpy(), t0_states['v'].item())
      refined = download(native(upload(inputs, dtypes.float32), weights, binary))
      check_output(inputs, refined)
      result = action.clone()
      result[0, :, 0].numpy()[:] = refined
      return super().action_to_traj(result, traj_history_xyz, traj_history_rot, t0_states=t0_states)

  config = dict(runtime.adapter.config.expert_config.action_space_cfg)
  config.pop('_target_')
  if config['accel_mean'] != MEAN or config['accel_std'] != STD or config['dt'] != 0.1:
    raise ValueError('Unexpected Alpamayo action scaling')
  return RefinedSpace(**config)


def check_output(inputs, result):
  if result.shape != (64,) or not np.isfinite(result).all():
    raise ValueError('Invalid C4 longitudinal result')
  before = inputs[:64] * STD + MEAN
  delta = (result - inputs[:64]) * STD
  cap = inputs[64:128] * (inputs[128] * 0.10 + inputs[129] * 0.08)
  if (np.any(np.abs(delta) > cap + 1e-6) or np.any(delta[before <= 0] != 0)
      or np.any((before >= 0) & (before + delta < -1e-6)) or (inputs[128] > 0 and np.any(delta > 0))):
    raise ValueError('C4 longitudinal correction exceeded its bounds')

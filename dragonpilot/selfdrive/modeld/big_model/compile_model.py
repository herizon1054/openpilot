#!/usr/bin/env python3
"""
dp - compile a big driving model's ONNX on this device, into the artifact selfdrive/modeld loads.

Two kinds of downloads: comma's ONNX, compiled here, and sunnypilot's plain files (plain_model.py), whose GPU programs are
already built. Those are put into the same artifact, and have to reproduce the reference frame in the file.

For an ONNX: same steps and same output as tinygrad's examples/openpilot/compile_onnx.py, which comma builds its own models with, plus:
 - models from before September 2026 get the new interface. Their ONNX takes the image, desire and feature history as
   inputs and modeld used to keep it; here that history becomes state_* inputs with next_* outputs, as in comma's newer
   models, so modeld runs both kinds alike. The sampling is sunnypilot's (modeld_v2/stock_dependencies.py, MIT).
 - a model with an input this branch does not feed is refused, before anything is compiled.

The camera warp is not part of it: modeld warps on the comma's own GPU and only the warped images go to the eGPU, see
selfdrive/modeld/modeld.py. So an artifact fits every camera: 1928x1208 (comma three, 3X) and 1344x760 (comma four, 3X).

  compile_model.py model.onnx|model.plain model.pkl [--input-values '{"behavior_cond": 1.0}']

Run by big_modeld with the environment of compile_env.py.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

NATIVE_INPUTS = {"new_img", "desire", "traffic_convention", "action_t"}
LEGACY_INPUTS = {"img", "big_img", "desire_pulse", "traffic_convention", "action_t", "features_buffer"}
FRAME_SKIP = 4  # 20 Hz model runs, 5 Hz history
DESIRE_LEN = 8


class Unsupported(ValueError):
  pass


def stage(name: str) -> None:
  print(f"STAGE {name}", flush=True)


def classify(inputs: dict[str, tuple], output_names, input_values: dict) -> str:
  """'native' or 'legacy'; Unsupported names what modeld cannot feed."""
  names = set(inputs)
  if "new_img" in names:
    states = {n for n in names if f"next_{n}" in output_names}
    missing, unknown = NATIVE_INPUTS - names, names - NATIVE_INPUTS - states - set(input_values)
    if missing or unknown:
      raise Unsupported(f"this branch cannot run the model: missing inputs {sorted(missing)}, unknown inputs {sorted(unknown)}")
    if tuple(inputs["new_img"]) != (2, 6, 128, 256):
      raise Unsupported(f"this branch cannot run the model: image input {inputs['new_img']}")
    return "native"
  if names != LEGACY_INPUTS:
    raise Unsupported(f"this branch cannot run the model: inputs {sorted(names)}")
  img, desire, feat = inputs["img"], inputs["desire_pulse"], inputs["features_buffer"]
  # past features only, one less than the desire history: the model appends the current frame's own
  if tuple(img) != (1, 12, 128, 256) or tuple(inputs["big_img"]) != tuple(img) or desire[2] != DESIRE_LEN or desire[1] != feat[1] + 1:
    raise Unsupported(f"this branch cannot run the model: image {img}, desire {desire}, features {feat}")
  return "legacy"


def legacy_interface(runner, input_shapes: dict, hidden_state: slice):
  """The legacy ONNX as a function with the native interface: (input specs, forward)."""
  from tinygrad import Tensor, dtypes
  n_desire, n_feat = input_shapes["desire_pulse"][1], input_shapes["features_buffer"][1]
  feat_dim = math.prod(input_shapes["features_buffer"][2:])
  h, w = input_shapes["img"][2:]
  shapes = {
    "new_img": ((2, 6, h, w), dtypes.uint8),
    "desire": ((DESIRE_LEN,), dtypes.float32),
    "traffic_convention": (tuple(input_shapes["traffic_convention"]), dtypes.float32),
    "action_t": (tuple(input_shapes["action_t"]), dtypes.float32),
    "state_img_q": ((2, FRAME_SKIP + 1, 6, h, w), dtypes.uint8),
    "state_desire_q": ((FRAME_SKIP * n_desire, 1, DESIRE_LEN), dtypes.float32),
    "state_feat_q": ((FRAME_SKIP * n_feat, 1, feat_dim), dtypes.float32),
  }

  def forward(inputs):
    img_q = inputs["state_img_q"][:, 1:].cat(inputs["new_img"].unsqueeze(1), dim=1).contiguous()
    desire_q = inputs["state_desire_q"][1:].cat(inputs["desire"].reshape(1, 1, DESIRE_LEN), dim=0).contiguous()
    feat_q = inputs["state_feat_q"]  # ends with the previous frame's feature
    images = img_q[:, ::FRAME_SKIP].reshape(2, 1, -1, h, w).contiguous()  # the previous image 200 ms back, and the new one
    values = {
      "img": images[0],
      "big_img": images[1],
      "desire_pulse": desire_q.reshape(n_desire, FRAME_SKIP, 1, DESIRE_LEN).max(1).reshape(1, n_desire, DESIRE_LEN),
      "traffic_convention": inputs["traffic_convention"],
      "action_t": inputs["action_t"],
      "features_buffer": feat_q[::FRAME_SKIP].contiguous().reshape(input_shapes["features_buffer"]),
    }
    values = {k: v.cast(runner.graph_inputs[k].dtype) for k, v in values.items()}
    out: Tensor = next(iter(runner(values).values())).cast(dtypes.float32)
    return {
      "outputs": out,
      "next_state_img_q": img_q,
      "next_state_desire_q": desire_q,
      "next_state_feat_q": feat_q[1:].cat(out[:, hidden_state].reshape(1, 1, feat_dim), dim=0),
    }
  return shapes, forward


def compile_onnx(onnx: str, output: str, input_values: dict, benchmark_runs: int) -> None:
  import base64
  import pickle
  from examples.openpilot.compile_onnx import onnx_metadata
  from examples.openpilot.helpers import allocate_inputs, benchmark, dump_pickle, load_pickle
  from tinygrad import Context, Device, Tensor, TinyJit
  from tinygrad.codegen.compile import lower_and_compile
  from tinygrad.dtype import _to_np_dtype
  from tinygrad.helpers import DEBUG
  from tinygrad.nn.onnx import OnnxRunner

  stage("load")
  properties, onnx_outputs = onnx_metadata(onnx)
  if "output_slices" not in properties:
    raise Unsupported("this branch cannot run the model: no output_slices")
  runner = OnnxRunner(onnx)
  graph_shapes = {k: tuple(v.shape) for k, v in runner.graph_inputs.items()}
  kind = classify(graph_shapes, onnx_outputs, input_values)
  if kind == "native":
    inputs_dtypes = {k: v.dtype for k, v in runner.graph_inputs.items()}
    shapes, forward, output_shapes = {k: (s, inputs_dtypes[k]) for k, s in graph_shapes.items()}, runner, dict(onnx_outputs)
  else:
    hidden_state = pickle.loads(base64.b64decode(properties["output_slices"]))["hidden_state"]
    shapes, forward = legacy_interface(runner, graph_shapes, hidden_state)
    output_shapes = {"outputs": next(iter(onnx_outputs.values()))} | {f"next_{k}": s for k, (s, _) in shapes.items() if k.startswith("state_")}
  print(f"{kind} model, inputs {shapes}", flush=True)

  metadata = {"metadata": properties, "input_shapes": {k: s for k, (s, _) in shapes.items()}, "output_shapes": output_shapes}
  input_specs = {k: (s, np.dtype(_to_np_dtype(t)).name, Device.DEFAULT) for k, (s, t) in shapes.items()}

  def make_inputs(seed: int):
    rng = np.random.default_rng(seed)

    def initialize(arrays):
      for value in arrays.values():
        value[...] = rng.integers(0, 256, value.shape, dtype=np.uint8) if value.dtype == np.uint8 else rng.standard_normal(value.shape)
    return allocate_inputs(input_specs, initialize) | {"output_buffers": allocate_inputs(output_specs)}

  outputs = forward(allocate_inputs(input_specs))
  output_specs = {k: (tuple(v.shape), np.dtype(_to_np_dtype(v.dtype)).name, Device.DEFAULT) for k, v in outputs.items()}
  del outputs

  @TinyJit(prune=True)
  def run(output_buffers, **inputs):
    result = forward({k: v.to(Device.DEFAULT) for k, v in inputs.items()})
    Tensor.realize(*(output_buffers[k].assign(v) for k, v in result.items()))

  stage("compile")
  with Context(DEBUG=max(DEBUG.value, 1)):
    expected = benchmark(run, **(inputs := make_inputs(42)))
  stage("capture")
  for _ in range(2):
    np.testing.assert_equal(benchmark(run, **inputs), expected)
  if not all(np.isfinite(e).all() for e in expected if e.dtype.kind == "f"):
    raise RuntimeError("the compiled model's output is not finite")
  other = benchmark(run, **make_inputs(43))
  if all(np.array_equal(a, b) for a, b in zip(other, expected, strict=True)):
    raise RuntimeError("the compiled model ignores its inputs")
  times: list[float] = []
  for _ in range(benchmark_runs):
    np.testing.assert_equal(benchmark(run, cb=lambda t: times.append(t * 1e3), **inputs), expected)
  if times:
    print(f"TIME {np.median(times):.1f}", flush=True)

  stage("save")
  dump_pickle({"metadata": metadata, "run": run, "input_specs": input_specs, "output_specs": output_specs}, output)

  # the file as modeld will load it has to give the same answer
  stage("verify")
  loaded = load_pickle(output, out_of_band=True)
  loaded["run"].captured._linear = lower_and_compile(loaded["run"].captured._linear)
  np.testing.assert_equal(benchmark(loaded["run"], **make_inputs(42)), expected)
  _sync(output)
  stage("done")


def convert_plain(source: str, output: str, input_values: dict, benchmark_runs: int) -> None:
  from examples.openpilot.helpers import benchmark, dump_pickle, load_pickle
  from tinygrad import Device, Tensor
  from tinygrad.codegen.compile import lower_and_compile
  from dragonpilot.selfdrive.modeld.big_model import plain_model

  stage("load")
  header, blob, extras = plain_model.read(source)
  shapes = {k: tuple(shape) for k, (shape, _, _) in extras["input_specs"].items()}
  if classify(shapes, set(extras["output_specs"]), input_values) != "native":
    raise Unsupported("this branch cannot run the model: an old model as a compiled file")
  arch = getattr(Device.default, "arch", "")
  if wrong := {c["target"].get("arch") for c in header["calls"] if c["kind"] == "program"} - {arch}:
    raise Unsupported(f"the model is compiled for {', '.join(sorted(map(str, wrong)))}, this eGPU is {arch or Device.DEFAULT}")
  input_specs = {k: (shape, dtype, Device.DEFAULT) for k, (shape, dtype, _) in extras["input_specs"].items()}
  output_specs = {k: (shape, dtype, Device.DEFAULT) for k, (shape, dtype, _) in extras["output_specs"].items()}
  arrays, reference = plain_model.reference(header, blob)

  def make_inputs(change: bool = False) -> dict:
    values = {k: np.zeros_like(v) if change and k == "new_img" else v for k, v in arrays.items() if k != "output_buffers"}
    return {k: Tensor(v, device=Device.DEFAULT).realize() for k, v in values.items()} | \
           {"output_buffers": {k: Tensor(v, device=Device.DEFAULT).realize() for k, v in arrays["output_buffers"].items()}}

  stage("compile")
  run = plain_model.build(header, blob, inputs := make_inputs())
  expected = benchmark(run, **inputs)
  for got, want in zip(expected, reference, strict=True):
    np.testing.assert_allclose(got, want, rtol=plain_model.TOLERANCE, atol=plain_model.TOLERANCE, err_msg="the reference frame differs")
  if np.array_equal(benchmark(run, **make_inputs(change=True))[0], expected[0]):
    raise RuntimeError("the model ignores its inputs")
  times: list[float] = []
  for _ in range(max(1, benchmark_runs)):
    np.testing.assert_equal(benchmark(run, cb=lambda t: times.append(t * 1e3), **inputs), expected)
  print(f"TIME {np.median(times):.1f}", flush=True)

  stage("save")
  dump_pickle({"metadata": extras["metadata"], "run": run, "input_specs": input_specs, "output_specs": output_specs}, output)

  stage("verify")
  del run
  loaded = load_pickle(output, out_of_band=True)
  loaded["run"].captured._linear = lower_and_compile(loaded["run"].captured._linear)
  np.testing.assert_equal(benchmark(loaded["run"], **make_inputs()), expected)
  _sync(output)
  stage("done")


def _sync(path: str) -> None:
  fd = os.open(path, os.O_RDONLY)
  try:
    os.fsync(fd)
  finally:
    os.close(fd)


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("source")
  parser.add_argument("output")
  parser.add_argument("--input-values", type=json.loads, default={})
  parser.add_argument("--benchmark-runs", type=int, default=10)
  args = parser.parse_args()
  if os.path.isfile("/TICI") and (os.cpu_count() or 0) >= 8:
    try:
      os.sched_setaffinity(0, {7})  # AGNOS keeps core 7 free of everything else, so the UI and Wi-Fi stay responsive (as zoompilot)
    except OSError:
      pass
  try:
    from dragonpilot.selfdrive.modeld.big_model import egpu, plain_model
    egpu.patch_fetch_fw()
    if plain_model.is_plain(args.source):
      convert_plain(args.source, args.output, args.input_values, args.benchmark_runs)
    else:
      compile_onnx(args.source, args.output, args.input_values, args.benchmark_runs)
  except Unsupported as e:
    print(f"ERROR {e}", flush=True)
    return 3
  return 0


if __name__ == "__main__":
  sys.exit(main())

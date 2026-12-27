"""
dp - turns sunnypilot's plain model file into the pickle this branch's modeld loads.

Some comma models are only published compiled, without their ONNX, for a tinygrad this branch does not have. sunnypilot
republishes them as "plain" files: the GPU programs, the weights, the order of the calls, and one reference frame with its
answer. Nothing in it is tied to a tinygrad version, so the calls are rebuilt with this branch's tinygrad.

The format and its reader are sunnypilot's (openpilot/sunnypilot/modeld_v2/helpers.py, MIT License, Copyright (c) 2021-,
Haibin Wen, sunnypilot, and a number of other contributors). dp - only what a single-part driving model needs, building the
jit as this tinygrad's TinyJit does.
"""
import builtins
import dataclasses
import io
import json
import math
import mmap
import pickle
import re
import struct

import numpy as np

MAGIC = b"SPTGPLN1"
ALIGNMENT = 256
METADATA_TYPES = ("slice", "tuple", "list", "dict", "set", "frozenset", "complex")
TOLERANCE = 1e-3  # sunnypilot's: the reference frame was computed by the same programs


class PlainFormatError(ValueError):
  pass


class _MetadataUnpickler(pickle.Unpickler):
  def find_class(self, module, name):
    if module == "builtins" and name in METADATA_TYPES:
      return getattr(builtins, name)
    raise pickle.UnpicklingError(f"{module}.{name} is not allowed in model metadata")


def is_plain(path) -> bool:
  with open(path, "rb") as f:
    return f.read(len(MAGIC)) == MAGIC


def read(path) -> tuple[dict, memoryview, dict]:
  """The model part's header, its bytes, and the metadata."""
  with open(path, "rb") as f:
    data = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
  if bytes(data[:len(MAGIC)]) != MAGIC:
    raise PlainFormatError("not a plain model")
  start = len(MAGIC) + 8 + struct.unpack_from("<Q", data, len(MAGIC))[0]
  header, blob = json.loads(bytes(data[len(MAGIC) + 8:start])), data[start + -start % ALIGNMENT:]
  parts = {str(e["key"]): (e["header"], blob[slice(*e["blob"])]) for e in header["parts"]}
  if "run" not in parts:
    raise PlainFormatError("no model in the file")
  extras = _MetadataUnpickler(io.BytesIO(bytes(blob[slice(*header["extras"])]))).load()
  return *parts["run"], extras


def _dtype(text: str):
  from tinygrad.dtype import DType, dtypes
  match = re.fullmatch(r"dtypes\.([a-z][a-z0-9]*)", text)
  dtype = getattr(dtypes, match[1], None) if match else None
  if not isinstance(dtype, DType):
    raise PlainFormatError(f"unknown dtype {text!r}")
  return dtype


def _program(call: dict, lib: bytes):
  from tinygrad.helpers import Target
  from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp
  params = []
  for name, slot, dtype, shape in call["signature"]:
    param = UOp.param(call["globals"][slot], _dtype(dtype), math.prod(shape))
    params.append(param.replace(arg=dataclasses.replace(param.arg, name=name)))
  info = ProgramInfo(global_size=tuple(call["global_size"]), local_size=tuple(call["local_size"]), params=tuple(params), globals=tuple(call["globals"]),
                     outs=tuple(call["outs"]), ins=tuple(call["ins"]), target=Target(**call["target"]))
  return UOp(Ops.PROGRAM, src=(UOp(Ops.SINK, arg=KernelInfo(name=call["name"])), UOp(Ops.LINEAR, src=tuple(params)), UOp(Ops.SOURCE, arg=""),
                               UOp(Ops.BINARY, arg=lib)), arg=info)


def reference(header: dict, blob: memoryview) -> tuple[dict, list[np.ndarray]]:
  """The frame stored with the model, as arrays, and its answer."""
  def array(stored):
    return np.frombuffer(blob[slice(*stored["data"])], dtype=np.dtype(stored["dtype"])).reshape(stored["shape"]).copy()
  check = header.get("check")
  if not check or check.get("output_container") != "output_buffers":
    raise PlainFormatError("the file has no reference frame")
  inputs: dict = {"output_buffers": {}}
  for path, stored, _ in check["inputs"]:
    (inputs if len(path) == 1 else inputs[path[0]])[path[-1]] = array(stored)
  return inputs, [array(o) for o in check["outputs"]]


def build(header: dict, blob: memoryview, inputs: dict):
  """The jit, as if it had been captured with these inputs."""
  from tinygrad.device import Buffer, Device
  from tinygrad.dtype import dtypes
  from tinygrad.engine.jit import CapturedJit, _prepare_jit_inputs, _TinyJit, jit_lower
  from tinygrad.uop.ops import Ops, UOp

  if header["returns"]["kind"] != "NoneType":
    raise PlainFormatError("the model returns tensors, only output buffers are supported")
  input_uops, _, names, input_info = _prepare_jit_inputs((), inputs)
  if names != header["input_names"] or len(input_uops) != len(header["inputs"]):
    raise PlainFormatError(f"unexpected inputs {names}")
  for spec, uop in zip(sorted(header["inputs"], key=lambda s: s["slot"]), input_uops, strict=True):
    if (_dtype(spec["dtype"]), spec["numel"]) != (uop.dtype, uop.max_numel()):
      raise PlainFormatError(f"unexpected input {spec['name']}")

  bases = []
  for entry in header["buffers"]:
    buffer = Buffer(Device.DEFAULT, entry["nbytes"], initial_value=bytes(blob[slice(*entry["init"])]) if "init" in entry else None).ensure_allocated()
    bases.append(UOp.from_buffer(buffer, _dtype(entry["dtype"])))

  def argument(described: dict):
    if "input" in described:
      return input_uops[described["input"]]
    base, dtype, offset, nbytes = bases[described["buffer"]], _dtype(described["dtype"]), described["offset"], described["nbytes"]
    if offset == 0 and nbytes == header["buffers"][described["buffer"]]["nbytes"] and dtype == base.dtype:
      return base
    return (base if base.dtype.itemsize == 1 else base.bitcast(dtypes.uint8)).shrink(((offset, offset + nbytes),)).bitcast(dtype)

  calls = []
  for call in header["calls"]:
    arguments = [argument(a) for a in call["args"]]
    calls.append(_program(call, bytes(blob[slice(*call["lib"])])).call(*arguments) if call["kind"] == "program" else arguments[0].store_call(arguments[1]))
  # every buffer is held: which ones carry something from call to call is not recorded
  linear, held = jit_lower(UOp(Ops.LINEAR, src=tuple(calls)), set(bases), input_uops)
  return _TinyJit(None, captured=CapturedJit(None, linear, held, names, input_info, {}))

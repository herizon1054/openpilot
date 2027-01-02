"""dp - LCA: tests for the Blendful strength ratio (dp_lat_blendful_ratio). Not in sunnypilot."""
import ast
from pathlib import Path

import numpy as np
import pytest

from openpilot.common.realtime import DT_MDL
from dragonpilot.selfdrive.modeld.blendful import Blendful
from dragonpilot.selfdrive.modeld.blendful_ratio import BlendfulRatio, parse_ratio, RAMP_PER_SEC
from dragonpilot.selfdrive.modeld.tests.test_blendful import frame

ROOT = Path(__file__).resolve().parents[4]
V = 20.0


def scenario():
  """A few seconds of driving that makes Blendful build, flip and release a real nudge."""
  frames = []
  frames += [(frame(center=0.5), 0.0)] * int(4.0 / DT_MDL)
  frames += [(frame(k=0.002, center=-0.4), 0.002)] * int(4.0 / DT_MDL)
  frames += [(frame(center=0.3, probs=(0.9, 0.1)), 0.0)] * int(3.0 / DT_MDL)
  return frames


def run(ratio_raw, base_curvature_offset=0.0):
  """Mimic modeld: build the partial, wrap it, add the nudge to the model curvature."""
  bf = Blendful()
  br = BlendfulRatio(ratio_raw)
  nudges, desired = [], []
  for model_output, k in scenario():
    fn = lambda dc, mo=model_output: bf.update(mo, V, True, dc)  # noqa: E731
    br.update()
    fn = br.wrap(fn)
    dc = k + base_curvature_offset
    n = fn(dc)
    nudges.append(n)
    dc += n  # same expression as get_action_from_model
    desired.append(dc)
  return np.array(nudges), np.array(desired)


class TestParse:
  @pytest.mark.parametrize("raw, expected", [
    (100, 1.0), (90, 0.9), (80, 0.8), (70, 0.7), (60, 0.6), (50, 0.5),
    ("70", 0.7), (b"60", 0.6), ("80.0", 0.8),
    (None, 1.0), ("", 1.0), ("abc", 1.0),        # missing / corrupt -> default 100%
    (30, 0.5), (0, 0.5), (-10, 0.5), (150, 1.0),  # clamped to 50..100
    (74, 0.7), (76, 0.8), (99, 1.0),               # snapped to 10% steps
  ])
  def test_parse(self, raw, expected):
    assert parse_ratio(raw) == expected


class TestWrap:
  def test_100_returns_same_function_object(self):
    fn = lambda dc: dc * 2  # noqa: E731
    br = BlendfulRatio(100)
    br.update()
    assert br.wrap(fn) is fn

  def test_none_passthrough(self):
    for raw in (100, 50):
      assert BlendfulRatio(raw).wrap(None) is None

  def test_100_is_bit_identical_to_no_setting(self):
    bf = Blendful()
    ref_n, ref_d = [], []
    for model_output, k in scenario():
      n = bf.update(model_output, V, True, k)  # what modeld did before this setting existed
      ref_n.append(n)
      ref_d.append(k + n)
    nudges, desired = run(100)
    assert np.abs(np.array(ref_n)).max() > 1e-4  # the scenario really nudges
    assert np.array(ref_n).tobytes() == nudges.tobytes()
    assert np.array(ref_d).tobytes() == desired.tobytes()

  @pytest.mark.parametrize("pct", [50, 60, 70, 80, 90])
  def test_scales_nudge_proportionally(self, pct):
    full, _ = run(100)
    scaled, desired = run(pct)
    r = pct / 100.0
    np.testing.assert_allclose(scaled, r * full, rtol=0, atol=1e-15)
    # model curvature itself is untouched, only the nudge part shrinks
    ks = np.array([k for _, k in scenario()])
    np.testing.assert_allclose(desired - ks, r * full, rtol=0, atol=1e-15)

  def test_lower_ratio_never_pushes_harder(self):
    prev = None
    for pct in (100, 90, 80, 70, 60, 50):
      nudges, _ = run(pct)
      peak = np.abs(nudges).max()
      if prev is not None:
        assert peak < prev
      prev = peak


class TestRamp:
  def test_ramp_down_and_back_up(self):
    br = BlendfulRatio(100)
    br.set_target(50)
    seen = []
    for _ in range(100):
      seen.append(br.update())
    seen = np.array(seen)
    n_frames = int(np.argmax(seen == 0.5)) + 1
    assert n_frames == pytest.approx(0.5 / (RAMP_PER_SEC * DT_MDL), abs=1)  # ~2 s
    assert np.all(np.diff(seen) <= 0)
    assert seen[-1] == 0.5

    br.set_target(100)
    for _ in range(100):
      br.update()
    assert br.applied == 1.0  # lands exactly, so wrap() is a no-op again
    fn = lambda dc: dc  # noqa: E731
    assert br.wrap(fn) is fn

  def test_max_change_per_frame(self):
    br = BlendfulRatio(100)
    br.set_target(50)
    prev = br.applied
    for _ in range(60):
      cur = br.update()
      assert prev - cur <= RAMP_PER_SEC * DT_MDL + 1e-12
      prev = cur

  def test_start_value_has_no_ramp(self):
    assert BlendfulRatio(60).update() == 0.6


def _settings_item(key):
  tree = ast.parse((ROOT / "dragonpilot/settings/min-feat.lat.blendful.py").read_text())
  for node in ast.walk(tree):
    if isinstance(node, ast.Dict):
      fields = {k.value: v for k, v in zip(node.keys, node.values, strict=True) if isinstance(k, ast.Constant)}
      if isinstance(fields.get("key"), ast.Constant) and fields["key"].value == key:
        return {k: (v.value if isinstance(v, ast.Constant) else v) for k, v in fields.items()}
  raise AssertionError(f"{key} not in settings")


class TestSetting:
  def test_settings_item(self):
    item = _settings_item("dp_lat_blendful_ratio")
    assert item["type"] == "spin_button_item"
    assert item["param_type"] == "INT"
    assert item["default"] == "100"
    assert (item["min_val"], item["max_val"], item["step"]) == (50, 100, 10)
    assert item["depends_on"] == "dp_lat_blendful"

  def test_params_keys(self):
    text = (ROOT / "openpilot/common/params_keys.h").read_text()
    assert '{"dp_lat_blendful_ratio", {PERSISTENT, INT, "100"}},' in text

  def test_modeld_wires_ratio_before_action(self):
    src = (ROOT / "openpilot/selfdrive/modeld/modeld.py").read_text()
    i_wrap = src.index("blendful_fn = blendful_ratio.wrap(blendful_fn)")
    i_action = src.index("action = get_action_from_model(model_output, prev_action, lat_action_t, long_action_t, v_ego, blendful_fn, low_speed_lookahead)")
    assert i_wrap < i_action
    assert "blendful_ratio.set_target(params.get(BLENDFUL_RATIO_KEY))" in src

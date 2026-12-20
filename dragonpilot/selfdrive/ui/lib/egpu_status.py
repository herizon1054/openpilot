"""
dp - eGPU (chestnut) status, reduced to a single enum.

The mici UI splits this across two widgets: a readiness icon on the home screen
(layouts/home.py) and a four-state running icon in the onroad HUD
(onroad/hud_renderer.py). tici/tizi show the onroad state on the border corners
and the offroad readiness icon + label in the sidebar, using the same chestnut
icons and ChestnutState as mici (cf. Candy0707/openpilot update). This module
holds the state decisions only - no drawing - so they can be unit tested.
"""
from enum import Enum


class EgpuStatus(Enum):
  ABSENT = "absent"            # no chestnut attached -> draw nothing
  NOT_COMPILED = "not_compiled"  # attached, but the big model was never built
  LOADING = "loading"          # big model is coming up
  FAILED = "failed"            # attached and compiled, but not running
  FALLBACK = "fallback"        # engaged on the small model after a big-model failure
  RUNNING = "running"          # modeld is running on the eGPU


def egpu_status(usbgpu: bool, usbgpu_compiled: bool, usbgpu_active: bool | None,
                usbgpu_loading: bool, chestnut_present: bool,
                model_started: bool, model_alive: bool,
                small_model_engaged: bool) -> EgpuStatus:
  """Collapse the eGPU signals into one state.

  Mirrors the big_failed/loading composition in mici's hud_renderer so the two
  UIs cannot drift on what "failed" means.

  usbgpu          -- chestnut attached (ui_state.usbgpu, sticky while onroad)
  usbgpu_compiled -- big model pkl was built (build-time sticky, latches true)
  usbgpu_active   -- UsbGpuActive param; None until modeld decides
  model_started   -- modelV2 has been received since the drive started
  """
  if not usbgpu:
    return EgpuStatus.ABSENT
  if not usbgpu_compiled:
    return EgpuStatus.NOT_COMPILED

  failed = (usbgpu_active is False or
            not chestnut_present or
            (usbgpu_active is True and model_started and not model_alive) or
            (usbgpu_active is None and model_started))
  if usbgpu_loading or (usbgpu_active is None and not failed):
    return EgpuStatus.LOADING
  if small_model_engaged and failed:
    return EgpuStatus.FALLBACK
  if failed:
    return EgpuStatus.FAILED
  return EgpuStatus.RUNNING


# Offroad sidebar display, keyed by ui_state.ChestnutState value. Icon names are
# the mici chestnut assets; severity picks the label color in the sidebar.
# DISCONNECTED draws nothing, matching mici home and the onroad corners.
_CHESTNUT_DISPLAY = {
  "ready":      ("icons_mici/chestnut_green.png",  "READY",   "good"),
  "active":     ("icons_mici/chestnut_green.png",  "ACTIVE",  "good"),
  "loading":    ("icons_mici/chestnut.png",        "LOADING", "loading"),
  "uncompiled": ("icons_mici/chestnut_orange.png", "UNBUILT", "warning"),
  "failed":     ("icons_mici/chestnut_orange.png", "FAILED",  "danger"),
}


def chestnut_display(state_value: str) -> tuple[str, str, str] | None:
  """(icon path, label, severity) for a ChestnutState value, or None to hide."""
  return _CHESTNUT_DISPLAY.get(state_value)


# Onroad HUD text, mirroring moumou758 XL-devtest developer_ui EgpuElement
# (model source + status label, colored). dp has no model-bundle names or
# chestnutGpuState telemetry service, so the label is the status only.
_CHESTNUT_HUD_LABEL = {
  "disconnected": ("未接", "muted"),
  "uncompiled":   ("未編譯", "danger"),
  "ready":        ("就緒", "warning"),
  "loading":      ("載入中", "warning"),
  "active":       ("運行", "good"),
  "failed":       ("異常", "danger"),
}


def chestnut_hud_label(state_value: str) -> tuple[str, str]:
  """(zh-TW status label, severity) for the onroad HUD eGPU text."""
  return _CHESTNUT_HUD_LABEL.get(state_value, ("未知", "muted"))

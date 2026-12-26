"""
dp - the big model manager of the tici/tizi UI: every big model with its state, and download, compile, use and delete.

The EGPU panel, below dp in the settings sidebar. big_modeld does the work, see dragonpilot/selfdrive/modeld/big_model;
this only shows snapshot() and calls request(). dashy has the same list in web/dist/js/bigmodel.js.
"""
import time

import raylib_nb as rl

from dragonpilot.selfdrive.modeld.big_model import big_modeld
from dragonpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.widgets import DialogResult, Widget
from openpilot.system.ui.widgets.button import Button, ButtonStyle
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog
from openpilot.system.ui.widgets.label import gui_label
from openpilot.system.ui.widgets.scroller_tici import Scroller

UPDATE_INTERVAL = 0.5
HEADER_HEIGHT = 120
NOTE_HEIGHT = 60
ROW_HEIGHT = 190
BUTTON_WIDTH = 200
BUTTON_HEIGHT = 110
BUTTON_GAP = 20
NAME_SIZE = 44
INFO_SIZE = 38

GRAY = rl.Color(170, 170, 170, 255)
GREEN = rl.Color(90, 210, 120, 255)
ORANGE = rl.Color(255, 170, 60, 255)
RED = rl.Color(255, 105, 105, 255)
BLUE = rl.Color(70, 91, 234, 255)
TRACK = rl.Color(60, 60, 60, 255)

BUTTONS = {
  "download": (tr_noop("Download"), ButtonStyle.PRIMARY),
  "resume": (tr_noop("Resume"), ButtonStyle.PRIMARY),
  "compile": (tr_noop("Compile"), ButtonStyle.PRIMARY),
  "recompile": (tr_noop("Recompile"), ButtonStyle.NORMAL),
  "select": (tr_noop("Use"), ButtonStyle.PRIMARY),
  "delete": (tr_noop("Delete"), ButtonStyle.DANGER),
  "cancel": (tr_noop("Cancel"), ButtonStyle.NORMAL),
}
REQUESTS = {"resume": "download", "recompile": "compile"}  # button -> request, where they differ

STATES = {
  "none": (tr_noop("Not downloaded"), GRAY),
  "partial": (tr_noop("Download paused"), ORANGE),
  "starting": (tr_noop("Starting"), BLUE),
  "downloading": (tr_noop("Downloading"), BLUE),
  "verifying": (tr_noop("Checking the download"), BLUE),
  "downloaded": (tr_noop("Downloaded, not compiled"), ORANGE),
  "waiting_egpu": (tr_noop("Downloaded, compiles once the eGPU is connected"), ORANGE),
  "compiling": (tr_noop("Compiling"), BLUE),
  "installing": (tr_noop("Installing"), BLUE),
  "stale": (tr_noop("Compile again, openpilot was updated"), ORANGE),
  "ready": (tr_noop("Ready"), GREEN),
}
STAGES = {
  "prepare": tr_noop("preparing the compiler"),
  "power": tr_noop("waiting for the eGPU to power up"),
  "load": tr_noop("reading the model"),
  "compile": tr_noop("building the GPU kernels"),
  "capture": tr_noop("building the GPU kernels"),
  "save": tr_noop("saving"),
  "verify": tr_noop("checking the result"),
  "done": tr_noop("done"),
}


def info_text(row: dict) -> tuple[str, rl.Color]:
  if row.get("error"):
    return tr("Failed: {}").format(" ".join(row["error"].split())), RED
  text, color = STATES.get(row["state"], (row["state"], GRAY))
  parts = [tr(text)]
  if row.get("text"):
    parts.append(tr(STAGES.get(row["text"], row["text"])))
  if row.get("progress") is not None:
    parts.append(f"{row['progress']}%")
  if row.get("speed"):
    parts.append(f"{row['speed']} MB/s")
  if row["state"] == "ready" and row.get("run_ms"):
    parts.append(f"{row['run_ms']:.0f} ms")
  return " | ".join(parts), color


def size_text(row: dict) -> str:
  parts = [f"{row['size'] / 1e9:.1f} GB"] if row.get("size") else []
  if row.get("date"):
    parts.append(row["date"][:10])
  if row.get("builtin"):
    parts.append(tr("comes with openpilot"))
  if row.get("recommended"):
    parts.append(tr("recommended"))
  if row.get("preview"):
    parts.append(tr("preview"))
  return " | ".join(parts)


class ModelRow(Widget):
  def __init__(self, manager: "BigModelLayout", row: dict):
    super().__init__()
    self._manager = manager
    self.row = row
    self._buttons: dict[str, Button] = {}
    for name, (_, style) in BUTTONS.items():
      button = Button(lambda n=name: self._label(n), click_callback=lambda n=name: manager.act(n, self.row), font_size=36, button_style=style,
                      border_radius=20, text_padding=5)
      button.set_enabled(lambda n=name: manager.allowed(n, self.row))
      self._buttons[name] = button
    self._rect.height = ROW_HEIGHT

  def _label(self, name: str) -> str:
    return tr("In use") if name == "select" and self.row["selected"] else tr(BUTTONS[name][0])

  def set_parent_rect(self, parent_rect: rl.Rectangle) -> None:
    super().set_parent_rect(parent_rect)
    self._rect.width = parent_rect.width
    for button in self._buttons.values():
      button.set_parent_rect(parent_rect)

  def set_touch_valid_callback(self, touch_callback) -> None:
    super().set_touch_valid_callback(touch_callback)
    for button in self._buttons.values():
      button.set_touch_valid_callback(touch_callback)

  def _render(self, rect: rl.Rectangle) -> None:
    parent = self._parent_rect
    if parent is not None and (rect.y + rect.height <= parent.y or rect.y >= parent.y + parent.height):
      return
    x = rect.x + rect.width - 20
    names = [n for n in self.row["actions"] if n in self._buttons]
    for name in reversed(names):
      x -= BUTTON_WIDTH
      self._buttons[name].render(rl.Rectangle(x, rect.y + (rect.height - BUTTON_HEIGHT) / 2, BUTTON_WIDTH, BUTTON_HEIGHT))
      x -= BUTTON_GAP

    if self.row["selected"]:
      rl.draw_rectangle_rounded(rl.Rectangle(rect.x + 4, rect.y + 30, 10, rect.height - 60), 1, 6, GREEN)
    left = rect.x + 40
    width = max(1, x - left - 20)
    name = self.row["name"] + ("  ✓" if self.row["selected"] else "")
    gui_label(rl.Rectangle(left, rect.y + 16, width, 60), name, NAME_SIZE, rl.WHITE, FontWeight.MEDIUM)
    if self.row.get("small"):
      gui_label(rl.Rectangle(left, rect.y + 82, width, 48), tr("Runs on the comma itself, no eGPU"), INFO_SIZE, GRAY)
      return
    text, color = info_text(self.row)
    gui_label(rl.Rectangle(left, rect.y + 78, width, 46), size_text(self.row), INFO_SIZE, GRAY)
    gui_label(rl.Rectangle(left, rect.y + 122, width, 46), text, INFO_SIZE, color)
    if self.row.get("progress") is not None:
      bar = rl.Rectangle(left, rect.y + rect.height - 18, width, 8)
      rl.draw_rectangle_rounded(bar, 1, 6, TRACK)
      rl.draw_rectangle_rounded(rl.Rectangle(bar.x, bar.y, max(8, bar.width * min(self.row["progress"], 100) / 100), 8), 1, 6, BLUE)


class BigModelLayout(Widget):
  def __init__(self):
    super().__init__()
    self._params = ui_state.params
    self._data: dict = {"models": [], "selected": "", "offroad": False, "egpu": False, "powered": True, "busy": False, "waiting": False, "list_error": ""}
    self._update_time = 0.
    self._rows: dict[str, ModelRow] = {}
    self._scroller = Scroller([], spacing=0, line_separator=True)
    self._refresh_btn = Button(lambda: tr("Refresh List"), click_callback=lambda: self._send("refresh"), font_size=42, border_radius=20)
    self._refresh_btn.set_enabled(lambda: self._data["offroad"])

  # --- actions ---
  def allowed(self, action: str, row: dict) -> bool:
    if not self._data["offroad"]:
      return False
    if action in ("download", "resume"):  # one at a time, until it is compiled
      return not self._data["busy"] and not self._data["waiting"]
    if action in ("compile", "recompile"):
      return not self._data["busy"]
    return not (action == "select" and row["selected"])

  def act(self, action: str, row: dict) -> None:
    question = None
    if action == "delete":
      question = tr("Delete {}? To use it again, it has to be downloaded and compiled again.").format(row["name"]), tr("Delete")
    elif row.get("alpamayo") and action in ("download", "resume"):
      question = tr("NVIDIA Alpamayo needs a Radeon RX 9060 or 9060 XT (gfx1200) and about 7 GB of free space. "
                    "It was tuned on the comma four camera. Once picked with Use, it drives. Download it?"), tr("Download")
    if question is None:
      self._send(REQUESTS.get(action, action), row["id"])
      return
    gui_app.push_widget(ConfirmDialog(question[0], question[1],
                                      callback=lambda result: self._send(REQUESTS.get(action, action), row["id"]) if result == DialogResult.CONFIRM else None))

  def _send(self, action: str, model_id: str = "") -> None:
    if not self._params.get_bool("IsOffroad"):
      return
    big_modeld.request(self._params, action, model_id)
    self._update_time = 0.

  # --- list ---
  def _refresh(self) -> None:
    now = time.monotonic()
    if self._update_time and now - self._update_time < UPDATE_INTERVAL:
      return
    self._update_time = now
    self._data = big_modeld.snapshot(self._params)
    small = {"id": "", "name": tr("Built-in small model"), "small": True, "selected": not self._data["selected"], "actions": ["select"], "state": "ready"}
    rows = [small, *self._data["models"]]
    if [r["id"] for r in rows] != list(self._rows):
      offset = self._scroller.scroll_panel.offset if self._rows else 0
      self._rows = {r["id"]: self._rows.get(r["id"]) or ModelRow(self, r) for r in rows}
      self._scroller = Scroller(list(self._rows.values()), spacing=0, line_separator=True)
      self._scroller.scroll_panel.set_offset(offset)
    for r in rows:
      self._rows[r["id"]].row = r

  def _note(self) -> tuple[str, rl.Color]:
    if not self._data["offroad"]:
      return tr("Park the car and turn it off to change the big model."), ORANGE
    if self._data["list_error"]:
      return tr("The model list could not be updated, check the internet connection."), ORANGE
    if self._data["egpu"] and not self._data["powered"]:
      return tr("The eGPU has no power. Check its 12 V supply; compiling starts by itself once it has."), ORANGE
    if self._data["waiting"] and not self._data["egpu"]:
      return tr("Connect the eGPU to compile the downloaded model. The next one can be downloaded after that."), ORANGE
    if not self._data["egpu"]:
      return tr("No eGPU found. Models can be downloaded, compiling starts once it is connected and has power."), ORANGE
    return tr("eGPU connected. A change applies from the next drive."), GREEN

  def show_event(self):
    super().show_event()
    self._update_time = 0.
    self._scroller.show_event()

  def _render(self, rect: rl.Rectangle) -> None:
    self._refresh()
    x, y, width = rect.x + 20, rect.y + 10, rect.width - 40
    self._refresh_btn.render(rl.Rectangle(x + width - 320, y, 320, BUTTON_HEIGHT))
    gui_label(rl.Rectangle(x, y, width - 340, BUTTON_HEIGHT), tr("Big Models (eGPU)"), 60, rl.WHITE, FontWeight.BOLD)
    text, color = self._note()
    gui_label(rl.Rectangle(x, y + HEADER_HEIGHT, width, NOTE_HEIGHT), text, 34, color)
    top = y + HEADER_HEIGHT + NOTE_HEIGHT + 10
    self._scroller.render(rl.Rectangle(x, top, width, rect.y + rect.height - top))



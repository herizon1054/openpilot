"""
dp - "Longitudinal Mode" on the tici/tizi Developer page: stock ACC or openpilot longitudinal.

What is offered depends on the car, see dragonpilot/selfdrive/controls/lib/lon_mode.py. dashy shows the
same setting from dragonpilot/settings/openpilot.developer.py; keep the texts of both in sync.
"""
from collections.abc import Callable

from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.widgets import DialogResult
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog
from openpilot.system.ui.widgets.list_view import text_spin_button_item
from dragonpilot.selfdrive.controls.lib.lon_mode import ALPHA_PARAM, MODE_PARAM, Caps, LonMode, read_caps
from dragonpilot.system.ui.lib.multilang import tr


class LonModeItem:
  def __init__(self, alpha_warning: Callable[[], str]):
    self._alpha_warning = alpha_warning
    self._caps = Caps.UNKNOWN
    self.item = text_spin_button_item(lambda: tr("Longitudinal Mode"), self._on_change, options=[""],
                                      description=self._description, enabled=lambda: not ui_state.engaged)
    self.refresh()

  def refresh(self) -> None:
    self._caps = read_caps(ui_state.params, ui_state.CP)
    stock, openpilot = tr("Stock ACC"), tr("OP Long")
    options, index = {
      Caps.UNKNOWN: ([tr("No car yet")], 0),
      Caps.STOCK_ONLY: ([stock], 0),
      Caps.OPENPILOT_ONLY: ([openpilot], 0),
      Caps.BOTH_STOCK: ([stock, openpilot], int(ui_state.params.get_bool(ALPHA_PARAM))),
      Caps.BOTH_OPENPILOT: ([stock, openpilot], ui_state.params.get(MODE_PARAM, return_default=True)),
    }[self._caps]
    self.item.action_item.set_options(options, index)

  def _description(self) -> str:
    return {
      Caps.UNKNOWN: tr("Start the car once so it can be identified, then the available modes are shown here."),
      Caps.STOCK_ONLY: tr("openpilot longitudinal control is not supported on this car, the built-in ACC handles gas and brake."),
      Caps.OPENPILOT_ONLY: tr("Only openpilot longitudinal control is supported on this car, the built-in ACC cannot be used."),
      Caps.BOTH_STOCK: tr("Who controls gas and brake. Steering always runs through openpilot.<br>Stock: the car's built-in ACC.<br>OP Long: openpilot longitudinal control.<br>This car defaults to Stock. <b>WARNING: openpilot longitudinal is in alpha for this car and may disable Automatic Emergency Braking (AEB).</b>"),
      Caps.BOTH_OPENPILOT: tr("Who controls gas and brake. Steering always runs through openpilot.<br>Stock: the car's built-in ACC.<br>OP Long: openpilot longitudinal control.<br>This car defaults to openpilot."),
    }[self._caps]

  def _on_change(self, mode: int) -> None:
    if self._caps != Caps.BOTH_STOCK or mode != LonMode.OPENPILOT:
      self._apply(mode)
      return

    # may disable AEB: keep showing stock until confirmed
    self.refresh()

    def confirm_callback(result: DialogResult):
      # may have been engaged while the dialog was open
      if result == DialogResult.CONFIRM and not ui_state.engaged:
        self._apply(LonMode.OPENPILOT)

    content = (f"<h1>{tr('openpilot Longitudinal Control (Alpha)')}</h1><br>" +
               f"<p>{self._alpha_warning()}</p>")
    gui_app.push_widget(ConfirmDialog(content, tr("Enable"), rich=True, callback=confirm_callback))

  def _apply(self, mode: int) -> None:
    if self._caps == Caps.BOTH_STOCK:
      ui_state.params.put_bool(ALPHA_PARAM, mode == LonMode.OPENPILOT, block=True)
    else:
      ui_state.params.put(MODE_PARAM, int(mode), block=True)
    ui_state.params.put_bool("OnroadCycleRequested", True, block=True)
    ui_state.update_params()
    self.refresh()

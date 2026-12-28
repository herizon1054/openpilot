import os
import math
import json

from openpilot.cereal import messaging, log
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.onroad.cabin_camera_dialog import CabinCameraDialog
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.selfdrive.ui.layouts.training_guide import TrainingGuide
from openpilot.selfdrive.ui.widgets.pairing_dialog import PairingDialog
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.multilang import multilang, tr, tr_noop
from openpilot.system.ui.widgets import Widget, DialogResult
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog, alert_dialog
from openpilot.system.ui.widgets.html_render import HtmlModal
from openpilot.system.ui.widgets.list_view import text_item, button_item, dual_button_item
from openpilot.system.ui.widgets.option_dialog import MultiOptionDialog
from openpilot.system.ui.widgets.scroller_tici import Scroller
from dragonpilot.system.manager.vehicle_model_collector import pack_selection, selection_name

# Description constants
DESCRIPTIONS = {
  'pair_device': tr_noop("Pair your device with comma connect (connect.comma.ai) and claim your comma prime offer."),
  'cabin_camera': tr_noop("Preview the cabin camera to ensure that driver monitoring has good visibility. (vehicle must be off)"),
  'reset_calibration': tr_noop("openpilot requires the device to be mounted within 4° left or right and within 5° up or 9° down."),
  'review_guide': tr_noop("Review the rules, features, and limitations of openpilot"),
}


class DeviceLayout(Widget):
  def __init__(self):
    super().__init__()

    self._params = Params()
    self._select_language_dialog: MultiOptionDialog | None = None
    self._fcc_dialog: HtmlModal | None = None
    self._training_guide: TrainingGuide | None = None

    # dp - vehicle selector
    self._dp_vehicle_selector_btn = button_item(lambda: tr("Vehicle Model"), lambda: tr("SELECT"), callback=self._on_vehicle_selector_btn_pressed)
    self._dp_vehicle_selector_btn.action_item.set_value(self._dp_vehicle_name() or tr("[AUTO DETECT]"))
    self._dp_vehicle_selector_make_dialog: MultiOptionDialog | None = None
    self._dp_vehicle_selector_model_dialog: MultiOptionDialog | None = None

    items = self._initialize_items()
    self._scroller = Scroller(items, line_separator=True, spacing=0)

    ui_state.add_offroad_transition_callback(self._offroad_transition)

  def _initialize_items(self):
    self._pair_device_btn = button_item(lambda: tr("Pair Device"), lambda: tr("PAIR"), lambda: tr(DESCRIPTIONS['pair_device']),
                                        callback=lambda: gui_app.push_widget(PairingDialog()))
    self._pair_device_btn.set_visible(lambda: not ui_state.prime_state.is_paired())

    self._reset_calib_btn = button_item(lambda: tr("Reset Calibration"), lambda: tr("RESET"), lambda: tr(DESCRIPTIONS['reset_calibration']),
                                        callback=self._reset_calibration_prompt)
    self._reset_calib_btn.set_description_opened_callback(self._update_calib_description)

    self._power_off_btn = dual_button_item(lambda: tr("Reboot"), lambda: tr("Power Off"),
                                           left_callback=self._reboot_prompt, right_callback=self._power_off_prompt)

    self._dp_on_off_road_btn = button_item(lambda: tr("On/Off Road"), lambda: tr("Go Offroad"), lambda: tr("Force openpilot to go into onroad/offroad state.<br>(e.g. for update purpose)"),
                                        callback=self._dp_on_off_road_prompt)

    items = [
      self._dp_vehicle_selector_btn,
      self._dp_on_off_road_btn,
      text_item(lambda: tr("Dongle ID"), self._params.get("DongleId") or (lambda: tr("N/A"))),
      text_item(lambda: tr("Serial"), self._params.get("HardwareSerial") or (lambda: tr("N/A"))),
      self._pair_device_btn,
      button_item(lambda: tr("Cabin Camera"), lambda: tr("PREVIEW"), lambda: tr(DESCRIPTIONS['cabin_camera']),
                  callback=lambda: gui_app.push_widget(CabinCameraDialog()), enabled=ui_state.is_offroad),
      self._reset_calib_btn,
      button_item(lambda: tr("Review Training Guide"), lambda: tr("REVIEW"), lambda: tr(DESCRIPTIONS['review_guide']),
                  self._on_review_training_guide, enabled=ui_state.is_offroad),
      button_item(lambda: tr("Regulatory"), lambda: tr("VIEW"), callback=self._on_regulatory, enabled=ui_state.is_offroad),
      button_item(lambda: tr("Change Language"), lambda: tr("CHANGE"), callback=self._show_language_dialog),
      self._power_off_btn,
    ]
    return items

  def _offroad_transition(self):
    self._power_off_btn.action_item.right_button.set_visible(ui_state.is_offroad())

  def show_event(self):
    super().show_event()
    self._scroller.show_event()
    ui_state.prime_state.start_onroad_fetch_window()

  def _render(self, rect):
    self._scroller.render(rect)

  def _show_language_dialog(self):
    def handle_language_selection(result: DialogResult):
      if result == DialogResult.CONFIRM and self._select_language_dialog:
        selected_language = multilang.languages[self._select_language_dialog.selection]
        multilang.change_language(selected_language)
        self._update_calib_description()
      self._select_language_dialog = None

    self._select_language_dialog = MultiOptionDialog(tr("Select a language"), multilang.languages, multilang.codes[multilang.language],
                                                     option_font_weight=FontWeight.UNIFONT, callback=handle_language_selection)
    gui_app.push_widget(self._select_language_dialog)

  def _reset_calibration_prompt(self):
    if ui_state.engaged:
      gui_app.push_widget(alert_dialog(tr("Disengage to Reset Calibration")))
      return

    def reset_calibration(result: DialogResult):
      # Check engaged again in case it changed while the dialog was open
      if ui_state.engaged or result != DialogResult.CONFIRM:
        return

      self._params.remove("CalibrationParams")
      self._params.remove("LiveTorqueParameters")
      self._params.remove("LiveParametersV2")
      self._params.remove("LiveDelay")
      self._params.put_bool("OnroadCycleRequested", True, block=True)
      self._update_calib_description()

    dialog = ConfirmDialog(tr("Are you sure you want to reset calibration?"), tr("Reset"), callback=reset_calibration)
    gui_app.push_widget(dialog)

  def _update_calib_description(self):
    desc = tr(DESCRIPTIONS['reset_calibration'])

    calib_bytes = self._params.get("CalibrationParams")
    if calib_bytes:
      try:
        calib = messaging.log_from_bytes(calib_bytes, log.Event).extrinsicsCalibration

        if calib.calStatus != log.ExtrinsicsCalibration.Status.uncalibrated:
          pitch = math.degrees(calib.rpyCalib[1])
          yaw = math.degrees(calib.rpyCalib[2])
          desc += tr(" Your device is pointed {:.1f}° {} and {:.1f}° {}.").format(abs(pitch), tr("down") if pitch > 0 else tr("up"),
                                                                                  abs(yaw), tr("left") if yaw > 0 else tr("right"))
      except Exception:
        cloudlog.exception("invalid CalibrationParams")

    lag_perc = 0
    lag_bytes = self._params.get("LiveDelay")
    if lag_bytes:
      try:
        lag_perc = messaging.log_from_bytes(lag_bytes, log.Event).lateralDelay.calPerc
      except Exception:
        cloudlog.exception("invalid LiveDelay")
    if lag_perc < 100:
      desc += tr("<br><br>Steering lag calibration is {}% complete.").format(lag_perc)
    else:
      desc += tr("<br><br>Steering lag calibration is complete.")

    torque_bytes = self._params.get("LiveTorqueParameters")
    if torque_bytes:
      try:
        torque = messaging.log_from_bytes(torque_bytes, log.Event).lateralTorqueParameters
        # don't add for non-torque cars
        if torque.useParams:
          torque_perc = torque.calPerc
          if torque_perc < 100:
            desc += tr(" Steering torque response calibration is {}% complete.").format(torque_perc)
          else:
            desc += tr(" Steering torque response calibration is complete.")
      except Exception:
        cloudlog.exception("invalid LiveTorqueParameters")

    desc += "<br><br>"
    desc += tr("openpilot is continuously calibrating, resetting is rarely required. " +
               "Resetting calibration will restart openpilot if the car is powered on.")

    self._reset_calib_btn.set_description(desc)

  def _reboot_prompt(self):
    if ui_state.engaged:
      gui_app.push_widget(alert_dialog(tr("Disengage to Reboot")))
      return

    def perform_reboot(result: DialogResult):
      if not ui_state.engaged and result == DialogResult.CONFIRM:
        self._params.put_bool("DoReboot", True)

    dialog = ConfirmDialog(tr("Are you sure you want to reboot?"), tr("Reboot"), callback=perform_reboot)
    gui_app.push_widget(dialog)

  def _power_off_prompt(self):
    if ui_state.engaged:
      gui_app.push_widget(alert_dialog(tr("Disengage to Power Off")))
      return

    def perform_power_off(result: DialogResult):
      if not ui_state.engaged and result == DialogResult.CONFIRM:
        self._params.put_bool("DoShutdown", True)

    dialog = ConfirmDialog(tr("Are you sure you want to power off?"), tr("Power Off"), callback=perform_power_off)
    gui_app.push_widget(dialog)

  def _on_regulatory(self):
    if not self._fcc_dialog:
      self._fcc_dialog = HtmlModal(os.path.join(BASEDIR, "openpilot/selfdrive/assets/offroad/fcc.html"))
    gui_app.push_widget(self._fcc_dialog)

  def _on_review_training_guide(self):
    if not self._training_guide:
      self._training_guide = TrainingGuide()
    gui_app.push_widget(self._training_guide)

  def _update_state(self):
    self._dp_vehicle_selector_btn.action_item.set_value(self._dp_vehicle_name() or tr("[AUTO DETECT]"))

  def _dp_vehicle_reboot_prompt(self):
    # the launch script reads the selection (dragonpilot/launch/50_model_fingerprint.sh), an onroad cycle doesn't apply it
    text = tr("The vehicle model change takes effect after a reboot.")
    if ui_state.engaged:
      gui_app.push_widget(alert_dialog(text))
      return

    def perform_reboot(result: DialogResult):
      if not ui_state.engaged and result == DialogResult.CONFIRM:
        self._params.put_bool("DoReboot", True)

    gui_app.push_widget(ConfirmDialog(text, tr("Reboot"), tr("Later"), callback=perform_reboot))

  def _dp_vehicle_name(self) -> str:
    return selection_name(self._params.get("dp_dev_model_selected"), self._params.get("dp_dev_model_name"))

  def _on_vehicle_selector_btn_pressed(self):
    # dp_dev_model_options: {make: [[car name, platform], ...]}, written by manager on every boot
    options_by_make = self._params.get("dp_dev_model_options")
    if not options_by_make:
      gui_app.push_widget(alert_dialog(tr("Vehicle Model list not found.")))
      return
    if not isinstance(options_by_make, dict):
      gui_app.push_widget(alert_dialog(tr("Vehicle Model list is not a valid format.")))
      return

    all_makes = [tr("[AUTO DETECT]")] + list(options_by_make)

    selected_platform = self._params.get("dp_dev_model_selected")
    current_selection = tr("[AUTO DETECT]")
    if selected_platform:
      selected = [self._dp_vehicle_name(), selected_platform]
      makes = [make for make, options in options_by_make.items() if selected in options] or \
              [make for make, options in options_by_make.items() if any(o[1] == selected_platform for o in options)]
      # an unknown platform must not look like auto detect, that would block going back to it
      current_selection = makes[0] if makes else ""

    def _on_vehicle_selector_make_selected(result: int):
      if result == DialogResult.CONFIRM and self._dp_vehicle_selector_make_dialog:
        make = self._dp_vehicle_selector_make_dialog.selection
        if make == tr("[AUTO DETECT]"):
          if self._params.get("dp_dev_model_selected"):
            self._params.remove("dp_dev_model_selected")
            self._params.remove("dp_dev_model_name")
            self._dp_vehicle_selector_btn.action_item.set_value(tr("[AUTO DETECT]"))
            self._dp_vehicle_reboot_prompt()
        else:
          self._show_model_selection(make, options_by_make[make])
      self._dp_vehicle_selector_make_dialog = None

    self._dp_vehicle_selector_make_dialog = MultiOptionDialog(
      tr("Select a Make"),
      all_makes,
      current_selection,
      callback=_on_vehicle_selector_make_selected,
    )
    gui_app.push_widget(self._dp_vehicle_selector_make_dialog)

  def _show_model_selection(self, make, options):
    platforms = {name: platform for name, platform in options}
    selected_name = self._dp_vehicle_name()

    def _on_vehicle_selector_model_selected(result: int):
      if result == DialogResult.CONFIRM and self._dp_vehicle_selector_model_dialog:
        selection = self._dp_vehicle_selector_model_dialog.selection
        platform_changed = self._params.get("dp_dev_model_selected") != platforms[selection]
        self._params.put("dp_dev_model_name", pack_selection(platforms[selection], selection))
        self._params.put("dp_dev_model_selected", platforms[selection])
        self._dp_vehicle_selector_btn.action_item.set_value(selection)
        if platform_changed:
          self._dp_vehicle_reboot_prompt()
      self._dp_vehicle_selector_model_dialog = None

    self._dp_vehicle_selector_model_dialog = MultiOptionDialog(
      tr("Select a Model") + f" ({make})",
      list(platforms),
      selected_name if selected_name in platforms else "",
      callback=_on_vehicle_selector_model_selected,
    )
    gui_app.push_widget(self._dp_vehicle_selector_model_dialog)

  def _dp_on_off_road_prompt(self):
    def on_off_road(result: int):
      if result != DialogResult.CONFIRM:
        return

      val = self._params.get_bool("dp_dev_go_off_road")
      self._params.put_bool("dp_dev_go_off_road", not val)

      self._dp_on_off_road_btn.action_item.set_text(tr("Go Onroad") if not val else tr("Go Offroad"))

    dialog = ConfirmDialog(tr("Are you sure you want to switch?"), tr("CONFIRM"), callback=on_off_road)
    gui_app.push_widget(dialog)

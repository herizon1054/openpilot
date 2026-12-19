from openpilot.common.params import Params
from openpilot.system.ui.widgets.scroller import NavScroller
from openpilot.selfdrive.ui.mici.widgets.button import BigButton, BigCircleButton
from openpilot.selfdrive.ui.mici.widgets.dialog import BigConfirmationDialog, BigDialog
from openpilot.selfdrive.ui.ui_state import ui_state
from dragonpilot.system.ui.lib.multilang import tr
from openpilot.selfdrive.ui.mici.layouts.settings.driving import DrivingLayoutMici
from openpilot.selfdrive.ui.mici.layouts.settings.network.network_layout import NetworkLayoutMici
from openpilot.selfdrive.ui.mici.layouts.settings.device.device_layout import DeviceLayoutMici
from openpilot.selfdrive.ui.mici.layouts.settings.developer import DeveloperLayoutMici
from openpilot.selfdrive.ui.mici.layouts.settings.software import SoftwareLayoutMici
from openpilot.selfdrive.ui.mici.layouts.settings.firehose import FirehoseLayout
from openpilot.system.ui.lib.application import gui_app, FontWeight


class SettingsBigButton(BigButton):
  def _get_label_font_size(self):
    return 64


class SettingsLayout(NavScroller):
  def __init__(self):
    super().__init__()
    self._params = Params()

    driving_panel = DrivingLayoutMici()
    driving_btn = SettingsBigButton("driving", "", gui_app.texture("icons_mici/wheel.png", 64, 64))
    driving_btn.set_click_callback(lambda: gui_app.push_widget(driving_panel))

    network_panel = NetworkLayoutMici()
    network_btn = SettingsBigButton("network", "", gui_app.texture("icons_mici/settings/network/wifi_strength_full.png", 76, 56))
    network_btn.set_click_callback(lambda: gui_app.push_widget(network_panel))

    self._device_panel = DeviceLayoutMici()
    self._device_button = SettingsBigButton("device", "", gui_app.texture("icons_mici/settings/device_icon.png", 72, 58))
    self._device_button.set_click_callback(lambda: gui_app.push_widget(self._device_panel))

    software_panel = SoftwareLayoutMici()
    software_btn = SettingsBigButton("software", "", gui_app.texture("icons_mici/settings/software.png", 64, 75))
    software_btn.set_click_callback(lambda: gui_app.push_widget(software_panel))

    developer_panel = DeveloperLayoutMici()
    developer_btn = SettingsBigButton("developer", "", gui_app.texture("icons_mici/settings/developer_icon.png", 64, 60))
    developer_btn.set_click_callback(lambda: gui_app.push_widget(developer_panel))

    firehose_panel = FirehoseLayout()
    firehose_btn = SettingsBigButton("firehose", "", gui_app.texture("icons_mici/settings/firehose.png", 52, 62))
    firehose_btn.set_click_callback(lambda: gui_app.push_widget(firehose_panel))

    # dp - Candy-style force offroad circle button (slide to confirm, engaged guard).
    # Backend is the existing dp_dev_go_off_road param (hardwared); the param is
    # CLEAR_ON_MANAGER_START, so a reboot always clears the forced state.
    # Icon reuses the existing power.png; replace with dedicated
    # always_offroad.png / disable_offroad.png under icons_mici/ if uploaded.
    self._force_offroad = self._params.get_bool("dp_dev_go_off_road")
    offroad_icon = gui_app.texture("icons_mici/settings/device/power.png", 110, 110)
    offroad_desc = tr("Force the device offroad, stopping onroad processes. Tap again to resume.")
    self._offroad_slider_icon = gui_app.texture("icons_mici/settings/device/lkas.png", 110, 110)

    # onroad: enable button sits at the front (left of driving)
    self._enable_offroad_btn_onroad = BigCircleButton(offroad_icon, red=True, description=offroad_desc, title=tr("Force Offroad"))
    self._enable_offroad_btn_onroad.set_click_callback(lambda: self._handle_force_offroad(True))
    self._enable_offroad_btn_onroad.set_visible(lambda: ui_state.started and not self._force_offroad)

    # offroad: enable button sits at the end (right of developer)
    self._enable_offroad_btn_offroad = BigCircleButton(offroad_icon, red=True, description=offroad_desc, title=tr("Force Offroad"))
    self._enable_offroad_btn_offroad.set_click_callback(lambda: self._handle_force_offroad(True))
    self._enable_offroad_btn_offroad.set_visible(lambda: not ui_state.started and not self._force_offroad)

    # forced offroad active: exit button at the front
    self._disable_offroad_btn = BigCircleButton(offroad_icon, red=False, description=offroad_desc,
                                                title=tr("Currently offroad — tap to resume"))
    self._disable_offroad_btn.set_click_callback(lambda: self._handle_force_offroad(False))
    self._disable_offroad_btn.set_visible(lambda: self._force_offroad)

    self._scroller.add_widgets([
      self._disable_offroad_btn,
      self._enable_offroad_btn_onroad,
      driving_btn,
      network_btn,
      self._device_button,
      software_btn,
      firehose_btn,
      developer_btn,
      self._enable_offroad_btn_offroad,
    ])

    ui_state.add_offroad_transition_callback(self._refresh_force_offroad)

    self._font_medium = gui_app.font(FontWeight.MEDIUM)

  def _set_force_offroad(self, status: bool):
    if not ui_state.engaged:
      self._params.put_bool("dp_dev_go_off_road", status, block=True)
      self._force_offroad = status

  def _handle_force_offroad(self, enable: bool):
    # Candy-style: slide to confirm both ways; engaged refuses enabling.
    if not enable:
      dlg = BigConfirmationDialog(tr("slide to exit force offroad"), self._offroad_slider_icon, red=False,
                                  confirm_callback=lambda: self._set_force_offroad(False))
    else:
      if ui_state.engaged:
        gui_app.push_widget(BigDialog(tr("disengage to enable force offroad"), ""))
        return
      dlg = BigConfirmationDialog(tr("slide to force offroad"), self._offroad_slider_icon, red=True,
                                  confirm_callback=lambda: self._set_force_offroad(True))
    gui_app.push_widget(dlg)

  def _refresh_force_offroad(self):
    self._force_offroad = self._params.get_bool("dp_dev_go_off_road")

  def show_event(self):
    super().show_event()
    self._refresh_force_offroad()

  def show_pairing(self):
    gui_app.push_widget(self)
    # add settings in the back stack without showing its entrance animation.
    self._y_pos_filter.x = 0.0
    self.set_visible(lambda: self.enabled or self._device_panel.is_dismissing)
    self.set_shown_callback(self._scroll_to_device)
    gui_app.push_widget(self._device_panel)
    self._device_panel.set_shown_callback(self._on_pairing_shown)

  def _scroll_to_device(self):
    self._scroller._layout()
    offset = (self._device_button.rect.x + self._device_button.rect.width / 2) - (self._rect.x + self._rect.width / 2)
    self._scroller.scroll_to(offset, smooth=False)

  def _on_pairing_shown(self):
    self.set_visible(True)
    self._device_panel.scroll_to_pairing()

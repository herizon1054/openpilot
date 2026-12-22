"""webrtcd：opview 移植後仍保留 openpilot v1.0 原版 webrtcd 的行為（非 opview session）。
  - raw 模式（system/webrtc/bridge.py）：bridge services 以原始 capnp bytes 傳送、收到的 bytes 原樣發佈、不套用 300 秒逾時
  - 啟動後 30 秒的 teardown（athenad 離線時送的請求如果沒到，IsLiveStreaming 不會一直開著）
  - opview session 一律走 JSON（OpviewOutgoing），即使請求帶 raw
"""
import asyncio
from types import SimpleNamespace

from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import messaging
from openpilot.system.webrtc import webrtcd
from openpilot.system.webrtc.webrtcd import CerealOutgoingMessageProxy, ServerState, StreamSession, schedule_teardown


class TestWebrtcdV1Compat(OpenpilotTestCase):
  def test_outgoing_proxy_raw(self, mocker):
    pm = messaging.PubMaster(["customReservedRawData0"])
    proxy = CerealOutgoingMessageProxy(["customReservedRawData0"], raw=True)
    channel = mocker.Mock()
    channel.is_open.return_value = True
    channel.max_message_size.return_value = 1024
    proxy.add_channel(channel)

    small = messaging.new_message(None, customReservedRawData0=b"test").to_bytes()
    big = messaging.new_message(None, customReservedRawData0=bytes(2048)).to_bytes()
    pm.send("customReservedRawData0", small)
    pm.send("customReservedRawData0", big)
    proxy.update()

    # 原始 capnp bytes 原樣送出，超過通道 max_message_size 的略過（同 v1.0 device/messaging.py）
    channel.send.assert_called_once_with(small)

  def test_opview_never_raw(self):
    proxy = CerealOutgoingMessageProxy(["carState"], opview=True, raw=True)
    assert not proxy.raw
    assert proxy.opview is not None

  def test_raw_incoming_publishes_bytes(self, mocker):
    dat = messaging.new_message(None, customReservedRawData0=b"x").to_bytes()
    pub = mocker.Mock()
    fake = SimpleNamespace(raw=True, incoming_bridge_services=["customReservedRawData0"], shared_pub_master=pub,
                           logger=mocker.Mock())
    StreamSession.message_handler(fake, dat)
    pub.send.assert_called_once_with("customReservedRawData0", dat)

  def test_raw_incoming_ignores_unrequested_service(self, mocker):
    dat = messaging.new_message(None, customReservedRawData0=b"x").to_bytes()
    pub = mocker.Mock()
    fake = SimpleNamespace(raw=True, incoming_bridge_services=["testJoystick"], shared_pub_master=pub, logger=mocker.Mock())
    StreamSession.message_handler(fake, dat)
    pub.send.assert_not_called()

  def test_schedule_teardown_delay(self, mocker):
    params = mocker.Mock()
    mocker.patch.object(webrtcd, "Params", return_value=params)
    loop = asyncio.new_event_loop()
    try:
      state = ServerState()
      loop.call_soon(schedule_teardown, state, 0.01)
      loop.run_until_complete(asyncio.sleep(0.05))
    finally:
      loop.close()
    params.put_bool.assert_called_once_with("IsLiveStreaming", False)

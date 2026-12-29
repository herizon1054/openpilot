# Copyright (c) 2026, Rick Lan
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, and/or sublicense,
# for non-commercial purposes only, subject to the following conditions:
#
# - The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
# - Commercial use (e.g. use in a product, service, or activity intended to
#   generate revenue) is prohibited without explicit written permission from
#   the copyright holder.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
# PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
# HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""Tier 2 — pure-logic unit tests (import the dashy_server package directly)."""

import os

from openpilot.common.test import OpenpilotTestCase
from dragonpilot.dashy.dashy_server import config, http, i18n
from dragonpilot.dashy.tests.helpers import tmp_path  # noqa: F401




class TestDashyUnits(OpenpilotTestCase):
  # ---- path safety ----
  def test_get_safe_path_within(self, tmp_path, monkeypatch):  # noqa: F811
    root = os.path.realpath(str(tmp_path))
    monkeypatch.setattr(config, "DEFAULT_DIR", root)
    assert http.get_safe_path("sub/dir") == os.path.join(root, "sub", "dir")
    assert http.get_safe_path("/") == root

  def test_get_safe_path_traversal_blocked(self, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "DEFAULT_DIR", os.path.realpath(str(tmp_path)))
    assert http.get_safe_path("../../../../etc/passwd") is None







  # ---- i18n map building ----
  def test_build_i18n_map_filters_header_and_empties(self, monkeypatch):
    class _Tr:
      _translations = {"": "hdr", "Hello": "Bonjour", "Empty": ""}

      def _ensure_loaded(self):
        pass

    monkeypatch.setattr(i18n, "dp_multilang", _Tr())
    assert i18n._build_i18n_map() == {"Hello": "Bonjour"}

  def test_build_i18n_map_reads_real_catalog(self, monkeypatch):
    # Guards against the wrapper's internals being renamed again: the mock above can't catch that.
    monkeypatch.setattr(i18n.base_multilang, "_language", "zh-CHT")
    assert i18n._build_i18n_map().get("Aggressive") == "積極"

  # ---- IPv6 listener ----
  def test_ipv6_listener_is_v6only_before_bind(self):
    # "::" without V6ONLY collides with the IPv4 listener on the same port. Uses a fake socket: CI may have no IPv6.
    calls = []

    class _Sock:
      def setsockopt(self, *args):
        calls.append(("opt", *args))

      def bind(self, addr):
        calls.append(("bind", addr))

      def getsockname(self):
        return ("::", 5088, 0, 0)

    srv = http.DashyServerV6.__new__(http.DashyServerV6)
    srv.socket, srv.server_address = _Sock(), ("::", 5088)
    srv.server_bind()
    v6only = ("opt", http.socket.IPPROTO_IPV6, http.socket.IPV6_V6ONLY, 1)
    assert v6only in calls and calls.index(v6only) < calls.index(("bind", ("::", 5088)))

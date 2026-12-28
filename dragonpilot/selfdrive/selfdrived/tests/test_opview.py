"""
Copyright (c) 2026, Rick Lan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, and/or sublicense,
for non-commercial purposes only, subject to the following conditions:

- The above copyright notice and this permission notice shall be included in
  all copies or substantial portions of the Software.
- Commercial use (e.g. use in a product, service, or activity intended to
  generate revenue) is prohibited without explicit written permission from
  the copyright holder.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Tests for opview's effect on selfdrived's process check.
"""
import unittest

from dragonpilot.selfdrive.selfdrived.opview import blocking_not_running


class TestBlockingNotRunning(unittest.TestCase):
  def test_off_is_upstream(self):
    for procs in (set(), {"webrtcd"}, {"stream_encoderd", "webrtcd"}, {"webrtcd", "modeld"}):
      with self.subTest(procs=procs):
        self.assertEqual(blocking_not_running(procs, False), procs)

  def test_on_ignores_only_the_display(self):
    self.assertEqual(blocking_not_running({"webrtcd", "stream_encoderd"}, True), set())
    self.assertEqual(blocking_not_running({"webrtcd", "modeld", "encoderd"}, True), {"modeld", "encoderd"})

  def test_input_is_not_mutated(self):
    procs = {"webrtcd", "modeld"}
    blocking_not_running(procs, True)
    self.assertEqual(procs, {"webrtcd", "modeld"})


if __name__ == "__main__":
  unittest.main()

import unittest
from unittest import mock

from dragonpilot.selfdrive.ui.lib import pending_params
from dragonpilot.selfdrive.ui.lib.pending_params import PendingParams


class SlowDisk(dict):
  """寫入要等 flush() 才看得到"""
  def __init__(self, **kw):
    super().__init__(**kw)
    self.queue = []

  def put(self, k, v):
    self.queue.append((k, v))

  put_bool = put

  def get_bool(self, k):
    return bool(self.get(k))

  def flush(self):
    self.update(self.queue)
    self.queue.clear()


class TestPendingParams(unittest.TestCase):
  def test_reads_back_before_and_after_the_disk_catches_up(self):
    d = SlowDisk(a=False, n=1)
    p = PendingParams(d)
    p.put_bool("a", True, block=True)
    p.put("n", 3)
    self.assertEqual((p.get_bool("a"), p.get("n"), d["a"]), (True, 3, False))
    d.flush()
    self.assertEqual((p.get_bool("a"), p.get("n")), (True, 3))
    d["a"], d["n"] = False, 2                      # 之後 dashy 改的要看得到
    self.assertEqual((p.get_bool("a"), p.get("n")), (False, 2))

  def test_gives_up_on_a_write_that_never_lands(self):
    p = PendingParams(SlowDisk(a=False))
    p.put_bool("a", True)
    with mock.patch.object(pending_params.time, "monotonic", return_value=pending_params.time.monotonic() + 11):
      self.assertFalse(p.get_bool("a"))


if __name__ == "__main__":
  unittest.main()

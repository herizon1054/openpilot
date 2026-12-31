"""dp - brand flags must not share bits. An IntFlag silently turns a duplicate into an alias, which is how
VolkswagenFlags.A0SnG became HAS_BSM and broke every VW without blind spot monitoring."""
import importlib
from enum import IntFlag

import pytest

from opendbc.car.values import BRANDS


@pytest.mark.parametrize("module", sorted({b.__module__ for b in BRANDS}))
def test_no_duplicate_bits(module):
  for name, cls in vars(importlib.import_module(module)).items():
    if isinstance(cls, type) and issubclass(cls, IntFlag) and cls is not IntFlag:
      aliases = {k: m.name for k, m in cls.__members__.items() if m.name != k}
      assert not aliases, f"{module}.{name}: {aliases}"

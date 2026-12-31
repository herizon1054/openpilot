#!/usr/bin/env python3
# dp - every alert text in events.py must have a msgid in app.pot so the
# UI tr_alert() can translate it (static strings and {} templates).
import ast
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[3]
EVENTS = BASE / "selfdrive/selfdrived/events.py"
POT = BASE / "selfdrive/ui/translations/app.pot"

ALERT_CLASSES = {'Alert', 'NoEntryAlert', 'SoftDisableAlert', 'UserSoftDisableAlert',
                 'ImmediateDisableAlert', 'UserImmediateDisableAlert', 'EngagementAlert',
                 'NormalPermanentAlert', 'StartupAlert'}


def _pot_msgids():
  text = POT.read_text(encoding='utf-8')
  ids = set()
  for m in re.finditer(r'msgid ((?:"(?:[^"\\]|\\.)*"\s*)+)', text):
    parts = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))
    ids.add(''.join(p.replace('\\n', '\n').replace('\\"', '"') for p in parts))
  return ids


def _event_texts():
  tree = ast.parse(EVENTS.read_text(encoding='utf-8'))
  texts = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Call) and getattr(node.func, 'id', '') in ALERT_CLASSES:
      for arg in list(node.args[:2]) + [kw.value for kw in node.keywords if kw.arg in ('alert_text_1', 'alert_text_2')]:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value:
          texts.add(arg.value)
        elif isinstance(arg, ast.JoinedStr):
          texts.add(''.join(v.value if isinstance(v, ast.Constant) else '{}' for v in arg.values))
    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
      for target in node.targets:
        if isinstance(target, ast.Attribute) and target.attr in ('alert_text_1', 'alert_text_2'):
          texts.add(node.value.value)
    if isinstance(node, ast.FunctionDef):
      for default in node.args.defaults:
        if isinstance(default, ast.Constant) and isinstance(default.value, str) and default.value:
          texts.add(default.value)
  return texts


def test_event_texts_in_pot():
  missing = sorted(t for t in _event_texts() if t not in _pot_msgids())
  assert not missing, f"alert texts missing from app.pot: {missing}"


if __name__ == "__main__":
  test_event_texts_in_pot()
  print("ok")

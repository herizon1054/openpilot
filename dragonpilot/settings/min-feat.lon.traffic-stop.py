from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Longitudinal",
    "key": "dp_lon_traffic_stop",
    "needs_restart": True,
    "type": "toggle_item",
    "title": lambda: tr("Traffic Stop (Beta)"),
    "description": lambda: tr("Uses the driving model's own planned trajectory to place a virtual stop line for red lights and stop signs, so the MPC brakes smoothly to it. Works with both the small and the big (chestnut) model. Above 50 km/h with opview connected, it only stops where opview's map shows an intersection ahead. With an intersection ahead (from opview) or a stationary lead, it also coasts or brakes lightly before the stop line, up to 130 km/h. The stop line itself works up to 82 km/h; above that it only slows down and will not stop the car. Ported from dplcc / carrot."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
    "lon_param": True,
  },
  {
    "section": "Longitudinal",
    "key": "dp_lon_traffic_stop_offset_m",
    "type": "spin_button_item",
    "title": lambda: tr("+ Stop Position Offset"),
    "description": lambda: tr("Positive = stop further back, negative = stop closer. Applied live."),
    "default": "0",
    "min_val": -5,
    "max_val": 5,
    "step": 1,
    "suffix": lambda: tr("m"),
    "depends_on": "dp_lon_traffic_stop == 1",
    "flags": "PERSISTENT",
    "param_type": "INT",
  },

]

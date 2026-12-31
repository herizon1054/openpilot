from dragonpilot.settings import tr

# dp - big driving models for the eGPU (chestnut), see dragonpilot/selfdrive/modeld/big_model.
# The manager itself (list, download, compile, use, delete) is not a generic item:
#   tici/tizi: selfdrive/ui/layouts/settings/big_model.py, the EGPU panel below dp in the settings sidebar
#   dashy:     the EGPU section, web/dist/js/bigmodel.js, which takes the place of the read-only item below
ITEMS = [
  {
    "section": "EGPU",
    "key": "dp_dev_big_model",
    "type": "text_display_item",
    "title": lambda: tr("Big Models (eGPU)"),
    "description": lambda: tr("Download, compile, use and delete the big driving models that run on an external GPU (chestnut)."),
    "condition": "DASHY",
    "flags": "PERSISTENT",
    "param_type": "STRING",
  },
  {"key": "dp_dev_big_model_request", "flags": "CLEAR_ON_MANAGER_START", "param_type": "JSON"},
  {"key": "dp_dev_big_model_status", "flags": "CLEAR_ON_MANAGER_START", "param_type": "JSON"},
]

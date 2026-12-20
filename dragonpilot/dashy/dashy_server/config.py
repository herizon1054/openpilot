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

"""Static configuration + shared constants for the dashy server."""

import logging
import os

from openpilot.common.hardware import PC

logger = logging.getLogger("dashy")

_HERE = os.path.dirname(__file__)

# --- Configuration ---
# DASHY_DATA_DIR overrides the drive-log/data directory (used by the file browser).
# Set only in tests to isolate against a temp dir; unset in production.
DEFAULT_DIR = os.path.realpath(os.environ.get("DASHY_DATA_DIR") or (os.path.join(_HERE, '..', '..') if PC else '/data/media/0/realdata'))
# dp training logs (accel_log.csv, ...) live in a dedicated dir OUTSIDE the drive-log dir,
# so they don't collide with loggerd's uploader/deleter (which walk realdata as segment
# dirs). DP_LOG_DIR overrides it (tests). Must match lon_accel_logger.py's LOG_DIR on device.
DP_LOG_DIR = os.path.realpath(os.environ.get("DP_LOG_DIR") or (os.path.join(_HERE, '..', '..') if PC else '/data/media/0/dp_logs'))
# Built web assets live at <dashy>/web/dist (this package is <dashy>/dashy_server).
WEB_DIST_PATH = os.path.realpath(os.path.join(_HERE, '..', 'web', 'dist'))
_WEB_DIST_REAL = WEB_DIST_PATH
CAR_PARAMS_CACHE_TTL = 30  # seconds

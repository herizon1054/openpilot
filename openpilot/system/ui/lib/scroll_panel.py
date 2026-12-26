import math
import time
from collections import deque
import raylib_nb as rl
from enum import IntEnum
from openpilot.system.ui.lib.application import gui_app, MouseEvent
from openpilot.common.filter_simple import FirstOrderFilter

# Scroll constants for smooth scrolling behavior
MOUSE_WHEEL_SCROLL_SPEED = 50
BOUNCE_RETURN_RATE = 5              # ~0.92 at 60fps
MIN_VELOCITY = 2                    # px/s, changes from auto scroll to steady state
MIN_VELOCITY_FOR_CLICKING = 2 * 60  # px/s, accepts clicks while auto scrolling below this velocity
DRAG_THRESHOLD = 12                 # pixels of movement to consider it a drag, not a click

# dp - fling velocity is the finger's average over its last moments, not a filter over single touch events.
# On tici/tizi the touch thread only runs while the renderer waits, so two events can be 0.1 ms apart (a huge
# velocity: the list jumps) or a whole frame apart, and a per-event filter also changes with the frame rate.
VELOCITY_WINDOW = 0.08              # s, movement before the release that counts
VELOCITY_MIN_SPAN = 1 / 60          # s, never divide by less than this
VELOCITY_HOLD_TIME = 0.08           # s, a finger resting this long before it lifts doesn't fling
MAX_VELOCITY = 12000                # px/s, faster than a finger moves on this screen
MAX_FRAME_DT = 0.1                  # s, a stalled frame or a hidden panel doesn't make the content leap

DEBUG = False


class ScrollState(IntEnum):
  IDLE = 0              # Not dragging, content may be bouncing or scrolling with inertia
  DRAGGING_CONTENT = 1  # User is actively dragging the content


class GuiScrollPanel:
  def __init__(self):
    self._scroll_state: ScrollState = ScrollState.IDLE
    self._last_mouse_y: float = 0.0
    self._start_mouse_y: float | None = None  # Track the initial mouse position for drag detection
    self._offset_filter_y = FirstOrderFilter(0.0, 0.1, 1 / gui_app.target_fps)
    self._velocity: float = 0.0  # px/s, of the content after the finger lifts
    self._finger_samples: deque[tuple[float, float]] = deque(maxlen=64)  # dp - (time, y) since the finger landed
    self._last_update_time: float | None = None

  def update(self, bounds: rl.Rectangle, content: rl.Rectangle) -> float:
    for mouse_event in gui_app.mouse_events:
      if mouse_event.slot == 0:
        self._handle_mouse_event(mouse_event, bounds, content)

    self._update_state(bounds, content)

    return float(self._offset_filter_y.x)

  def _frame_dt(self) -> float:
    # dp - the time that really passed: the frame rate changes while scrolling, and slow frames take longer
    now = time.monotonic()
    dt = 1 / gui_app.target_fps if self._last_update_time is None else now - self._last_update_time
    self._last_update_time = now
    return min(max(dt, 1e-3), MAX_FRAME_DT)

  def _update_state(self, bounds: rl.Rectangle, content: rl.Rectangle):
    dt = self._frame_dt()

    if DEBUG:
      rl.draw_rectangle_lines(0, 0, abs(int(self._velocity)), 10, rl.RED)

    # Handle mouse wheel
    self._offset_filter_y.x += rl.get_mouse_wheel_move() * MOUSE_WHEEL_SCROLL_SPEED

    max_scroll_distance = max(0, content.height - bounds.height)
    if self._scroll_state == ScrollState.IDLE:
      above_bounds, below_bounds = self._check_bounds(bounds, content)

      # Decay velocity when idle
      if abs(self._velocity) > MIN_VELOCITY:
        # Faster decay if bouncing back from out of bounds
        friction = math.exp(-BOUNCE_RETURN_RATE * dt)
        self._velocity *= friction ** 2 if (above_bounds or below_bounds) else friction
      else:
        self._velocity = 0.0

      if above_bounds or below_bounds:
        self._offset_filter_y.dt = dt
        self._offset_filter_y.update_alpha(0.1)
        if above_bounds:
          self._offset_filter_y.update(0)
        else:
          self._offset_filter_y.update(-max_scroll_distance)

      self._offset_filter_y.x += self._velocity * dt
      if self._velocity != 0.0:
        gui_app.request_smooth_scroll()  # dp - until the content comes to rest

    # Settle to exact bounds
    if abs(self._offset_filter_y.x) < 1e-2:
      self._offset_filter_y.x = 0.0
    elif abs(self._offset_filter_y.x + max_scroll_distance) < 1e-2:
      self._offset_filter_y.x = -max_scroll_distance

  def _handle_mouse_event(self, mouse_event: MouseEvent, bounds: rl.Rectangle, content: rl.Rectangle):
    y = mouse_event.pos.y
    if mouse_event.left_pressed:
      self._finger_samples.clear()
      self._finger_samples.append((mouse_event.t, y))
      self._start_mouse_y = None
    elif y != self._last_mouse_y:
      # the release can bring the last movement with it, when both came between two polls
      self._finger_samples.append((mouse_event.t, y))

    if self._scroll_state == ScrollState.IDLE:
      if rl.check_collision_point_rec(rl.Vector2(mouse_event.pos.x, y), bounds):
        if mouse_event.left_pressed:
          # Interrupt scrolling with new drag
          # TODO: stop scrolling with any tap, need to fix is_touch_valid
          if abs(self._velocity) > MIN_VELOCITY_FOR_CLICKING:
            self._scroll_state = ScrollState.DRAGGING_CONTENT
            self._velocity = 0.0

        if mouse_event.left_down:
          # a finger that landed outside, or before this panel showed, starts where it's first seen inside
          if self._start_mouse_y is None:
            self._start_mouse_y = y
          moved = y - self._start_mouse_y
          if abs(moved) > DRAG_THRESHOLD:
            self._scroll_state = ScrollState.DRAGGING_CONTENT
            self._velocity = 0.0
            # dp - with few events per frame this one can be far past the threshold, don't leave the content behind
            self._drag(moved - math.copysign(DRAG_THRESHOLD, moved), bounds, content)

    elif self._scroll_state == ScrollState.DRAGGING_CONTENT:
      self._drag(y - self._last_mouse_y, bounds, content)
      if mouse_event.left_released:
        self._velocity = self._release_velocity(mouse_event.t)
        if any(self._check_bounds(bounds, content)):
          self._velocity /= 3
        self._scroll_state = ScrollState.IDLE

    if mouse_event.left_released:
      self._start_mouse_y = None
    self._last_mouse_y = y

  def _drag(self, delta_y: float, bounds: rl.Rectangle, content: rl.Rectangle) -> None:
    # Rubber banding effect when out of bands
    if any(self._check_bounds(bounds, content)):
      delta_y /= 3
    self._offset_filter_y.x += delta_y

  def _release_velocity(self, release_time: float) -> float:
    samples = list(self._finger_samples)
    if not samples or release_time - samples[-1][0] > VELOCITY_HOLD_TIME:
      return 0.0
    # movement that came with the release was seen late, up to a frame after the finger lifted: its time can't be trusted
    if len(samples) > 2 and samples[-1][0] == release_time and samples[-2][0] - samples[0][0] >= VELOCITY_MIN_SPAN:
      samples.pop()
    last_t, last_y = samples[-1]
    first_t, first_y = next(s for s in samples if last_t - s[0] <= VELOCITY_WINDOW)
    velocity = (last_y - first_y) / max(last_t - first_t, VELOCITY_MIN_SPAN)
    return max(-MAX_VELOCITY, min(MAX_VELOCITY, velocity))

  def _check_bounds(self, bounds: rl.Rectangle, content: rl.Rectangle) -> tuple[bool, bool]:
    max_scroll_distance = max(0, content.height - bounds.height)
    above_bounds = self._offset_filter_y.x > 0
    below_bounds = self._offset_filter_y.x < -max_scroll_distance
    return above_bounds, below_bounds

  def is_touch_valid(self):
    return self._scroll_state == ScrollState.IDLE and abs(self._velocity) < MIN_VELOCITY_FOR_CLICKING

  def set_offset(self, position: float) -> None:
    self._offset_filter_y.x = position
    self._velocity = 0.0
    self._scroll_state = ScrollState.IDLE

  @property
  def offset(self) -> float:
    return float(self._offset_filter_y.x)

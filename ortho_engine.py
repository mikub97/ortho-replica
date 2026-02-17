"""
ortho_engine.py — Pure game logic for ORTHO. Zero pygame imports.

OrthoEngine encapsulates all game state: ball position, path segments,
score, episode tracking, collision detection and reward computation.
It is fully importable without a display.
"""

import math
from enum import Enum
from typing import Dict, Any, Tuple, Optional

# ── Path constants (no rendering values here) ─────────────────────────────────
SCREEN_WIDTH  = 1200
SCREEN_HEIGHT = 1200
BALL_RADIUS   = 15
PATH_WIDTH    = 40
BALL_SPEED    = 4          # pixels per step
GOAL_RADIUS   = 30


class Direction(Enum):
    HORIZONTAL = 1
    VERTICAL   = 2


# Default reward values (override via reward_config dict)
DEFAULT_REWARDS: Dict[str, float] = {
    "REWARD_GOAL":       100,
    "REWARD_FAIL":       -50,
    "REWARD_ON_PATH":      1,
    "REWARD_CENTER":       1,
    "REWARD_COORD":        1,
    "EXPLORATION_BONUS":  10,
    "REVISIT_PENALTY":    -3,
    "PROGRESS_REWARD":     5,
}


def _simple_maze():
    """Return the canonical 5-segment ORTHO path."""
    return [
        {"start": (100,  600), "end": (400,  600), "dir": Direction.HORIZONTAL},
        {"start": (400,  600), "end": (400,  800), "dir": Direction.VERTICAL},
        {"start": (400,  800), "end": (700,  800), "dir": Direction.HORIZONTAL},
        {"start": (700,  800), "end": (700,  400), "dir": Direction.VERTICAL},
        {"start": (700,  400), "end": (1100, 400), "dir": Direction.HORIZONTAL},
    ]


def _normalize_segments(segments) -> list:
    """
    Normalise a list of path-segment dicts so each ``"dir"`` value is a
    :class:`Direction` enum member.

    Accepts either ``Direction`` enum values *or* the strings
    ``"horizontal"`` / ``"vertical"`` (case-insensitive).  Tuples/lists are
    also accepted for ``"start"`` and ``"end"`` and are left as-is.
    """
    result = []
    for seg in segments:
        d = seg["dir"]
        if isinstance(d, str):
            d_lower = d.lower()
            if d_lower == "horizontal":
                d = Direction.HORIZONTAL
            elif d_lower == "vertical":
                d = Direction.VERTICAL
            else:
                raise ValueError(
                    f"Unknown direction string {d!r}; expected 'horizontal' or 'vertical'"
                )
        # Coerce start/end to plain tuples so they are always indexable
        start = tuple(seg["start"])
        end   = tuple(seg["end"])
        result.append({"start": start, "end": end, "dir": d})
    return result


class OrthoEngine:
    """
    Pure game-logic engine for ORTHO.

    Usage
    -----
    engine = OrthoEngine()
    state  = engine.reset()
    while True:
        state, rx, ry, done, info = engine.step(action_x, action_y)
        if done:
            state = engine.reset()

    Action space (per axis): 0 = negative (left/up), 1 = positive (right/down), 2 = stay
    """

    # ── Construction ──────────────────────────────────────────────────────────

    def __init__(
        self,
        reward_config: Optional[Dict[str, float]] = None,
        path_segments=None,
        ball_start: Optional[Tuple[int, int]] = None,
        goal: Optional[Tuple[int, int]] = None,
        ball_speed: int = BALL_SPEED,
        game_id: str = "",
    ):
        self.game_id = game_id
        self.ball_speed = ball_speed

        # Merge reward config with defaults
        self.rewards = dict(DEFAULT_REWARDS)
        if reward_config:
            self.rewards.update(reward_config)

        # Path definition — normalise direction values (string → enum)
        raw_segments = path_segments if path_segments is not None else _simple_maze()
        self.path_segments = _normalize_segments(raw_segments)

        # Ball start: explicit override > first segment start
        if ball_start is not None:
            self._ball_start: Tuple[float, float] = (float(ball_start[0]), float(ball_start[1]))
        else:
            self._ball_start = (
                float(self.path_segments[0]["start"][0]),
                float(self.path_segments[0]["start"][1]),
            )

        # Goal: explicit override > last segment end
        if goal is not None:
            self.goal_pos: Tuple[int, int] = tuple(goal)
        else:
            self.goal_pos = self.path_segments[-1]["end"]

        # Global exploration tracking (persists across episodes)
        self._visited_cells_global: set = set()
        self._exploration_cell_size: int = 30

        # Per-episode state (initialised properly in reset())
        self.ball_x: float = 0.0
        self.ball_y: float = 0.0
        self.current_segment: int = 0
        self.steps: int = 0
        self.episode: int = 0
        self.game_over: bool = False
        self.success: bool = False
        self._episode_cells: Dict[tuple, int] = {}
        self._prev_goal_dist: float = 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    def reset(self) -> Dict[str, Any]:
        """Start a new episode and return the initial state."""
        self.ball_x, self.ball_y = self._ball_start
        self.current_segment = 0
        self.steps = 0
        self.episode += 1
        self.game_over = False
        self.success = False
        self._episode_cells = {}

        self._prev_goal_dist = math.hypot(
            self.ball_x - self.goal_pos[0],
            self.ball_y - self.goal_pos[1],
        )

        return self._build_state()

    def step(
        self, action_x: int, action_y: int
    ) -> Tuple[Dict[str, Any], float, float, bool, Dict[str, Any]]:
        """
        Advance the simulation by one step.

        Parameters
        ----------
        action_x : int   0=left, 1=right, 2=stay
        action_y : int   0=up,   1=down,  2=stay

        Returns
        -------
        state    : dict
        reward_x : float
        reward_y : float
        done     : bool
        info     : dict   (contains 'success', 'steps', 'episode', etc.)
        """
        if self.game_over or self.success:
            state = self._build_state()
            return state, 0.0, 0.0, True, self._build_info(success=self.success)

        self.steps += 1

        # ── Compute movement ──────────────────────────────────────────────────
        dx = self._action_to_delta(action_x)
        dy = self._action_to_delta(action_y)

        new_x = self.ball_x + dx * self.ball_speed
        new_y = self.ball_y + dy * self.ball_speed

        # ── Collision / path check ────────────────────────────────────────────
        if self.is_on_path(new_x, new_y):
            self.ball_x = new_x
            self.ball_y = new_y
            on_path = True
        else:
            # Ball fell off path — keep current position for state reporting
            on_path = False
            self.game_over = True

        # ── Segment advancement ───────────────────────────────────────────────
        if on_path:
            self._advance_segment()

        # ── Goal check ────────────────────────────────────────────────────────
        if on_path and self._at_goal():
            self.success = True

        done = self.game_over or self.success

        # ── Reward signals ────────────────────────────────────────────────────
        reward_x, reward_y = self._compute_rewards(
            on_path=on_path,
            success=self.success,
            game_over=self.game_over,
            action_x=action_x,
            action_y=action_y,
        )

        state = self._build_state()
        info  = self._build_info(success=self.success)
        return state, reward_x, reward_y, done, info

    # ── Path geometry ─────────────────────────────────────────────────────────

    def is_on_path(self, x: float, y: float) -> bool:
        """Return True if (x, y) lies within any path segment."""
        hw = PATH_WIDTH / 2
        for seg in self.path_segments:
            sx, sy = seg["start"]
            ex, ey = seg["end"]
            if seg["dir"] == Direction.HORIZONTAL:
                if (min(sx, ex) - hw <= x <= max(sx, ex) + hw
                        and sy - hw <= y <= sy + hw):
                    return True
            else:
                if (sx - hw <= x <= sx + hw
                        and min(sy, ey) - hw <= y <= max(sy, ey) + hw):
                    return True
        return False

    def get_path_center(self) -> Tuple[float, float]:
        """Return the path-centre (x, y) nearest to the ball on the current segment."""
        if self.current_segment >= len(self.path_segments):
            return self.ball_x, self.ball_y

        seg  = self.path_segments[self.current_segment]
        sx, sy = seg["start"]
        ex, ey = seg["end"]

        if seg["dir"] == Direction.HORIZONTAL:
            t    = max(0.0, min(1.0, (self.ball_x - min(sx, ex)) / max(abs(ex - sx), 1)))
            return sx + (ex - sx) * t, float(sy)
        else:
            t    = max(0.0, min(1.0, (self.ball_y - min(sy, ey)) / max(abs(ey - sy), 1)))
            return float(sx), sy + (ey - sy) * t

    def distance_to_path_center(self) -> float:
        pcx, pcy = self.get_path_center()
        return math.hypot(self.ball_x - pcx, self.ball_y - pcy)

    def get_current_segment_dir(self) -> Direction:
        if self.current_segment < len(self.path_segments):
            return self.path_segments[self.current_segment]["dir"]
        return Direction.HORIZONTAL

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _action_to_delta(action: int) -> int:
        """Convert action index to signed unit displacement."""
        if action == 0:
            return -1
        if action == 1:
            return 1
        return 0                  # action == 2 → stay

    def _advance_segment(self):
        """Advance current_segment if the ball is near the end of it."""
        if self.current_segment >= len(self.path_segments) - 1:
            return
        seg = self.path_segments[self.current_segment]
        ex, ey = seg["end"]
        if seg["dir"] == Direction.HORIZONTAL:
            if abs(self.ball_x - ex) < 20:
                self.current_segment += 1
        else:
            if abs(self.ball_y - ey) < 20:
                self.current_segment += 1

    def _at_goal(self) -> bool:
        return math.hypot(
            self.ball_x - self.goal_pos[0],
            self.ball_y - self.goal_pos[1]
        ) < GOAL_RADIUS

    def _compute_rewards(
        self,
        on_path: bool,
        success: bool,
        game_over: bool,
        action_x: int,
        action_y: int,
    ) -> Tuple[float, float]:
        """Compute shared reward signal (identical for both agents)."""
        r = self.rewards

        if success:
            base = r["REWARD_GOAL"]
        elif game_over:
            base = r["REWARD_FAIL"]
        elif on_path:
            # Base on-path reward
            base = r["REWARD_ON_PATH"]

            # Centre bonus
            dist = self.distance_to_path_center()
            centre_bonus = max(0.0, r["REWARD_CENTER"] - dist / (PATH_WIDTH / 4))
            base += centre_bonus

            # Coordination bonus: both agents actively moving on horiz segment
            seg_dir = self.get_current_segment_dir()
            if (seg_dir == Direction.HORIZONTAL
                    and action_x != 2 and action_y != 2):
                base += r["REWARD_COORD"]

            # Exploration bonus (first global visit to this grid cell)
            cell = (
                int(self.ball_x / self._exploration_cell_size),
                int(self.ball_y / self._exploration_cell_size),
            )
            if cell not in self._visited_cells_global:
                self._visited_cells_global.add(cell)
                base += r["EXPLORATION_BONUS"]

            # Revisit penalty (visited this episode already)
            visit_count = self._episode_cells.get(cell, 0)
            if visit_count > 0:
                base += r["REVISIT_PENALTY"]
            self._episode_cells[cell] = visit_count + 1

            # Progress reward (moved closer to goal)
            goal_dist = math.hypot(
                self.ball_x - self.goal_pos[0],
                self.ball_y - self.goal_pos[1],
            )
            if goal_dist < self._prev_goal_dist:
                base += r["PROGRESS_REWARD"]
            self._prev_goal_dist = goal_dist
        else:
            base = -2.0   # off-path penalty (shouldn't normally reach here)

        return base, base   # symmetric shared reward

    def _build_state(self) -> Dict[str, Any]:
        pcx, pcy = self.get_path_center()
        seg_dir = self.get_current_segment_dir()
        seg_idx = min(self.current_segment, len(self.path_segments) - 1)
        seg     = self.path_segments[seg_idx]
        seg_end_x, seg_end_y = seg["end"]
        return {
            "game_id":           self.game_id,
            "ball_x":            self.ball_x,
            "ball_y":            self.ball_y,
            "path_center_x":     pcx,
            "path_center_y":     pcy,
            "current_segment":   self.current_segment,
            "total_segments":    len(self.path_segments),
            "segment_dir":       seg_dir,
            "segment_dir_bit":   1 if seg_dir == Direction.HORIZONTAL else 0,
            "segment_end_x":     seg_end_x,
            "segment_end_y":     seg_end_y,
            "distance_to_path":  self.distance_to_path_center(),
            "goal_pos":          self.goal_pos,
            "steps":             self.steps,
            "episode":           self.episode,
            "on_path":           self.is_on_path(self.ball_x, self.ball_y),
            # Relative displacement from path centre (useful for agents)
            "dx_from_center":    self.ball_x - pcx,
            "dy_from_center":    self.ball_y - pcy,
            # Full path for renderer (serialised so no enum leaks out)
            "path_segments":     [
                {
                    "start": seg_["start"],
                    "end":   seg_["end"],
                    "dir":   seg_["dir"],   # Direction enum — renderer can handle
                }
                for seg_ in self.path_segments
            ],
        }

    def _build_info(self, success: bool) -> Dict[str, Any]:
        return {
            "success":         success,
            "game_over":       self.game_over,
            "steps":           self.steps,
            "episode":         self.episode,
            "current_segment": self.current_segment,
            "total_segments":  len(self.path_segments),
            "explored_cells":  len(self._visited_cells_global),
        }

    # ── Convenience properties ────────────────────────────────────────────────

    @property
    def done(self) -> bool:
        return self.game_over or self.success

    def get_state(self) -> Dict[str, Any]:
        """Return current state without stepping."""
        return self._build_state()

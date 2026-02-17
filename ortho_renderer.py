"""
ortho_renderer.py — Pygame rendering for ORTHO engine states.

OrthoRenderer is the only file that imports pygame.
It accepts a list of engine state dicts and draws them tiled.

Usage (single game)
-------------------
renderer = OrthoRenderer(n_games=1)
renderer.render([engine.get_state()])

Usage (4-game tiled 2×2 grid)
------------------------------
renderer = OrthoRenderer(n_games=4)
renderer.render([e.get_state() for e in engines])
"""

import math
import sys
from typing import Any, Dict, List, Optional, Tuple

import pygame

# ── Visual constants ──────────────────────────────────────────────────────────
CELL_SIZE       = 600           # Each game tile size (pixels, used for ≤2 games)
MAX_WIN_W       = 1800          # Max window width in pixels
MAX_WIN_H       = 1000          # Max window height in pixels
PATH_WIDTH      = 40
BALL_RADIUS     = 15

WALL_COLOR       = (50,  50,  80)
PATH_COLOR       = (255, 255, 100)
BALL_COLOR       = (255, 255, 255)
BACKGROUND_COLOR = (30,  30,  40)
GOAL_COLOR       = (0,   255,  0)
TEXT_COLOR       = (220, 220, 255)
AGENT_X_COLOR    = (255, 100, 100)   # Red  – X-axis agent indicator
AGENT_Y_COLOR    = (100, 200, 255)   # Blue – Y-axis agent indicator
BORDER_COLOR     = (80,  80, 120)

# Original game coordinates are in 1200×1200
_GAME_SIZE = 1200


class OrthoRenderer:
    """
    Pygame-backed renderer that can display one or many ORTHO games
    tiled in a single window.

    Parameters
    ----------
    n_games  : Total number of games to display (determines window size).
    fps      : Target frame-rate (for clock.tick calls).
    title    : Window caption.
    """

    def __init__(
        self,
        n_games:  int = 1,
        fps:      int = 60,
        title:    str = "ORTHO",
    ):
        self.n_games   = n_games
        self.fps       = fps

        # Auto-calculate grid layout to maximise tile size within MAX_WIN_W × MAX_WIN_H
        best_cols, best_cell = 1, 0
        for cols in range(1, n_games + 1):
            rows = math.ceil(n_games / cols)
            cell = min(MAX_WIN_W // cols, MAX_WIN_H // rows, CELL_SIZE)
            if cell > best_cell:
                best_cols, best_cell = cols, cell

        self._cols     = best_cols
        self._rows     = math.ceil(n_games / self._cols)
        self._cell     = best_cell
        self._win_w    = self._cols * self._cell
        self._win_h    = self._rows * self._cell
        self._sc       = self._cell / _GAME_SIZE   # scale factor

        self._initialized = False
        self._screen: Optional[pygame.Surface] = None
        self._clock:  Optional[pygame.time.Clock] = None
        self._font:   Optional[pygame.font.Font]  = None
        self._sfont:  Optional[pygame.font.Font]  = None
        self.title    = title

    # ── Scaling helpers ────────────────────────────────────────────────────────

    def _s(self, v: float) -> int:
        """Scale a game-coordinate value to screen pixels."""
        return int(v * self._sc)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def init(self) -> None:
        """Initialise pygame display (idempotent)."""
        if self._initialized:
            return
        pygame.init()
        self._screen = pygame.display.set_mode((self._win_w, self._win_h))
        pygame.display.set_caption(self.title)
        self._clock  = pygame.time.Clock()
        self._font   = pygame.font.SysFont(None, max(14, self._s(56)))
        self._sfont  = pygame.font.SysFont(None, max(10, self._s(40)))
        self._initialized = True

    def quit(self) -> None:
        if self._initialized:
            pygame.quit()
            self._initialized = False

    # ── Main render call ──────────────────────────────────────────────────────

    def render(
        self,
        engine_states:  List[Dict[str, Any]],
        agent_x_stats:  Optional[List[Dict]] = None,
        agent_y_stats:  Optional[List[Dict]] = None,
    ) -> bool:
        """
        Draw all engine states.  Returns False if the user closed the window.

        Parameters
        ----------
        engine_states  : List of state dicts from OrthoEngine.get_state()
        agent_x_stats  : Optional list of stat dicts for X-agents (one per game)
        agent_y_stats  : Optional list of stat dicts for Y-agents (one per game)
        """
        self.init()

        # Process events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False

        self._screen.fill(BACKGROUND_COLOR)

        for idx, state in enumerate(engine_states):
            col = idx % self._cols
            row = idx // self._cols
            ox  = col * self._cell
            oy  = row * self._cell

            ax_stats = (agent_x_stats[idx] if agent_x_stats and idx < len(agent_x_stats)
                        else None)
            ay_stats = (agent_y_stats[idx] if agent_y_stats and idx < len(agent_y_stats)
                        else None)

            self._draw_game(state, ox, oy, idx, ax_stats, ay_stats)

        pygame.display.flip()
        self._clock.tick(self.fps)
        return True

    # ── Process pygame events (call from outer loop) ──────────────────────────

    def pump_events(self) -> bool:
        """
        Poll pygame events; return False if the window was closed.
        Call this when not rendering every frame.
        """
        pygame.event.pump()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
        return True

    # ── Per-tile drawing ──────────────────────────────────────────────────────

    def _draw_game(
        self,
        state:     Dict[str, Any],
        ox:        int,
        oy:        int,
        game_idx:  int,
        ax_stats:  Optional[Dict],
        ay_stats:  Optional[Dict],
    ) -> None:
        s = self._s
        cell = self._cell

        # Tile background
        tile_rect = pygame.Rect(ox, oy, cell, cell)
        pygame.draw.rect(self._screen, BACKGROUND_COLOR, tile_rect)

        from ortho_engine import _simple_maze, Direction as Dir

        segments = state.get("path_segments") or _simple_maze()
        goal_pos = state.get("goal_pos", (1100, 400))
        bx       = state.get("ball_x", 100)
        by       = state.get("ball_y", 600)
        seg_idx  = state.get("current_segment", 0)
        n_segs   = state.get("total_segments", len(segments))
        ep       = state.get("episode", 0)
        steps    = state.get("steps", 0)
        on_path  = state.get("on_path", True)

        hw = s(PATH_WIDTH / 2)

        # ── Path segments ──────────────────────────────────────────────────
        for i, seg in enumerate(segments):
            sx, sy = seg["start"]
            ex, ey = seg["end"]
            colour = (200, 200, 80) if i < seg_idx else PATH_COLOR

            if seg["dir"] == Dir.HORIZONTAL:
                r = pygame.Rect(
                    ox + s(min(sx, ex)) - hw,
                    oy + s(sy)          - hw,
                    s(abs(ex - sx)) + 2 * hw,
                    2 * hw,
                )
            else:
                r = pygame.Rect(
                    ox + s(sx)          - hw,
                    oy + s(min(sy, ey)) - hw,
                    2 * hw,
                    s(abs(ey - sy)) + 2 * hw,
                )
            pygame.draw.rect(self._screen, colour, r)

        # ── Goal ──────────────────────────────────────────────────────────
        gx, gy = goal_pos
        pygame.draw.circle(self._screen, GOAL_COLOR,
                           (ox + s(gx), oy + s(gy)), max(2, s(25)))

        # ── Ball ──────────────────────────────────────────────────────────
        ball_col = BALL_COLOR if on_path else (255, 60, 60)
        pygame.draw.circle(
            self._screen, ball_col,
            (ox + s(bx), oy + s(by)),
            max(2, s(BALL_RADIUS)),
        )

        # Axis control indicators
        bxi, byi = ox + s(bx), oy + s(by)
        arm = max(4, s(30))
        pygame.draw.line(self._screen, AGENT_X_COLOR,
                         (bxi, byi - arm), (bxi, byi + arm), 2)
        pygame.draw.line(self._screen, AGENT_Y_COLOR,
                         (bxi - arm, byi), (bxi + arm, byi), 2)

        # ── Tile border ───────────────────────────────────────────────────
        pygame.draw.rect(self._screen, BORDER_COLOR, tile_rect, 2)

        # ── HUD text ──────────────────────────────────────────────────────
        game_id = state.get("game_id", "")
        title = game_id if game_id else f"Game {game_idx + 1}"
        lines = [title]

        # Agent names
        ax_name = ax_stats.get("name", "?") if ax_stats else "?"
        ay_name = ay_stats.get("name", "?") if ay_stats else "?"
        lines.append(f"X:{ax_name}  Y:{ay_name}")

        lines.append(f"Ep:{ep}  Step:{steps}  Seg:{seg_idx + 1}/{n_segs}")

        if ax_stats:
            sr  = ax_stats.get("success_rate", 0)
            eps = ax_stats.get("exploration_rate", None)
            eps_str = f" e:{eps:.3f}" if isinstance(eps, float) else ""
            lines.append(f"X-SR:{sr:.1%}{eps_str}")
        if ay_stats:
            sr  = ay_stats.get("success_rate", 0)
            eps = ay_stats.get("exploration_rate", None)
            eps_str = f" e:{eps:.3f}" if isinstance(eps, float) else ""
            lines.append(f"Y-SR:{sr:.1%}{eps_str}")

        line_h = max(10, self._sfont.get_height())
        for i, txt in enumerate(lines):
            surf = self._sfont.render(txt, True, TEXT_COLOR)
            self._screen.blit(surf, (ox + 4, oy + 4 + i * line_h))

    # ── Convenience tiled render ──────────────────────────────────────────────

    @staticmethod
    def tile_count_for(n_games: int) -> Tuple[int, int]:
        """Return (cols, rows) for a grid that fits n_games."""
        cols = min(n_games, 5)
        rows = math.ceil(n_games / cols)
        return cols, rows

"""
ortho_two_agents.py — Two Q-learning agents playing ORTHO together.

Refactored to use OrthoEngine + QLearningAgent + OrthoRenderer while
preserving identical CLI behaviour and the live rules editor (E key).

Controls
--------
  ↑ / ↓   Simulation speed (steps per frame)
  R        Restart episode
  P        Pause / resume
  S        Toggle stats overlay
  E        Toggle live rules editor
  1–8      Select rule in editor
  + / =    Increase selected rule value
  -        Decrease selected rule value
  L        Save Q-tables now
  ESC      Quit
"""

import json
import os
import sys

import pygame

from ortho_agent  import QLearningAgent
from ortho_engine import OrthoEngine

# ── Rule / config management ─────────────────────────────────────────────────

RULE_KEYS   = ['REWARD_GOAL', 'REWARD_FAIL', 'REWARD_ON_PATH',
               'REWARD_CENTER', 'REWARD_COORD',
               'EXPLORATION_BONUS', 'REVISIT_PENALTY', 'PROGRESS_REWARD']
RULE_LABELS = ['Goal reward', 'Fail penalty', 'On-path base',
               'Centre bonus', 'Coord bonus',
               'Explore bonus', 'Revisit penalty', 'Progress reward']
RULE_STEPS  = [5, 5, 1, 1, 1, 1, 1, 1]

CONFIG_PATH = 'config.json'

_DEFAULT_REWARDS = {
    'REWARD_GOAL':       100,
    'REWARD_FAIL':       -50,
    'REWARD_ON_PATH':      1,
    'REWARD_CENTER':       1,
    'REWARD_COORD':        1,
    'EXPLORATION_BONUS':  10,
    'REVISIT_PENALTY':    -3,
    'PROGRESS_REWARD':     5,
}


def load_config() -> dict:
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH) as f:
                cfg = json.load(f)
            merged = dict(_DEFAULT_REWARDS)
            merged.update({k: cfg[k] for k in RULE_KEYS if k in cfg})
            print(f"Config loaded from {CONFIG_PATH}")
            return merged
        except Exception as e:
            print(f"Could not load {CONFIG_PATH}: {e} — using defaults")
    else:
        save_config(_DEFAULT_REWARDS)
        print(f"Created {CONFIG_PATH} with default values")
    return dict(_DEFAULT_REWARDS)


def save_config(cfg: dict) -> None:
    with open(CONFIG_PATH, 'w') as f:
        json.dump({k: cfg[k] for k in RULE_KEYS}, f, indent=2)


# ── Visual constants ─────────────────────────────────────────────────────────

SCREEN_WIDTH  = 1200
SCREEN_HEIGHT = 1200
PATH_WIDTH    = 40
BALL_RADIUS   = 15

WALL_COLOR       = (50,  50,  80)
PATH_COLOR       = (255, 255, 100)
BALL_COLOR       = (255, 255, 255)
BACKGROUND_COLOR = (30,  30,  40)
GOAL_COLOR       = (0,   255,  0)
TEXT_COLOR       = (220, 220, 255)
AGENT1_COLOR     = (255, 100, 100)   # Red  – X-axis agent
AGENT2_COLOR     = (100, 200, 255)   # Blue – Y-axis agent


# ── Main game class ───────────────────────────────────────────────────────────

class ORTHOTwoAgents:
    """
    Two Q-learning agents driving an OrthoEngine.

    Agent X controls the x-axis (horizontal), Agent Y the y-axis (vertical).
    Rendering is done inline here (not via OrthoRenderer) so the live rules
    editor panel can access the game class state directly.
    """

    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("ORTHO – Two Learning Agents Playing Together")

        self.font   = pygame.font.SysFont(None, 36)
        self.sfont  = pygame.font.SysFont(None, 24)

        # Load reward config
        self.reward_cfg = load_config()

        # Build engine
        self.engine = OrthoEngine(reward_config=self.reward_cfg)
        self._path_segments = self.engine.path_segments
        self.goal_pos       = self.engine.goal_pos

        # Build agents
        self.agent_x = QLearningAgent(
            name="Agent1-X", axis="x",
            pkl_path="ortho_agent1_q_table.pkl",
        )
        self.agent_y = QLearningAgent(
            name="Agent2-Y", axis="y",
            pkl_path="ortho_agent2_q_table.pkl",
        )

        # UI state
        self.show_stats   = True
        self.paused       = False
        self.show_rules   = False
        self.selected_rule = 0
        self.sim_speed    = 1        # steps per frame

        # Episode tracking
        self.current_episode = 0
        self._last_ax        = 2
        self._last_ay        = 2

        # Start first episode
        self._state  = self.engine.reset()
        self.current_episode += 1

    # ── Game loop ─────────────────────────────────────────────────────────────

    def reset_episode(self):
        """Reset the engine and agent episode bookkeeping."""
        self.agent_x.on_episode_end(self.engine.success)
        self.agent_y.on_episode_end(self.engine.success)
        self._state = self.engine.reset()
        self.current_episode += 1
        self._last_ax = 2
        self._last_ay = 2
        self.agent_x.on_episode_start()
        self.agent_y.on_episode_start()

    def _rebuild_engine_reward(self):
        """Re-create the engine with updated reward config."""
        ball_x  = self.engine.ball_x
        ball_y  = self.engine.ball_y
        self.engine = OrthoEngine(reward_config=self.reward_cfg)
        self._state = self.engine.reset()

    def update(self):
        if self.engine.done or self.paused:
            return

        # Inject partner's last action into state for conditioned lookup
        state_for_x = dict(self._state)
        state_for_x["other_action"] = self._last_ay

        state_for_y = dict(self._state)
        state_for_y["other_action"] = self._last_ax

        ax = self.agent_x.select_action(state_for_x)
        ay = self.agent_y.select_action(state_for_y)
        self._last_ax = ax
        self._last_ay = ay

        next_state, rx, ry, done, info = self.engine.step(ax, ay)

        # Build next-states with partner action embedded
        ns_x = dict(next_state); ns_x["other_action"] = ay
        ns_y = dict(next_state); ns_y["other_action"] = ax

        self.agent_x.update(state_for_x, ax, rx, ns_x, done)
        self.agent_y.update(state_for_y, ay, ry, ns_y, done)

        self._state = next_state

    def draw(self):
        self.screen.fill(BACKGROUND_COLOR)
        hw = PATH_WIDTH // 2

        # ── Path ──────────────────────────────────────────────────────────
        for seg in self._path_segments:
            sx, sy = seg["start"]
            ex, ey = seg["end"]
            from ortho_engine import Direction
            if seg["dir"] == Direction.HORIZONTAL:
                r = pygame.Rect(min(sx,ex)-hw, sy-hw,
                                abs(ex-sx)+PATH_WIDTH, PATH_WIDTH)
            else:
                r = pygame.Rect(sx-hw, min(sy,ey)-hw,
                                PATH_WIDTH, abs(ey-sy)+PATH_WIDTH)
            pygame.draw.rect(self.screen, PATH_COLOR, r)

        # ── Goal ──────────────────────────────────────────────────────────
        pygame.draw.circle(self.screen, GOAL_COLOR, self.goal_pos, 25)

        # ── Ball ──────────────────────────────────────────────────────────
        bx = int(self.engine.ball_x)
        by = int(self.engine.ball_y)
        pygame.draw.circle(self.screen, BALL_COLOR, (bx, by), BALL_RADIUS)

        # Axis indicators
        pygame.draw.line(self.screen, AGENT1_COLOR,
                         (bx, by-30), (bx, by+30), 3)
        pygame.draw.line(self.screen, AGENT2_COLOR,
                         (bx-30, by), (bx+30, by), 3)

        # ── HUD ───────────────────────────────────────────────────────────
        info_lines = [
            "ORTHO – Two Learning Agents Playing Together",
            "Red Agent: Controls X-axis (horizontal)",
            "Blue Agent: Controls Y-axis (vertical)",
            "Both learn through reinforcement learning!",
            f"Episode: {self.current_episode}",
        ]
        for i, txt in enumerate(info_lines):
            self.screen.blit(
                self.sfont.render(txt, True, TEXT_COLOR), (20, 20 + i * 25))

        seg_idx = self.engine.current_segment
        n_segs  = len(self._path_segments)
        stats_line = (f"Steps: {self.engine.steps} | "
                      f"Seg: {seg_idx+1}/{n_segs} | "
                      f"Explored: {len(self.engine._visited_cells_global)} cells")
        self.screen.blit(
            self.font.render(stats_line, True, TEXT_COLOR),
            (20, SCREEN_HEIGHT - 180))

        # Agent stats
        if self.show_stats:
            ax_s = self.agent_x.get_stats()
            ay_s = self.agent_y.get_stats()

            lines_x = [
                "Agent 1 (X-axis):",
                f"  Success: {ax_s['success_rate']:.1%}",
                f"  Explore: {ax_s.get('exploration_rate', '?'):.3f}",
                f"  States:  {ax_s.get('q_table_size', '?')}",
            ]
            lines_y = [
                "Agent 2 (Y-axis):",
                f"  Success: {ay_s['success_rate']:.1%}",
                f"  Explore: {ay_s.get('exploration_rate', '?'):.3f}",
                f"  States:  {ay_s.get('q_table_size', '?')}",
            ]
            for i, line in enumerate(lines_x):
                self.screen.blit(
                    self.sfont.render(line, True, AGENT1_COLOR),
                    (20, SCREEN_HEIGHT - 120 + i * 25))
            for i, line in enumerate(lines_y):
                self.screen.blit(
                    self.sfont.render(line, True, AGENT2_COLOR),
                    (SCREEN_WIDTH - 260, SCREEN_HEIGHT - 120 + i * 25))

        # Controls legend
        stats_lbl = "ON" if self.show_stats else "OFF"
        rules_lbl = "ON" if self.show_rules else "OFF"
        ctrls = [
            "Controls:",
            f"↑/↓  Speed: {self.sim_speed}x",
            "R    Restart",
            "P    Pause/Resume",
            f"S    Stats: {stats_lbl}",
            f"E    Rules: {rules_lbl}",
            "L    Save progress",
            "ESC  Quit",
        ]
        for i, txt in enumerate(ctrls):
            self.screen.blit(
                self.sfont.render(txt, True, (200, 200, 100)),
                (SCREEN_WIDTH - 220, 20 + i * 22))

        # ── Live rules editor panel ────────────────────────────────────────
        if self.show_rules:
            px, py = SCREEN_WIDTH//2 - 180, SCREEN_HEIGHT//2 - 130
            panel_h = 30 + len(RULE_KEYS) * 26
            pygame.draw.rect(self.screen, (20, 20, 50),
                             (px-10, py-10, 380, panel_h))
            pygame.draw.rect(self.screen, (100, 100, 200),
                             (px-10, py-10, 380, panel_h), 2)
            hdr = self.sfont.render(
                "LIVE RULES  (1-8 select  +/- adjust)", True, (200, 200, 255))
            self.screen.blit(hdr, (px, py))
            for idx, (key, label) in enumerate(zip(RULE_KEYS, RULE_LABELS)):
                val    = self.reward_cfg[key]
                colour = (255, 255, 100) if idx == self.selected_rule else (200, 200, 200)
                prefix = "▶ " if idx == self.selected_rule else "  "
                row = self.sfont.render(
                    f"{prefix}{idx+1}. {label:<18} {val:+.0f}", True, colour)
                self.screen.blit(row, (px, py + 26 + idx * 26))

        # ── Pause overlay ──────────────────────────────────────────────────
        if self.paused:
            self.screen.blit(
                self.font.render("PAUSED – Learning disabled", True, (255, 200, 100)),
                (SCREEN_WIDTH//2 - 200, SCREEN_HEIGHT//2))

    def run(self):
        clock   = pygame.time.Clock()
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

                    elif event.key == pygame.K_r:
                        self.reset_episode()

                    elif event.key == pygame.K_p:
                        self.paused = not self.paused
                        print(f"Learning {'paused' if self.paused else 'resumed'}")

                    elif event.key == pygame.K_s:
                        self.show_stats = not self.show_stats

                    elif event.key == pygame.K_l:
                        self.agent_x.save()
                        self.agent_y.save()
                        print("Learning progress saved for both agents!")

                    elif event.key == pygame.K_UP:
                        self.sim_speed = min(self.sim_speed + 1, 20)
                        print(f"Speed: {self.sim_speed}x")

                    elif event.key == pygame.K_DOWN:
                        self.sim_speed = max(self.sim_speed - 1, 1)
                        print(f"Speed: {self.sim_speed}x")

                    elif event.key == pygame.K_e:
                        self.show_rules = not self.show_rules

                    # Number keys 1–8 select a rule
                    elif pygame.K_1 <= event.key <= pygame.K_8:
                        self.selected_rule = event.key - pygame.K_1

                    # +/= increase selected rule
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                        key = RULE_KEYS[self.selected_rule]
                        self.reward_cfg[key] += RULE_STEPS[self.selected_rule]
                        save_config(self.reward_cfg)
                        # Apply immediately to running engine
                        self.engine.rewards[key] = self.reward_cfg[key]
                        print(f"{RULE_LABELS[self.selected_rule]} = {self.reward_cfg[key]}")

                    # - decrease selected rule
                    elif event.key == pygame.K_MINUS:
                        key = RULE_KEYS[self.selected_rule]
                        self.reward_cfg[key] -= RULE_STEPS[self.selected_rule]
                        save_config(self.reward_cfg)
                        self.engine.rewards[key] = self.reward_cfg[key]
                        print(f"{RULE_LABELS[self.selected_rule]} = {self.reward_cfg[key]}")

            # Simulation ticks
            if not self.paused:
                for _ in range(self.sim_speed):
                    self.update()
                    if self.engine.done:
                        self.reset_episode()
                        break

            self.draw()
            pygame.display.flip()
            clock.tick(60)

        # Save on quit
        self.agent_x.save()
        self.agent_y.save()
        print("Q-tables saved. Goodbye!")


def main():
    game = ORTHOTwoAgents()
    game.run()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()

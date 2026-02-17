"""
ortho_runner.py — Multi-game orchestrator for ORTHO.

GameRunner runs N simultaneous game instances either headlessly (max speed)
or with live pygame rendering (one tiled window showing all games).

Supported matchups
------------------
  QLearning vs Random    (agents share classes but use different PKL paths)
  QLearning vs QLearning
  QLearning vs Greedy
  Random    vs Greedy
  ... any combination of BaseAgent sub-classes

Example
-------
from ortho_engine import OrthoEngine
from ortho_agent  import QLearningAgent, RandomAgent
from ortho_runner import GameRunner

agent_x = QLearningAgent("QL-X", "x", pkl_path="agent_x.pkl")
agent_y = RandomAgent("Rand-Y", "y")
runner  = GameRunner(agent_x, agent_y, n_games=4, render=True)
df      = runner.run(n_episodes=500)
print(df.tail())
"""

import copy
import json
import time
from typing import Any, Dict, List, Optional

import pandas as pd

from ortho_agent import BaseAgent, QLearningAgent
from ortho_engine import OrthoEngine


class GameRunner:
    """
    Orchestrates multiple simultaneous ORTHO game instances.

    Each game instance uses the *same* agent objects but maintains its own
    OrthoEngine state.  Between games the shared Q-tables are updated with
    experience from all instances (ensemble training).

    When render=True a single pygame window tiles all n_games.

    Parameters
    ----------
    agent_x       : Agent controlling the X-axis (shared across all games)
    agent_y       : Agent controlling the Y-axis (shared across all games)
    n_games       : Number of simultaneous game instances
    render        : Show pygame window (True) or run headless (False)
    reward_config : Reward dict (config.json format); None = engine defaults
    fps           : Rendering frame-rate (ignored when render=False)
    save_every    : Save QLearning Q-tables every N episodes (0 = never)
    """

    def __init__(
        self,
        agent_x:       BaseAgent,
        agent_y:       BaseAgent,
        n_games:       int  = 1,
        render:        bool = False,
        reward_config: Optional[Dict[str, float]] = None,
        fps:           int  = 60,
        save_every:    int  = 50,
    ):
        self.agent_x       = agent_x
        self.agent_y       = agent_y
        self.n_games       = n_games
        self.render        = render
        self.reward_config = reward_config
        self.fps           = fps
        self.save_every    = save_every

        # Build one engine per game
        self.engines: List[OrthoEngine] = [
            OrthoEngine(reward_config=reward_config)
            for _ in range(n_games)
        ]

        # Current episode number (global across all games)
        self._global_episode: int = 0

        # Renderer (lazy-initialised when render=True)
        self._renderer = None

    # ── Main API ──────────────────────────────────────────────────────────────

    def run(self, n_episodes: int = 1000) -> pd.DataFrame:
        """
        Run for n_episodes (per game instance) and return a DataFrame.

        The DataFrame has one row per (game_instance, episode) with columns:
          game, episode, steps, success, reward_x, reward_y,
          explored_cells, duration_s

        When render=True the window ticks at the configured fps.
        When render=False each episode runs as fast as Python can go.
        """
        if self.render:
            from ortho_renderer import OrthoRenderer
            self._renderer = OrthoRenderer(
                n_games=self.n_games,
                fps=self.fps,
                title=f"ORTHO – {self.agent_x.name} vs {self.agent_y.name}",
            )
            self._renderer.init()

        records: List[Dict[str, Any]] = []

        # Episode counters per game
        ep_counts = [0] * self.n_games

        # Current states
        states = [e.reset() for e in self.engines]

        # Cumulative rewards for current episode per game
        cum_rx = [0.0] * self.n_games
        cum_ry = [0.0] * self.n_games
        ep_start = [time.time()] * self.n_games

        # Per-game "other action" memory (for QL agents that condition on it)
        last_ax = [2] * self.n_games
        last_ay = [2] * self.n_games

        # Agents on episode start
        self.agent_x.on_episode_start()
        self.agent_y.on_episode_start()

        running = True
        while running and any(ep_counts[i] < n_episodes for i in range(self.n_games)):

            # ── Render ────────────────────────────────────────────────────────
            if self.render and self._renderer:
                engine_states = [e.get_state() for e in self.engines]
                ax_stats = [self.agent_x.get_stats()] * self.n_games
                ay_stats = [self.agent_y.get_stats()] * self.n_games
                running = self._renderer.render(engine_states, ax_stats, ay_stats)
                if not running:
                    break

            # ── Step each game ────────────────────────────────────────────────
            for i, engine in enumerate(self.engines):
                if ep_counts[i] >= n_episodes:
                    continue
                if engine.done:
                    continue  # will be reset below

                # Inject last partner action into state for conditioned agents
                states[i]["other_action"] = last_ay[i]
                ax_state = dict(states[i])

                states[i]["other_action"] = last_ax[i]
                ay_state = dict(states[i])

                ax = self.agent_x.select_action(ax_state)
                ay = self.agent_y.select_action(ay_state)
                last_ax[i] = ax
                last_ay[i] = ay

                next_state, rx, ry, done, info = engine.step(ax, ay)

                # Update agents
                next_state_ax = dict(next_state); next_state_ax["other_action"] = ay
                next_state_ay = dict(next_state); next_state_ay["other_action"] = ax

                self.agent_x.update(ax_state, ax, rx, next_state_ax, done)
                self.agent_y.update(ay_state, ay, ry, next_state_ay, done)

                cum_rx[i] += rx
                cum_ry[i] += ry

                states[i] = next_state

            # ── Handle episode endings ────────────────────────────────────────
            for i, engine in enumerate(self.engines):
                if ep_counts[i] >= n_episodes:
                    continue
                if not engine.done:
                    continue

                success  = engine.success
                ep_steps = engine.steps
                duration = time.time() - ep_start[i]

                records.append({
                    "game":           i,
                    "episode":        ep_counts[i],
                    "steps":          ep_steps,
                    "success":        int(success),
                    "reward_x":       round(cum_rx[i], 3),
                    "reward_y":       round(cum_ry[i], 3),
                    "explored_cells": engine._build_info(success)["explored_cells"],
                    "duration_s":     round(duration, 4),
                    "agent_x_eps":    (self.agent_x.eps
                                       if isinstance(self.agent_x, QLearningAgent)
                                       else None),
                    "agent_y_eps":    (self.agent_y.eps
                                       if isinstance(self.agent_y, QLearningAgent)
                                       else None),
                    "agent_x_sr":     self.agent_x.success_rate,
                    "agent_y_sr":     self.agent_y.success_rate,
                })

                ep_counts[i] += 1
                self._global_episode += 1

                # Episode-level hooks
                self.agent_x.on_episode_end(success)
                self.agent_y.on_episode_end(success)

                # Periodic save
                if self.save_every and (self._global_episode % self.save_every == 0):
                    self.agent_x.save()
                    self.agent_y.save()

                # Reset for next episode
                if ep_counts[i] < n_episodes:
                    states[i] = engine.reset()
                    cum_rx[i] = 0.0
                    cum_ry[i] = 0.0
                    ep_start[i] = time.time()
                    last_ax[i] = 2
                    last_ay[i] = 2
                    self.agent_x.on_episode_start()
                    self.agent_y.on_episode_start()

        # Final save
        self.agent_x.save()
        self.agent_y.save()

        if self.render and self._renderer:
            self._renderer.quit()

        return pd.DataFrame(records) if records else pd.DataFrame()

    # ── Convenience class methods ─────────────────────────────────────────────

    @classmethod
    def from_config(
        cls,
        config_path: str,
        render:     bool = False,
        fps:        int  = 60,
        save_every: int  = 50,
    ) -> "GameRunner":
        """
        Build a :class:`GameRunner` from a ``games_config.json`` file.

        The config file must contain a ``"games"`` list (each entry describes
        one game) and an optional ``"reward_config"`` dict.

        Each game entry should have the keys:

        ``"path"``
            List of segment dicts with ``"start"``, ``"end"``, and ``"dir"``
            (string ``"horizontal"`` or ``"vertical"``).
        ``"ball_start"`` *(optional)*
            ``[x, y]`` override for the ball's initial position.
        ``"goal"`` *(optional)*
            ``[x, y]`` override for the goal position.
        ``"agent_x"``
            Agent config dict: ``{"type": "qlearning", "pkl": "..."}`` etc.
        ``"agent_y"``
            Same format as ``agent_x``.

        Returns
        -------
        A :class:`GameRunner` instance whose :meth:`run` expects a single
        ``n_episodes`` argument.  Only the *first* game entry is used to
        configure the shared agents; all game instances share those same
        agent objects (ensemble training).

        .. note::
            If the config contains multiple game entries with *different* agent
            configs, only the first entry's agents are used.  To run truly
            independent per-game agents, call :meth:`from_config` once per
            game entry.
        """
        with open(config_path) as fh:
            data = json.load(fh)

        reward_config: Optional[Dict[str, float]] = data.get("reward_config")
        games: List[Dict[str, Any]] = data.get("games", [])

        if not games:
            raise ValueError(f"No 'games' entries found in {config_path!r}")

        # Build engines (one per game entry)
        engines: List[OrthoEngine] = []
        for game_cfg in games:
            path_segs  = game_cfg.get("path")
            ball_start = game_cfg.get("ball_start")
            goal       = game_cfg.get("goal")
            engine = OrthoEngine(
                reward_config=reward_config,
                path_segments=path_segs,
                ball_start=ball_start,
                goal=goal,
            )
            engines.append(engine)

        # Build shared agents from the first game entry
        # (all engine instances share the same Q-tables → ensemble training)
        first_game = games[0]
        from ortho_agent import BaseAgent as _BA
        agent_x = _BA.from_config(first_game.get("agent_x", {"type": "random"}), axis="x")
        agent_y = _BA.from_config(first_game.get("agent_y", {"type": "random"}), axis="y")

        runner = cls(
            agent_x=agent_x,
            agent_y=agent_y,
            n_games=len(engines),
            render=render,
            reward_config=reward_config,
            fps=fps,
            save_every=save_every,
        )
        # Replace default engines with the properly configured ones
        runner.engines = engines
        return runner

    @classmethod
    def headless(
        cls,
        agent_x:       BaseAgent,
        agent_y:       BaseAgent,
        n_episodes:    int  = 1000,
        n_games:       int  = 1,
        reward_config: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """One-liner headless run. Returns DataFrame of results."""
        runner = cls(agent_x, agent_y, n_games=n_games,
                     render=False, reward_config=reward_config)
        return runner.run(n_episodes)

    @classmethod
    def with_display(
        cls,
        agent_x:       BaseAgent,
        agent_y:       BaseAgent,
        n_episodes:    int  = 10000,
        n_games:       int  = 1,
        reward_config: Optional[Dict[str, float]] = None,
        fps:           int  = 60,
    ) -> pd.DataFrame:
        """One-liner rendered run. Returns DataFrame of results."""
        runner = cls(agent_x, agent_y, n_games=n_games,
                     render=True, reward_config=reward_config, fps=fps)
        return runner.run(n_episodes)

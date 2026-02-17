"""
ortho_runner.py — Multi-game orchestrator for ORTHO.

GameRunner runs N simultaneous game instances either headlessly (max speed)
or with live pygame rendering (one tiled window showing all games).

Each game can have its own independent agent pair (per-game training) or
share agents across games (ensemble training).

Supported matchups
------------------
  QLearning vs Random
  QLearning vs QLearning
  QLearning vs Greedy
  Random    vs Greedy
  ... any combination of BaseAgent sub-classes

Example
-------
from ortho_engine import OrthoEngine
from ortho_agent  import QLearningAgent, RandomAgent
from ortho_runner import GameRunner

agent_x = QLearningAgent("QL-X", "x", pkl_path="learnt/agent_x.pkl")
agent_y = RandomAgent("Rand-Y", "y")
runner  = GameRunner([(agent_x, agent_y)], n_games=1, render=True)
df      = runner.run(n_episodes=500)
print(df.tail())
"""

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ortho_agent import BaseAgent, QLearningAgent
from ortho_engine import OrthoEngine


class GameRunner:
    """
    Orchestrates multiple simultaneous ORTHO game instances.

    Each game has its own (agent_x, agent_y) pair and its own OrthoEngine.

    Parameters
    ----------
    agent_pairs   : List of (agent_x, agent_y) tuples, one per game.
    render        : Show pygame window (True) or run headless (False).
    reward_config : Reward dict (config.json format); None = engine defaults.
    fps           : Rendering frame-rate (ignored when render=False).
    save_every    : Save QLearning Q-tables every N episodes (0 = never).
    """

    def __init__(
        self,
        agent_pairs:   List[Tuple[BaseAgent, BaseAgent]],
        render:        bool = False,
        reward_config: Optional[Dict[str, float]] = None,
        fps:           int  = 60,
        save_every:    int  = 50,
    ):
        self.agent_pairs   = agent_pairs
        self.n_games       = len(agent_pairs)
        self.render        = render
        self.reward_config = reward_config
        self.fps           = fps
        self.save_every    = save_every

        # Build one engine per game (can be replaced by from_config)
        self.engines: List[OrthoEngine] = [
            OrthoEngine(reward_config=reward_config)
            for _ in range(self.n_games)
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
        """
        if self.render:
            from ortho_renderer import OrthoRenderer
            self._renderer = OrthoRenderer(
                n_games=self.n_games,
                fps=self.fps,
                title="ORTHO",
            )
            self._renderer.init()

        records: List[Dict[str, Any]] = []

        ep_counts = [0] * self.n_games
        states = [e.reset() for e in self.engines]
        cum_rx = [0.0] * self.n_games
        cum_ry = [0.0] * self.n_games
        ep_start = [time.time()] * self.n_games
        last_ax = [2] * self.n_games
        last_ay = [2] * self.n_games

        # Episode start for all agents
        for ax, ay in self.agent_pairs:
            ax.on_episode_start()
            ay.on_episode_start()

        running = True
        while running and any(ep_counts[i] < n_episodes for i in range(self.n_games)):

            # ── Render ────────────────────────────────────────────────────────
            if self.render and self._renderer:
                engine_states = [e.get_state() for e in self.engines]
                ax_stats = [self.agent_pairs[i][0].get_stats() for i in range(self.n_games)]
                ay_stats = [self.agent_pairs[i][1].get_stats() for i in range(self.n_games)]
                running = self._renderer.render(engine_states, ax_stats, ay_stats)
                if not running:
                    break

            # ── Step each game ────────────────────────────────────────────────
            for i, engine in enumerate(self.engines):
                if ep_counts[i] >= n_episodes:
                    continue
                if engine.done:
                    continue

                agent_x, agent_y = self.agent_pairs[i]

                states[i]["other_action"] = last_ay[i]
                ax_state = dict(states[i])

                states[i]["other_action"] = last_ax[i]
                ay_state = dict(states[i])

                ax = agent_x.select_action(ax_state)
                ay = agent_y.select_action(ay_state)
                last_ax[i] = ax
                last_ay[i] = ay

                next_state, rx, ry, done, info = engine.step(ax, ay)

                next_state_ax = dict(next_state); next_state_ax["other_action"] = ay
                next_state_ay = dict(next_state); next_state_ay["other_action"] = ax

                agent_x.update(ax_state, ax, rx, next_state_ax, done)
                agent_y.update(ay_state, ay, ry, next_state_ay, done)

                cum_rx[i] += rx
                cum_ry[i] += ry
                states[i] = next_state

            # ── Handle episode endings ────────────────────────────────────────
            for i, engine in enumerate(self.engines):
                if ep_counts[i] >= n_episodes:
                    continue
                if not engine.done:
                    continue

                agent_x, agent_y = self.agent_pairs[i]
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
                    "agent_x_eps":    (agent_x.eps
                                       if isinstance(agent_x, QLearningAgent)
                                       else None),
                    "agent_y_eps":    (agent_y.eps
                                       if isinstance(agent_y, QLearningAgent)
                                       else None),
                    "agent_x_sr":     agent_x.success_rate,
                    "agent_y_sr":     agent_y.success_rate,
                })

                ep_counts[i] += 1
                self._global_episode += 1

                agent_x.on_episode_end(success)
                agent_y.on_episode_end(success)

                # Periodic save
                if self.save_every and (self._global_episode % self.save_every == 0):
                    agent_x.save()
                    agent_y.save()

                # Reset for next episode
                if ep_counts[i] < n_episodes:
                    states[i] = engine.reset()
                    cum_rx[i] = 0.0
                    cum_ry[i] = 0.0
                    ep_start[i] = time.time()
                    last_ax[i] = 2
                    last_ay[i] = 2
                    agent_x.on_episode_start()
                    agent_y.on_episode_start()

        # Final save
        for ax, ay in self.agent_pairs:
            ax.save()
            ay.save()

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

        Config format::

            {
              "paths_dir": "paths",          // directory containing path JSON files
              "games": [
                {
                  "path": "path1_spiral",    // id matching <paths_dir>/<id>.json
                  "agent_x": {"type": "qlearning", "pkl": "...", "reward_config": {...}},
                  "agent_y": {"type": "greedy"}
                }
              ]
            }

        Each path file contains ``id``, ``description``, ``ball_start``,
        ``goal``, and ``path`` (list of segments).

        ``reward_config`` is optional per-agent; when present it is passed
        to the engine for that game.
        """
        config_dir = os.path.dirname(os.path.abspath(config_path))
        with open(config_path) as fh:
            data = json.load(fh)

        paths_dir = os.path.join(config_dir, data.get("paths_dir", "paths"))
        games: List[Dict[str, Any]] = data.get("games", [])

        if not games:
            raise ValueError(f"No 'games' entries found in {config_path!r}")

        engines: List[OrthoEngine] = []
        agent_pairs: List[Tuple[BaseAgent, BaseAgent]] = []

        for game_cfg in games:
            # Load path definition from separate file
            path_id = game_cfg["path"]
            path_file = os.path.join(paths_dir, f"{path_id}.json")
            with open(path_file) as pf:
                path_data = json.load(pf)

            # Collect reward_config from whichever agent defines it
            ax_cfg = game_cfg.get("agent_x", {"type": "random"})
            ay_cfg = game_cfg.get("agent_y", {"type": "random"})
            reward_config = ax_cfg.get("reward_config") or ay_cfg.get("reward_config")

            engine = OrthoEngine(
                reward_config=reward_config,
                path_segments=path_data["path"],
                ball_start=path_data.get("ball_start"),
                goal=path_data.get("goal"),
                game_id=path_data.get("id", path_id),
            )
            engines.append(engine)

            agent_x = BaseAgent.from_config(ax_cfg, axis="x")
            agent_y = BaseAgent.from_config(ay_cfg, axis="y")
            agent_pairs.append((agent_x, agent_y))

        runner = cls(
            agent_pairs=agent_pairs,
            render=render,
            fps=fps,
            save_every=save_every,
        )
        runner.engines = engines
        return runner

    @classmethod
    def all_paths(
        cls,
        agent_x_cfg:  Dict[str, Any],
        agent_y_cfg:  Dict[str, Any],
        paths_dir:    str  = "paths",
        render:       bool = True,
        fps:          int  = 60,
        save_every:   int  = 50,
        reward_config: Optional[Dict[str, float]] = None,
    ) -> "GameRunner":
        """
        Run every path in ``paths_dir`` with the same agent configuration.

        Parameters
        ----------
        agent_x_cfg  : Agent config dict, e.g. ``{"type": "qlearning"}``
                       or ``{"type": "greedy"}``.  A ``pkl`` key with the
                       placeholder ``{path_id}`` is expanded per-path,
                       e.g. ``"learnt/{path_id}_x.pkl"``.
        agent_y_cfg  : Same format as agent_x_cfg.
        paths_dir    : Directory containing ``<path_id>.json`` files.
        reward_config: Optional reward dict applied to every engine.

        Example
        -------
        ::

            runner = GameRunner.all_paths(
                {"type": "qlearning", "pkl": "learnt/{path_id}_x.pkl"},
                {"type": "greedy"},
                render=True,
            )
            runner.run(500)
        """
        import glob as _glob

        path_files = sorted(_glob.glob(os.path.join(paths_dir, "*.json")))
        if not path_files:
            raise ValueError(f"No path files found in {paths_dir!r}")

        engines: List[OrthoEngine] = []
        agent_pairs: List[Tuple[BaseAgent, BaseAgent]] = []

        for pf in path_files:
            with open(pf) as fh:
                path_data = json.load(fh)

            path_id = path_data.get("id", os.path.splitext(os.path.basename(pf))[0])

            # Expand {path_id} placeholder in pkl paths
            ax_cfg = {k: (v.format(path_id=path_id) if isinstance(v, str) else v)
                       for k, v in agent_x_cfg.items()}
            ay_cfg = {k: (v.format(path_id=path_id) if isinstance(v, str) else v)
                       for k, v in agent_y_cfg.items()}

            rc = reward_config or ax_cfg.get("reward_config") or ay_cfg.get("reward_config")

            engine = OrthoEngine(
                reward_config=rc,
                path_segments=path_data["path"],
                ball_start=path_data.get("ball_start"),
                goal=path_data.get("goal"),
                game_id=path_id,
            )
            engines.append(engine)

            agent_x = BaseAgent.from_config(ax_cfg, axis="x")
            agent_y = BaseAgent.from_config(ay_cfg, axis="y")
            agent_pairs.append((agent_x, agent_y))

        runner = cls(
            agent_pairs=agent_pairs,
            render=render,
            fps=fps,
            save_every=save_every,
        )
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
        pairs = [(agent_x, agent_y)] * n_games
        runner = cls(pairs, render=False, reward_config=reward_config)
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
        pairs = [(agent_x, agent_y)] * n_games
        runner = cls(pairs, render=True, reward_config=reward_config, fps=fps)
        return runner.run(n_episodes)

if __name__ == "__main__":


    # # All 10 paths with QLearning X vs Greedy Y
    # runner = GameRunner.all_paths(
    #     {"type": "qlearning", "pkl": "learnt/{path_id}_x.pkl"},
    #     {"type": "greedy"},
    #     render=True,
    # )

    # # All paths with two random agents
    # runner = GameRunner.all_paths(
    #     {"type": "random"},
    #     {"type": "random"},
    # )

    # All paths, both greedy, no saving
    runner = GameRunner.all_paths(
        {"type": "gradient"},
        {"type": "greedy"},
        save_every=0,
    )

    runner.run(500)


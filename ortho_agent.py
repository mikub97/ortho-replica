"""
ortho_agent.py — Abstract base agent + concrete implementations for ORTHO.

All agents share the same interface:
  - select_action(state)  →  int  (0=negative, 1=positive, 2=stay)
  - update(state, action, reward, next_state, done)  →  None

Action space (per axis):
  0 = negative direction  (left for x-axis, up for y-axis)
  1 = positive direction  (right for x-axis, down for y-axis)
  2 = stay
"""

import math
import os
import pickle
import random
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any, Dict, Optional

import numpy as np


# ── Q-learning defaults ───────────────────────────────────────────────────────

LEARNING_RATE    = 0.1
DISCOUNT_FACTOR  = 0.95
EXPLORATION_RATE = 0.4
EXPLORATION_DECAY = 0.9995
MIN_EXPLORATION  = 0.05


# ── Abstract base ─────────────────────────────────────────────────────────────

class BaseAgent(ABC):
    """
    Abstract base class for ORTHO agents.

    Sub-class this to create new agent types.  Only two methods need
    implementation: select_action() and update().
    """

    def __init__(self, name: str, axis: str, pkl_path: Optional[str] = None):
        """
        Parameters
        ----------
        name     : Human-readable label (e.g. "QLearning-X")
        axis     : 'x' or 'y' — which axis this agent controls
        pkl_path : Optional path for loading/saving persistent state (Q-tables etc.)
        """
        if axis not in ("x", "y"):
            raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
        self.name     = name
        self.axis     = axis
        self.pkl_path = pkl_path

        # Stats
        self.episodes  = 0
        self.successes = 0
        self.episode_reward: float = 0.0
        self.total_reward:   float = 0.0

    # ── Abstract interface ────────────────────────────────────────────────────

    @abstractmethod
    def select_action(self, state: Dict[str, Any]) -> int:
        """Choose an action given the current game state dict. Must return 0/1/2."""

    @abstractmethod
    def update(
        self,
        state:      Dict[str, Any],
        action:     int,
        reward:     float,
        next_state: Dict[str, Any],
        done:       bool,
    ) -> None:
        """Learn from a transition (state, action, reward, next_state, done)."""

    # ── Optional save/load ────────────────────────────────────────────────────

    def save(self) -> None:
        """Persist agent state to pkl_path (if set). Override in sub-classes."""

    def load(self) -> None:
        """Restore agent state from pkl_path (if set). Override in sub-classes."""

    # ── Episode bookkeeping ───────────────────────────────────────────────────

    def on_episode_start(self) -> None:
        """Called at the beginning of each episode."""
        self.episode_reward = 0.0

    def on_episode_end(self, success: bool) -> None:
        """Called at the end of each episode."""
        self.episodes += 1
        if success:
            self.successes += 1

    def record_reward(self, reward: float) -> None:
        self.episode_reward += reward
        self.total_reward   += reward

    # ── Helpers ───────────────────────────────────────────────────────────────

    @property
    def success_rate(self) -> float:
        return self.successes / max(self.episodes, 1)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "name":           self.name,
            "axis":           self.axis,
            "episodes":       self.episodes,
            "successes":      self.successes,
            "success_rate":   self.success_rate,
            "total_reward":   self.total_reward,
            "episode_reward": self.episode_reward,
        }

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], axis: str) -> "BaseAgent":
        """
        Create the right agent sub-class from a games_config agent dict.

        Parameters
        ----------
        cfg  : Agent config dict, e.g.
               ``{"type": "qlearning", "pkl": "game1_agent_x.pkl"}``
               ``{"type": "greedy"}``
               ``{"type": "random"}``
               ``{"type": "human"}``
        axis : ``'x'`` or ``'y'``

        Returns
        -------
        A concrete :class:`BaseAgent` instance.
        """
        agent_type = cfg.get("type", "random").lower()
        pkl_path   = cfg.get("pkl", None)

        if agent_type == "qlearning":
            name = f"QL-{axis.upper()}"
            if pkl_path:
                name = f"QL-{axis.upper()}({pkl_path})"
            return QLearningAgent(name=name, axis=axis, pkl_path=pkl_path)

        if agent_type == "greedy":
            return GreedyAgent(name=f"Greedy-{axis.upper()}", axis=axis)

        if agent_type == "random":
            return RandomAgent(name=f"Random-{axis.upper()}", axis=axis)

        if agent_type == "human":
            return HumanAgent(name=f"Human-{axis.upper()}", axis=axis)

        raise ValueError(
            f"Unknown agent type {agent_type!r}. "
            "Expected one of: 'qlearning', 'greedy', 'random', 'human'."
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, axis={self.axis!r})"


# ── Q-Learning agent ──────────────────────────────────────────────────────────

class QLearningAgent(BaseAgent):
    """
    Tabular Q-learning agent, extracted and generalised from the existing
    MultiAgentQLearning / CoordinatingAgent classes.

    State features used:
      (dx_from_center, dy_from_center, current_segment, segment_dir_bit, other_action)

    The 'other_action' slot lets agents condition on what the partner did
    last step (pass it in as part of the state dict under 'other_action',
    or leave it absent for a simpler 4-tuple key).
    """

    DISC = 10    # px per discretisation bucket
    CLIP = 20    # ±buckets for clipping

    def __init__(
        self,
        name:      str,
        axis:      str,
        pkl_path:  Optional[str] = None,
        lr:        float = LEARNING_RATE,
        gamma:     float = DISCOUNT_FACTOR,
        eps_start: float = EXPLORATION_RATE,
        eps_decay: float = EXPLORATION_DECAY,
        eps_min:   float = MIN_EXPLORATION,
    ):
        super().__init__(name, axis, pkl_path)
        self.lr        = lr
        self.gamma     = gamma
        self.eps       = eps_start
        self.eps_decay = eps_decay
        self.eps_min   = eps_min

        self.q: Dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(3))

        if pkl_path and os.path.exists(pkl_path):
            self.load()

    # ── State key ─────────────────────────────────────────────────────────────

    def _key(self, state: Dict[str, Any]) -> tuple:
        dx  = state.get("dx_from_center", 0.0)
        dy  = state.get("dy_from_center", 0.0)
        si  = state.get("current_segment", 0)
        sd  = state.get("segment_dir_bit", 1)
        oa  = state.get("other_action", 2)

        dx_d = max(-self.CLIP, min(self.CLIP, int(dx / self.DISC)))
        dy_d = max(-self.CLIP, min(self.CLIP, int(dy / self.DISC)))
        return (dx_d, dy_d, si, sd, oa)

    # ── BaseAgent interface ───────────────────────────────────────────────────

    def select_action(self, state: Dict[str, Any]) -> int:
        if random.random() < self.eps:
            return random.randint(0, 2)
        return int(np.argmax(self.q[self._key(state)]))

    def update(
        self,
        state:      Dict[str, Any],
        action:     int,
        reward:     float,
        next_state: Dict[str, Any],
        done:       bool,
    ) -> None:
        k  = self._key(state)
        k2 = self._key(next_state)

        target = reward if done else reward + self.gamma * float(np.max(self.q[k2]))
        self.q[k][action] += self.lr * (target - self.q[k][action])

        # Decay epsilon
        self.eps = max(self.eps_min, self.eps * self.eps_decay)

        self.record_reward(reward)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        if not self.pkl_path:
            return
        parent = os.path.dirname(self.pkl_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.pkl_path, "wb") as f:
            pickle.dump(dict(self.q), f)

    def load(self) -> None:
        if not self.pkl_path or not os.path.exists(self.pkl_path):
            return
        try:
            with open(self.pkl_path, "rb") as f:
                loaded = pickle.load(f)
            self.q = defaultdict(lambda: np.zeros(3), loaded)
        except Exception as exc:
            print(f"[QLearningAgent] Could not load {self.pkl_path}: {exc}")

    def get_stats(self) -> Dict[str, Any]:
        stats = super().get_stats()
        stats["exploration_rate"] = self.eps
        stats["q_table_size"]     = len(self.q)
        return stats


# ── Random agent ──────────────────────────────────────────────────────────────

class RandomAgent(BaseAgent):
    """Selects a uniformly random action each step. Useful as a baseline."""

    def select_action(self, state: Dict[str, Any]) -> int:
        return random.randint(0, 2)

    def update(self, state, action, reward, next_state, done) -> None:
        self.record_reward(reward)


# ── Human / external agent ────────────────────────────────────────────────────

class HumanAgent(BaseAgent):
    """
    Action is injected externally (e.g. from keyboard / GUI).

    Usage
    -----
    agent = HumanAgent("Human-X", "x")
    agent.set_action(1)               # tell the agent the human pressed right
    action = agent.select_action(state)  # returns 1
    """

    def __init__(self, name: str, axis: str, pkl_path: Optional[str] = None):
        super().__init__(name, axis, pkl_path)
        self._pending_action: int = 2  # default: stay

    def set_action(self, action: int) -> None:
        """Inject the current human action (called by the renderer/event loop)."""
        if action not in (0, 1, 2):
            raise ValueError(f"action must be 0/1/2, got {action!r}")
        self._pending_action = action

    def select_action(self, state: Dict[str, Any]) -> int:
        return self._pending_action

    def update(self, state, action, reward, next_state, done) -> None:
        self.record_reward(reward)
        # Reset to 'stay' after each step so the agent doesn't keep moving
        self._pending_action = 2


# ── Greedy (heuristic) agent ──────────────────────────────────────────────────

class GreedyAgent(BaseAgent):
    """
    Always moves toward the path centre on its own axis.

    On horizontal segments the x-agent drives right (toward goal), and
    the y-agent corrects to centre.  On vertical segments the roles swap.
    Simple but surprisingly effective on the fixed maze.
    """

    def select_action(self, state: Dict[str, Any]) -> int:
        """
        On the driving axis: move toward the current segment end.
        On the stabilising axis: keep the ball centred on the path.
        """
        sd  = state.get("segment_dir_bit", 1)   # 1=HORIZONTAL, 0=VERTICAL
        bx  = state.get("ball_x", 0.0)
        by  = state.get("ball_y", 0.0)
        # Target: segment end (drives along path); path centre (stabilises)
        sex = state.get("segment_end_x", state.get("path_center_x", bx))
        sey = state.get("segment_end_y", state.get("path_center_y", by))
        pcx = state.get("path_center_x", bx)
        pcy = state.get("path_center_y", by)

        THRESHOLD = 3.0   # px dead-zone before correcting

        if self.axis == "x":
            if sd == 1:  # HORIZONTAL → drive x toward segment end x
                err = sex - bx
                if err > THRESHOLD:  return 1   # move right
                if err < -THRESHOLD: return 0   # move left
                return 2
            else:        # VERTICAL → stabilise x on path centre
                err = bx - pcx
                if err > THRESHOLD:  return 0   # too far right → move left
                if err < -THRESHOLD: return 1   # too far left  → move right
                return 2
        else:            # axis == 'y'
            if sd == 0:  # VERTICAL → drive y toward segment end y
                err = sey - by
                if err > THRESHOLD:  return 1   # move down
                if err < -THRESHOLD: return 0   # move up
                return 2
            else:        # HORIZONTAL → stabilise y on path centre
                err = by - pcy
                if err > THRESHOLD:  return 0   # too far down → move up
                if err < -THRESHOLD: return 1   # too far up   → move down
                return 2

    def update(self, state, action, reward, next_state, done) -> None:
        self.record_reward(reward)

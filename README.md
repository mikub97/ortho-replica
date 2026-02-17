# ORTHO PyGame Replica — Two-Agent Q-Learning

A simulation of the ORTHO museum exhibit game where two independent Q-learning agents
collaboratively guide a ball through a maze. One agent controls the **X-axis** (horizontal),
the other controls the **Y-axis** (vertical). Neither agent can succeed alone.

Based on the research paper:
> Potega vel Żabik, K., Abrahamson, D., & Iłowiecka‑Tańska, I. (2024).
> *It Takes Two to OЯTHO: A Tabletop Action‑Based Embodied Design for the Cartesian System.*
> Digital Experiences in Mathematics Education, 10, 189–201.

---

## Project Structure

| File | Description |
|------|-------------|
| `ortho_two_agents.py` | **Main simulation** — two coordinating Q-learning agents, live reward editor |
| `ortho_roles.py` | Benchmark A — Traffic Controller (role-based driver/stabilizer rewards) |
| `ortho_gradient.py` | Benchmark B — Manhattan Flow (potential-based reward shaping) |
| `ortho_checkpoints.py` | Benchmark C — Checkpoint Sprinter (sparse rewards + time pressure) |
| `ortho_pygame.py` | Original single-agent + mouse control version |
| `config.json` | Persisted reward values for `ortho_two_agents.py` (auto-created) |

---

## How to Run

```bash
# Install dependency
pip install pygame numpy

# Main two-agent simulation
python ortho_two_agents.py

# Benchmark strategies (run separately; each logs to its own CSV)
python ortho_roles.py        # → logs_roles.csv
python ortho_gradient.py     # → logs_gradient.csv
python ortho_checkpoints.py  # → logs_checkpoints.csv
```

---

## Game Concept

The maze is a fixed path of 5 segments (alternating horizontal and vertical).
The ball starts at the left and must reach the green goal at the right end.

```
 START ──────┐
             │
        ┌────┘
        │
        └──────── GOAL
```

- **Agent-X** (red) chooses: move left, move right, or stay
- **Agent-Y** (blue) chooses: move up, move down, or stay
- Ball falls off path → **episode fails**, instant restart
- Ball reaches goal → **episode succeeds**, instant restart

---

## Main Simulation — `ortho_two_agents.py`

### Q-Learning Parameters

| Parameter | Value |
|-----------|-------|
| Learning rate (α) | 0.1 |
| Discount factor (γ) | 0.95 |
| Initial exploration (ε) | 0.4 |
| Exploration decay | 0.995 per episode |
| Min exploration | 0.05 |

### State Space

Each agent observes:
- Ball X position (bucketed to 20px)
- Ball Y position (bucketed to 20px)
- Current segment index
- Distance to path center (bucketed)
- Other agent's last action (0/1/2)

### Reward Table

| Event | Reward |
|-------|--------|
| Reach goal | `+100` |
| Fall off path | `−50` |
| On path, each step (base) | `+1` |
| Close to path centre (max bonus) | `+0` to `+1` |
| Coordination bonus | `+1` |
| First-ever visit to a grid cell | `+10` |
| Re-entering a cell seen this episode | `−3` |
| Moving closer to goal (Euclidean) | `+2` |

All reward values are **editable at runtime** (see Live Rules Editor below).

### Controls

| Key | Action |
|-----|--------|
| `↑` / `↓` | Increase / decrease simulation speed (1–20×) |
| `P` | Pause / resume |
| `S` | Toggle stats overlay |
| `E` | Toggle live rules editor panel |
| `1`–`8` | Select rule to edit (when panel is open) |
| `+` / `=` | Increase selected rule value |
| `-` | Decrease selected rule value |
| `ESC` | Quit |

### Live Rules Editor

Press **E** to open the rules panel. Select a rule with **1–8**, adjust with **+/−**.
Changes take effect immediately and are saved to `config.json` (reloaded on next launch).

```json
{
  "REWARD_GOAL": 100,
  "REWARD_FAIL": -50,
  "REWARD_ON_PATH": 1,
  "REWARD_CENTER": 1,
  "REWARD_COORD": 1,
  "EXPLORATION_BONUS": 10,
  "REVISIT_PENALTY": -3,
  "PROGRESS_REWARD": 2
}
```

### Exploration Mechanics

- **Global exploration map**: 30px grid cells, tracked across all episodes.
  First visit to any cell → `EXPLORATION_BONUS` reward.
- **Episode revisit tracking**: cells visited this episode are counted.
  Re-entering a previously-visited cell (this episode) → `REVISIT_PENALTY`.
- **Progress reward**: if the Euclidean distance to the goal decreased vs. last step → `PROGRESS_REWARD`.

All three use a **1-frame delay pattern**: the signal is computed after the move and stored as
a flag, then consumed on the next agent `update()` call (since agents learn from the previous step).

### Q-Table Persistence

Q-tables are saved to `agent1_q_table.pkl` and `agent2_q_table.pkl` on exit and
loaded on startup, allowing learning to continue across sessions.

---

## Benchmark Strategies

All three benchmark files share the same base architecture:

- **Relative state space**: `(dx_to_ref, dy_to_ref, seg_idx, seg_dir_bit, other_action)`
  clipped at ±15 buckets of 10px each (more generalizable than absolute coordinates)
- Speed control (`↑`/`↓`), pause (`P`), stats toggle (`S`)
- Instant restart between episodes (no delay)
- CSV episode logging for learning curve analysis
- Per-agent pickle Q-table persistence

---

### Benchmark A — Traffic Controller (`ortho_roles.py`)

**Philosophy**: Assign explicit roles based on segment direction.
On a horizontal segment, Agent-X is the *driver* and Agent-Y is the *stabilizer*, and vice versa.

**State**: relative to path centre `(dx, dy, seg_idx, dir_bit, other_action)`

**Reward Table**

| Event | Reward |
|-------|--------|
| Reach goal | `+500` |
| Fall off path | `−50` |
| Driver moves toward segment end | `+5` |
| Driver moves away from segment end | `−2` |
| Stabilizer moves when it should stay | `−2` |

**Output files**: `logs_roles.csv`, `roles_agent1.pkl`, `roles_agent2.pkl`

---

### Benchmark B — Manhattan Flow (`ortho_gradient.py`)

**Philosophy**: Potential-Based Reward Shaping (PBRS) using Manhattan distance to the
current segment's end corner as the potential function.

```
reward = (D_prev − D_curr) × DIST_MULT
```

Where `D` = Manhattan distance to the active corner (next segment end).
This gives dense, smooth gradients toward each sub-goal without manually coding direction logic.

**State**: relative to current segment end (the active corner) `(dx, dy, seg_idx, dir_bit, other_action)`

Active corner visualized as an **orange circle** in the game window.

**Reward Table**

| Event | Reward |
|-------|--------|
| Reach goal | `+200` |
| Fall off path | `−50` |
| PBRS distance delta | `× 5.0` per pixel |
| Advance to next segment (corner bonus) | `+50` |
| Living cost (per step) | `−0.1` |

**Output files**: `logs_gradient.csv`, `gradient_agent1.pkl`, `gradient_agent2.pkl`

---

### Benchmark C — Checkpoint Sprinter (`ortho_checkpoints.py`)

**Philosophy**: Sparse rewards only at discrete milestones, with escalating time pressure
to prevent agents from idling.

15 checkpoints are placed at the **start, midpoint, and end of each segment**.
A checkpoint reward is only given on the **first visit this episode** (teal circle = unvisited,
dark green = already collected).

Living cost escalates over time:
```
living_cost = −0.5 × (1 + episode_steps / 1000)
```

**State**: relative to nearest unvisited checkpoint `(dx, dy, seg_idx, dir_bit, other_action)`

**Reward Table**

| Event | Reward |
|-------|--------|
| Reach goal | `+1000` |
| Fall off path | `−100` |
| First visit to a checkpoint | `+100` |
| Living cost (escalating) | `−0.5` to `~−1.5+` |

**Output files**: `logs_checkpoints.csv`, `checkpoint_agent1.pkl`, `checkpoint_agent2.pkl`

---

## Comparing Strategies

Each benchmark logs one row per episode to its CSV:

```
episode, steps, total_reward, success, epsilon
```

You can plot learning curves to compare convergence speed and final performance:

```python
import pandas as pd
import matplotlib.pyplot as plt

for name, path in [("Roles", "logs_roles.csv"),
                   ("Gradient", "logs_gradient.csv"),
                   ("Checkpoints", "logs_checkpoints.csv")]:
    df = pd.read_csv(path)
    df["success_rate"] = df["success"].rolling(100).mean()
    plt.plot(df["episode"], df["success_rate"], label=name)

plt.xlabel("Episode")
plt.ylabel("Success rate (100-ep rolling)")
plt.legend()
plt.show()
```

---

## Architecture Notes

### Multi-Agent Split-Axis Control

Agent-X outputs `{left, right, stay}` → applied to ball X coordinate.
Agent-Y outputs `{up, down, stay}` → applied to ball Y coordinate.
Both agents observe the full state but can only act on their own axis.
Coordination emerges through shared environmental reward signals.

### Tabular Q-Learning

Each agent maintains a `defaultdict` Q-table mapping `state → [Q(s,a0), Q(s,a1), Q(s,a2)]`.

Update rule (Bellman):
```
Q(s,a) ← Q(s,a) + α × [r + γ × max Q(s',a') − Q(s,a)]
```

Action selection: ε-greedy (random with probability ε, greedy otherwise).
ε decays multiplicatively each episode until it reaches `MIN_EXPLORATION`.

### Simulation Speed

The run loop calls `update()` multiple times per rendered frame:

```python
for _ in range(sim_speed):
    self.update()
    if self.game_over or self.success:
        self.reset_game()
        break
```

`sim_speed` ranges from 1 (real-time) to 20 (20× faster, fewer frames drawn).
Use `↑`/`↓` arrow keys to adjust while the simulation is running.

---

## Requirements

- Python 3.8+
- `pygame` — `pip install pygame`
- `numpy` — `pip install numpy`

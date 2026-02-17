"""
ORTHO Strategy 3: The Checkpoint Sprinter (Sparse Rewards + Time Decay)
No continuous distance rewards. Reward only from:
  - Hitting a checkpoint for the first time this episode: +100
  - Reaching the goal: +1000
  - Falling off: -100
  - Living cost (escalating): -0.5 * (1 + steps/1000)
Checkpoints placed at start, midpoint, end of each segment (15 total).
Logs to logs_checkpoints.csv
"""

import pygame, sys, random, math, os, csv, pickle
import numpy as np
from enum import Enum
from collections import defaultdict

pygame.init()

# ── Display ──────────────────────────────────────────────────────────────────
SCREEN_WIDTH  = 1200
SCREEN_HEIGHT = 1200
BALL_RADIUS   = 15
PATH_WIDTH    = 40
PATH_COLOR    = (255, 255, 100)
BALL_COLOR    = (255, 255, 255)
BG_COLOR      = (30,  30,  40)
GOAL_COLOR    = (0,   255,  0)
CP_COLOR      = (100, 255, 200)   # unvisited checkpoint
CP_HIT_COLOR  = (50,  120,  80)   # visited checkpoint
TEXT_COLOR    = (220, 220, 255)
A1_COLOR      = (255, 100, 100)
A2_COLOR      = (100, 200, 255)

# ── Q-learning ───────────────────────────────────────────────────────────────
LR        = 0.1
GAMMA     = 0.95
EPS_START = 0.4
EPS_DECAY = 0.9995
EPS_MIN   = 0.05

# ── Rewards ──────────────────────────────────────────────────────────────────
R_GOAL        = 1000
R_CHECKPOINT  =  100
R_FAIL        = -100
LIVING_BASE   =   -0.5   # multiplied by (1 + steps/1000)

LOG_PATH = "logs_checkpoints.csv"
CP_RADIUS = 30   # pixels – how close to trigger a checkpoint


class Direction(Enum):
    HORIZONTAL = 1
    VERTICAL   = 2


def generate_maze():
    return [
        {"start": (100, 600),  "end": (400, 600),  "dir": Direction.HORIZONTAL},
        {"start": (400, 600),  "end": (400, 800),  "dir": Direction.VERTICAL},
        {"start": (400, 800),  "end": (700, 800),  "dir": Direction.HORIZONTAL},
        {"start": (700, 800),  "end": (700, 400),  "dir": Direction.VERTICAL},
        {"start": (700, 400),  "end": (1100, 400), "dir": Direction.HORIZONTAL},
    ]


def build_checkpoints(path):
    """Return list of (x, y) for start, mid, end of every segment."""
    cps = []
    for seg in path:
        sx, sy = seg["start"]
        ex, ey = seg["end"]
        mx, my = (sx+ex)//2, (sy+ey)//2
        cps.append((sx, sy))
        cps.append((mx, my))
        cps.append((ex, ey))
    return cps


def log_episode(ep, steps, reward, success):
    new_file = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["episode", "steps", "total_reward", "success"])
        w.writerow([ep, steps, round(reward, 2), int(success)])


# ── Q-table ───────────────────────────────────────────────────────────────────
class CheckpointQ:
    DISC = 10
    CLIP = 15

    def __init__(self, agent_id):
        self.agent_id = agent_id
        self.eps = EPS_START
        self.q = defaultdict(lambda: np.zeros(3))
        self._load()

    def _key(self, s):
        dx, dy, si, sd, oa = s
        dx = max(-self.CLIP, min(self.CLIP, int(dx / self.DISC)))
        dy = max(-self.CLIP, min(self.CLIP, int(dy / self.DISC)))
        return (dx, dy, si, sd, oa)

    def act(self, s):
        return random.randint(0,2) if random.random() < self.eps \
               else int(np.argmax(self.q[self._key(s)]))

    def learn(self, s, a, r, s2, done):
        k, k2 = self._key(s), self._key(s2)
        t = r if done else r + GAMMA * np.max(self.q[k2])
        self.q[k][a] += LR * (t - self.q[k][a])
        self.eps = max(EPS_MIN, self.eps * EPS_DECAY)

    def save(self):
        with open(f"checkpoint_agent{self.agent_id}.pkl", "wb") as f:
            pickle.dump(dict(self.q), f)

    def _load(self):
        p = f"checkpoint_agent{self.agent_id}.pkl"
        if os.path.exists(p):
            try:
                with open(p, "rb") as f:
                    self.q = defaultdict(lambda: np.zeros(3), pickle.load(f))
            except Exception: pass


# ── Shared-reward agent ───────────────────────────────────────────────────────
class CheckpointAgent:
    SPEED = 4

    def __init__(self, agent_id, axis):
        self.agent_id = agent_id
        self.axis     = axis
        self.q        = CheckpointQ(agent_id)
        self.last_state  = None
        self.last_action = None
        self.episode_reward = 0.0
        self.total_reward   = 0.0
        self.episodes  = 0
        self.successes = 0

    def build_state(self, bx, by, pcx, pcy, si, sd, oa):
        dir_bit = 1 if sd == Direction.HORIZONTAL else 0
        return (bx - pcx, by - pcy, si, dir_bit, oa)

    def step(self, state):
        action = self.q.act(state)
        self.last_state  = state
        self.last_action = action
        return action

    def learn(self, reward, next_state, done):
        if self.last_state is None: return
        self.q.learn(self.last_state, self.last_action, reward, next_state, done)
        self.episode_reward += reward
        self.total_reward   += reward
        if done and reward > 0:
            self.successes += 1

    def move_from_action(self, action):
        v = (-self.SPEED if action == 0 else self.SPEED if action == 1 else 0)
        return (v, 0) if self.axis == 'x' else (0, v)

    def reset_episode(self):
        if self.last_state is not None:
            self.q.learn(self.last_state, self.last_action, 0, self.last_state, True)
        self.last_state = self.last_action = None
        self.episode_reward = 0.0
        self.episodes += 1
        if self.episodes % 50 == 0:
            self.q.save()

    @property
    def stats(self):
        return dict(sr=self.successes/max(self.episodes,1),
                    eps=self.q.eps, states=len(self.q.q))


# ── Game ─────────────────────────────────────────────────────────────────────
class ORTHOCheckpoints:
    def __init__(self):
        self.screen  = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("ORTHO – Strategy 3: Checkpoint Sprinter")
        self.path    = generate_maze()
        self.goal    = self.path[-1]["end"]
        self.cps     = build_checkpoints(self.path)   # 15 checkpoints
        self.font    = pygame.font.SysFont(None, 32)
        self.sfont   = pygame.font.SysFont(None, 22)
        self.agent_x = CheckpointAgent(1, 'x')
        self.agent_y = CheckpointAgent(2, 'y')
        self.show_stats = True
        self.paused     = False
        self.speed      = 1
        self.episode    = 0
        self._success   = False
        self.reset()

    def reset(self):
        if self.episode > 0:
            ep_r = (self.agent_x.episode_reward + self.agent_y.episode_reward) / 2
            log_episode(self.episode, self.moves, ep_r, self._success)
            self.agent_x.reset_episode()
            self.agent_y.reset_episode()
        self.ball_x, self.ball_y = self.path[0]["start"]
        self.seg_idx = 0
        self.moves   = 0
        self.ep_steps = 0
        self.game_over = self.success = False
        self._success  = False
        self.visited_cps = set()   # indices of hit checkpoints this episode
        self.episode  += 1

    def _seg(self):     return self.path[self.seg_idx]
    def _seg_dir(self): return self._seg()["dir"]

    def _path_center(self):
        seg = self._seg()
        sx, sy = seg["start"]; ex, ey = seg["end"]
        if seg["dir"] == Direction.HORIZONTAL:
            t = max(0.0, min(1.0, (self.ball_x-min(sx,ex))/max(abs(ex-sx),1)))
            return sx+(ex-sx)*t, sy
        else:
            t = max(0.0, min(1.0, (self.ball_y-min(sy,ey))/max(abs(ey-sy),1)))
            return sx, sy+(ey-sy)*t

    def _on_path(self, x, y):
        hw = PATH_WIDTH / 2
        for seg in self.path:
            sx, sy = seg["start"]; ex, ey = seg["end"]
            if seg["dir"] == Direction.HORIZONTAL:
                if min(sx,ex)-hw <= x <= max(sx,ex)+hw and sy-hw <= y <= sy+hw:
                    return True
            else:
                if sx-hw <= x <= sx+hw and min(sy,ey)-hw <= y <= max(sy,ey)+hw:
                    return True
        return False

    def _advance_seg(self):
        if self.seg_idx >= len(self.path)-1: return
        seg = self._seg()
        ex, ey = seg["end"]
        if seg["dir"] == Direction.HORIZONTAL:
            if abs(self.ball_x - ex) < 20: self.seg_idx += 1
        else:
            if abs(self.ball_y - ey) < 20: self.seg_idx += 1

    def _at_goal(self):
        return math.hypot(self.ball_x-self.goal[0], self.ball_y-self.goal[1]) < 30

    def _check_checkpoints(self):
        """Return bonus reward for newly hit checkpoints."""
        bonus = 0
        for i, (cx, cy) in enumerate(self.cps):
            if i not in self.visited_cps:
                if math.hypot(self.ball_x-cx, self.ball_y-cy) < CP_RADIUS:
                    self.visited_cps.add(i)
                    bonus += R_CHECKPOINT
        return bonus

    def _living_cost(self):
        return LIVING_BASE * (1 + self.ep_steps / 1000)

    def update(self):
        if self.game_over or self.success or self.paused: return

        self.ep_steps += 1
        sd = self._seg_dir()
        pcx, pcy = self._path_center()

        y_la = self.agent_y.last_action if self.agent_y.last_action is not None else 2
        x_la = self.agent_x.last_action if self.agent_x.last_action is not None else 2

        sx = self.agent_x.build_state(self.ball_x, self.ball_y, pcx, pcy, self.seg_idx, sd, y_la)
        sy = self.agent_y.build_state(self.ball_x, self.ball_y, pcx, pcy, self.seg_idx, sd, x_la)

        ax = self.agent_x.step(sx)
        ay = self.agent_y.step(sy)

        mx, _ = self.agent_x.move_from_action(ax)
        _, my  = self.agent_y.move_from_action(ay)

        nx, ny = self.ball_x + mx, self.ball_y + my

        if self._on_path(nx, ny):
            self.ball_x, self.ball_y = nx, ny
            self.moves += 1
            self._advance_seg()

            cp_bonus  = self._check_checkpoints()
            living    = self._living_cost()

            if self._at_goal():
                self.success = self._success = True
                step_r = R_GOAL + cp_bonus
                sd2 = self._seg_dir()
                pcx2, pcy2 = self._path_center()
                sx2 = self.agent_x.build_state(nx, ny, pcx2, pcy2, self.seg_idx, sd2, ay)
                sy2 = self.agent_y.build_state(nx, ny, pcx2, pcy2, self.seg_idx, sd2, ax)
                self.agent_x.learn(step_r, sx2, True)
                self.agent_y.learn(step_r, sy2, True)
            else:
                step_r = cp_bonus + living
                sd2 = self._seg_dir()
                pcx2, pcy2 = self._path_center()
                sx2 = self.agent_x.build_state(nx, ny, pcx2, pcy2, self.seg_idx, sd2, ay)
                sy2 = self.agent_y.build_state(nx, ny, pcx2, pcy2, self.seg_idx, sd2, ax)
                self.agent_x.learn(step_r, sx2, False)
                self.agent_y.learn(step_r, sy2, False)
        else:
            self.game_over = True
            sd2 = self._seg_dir()
            pcx2, pcy2 = self._path_center()
            sx2 = self.agent_x.build_state(self.ball_x, self.ball_y, pcx2, pcy2, self.seg_idx, sd2, ay)
            sy2 = self.agent_y.build_state(self.ball_x, self.ball_y, pcx2, pcy2, self.seg_idx, sd2, ax)
            self.agent_x.learn(R_FAIL, sx2, True)
            self.agent_y.learn(R_FAIL, sy2, True)

    def draw(self):
        self.screen.fill(BG_COLOR)
        hw = PATH_WIDTH // 2
        for seg in self.path:
            sx, sy = seg["start"]; ex, ey = seg["end"]
            if seg["dir"] == Direction.HORIZONTAL:
                r = pygame.Rect(min(sx,ex)-hw, sy-hw, abs(ex-sx)+PATH_WIDTH, PATH_WIDTH)
            else:
                r = pygame.Rect(sx-hw, min(sy,ey)-hw, PATH_WIDTH, abs(ey-sy)+PATH_WIDTH)
            pygame.draw.rect(self.screen, PATH_COLOR, r)

        # Draw checkpoints
        for i, (cx, cy) in enumerate(self.cps):
            colour = CP_HIT_COLOR if i in self.visited_cps else CP_COLOR
            pygame.draw.circle(self.screen, colour, (cx, cy), CP_RADIUS, 2)

        pygame.draw.circle(self.screen, GOAL_COLOR, self.goal, 25)

        bx, by = int(self.ball_x), int(self.ball_y)
        pygame.draw.circle(self.screen, BALL_COLOR, (bx, by), BALL_RADIUS)
        pygame.draw.line(self.screen, A1_COLOR, (bx, by-30), (bx, by+30), 3)
        pygame.draw.line(self.screen, A2_COLOR, (bx-30, by), (bx+30, by), 3)

        living = self._living_cost()
        for i, t in enumerate([
            "Strategy 3: Checkpoint Sprinter",
            f"Episode: {self.episode}   Moves: {self.moves}",
            f"Segment: {self.seg_idx+1}/{len(self.path)}",
            f"Checkpoints: {len(self.visited_cps)}/{len(self.cps)}",
            f"Living cost: {living:.3f}/step",
        ]):
            self.screen.blit(self.sfont.render(t, True, TEXT_COLOR), (20, 20+i*22))

        if self.show_stats:
            sx_s, sy_s = self.agent_x.stats, self.agent_y.stats
            for i, (t, c) in enumerate([
                (f"X  SR:{sx_s['sr']:.1%}  ε:{sx_s['eps']:.3f}  Q:{sx_s['states']}", A1_COLOR),
                (f"Y  SR:{sy_s['sr']:.1%}  ε:{sy_s['eps']:.3f}  Q:{sy_s['states']}", A2_COLOR),
            ]):
                self.screen.blit(self.sfont.render(t, True, c), (20, SCREEN_HEIGHT-60+i*22))

        for i, t in enumerate([f"↑/↓ Speed:{self.speed}x","R Restart","P Pause",
                                f"S Stats:{'ON' if self.show_stats else 'OFF'}","ESC Quit"]):
            self.screen.blit(self.sfont.render(t, True, (200,200,100)),
                             (SCREEN_WIDTH-180, 20+i*22))
        if self.paused:
            self.screen.blit(self.font.render("PAUSED", True,(255,200,100)),
                             (SCREEN_WIDTH//2-60, SCREEN_HEIGHT//2))

    def run(self):
        clock = pygame.time.Clock()
        running = True
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT: running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE: running = False
                    elif ev.key == pygame.K_r: self.reset()
                    elif ev.key == pygame.K_p: self.paused = not self.paused
                    elif ev.key == pygame.K_s: self.show_stats = not self.show_stats
                    elif ev.key == pygame.K_UP:   self.speed = min(self.speed+1, 30)
                    elif ev.key == pygame.K_DOWN: self.speed = max(self.speed-1, 1)
            if not self.paused:
                for _ in range(self.speed):
                    self.update()
                    if self.game_over or self.success:
                        self.reset(); break
            self.draw()
            pygame.display.flip()
            clock.tick(60)
        self.agent_x.q.save()
        self.agent_y.q.save()


if __name__ == "__main__":
    ORTHOCheckpoints().run()
    pygame.quit(); sys.exit()

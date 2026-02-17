"""
ORTHO Strategy 1: The Traffic Controller (Axis Lock)
Role-based reward: Driver moves toward segment end, Stabilizer must stay still.
  - Horizontal segment: Agent-X drives (+5 progress, -2 wrong dir), Agent-Y stabilizes (-2 if moves)
  - Vertical segment:   Agent-Y drives (+5 progress, -2 wrong dir), Agent-X stabilizes (-2 if moves)
Logs to logs_roles.csv
"""

import pygame, sys, random, math, os, csv, pickle
import numpy as np
from enum import Enum
from collections import defaultdict

pygame.init()

# ── Display ─────────────────────────────────────────────────────────────────
SCREEN_WIDTH  = 1200
SCREEN_HEIGHT = 1200
BALL_RADIUS   = 15
PATH_WIDTH    = 40
PATH_COLOR    = (255, 255, 100)
BALL_COLOR    = (255, 255, 255)
BG_COLOR      = (30,  30,  40)
GOAL_COLOR    = (0,   255,  0)
TEXT_COLOR    = (220, 220, 255)
A1_COLOR      = (255, 100, 100)   # red  – X agent
A2_COLOR      = (100, 200, 255)   # blue – Y agent

# ── Q-learning ───────────────────────────────────────────────────────────────
LR            = 0.1
GAMMA         = 0.95
EPS_START     = 0.4
EPS_DECAY     = 0.9995
EPS_MIN       = 0.05

# ── Rewards ──────────────────────────────────────────────────────────────────
R_GOAL        =  500
R_FAIL        =  -50
R_PROGRESS    =    5   # driver moved toward segment end
R_WRONG       =   -2   # driver moved away
R_STABILIZER  =   -2   # stabilizer moved when it should not

LOG_PATH = "logs_roles.csv"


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


def log_episode(ep, steps, reward, success):
    new_file = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["episode", "steps", "total_reward", "success"])
        w.writerow([ep, steps, round(reward, 2), int(success)])


# ── Q-table ──────────────────────────────────────────────────────────────────
class RolesQ:
    DISC = 10      # px per bucket
    CLIP = 15      # ±buckets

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
        if random.random() < self.eps:
            return random.randint(0, 2)
        return int(np.argmax(self.q[self._key(s)]))

    def learn(self, s, a, r, s2, done):
        k, k2 = self._key(s), self._key(s2)
        target = r if done else r + GAMMA * np.max(self.q[k2])
        self.q[k][a] += LR * (target - self.q[k][a])
        self.eps = max(EPS_MIN, self.eps * EPS_DECAY)

    def save(self):
        with open(f"roles_agent{self.agent_id}.pkl", "wb") as f:
            pickle.dump(dict(self.q), f)

    def _load(self):
        p = f"roles_agent{self.agent_id}.pkl"
        if os.path.exists(p):
            try:
                with open(p, "rb") as f:
                    self.q = defaultdict(lambda: np.zeros(3), pickle.load(f))
            except Exception:
                pass


# ── Agent ────────────────────────────────────────────────────────────────────
class RolesAgent:
    SPEED = 4

    def __init__(self, agent_id, axis):
        self.agent_id = agent_id
        self.axis     = axis    # 'x' or 'y'
        self.q        = RolesQ(agent_id)
        # per-step memory
        self.last_state    = None
        self.last_action   = None
        self.last_seg_dir  = None
        self.last_seg_start= None
        self.last_seg_end  = None
        # stats
        self.episode_reward = 0.0
        self.total_reward   = 0.0
        self.episodes       = 0
        self.successes      = 0

    # relative state to path centre
    def build_state(self, bx, by, pcx, pcy, si, sd, oa):
        dir_bit = 1 if sd == Direction.HORIZONTAL else 0
        return (bx - pcx, by - pcy, si, dir_bit, oa)

    def _reward(self, reached_goal, game_over):
        if reached_goal:
            self.successes += 1
            return R_GOAL
        if game_over:
            return R_FAIL
        if self.last_action is None or self.last_seg_dir is None:
            return 0
        a   = self.last_action
        sd  = self.last_seg_dir
        ss  = self.last_seg_start
        se  = self.last_seg_end
        is_driver = (self.axis == 'x' and sd == Direction.HORIZONTAL) or \
                    (self.axis == 'y' and sd == Direction.VERTICAL)
        if is_driver:
            if self.axis == 'x':
                correct = 1 if se[0] > ss[0] else 0
            else:
                correct = 1 if se[1] > ss[1] else 0
            if a == correct:   return R_PROGRESS
            if a == 2:         return 0
            return R_WRONG
        else:
            return 0 if a == 2 else R_STABILIZER

    def step(self, state, seg_dir, seg_start, seg_end, reached_goal, game_over):
        """Learn from previous step, then choose action for current step."""
        if self.last_state is not None:
            r = self._reward(reached_goal, game_over)
            self.episode_reward += r
            self.total_reward   += r
            self.q.learn(self.last_state, self.last_action, r,
                         state, reached_goal or game_over)

        action = self.q.act(state)
        self.last_state    = state
        self.last_action   = action
        self.last_seg_dir  = seg_dir
        self.last_seg_start= seg_start
        self.last_seg_end  = seg_end
        return action

    def move_from_action(self, action):
        v = (-self.SPEED if action == 0 else self.SPEED if action == 1 else 0)
        return (v, 0) if self.axis == 'x' else (0, v)

    def reset_episode(self):
        if self.last_state is not None:
            self.q.learn(self.last_state, self.last_action, 0, self.last_state, True)
        self.last_state = self.last_action = self.last_seg_dir = None
        self.last_seg_start = self.last_seg_end = None
        self.episode_reward = 0.0
        self.episodes += 1
        if self.episodes % 50 == 0:
            self.q.save()

    @property
    def stats(self):
        return dict(sr=self.successes / max(self.episodes, 1),
                    eps=self.q.eps, states=len(self.q.q))


# ── Game ─────────────────────────────────────────────────────────────────────
class ORTHORoles:
    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("ORTHO – Strategy 1: Traffic Controller")
        self.path   = generate_maze()
        self.goal   = self.path[-1]["end"]
        self.font   = pygame.font.SysFont(None, 32)
        self.sfont  = pygame.font.SysFont(None, 22)
        self.agent_x = RolesAgent(1, 'x')
        self.agent_y = RolesAgent(2, 'y')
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
        self.game_over = self.success = False
        self._success  = False
        self.episode  += 1

    def _seg(self):          return self.path[self.seg_idx]
    def _seg_dir(self):      return self._seg()["dir"]
    def _seg_start(self):    return self._seg()["start"]
    def _seg_end(self):      return self._seg()["end"]

    def _path_center(self):
        seg = self._seg()
        sx, sy = seg["start"]; ex, ey = seg["end"]
        if seg["dir"] == Direction.HORIZONTAL:
            t = max(0.0, min(1.0, (self.ball_x - min(sx,ex)) / max(abs(ex-sx), 1)))
            return sx + (ex-sx)*t, sy
        else:
            t = max(0.0, min(1.0, (self.ball_y - min(sy,ey)) / max(abs(ey-sy), 1)))
            return sx, sy + (ey-sy)*t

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
        if self.seg_idx >= len(self.path) - 1: return
        seg = self._seg()
        ex, ey = seg["end"]
        if seg["dir"] == Direction.HORIZONTAL:
            if abs(self.ball_x - ex) < 20: self.seg_idx += 1
        else:
            if abs(self.ball_y - ey) < 20: self.seg_idx += 1

    def _at_goal(self):
        return math.hypot(self.ball_x - self.goal[0], self.ball_y - self.goal[1]) < 30

    def update(self):
        if self.game_over or self.success or self.paused: return

        sd  = self._seg_dir()
        ss  = self._seg_start()
        se  = self._seg_end()
        pcx, pcy = self._path_center()

        y_la = self.agent_y.last_action if self.agent_y.last_action is not None else 2
        x_la = self.agent_x.last_action if self.agent_x.last_action is not None else 2

        sx = self.agent_x.build_state(self.ball_x, self.ball_y, pcx, pcy, self.seg_idx, sd, y_la)
        sy = self.agent_y.build_state(self.ball_x, self.ball_y, pcx, pcy, self.seg_idx, sd, x_la)

        ax = self.agent_x.step(sx, sd, ss, se, False, False)
        ay = self.agent_y.step(sy, sd, ss, se, False, False)

        mx, _ = self.agent_x.move_from_action(ax)
        _, my  = self.agent_y.move_from_action(ay)

        nx, ny = self.ball_x + mx, self.ball_y + my

        if self._on_path(nx, ny):
            self.ball_x, self.ball_y = nx, ny
            self.moves += 1
            self._advance_seg()
            if self._at_goal():
                self.success  = True
                self._success = True
                pcx2, pcy2 = self._path_center()
                sd2, ss2, se2 = self._seg_dir(), self._seg_start(), self._seg_end()
                sx2 = self.agent_x.build_state(nx, ny, pcx2, pcy2, self.seg_idx, sd2, ay)
                sy2 = self.agent_y.build_state(nx, ny, pcx2, pcy2, self.seg_idx, sd2, ax)
                self.agent_x.step(sx2, sd2, ss2, se2, True, False)
                self.agent_y.step(sy2, sd2, ss2, se2, True, False)
        else:
            self.game_over = True
            sx2 = self.agent_x.build_state(self.ball_x, self.ball_y, pcx, pcy, self.seg_idx, sd, ay)
            sy2 = self.agent_y.build_state(self.ball_x, self.ball_y, pcx, pcy, self.seg_idx, sd, ax)
            self.agent_x.step(sx2, sd, ss, se, False, True)
            self.agent_y.step(sy2, sd, ss, se, False, True)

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

        pygame.draw.circle(self.screen, GOAL_COLOR, self.goal, 25)
        bx, by = int(self.ball_x), int(self.ball_y)
        pygame.draw.circle(self.screen, BALL_COLOR, (bx, by), BALL_RADIUS)
        pygame.draw.line(self.screen, A1_COLOR, (bx, by-30), (bx, by+30), 3)
        pygame.draw.line(self.screen, A2_COLOR, (bx-30, by), (bx+30, by), 3)

        sd = self._seg_dir()
        role_x = "DRIVER" if sd == Direction.HORIZONTAL else "STABILIZER"
        role_y = "DRIVER" if sd == Direction.VERTICAL   else "STABILIZER"

        for i, t in enumerate([
            "Strategy 1: Traffic Controller",
            f"Episode: {self.episode}   Moves: {self.moves}",
            f"Segment: {self.seg_idx+1}/{len(self.path)}",
            f"X-Agent: {role_x}   Y-Agent: {role_y}",
        ]):
            self.screen.blit(self.sfont.render(t, True, TEXT_COLOR), (20, 20+i*22))

        if self.show_stats:
            sx_s, sy_s = self.agent_x.stats, self.agent_y.stats
            for i, (t, c) in enumerate([
                (f"X  SR:{sx_s['sr']:.1%}  ε:{sx_s['eps']:.3f}  Q:{sx_s['states']}", A1_COLOR),
                (f"Y  SR:{sy_s['sr']:.1%}  ε:{sy_s['eps']:.3f}  Q:{sy_s['states']}", A2_COLOR),
            ]):
                self.screen.blit(self.sfont.render(t, True, c), (20, SCREEN_HEIGHT-60+i*22))

        for i, t in enumerate([
            f"↑/↓ Speed:{self.speed}x", "R Restart", "P Pause",
            f"S Stats:{'ON' if self.show_stats else 'OFF'}", "ESC Quit"
        ]):
            self.screen.blit(self.sfont.render(t, True, (200,200,100)),
                             (SCREEN_WIDTH-180, 20+i*22))

        if self.paused:
            self.screen.blit(self.font.render("PAUSED", True, (255,200,100)),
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
    ORTHORoles().run()
    pygame.quit(); sys.exit()

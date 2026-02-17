import pygame
import sys
import random
import math
import numpy as np
import pickle
import os
import json
from enum import Enum
from collections import defaultdict

# Initialize PyGame
pygame.init()

# Constants
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 1200
BALL_RADIUS = 15
PATH_WIDTH = 40
WALL_COLOR = (50, 50, 80)
PATH_COLOR = (255, 255, 100)
BALL_COLOR = (255, 255, 255)
BACKGROUND_COLOR = (30, 30, 40)
GOAL_COLOR = (0, 255, 0)
TEXT_COLOR = (220, 220, 255)
AGENT1_COLOR = (255, 100, 100)    # Red - X-axis agent
AGENT2_COLOR = (100, 200, 255)    # Blue - Y-axis agent

# Q-Learning parameters
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.95
EXPLORATION_RATE = 0.4  # Higher for multi-agent
EXPLORATION_DECAY = 0.995
MIN_EXPLORATION = 0.05
REWARD_GOAL        = 100  # Reaching the goal
REWARD_FAIL        = -50  # Falling off path
REWARD_ON_PATH     =   1  # Base reward each step on path
REWARD_CENTER      =   1  # Max bonus for being at path centre
REWARD_COORD       =   1  # Coordination bonus (both agents moving on horiz. segment)
EXPLORATION_BONUS  =  10  # First-ever visit to a cell (across all episodes)
REVISIT_PENALTY    =  -3  # Re-entering a cell already seen this episode
PROGRESS_REWARD    =   2  # Moving closer to the goal

# Labels used by the live rules editor (order matches RULE_KEYS below)
RULE_KEYS   = ['REWARD_GOAL', 'REWARD_FAIL', 'REWARD_ON_PATH',
               'REWARD_CENTER', 'REWARD_COORD',
               'EXPLORATION_BONUS', 'REVISIT_PENALTY', 'PROGRESS_REWARD']
RULE_LABELS = ['Goal reward', 'Fail penalty', 'On-path base',
               'Centre bonus', 'Coord bonus',
               'Explore bonus', 'Revisit penalty', 'Progress reward']
RULE_STEPS  = [5, 5, 1, 1, 1, 1, 1, 1]  # How much +/- changes each value

CONFIG_PATH = 'config.json'

def save_config():
    """Write current rule values to config.json."""
    cfg = {key: globals()[key] for key in RULE_KEYS}
    with open(CONFIG_PATH, 'w') as f:
        json.dump(cfg, f, indent=2)

def load_config():
    """Load rule values from config.json, overriding module-level defaults."""
    global REWARD_GOAL, REWARD_FAIL, REWARD_ON_PATH, REWARD_CENTER, REWARD_COORD
    global EXPLORATION_BONUS, REVISIT_PENALTY, PROGRESS_REWARD
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH) as f:
                cfg = json.load(f)
            for key in RULE_KEYS:
                if key in cfg:
                    globals()[key] = cfg[key]
            print(f"Config loaded from {CONFIG_PATH}")
        except Exception as e:
            print(f"Could not load {CONFIG_PATH}: {e} — using defaults")
    else:
        save_config()  # create file with current defaults
        print(f"Created {CONFIG_PATH} with default values")

load_config()

class Direction(Enum):
    HORIZONTAL = 1
    VERTICAL = 2

class MazeGenerator:
    @staticmethod
    def generate_simple_maze():
        path_segments = [
            {"start": (100, 600), "end": (400, 600), "dir": Direction.HORIZONTAL},
            {"start": (400, 600), "end": (400, 800), "dir": Direction.VERTICAL},
            {"start": (400, 800), "end": (700, 800), "dir": Direction.HORIZONTAL},
            {"start": (700, 800), "end": (700, 400), "dir": Direction.VERTICAL},
            {"start": (700, 400), "end": (1100, 400), "dir": Direction.HORIZONTAL},
        ]
        return path_segments

class MultiAgentQLearning:
    def __init__(self, state_size, action_size, agent_id):
        self.q_table = defaultdict(lambda: np.zeros(action_size))
        self.learning_rate = LEARNING_RATE
        self.discount_factor = DISCOUNT_FACTOR
        self.exploration_rate = EXPLORATION_RATE
        self.min_exploration = MIN_EXPLORATION
        self.action_size = action_size
        self.agent_id = agent_id
        
        # Load existing Q-table if available
        self.load_q_table()
    
    def get_state_key(self, state):
        """Convert state to a hashable key for Q-table"""
        # Multi-agent state: (ball_x, ball_y, path_center_x, path_center_y, segment_progress, other_agent_action)
        ball_x, ball_y, path_x, path_y, progress, other_action = state
        
        # Discretize for state space reduction
        disc_x = int(ball_x / 60)      # 20 possible x positions
        disc_y = int(ball_y / 60)      # 20 possible y positions
        disc_path_x = int(path_x / 60)
        disc_path_y = int(path_y / 60)
        disc_progress = min(4, int(progress * 5))
        
        # Include other agent's last action in state
        return (disc_x, disc_y, disc_path_x, disc_path_y, disc_progress, other_action)
    
    def choose_action(self, state):
        """Choose action using epsilon-greedy policy"""
        state_key = self.get_state_key(state)
        
        if random.random() < self.exploration_rate:
            # Explore: random action
            return random.randint(0, self.action_size - 1)
        else:
            # Exploit: best known action
            return np.argmax(self.q_table[state_key])
    
    def learn(self, state, action, reward, next_state, done):
        """Update Q-table using Q-learning"""
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)
        
        current_q = self.q_table[state_key][action]
        
        if done:
            target = reward
        else:
            target = reward + self.discount_factor * np.max(self.q_table[next_state_key])
        
        # Q-learning update
        self.q_table[state_key][action] = current_q + self.learning_rate * (target - current_q)
        
        # Decay exploration rate
        self.exploration_rate = max(self.min_exploration, self.exploration_rate * EXPLORATION_DECAY)
    
    def save_q_table(self):
        """Save Q-table to file"""
        filename = f'ortho_agent{self.agent_id}_q_table.pkl'
        with open(filename, 'wb') as f:
            regular_dict = dict(self.q_table)
            pickle.dump(regular_dict, f)
        print(f"Agent {self.agent_id} Q-table saved with {len(self.q_table)} states")
    
    def load_q_table(self):
        """Load Q-table from file"""
        filename = f'ortho_agent{self.agent_id}_q_table.pkl'
        if os.path.exists(filename):
            try:
                with open(filename, 'rb') as f:
                    loaded_dict = pickle.load(f)
                    self.q_table = defaultdict(lambda: np.zeros(self.action_size), loaded_dict)
                print(f"Agent {self.agent_id} Q-table loaded with {len(self.q_table)} states")
            except:
                print(f"Could not load Agent {self.agent_id} Q-table, starting fresh")
        else:
            print(f"No existing Q-table found for Agent {self.agent_id}, starting fresh")

class CoordinatingAgent:
    def __init__(self, agent_id, axis):
        self.agent_id = agent_id
        self.axis = axis  # 'x' or 'y'
        
        # State: (ball_x, ball_y, path_center_x, path_center_y, segment_progress, other_agent_action)
        # Actions: 0=negative, 1=positive, 2=stay (relative to axis)
        self.q_agent = MultiAgentQLearning(state_size=6, action_size=3, agent_id=agent_id)
        
        # Movement parameters
        self.speed = 4
        self.last_state = None
        self.last_action = None
        self.last_other_action = 2  # Start with "stay"
        self.total_reward = 0
        self.episode_reward = 0
        
        # Statistics
        self.episodes = 0
        self.successes = 0
        self.coordination_score = 0  # Measures how well agents coordinate
    
    def get_state(self, ball_x, ball_y, path_center_x, path_center_y, current_segment, 
                  total_segments, other_agent_action):
        """Get current state representation for this agent"""
        segment_progress = current_segment / max(total_segments, 1)
        return (ball_x, ball_y, path_center_x, path_center_y, segment_progress, other_agent_action)
    
    def get_reward(self, on_path, reached_goal, game_over, distance_to_path_center,
                   other_agent_action, coordination_needed, explored_new=False,
                   revisiting=False, closer_to_goal=False):
        """Calculate reward considering coordination with other agent"""
        reward = 0

        if reached_goal:
            reward = REWARD_GOAL
            self.successes += 1
        elif game_over:
            reward = REWARD_FAIL
        elif on_path:
            reward = REWARD_ON_PATH

            # Reward for being close to path center
            center_bonus = max(0, REWARD_CENTER - distance_to_path_center / (PATH_WIDTH / 4))
            reward += center_bonus

            # Coordination bonus if both agents are moving appropriately
            if coordination_needed and other_agent_action != 2:
                reward += REWARD_COORD

            # Exploration bonus for jointly reaching new territory
            if explored_new:
                reward += EXPLORATION_BONUS

            # Penalty for loitering in an already-visited cell this episode
            if revisiting:
                reward += REVISIT_PENALTY

            # Reward for moving closer to the goal
            if closer_to_goal:
                reward += PROGRESS_REWARD
        else:
            reward = -2  # Off-path penalty

        # Update coordination score
        if coordination_needed and other_agent_action != 2:
            self.coordination_score += 1

        return reward
    
    def update(self, ball_x, ball_y, path_center_x, path_center_y, current_segment,
               total_segments, other_agent_action, on_path, reached_goal, game_over,
               distance_to_path_center, coordination_needed, explored_new=False,
               revisiting=False, closer_to_goal=False):
        """Update agent and return movement"""

        # Get current state
        current_state = self.get_state(ball_x, ball_y, path_center_x, path_center_y,
                                       current_segment, total_segments, other_agent_action)

        # Choose action
        action = self.q_agent.choose_action(current_state)

        # Convert action to movement based on axis
        if self.axis == 'x':
            if action == 0:  # Move left
                move = -self.speed
            elif action == 1:  # Move right
                move = self.speed
            else:  # Stay
                move = 0
        else:  # 'y' axis
            if action == 0:  # Move up
                move = -self.speed
            elif action == 1:  # Move down
                move = self.speed
            else:  # Stay
                move = 0

        # Learn from previous step if available
        if self.last_state is not None and self.last_action is not None:
            reward = self.get_reward(on_path, reached_goal, game_over,
                                     distance_to_path_center, other_agent_action,
                                     coordination_needed, explored_new, revisiting,
                                     closer_to_goal)
            self.episode_reward += reward
            self.total_reward += reward

            # Learn from experience
            self.q_agent.learn(self.last_state, self.last_action, reward,
                               current_state, game_over or reached_goal)

        # Store for next learning step
        self.last_state = current_state
        self.last_action = action
        self.last_other_action = other_agent_action

        return move, action
    
    def reset_episode(self):
        """Reset episode statistics"""
        if self.last_state is not None and self.last_action is not None:
            # Final learning step with terminal state
            self.q_agent.learn(self.last_state, self.last_action, 0, 
                             self.last_state, True)
        
        self.last_state = None
        self.last_action = None
        self.last_other_action = 2
        self.episode_reward = 0
        self.coordination_score = 0
        self.episodes += 1
        
        # Save Q-table periodically
        if self.episodes % 10 == 0:
            self.q_agent.save_q_table()
    
    def get_stats(self):
        """Get agent statistics"""
        success_rate = self.successes / max(self.episodes, 1)
        avg_coordination = self.coordination_score / max(self.episodes, 1)
        return {
            'agent_id': self.agent_id,
            'axis': self.axis,
            'episodes': self.episodes,
            'successes': self.successes,
            'success_rate': success_rate,
            'exploration_rate': self.q_agent.exploration_rate,
            'states_learned': len(self.q_agent.q_table),
            'total_reward': self.total_reward,
            'avg_coordination': avg_coordination
        }

class ORTHOTwoAgents:
    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("ORTHO - Two Learning Agents Playing Together")
        
        # Generate maze
        self.path_segments = MazeGenerator.generate_simple_maze()

        # Goal position (must be set before reset_game())
        self.goal_pos = self.path_segments[-1]["end"]

        # Font for UI
        self.font = pygame.font.SysFont(None, 36)
        self.small_font = pygame.font.SysFont(None, 24)

        # Initialize positions
        self.reset_game()

        # Create two learning agents
        self.agent_x = CoordinatingAgent(agent_id=1, axis='x')  # Controls X-axis
        self.agent_y = CoordinatingAgent(agent_id=2, axis='y')  # Controls Y-axis
        
        # Statistics display
        self.show_stats = True
        self.paused = False

        # Live rules editor
        self.show_rules = False
        self.selected_rule = 0
        
        # Episode tracking
        self.current_episode = 0
        self.restart_timer = 0
        self.auto_restart_delay = 0   # instant restart
        self.sim_speed = 1            # simulation steps per frame (UP/DOWN to change)

        # Exploration tracking: cells visited across all episodes (30px grid)
        self.visited_cells = set()
        self.exploration_cell_size = 30
        # Per-episode revisit tracking
        self.episode_cells = {}  # cell -> visit count, reset each episode
    
    def reset_game(self):
        """Reset game to initial state"""
        self.ball_x, self.ball_y = self.path_segments[0]["start"]
        self.current_segment = 0
        self.moves = 0
        self.start_time = pygame.time.get_ticks()
        self.game_over = False
        self.success = False
        self.restart_timer = 0
        self._explored_new_last_frame = False
        self._revisiting_last_frame = False
        self._closer_to_goal_last_frame = False
        self.episode_cells = {}  # reset per-episode revisit map
        start = self.path_segments[0]["start"]
        self._prev_goal_dist = math.sqrt(
            (start[0] - self.goal_pos[0])**2 + (start[1] - self.goal_pos[1])**2
        )

        # Reset agents for new episode (agents may not exist on first call)
        if hasattr(self, 'agent_x'):
            self.agent_x.reset_episode()
            self.agent_y.reset_episode()
            self.current_episode += 1
    
    def get_current_path_center(self):
        """Get the center coordinates of the current path segment"""
        if self.current_segment >= len(self.path_segments):
            return self.ball_x, self.ball_y
            
        segment = self.path_segments[self.current_segment]
        start_x, start_y = segment["start"]
        end_x, end_y = segment["end"]
        
        if segment["dir"] == Direction.HORIZONTAL:
            # For horizontal segments, x varies, y is constant
            segment_length = abs(end_x - start_x)
            progress = (self.ball_x - min(start_x, end_x)) / max(segment_length, 1)
            path_x = start_x + (end_x - start_x) * progress
            path_y = start_y
        else:
            # For vertical segments, y varies, x is constant
            segment_length = abs(end_y - start_y)
            progress = (self.ball_y - min(start_y, end_y)) / max(segment_length, 1)
            path_x = start_x
            path_y = start_y + (end_y - start_y) * progress
        
        return path_x, path_y
    
    def get_distance_to_path_center(self):
        """Calculate distance from ball to path center"""
        path_x, path_y = self.get_current_path_center()
        distance = math.sqrt((self.ball_x - path_x)**2 + (self.ball_y - path_y)**2)
        return distance
    
    def is_on_path(self, x, y):
        """Check if position is on the path"""
        for segment in self.path_segments:
            start_x, start_y = segment["start"]
            end_x, end_y = segment["end"]
            
            if segment["dir"] == Direction.HORIZONTAL:
                min_x = min(start_x, end_x) - PATH_WIDTH/2
                max_x = max(start_x, end_x) + PATH_WIDTH/2
                min_y = start_y - PATH_WIDTH/2
                max_y = start_y + PATH_WIDTH/2
                
                if min_x <= x <= max_x and min_y <= y <= max_y:
                    return True
            else:
                min_x = start_x - PATH_WIDTH/2
                max_x = start_x + PATH_WIDTH/2
                min_y = min(start_y, end_y) - PATH_WIDTH/2
                max_y = max(start_y, end_y) + PATH_WIDTH/2
                
                if min_x <= x <= max_x and min_y <= y <= max_y:
                    return True
                    
        return False
    
    def update_segment(self):
        """Update current segment based on ball position"""
        if self.current_segment >= len(self.path_segments) - 1:
            return
            
        segment = self.path_segments[self.current_segment]
        start_x, start_y = segment["start"]
        end_x, end_y = segment["end"]
        
        if segment["dir"] == Direction.HORIZONTAL:
            if abs(self.ball_x - end_x) < 20:
                self.current_segment += 1
        else:
            if abs(self.ball_y - end_y) < 20:
                self.current_segment += 1
    
    def check_coordination_needed(self):
        """Check if coordination is needed (diagonal movement required)"""
        if self.current_segment >= len(self.path_segments):
            return False
            
        segment = self.path_segments[self.current_segment]
        return segment["dir"] == Direction.HORIZONTAL  # For horizontal segments, need both axes
    
    def check_goal(self):
        """Check if ball has reached the goal"""
        distance = math.sqrt((self.ball_x - self.goal_pos[0])**2 + 
                           (self.ball_y - self.goal_pos[1])**2)
        return distance < 30
    
    def update(self):
        if self.game_over or self.success or self.paused:
            return

        # Get current state information
        path_x, path_y = self.get_current_path_center()
        distance_to_path = self.get_distance_to_path_center()
        on_path = self.is_on_path(self.ball_x, self.ball_y)
        coordination_needed = self.check_coordination_needed()

        # Pass last frame's flags so agents learn from them now
        explored_new = getattr(self, '_explored_new_last_frame', False)
        revisiting = getattr(self, '_revisiting_last_frame', False)
        closer_to_goal = getattr(self, '_closer_to_goal_last_frame', False)

        # Update X-axis agent (knows Y-agent's last action)
        move_x, x_action = self.agent_x.update(
            self.ball_x, self.ball_y, path_x, path_y,
            self.current_segment, len(self.path_segments),
            self.agent_y.last_action if self.agent_y.last_action is not None else 2,
            on_path, False, False, distance_to_path,
            coordination_needed, explored_new, revisiting, closer_to_goal
        )

        # Update Y-axis agent (knows X-agent's action from this step)
        move_y, y_action = self.agent_y.update(
            self.ball_x, self.ball_y, path_x, path_y,
            self.current_segment, len(self.path_segments),
            x_action,  # X-agent's current action
            on_path, False, False, distance_to_path,
            coordination_needed, explored_new, revisiting, closer_to_goal
        )
        
        # Update ball position with both agents' moves
        new_x = self.ball_x + move_x
        new_y = self.ball_y + move_y

        # Check if new position is valid
        if self.is_on_path(new_x, new_y):
            self.ball_x = new_x
            self.ball_y = new_y
            self.moves += 1

            # Check if agents jointly reached a new cell (exploration bonus)
            cell = (int(new_x / self.exploration_cell_size),
                    int(new_y / self.exploration_cell_size))
            self._explored_new_last_frame = cell not in self.visited_cells
            if self._explored_new_last_frame:
                self.visited_cells.add(cell)

            # Track per-episode revisits (penalty for loitering)
            visit_count = self.episode_cells.get(cell, 0)
            self._revisiting_last_frame = visit_count > 0
            self.episode_cells[cell] = visit_count + 1

            # Check if ball moved closer to the goal
            goal_dist = math.sqrt(
                (new_x - self.goal_pos[0])**2 + (new_y - self.goal_pos[1])**2
            )
            self._closer_to_goal_last_frame = goal_dist < self._prev_goal_dist
            self._prev_goal_dist = goal_dist
        else:
            self.game_over = True
            # Give final rewards for failure
            self.agent_x.update(
                self.ball_x, self.ball_y, path_x, path_y,
                self.current_segment, len(self.path_segments),
                y_action, False, False, True, distance_to_path,
                coordination_needed
            )
            self.agent_y.update(
                self.ball_x, self.ball_y, path_x, path_y,
                self.current_segment, len(self.path_segments),
                x_action, False, False, True, distance_to_path,
                coordination_needed
            )
            return
        
        # Update segment
        self.update_segment()
        
        # Check for goal
        if self.check_goal():
            self.success = True
            # Give final rewards for success
            self.agent_x.update(
                self.ball_x, self.ball_y, path_x, path_y,
                self.current_segment, len(self.path_segments),
                y_action, True, True, False, 0,
                coordination_needed
            )
            self.agent_y.update(
                self.ball_x, self.ball_y, path_x, path_y,
                self.current_segment, len(self.path_segments),
                x_action, True, True, False, 0,
                coordination_needed
            )
    
    def draw(self):
        self.screen.fill(BACKGROUND_COLOR)
        
        # Draw maze
        for segment in self.path_segments:
            start_x, start_y = segment["start"]
            end_x, end_y = segment["end"]
            
            if segment["dir"] == Direction.HORIZONTAL:
                rect = pygame.Rect(
                    min(start_x, end_x) - PATH_WIDTH/2,
                    start_y - PATH_WIDTH/2,
                    abs(end_x - start_x) + PATH_WIDTH,
                    PATH_WIDTH
                )
                pygame.draw.rect(self.screen, PATH_COLOR, rect)
            else:
                rect = pygame.Rect(
                    start_x - PATH_WIDTH/2,
                    min(start_y, end_y) - PATH_WIDTH/2,
                    PATH_WIDTH,
                    abs(end_y - start_y) + PATH_WIDTH
                )
                pygame.draw.rect(self.screen, PATH_COLOR, rect)
        
        # Draw goal
        pygame.draw.circle(self.screen, GOAL_COLOR, self.goal_pos, 25)
        
        # Draw ball
        pygame.draw.circle(self.screen, BALL_COLOR, (int(self.ball_x), int(self.ball_y)), BALL_RADIUS)
        
        # Draw agent control indicators
        # X-axis agent (red)
        pygame.draw.line(self.screen, AGENT1_COLOR, 
                        (int(self.ball_x), int(self.ball_y) - 30),
                        (int(self.ball_x), int(self.ball_y) + 30), 3)
        
        # Y-axis agent (blue)
        pygame.draw.line(self.screen, AGENT2_COLOR,
                        (int(self.ball_x) - 30, int(self.ball_y)),
                        (int(self.ball_x) + 30, int(self.ball_y)), 3)
        
        # Draw UI
        time_elapsed = (pygame.time.get_ticks() - self.start_time) // 1000
        
        # Title and instructions
        instructions = [
            "ORTHO - Two Learning Agents Playing Together",
            "Red Agent: Controls X-axis (horizontal)",
            "Blue Agent: Controls Y-axis (vertical)",
            "Both learn through reinforcement learning!",
            f"Episode: {self.current_episode}"
        ]
        
        for i, text in enumerate(instructions):
            text_surface = self.small_font.render(text, True, TEXT_COLOR)
            self.screen.blit(text_surface, (20, 20 + i * 25))
        
        # Game stats
        stats_text = (f"Moves: {self.moves} | Time: {time_elapsed}s | "
                      f"Segment: {self.current_segment + 1}/{len(self.path_segments)} | "
                      f"Explored: {len(self.visited_cells)} cells")
        stats_surface = self.font.render(stats_text, True, TEXT_COLOR)
        self.screen.blit(stats_surface, (20, SCREEN_HEIGHT - 180))
        
        # Agent statistics
        if self.show_stats:
            agent1_stats = self.agent_x.get_stats()
            agent2_stats = self.agent_y.get_stats()
            
            # Agent 1 (X-axis) stats
            stats_x = [
                f"Agent 1 (X-axis):",
                f"  Success: {agent1_stats['success_rate']:.1%}",
                f"  Explore: {agent1_stats['exploration_rate']:.3f}",
                f"  States: {agent1_stats['states_learned']}",
                f"  Coord: {agent1_stats['avg_coordination']:.1f}"
            ]
            
            # Agent 2 (Y-axis) stats
            stats_y = [
                f"Agent 2 (Y-axis):",
                f"  Success: {agent2_stats['success_rate']:.1%}",
                f"  Explore: {agent2_stats['exploration_rate']:.3f}",
                f"  States: {agent2_stats['states_learned']}",
                f"  Coord: {agent2_stats['avg_coordination']:.1f}"
            ]
            
            # Draw agent 1 stats on left
            for i, line in enumerate(stats_x):
                stat_surface = self.small_font.render(line, True, AGENT1_COLOR)
                self.screen.blit(stat_surface, (20, SCREEN_HEIGHT - 120 + i * 25))
            
            # Draw agent 2 stats on right
            for i, line in enumerate(stats_y):
                stat_surface = self.small_font.render(line, True, AGENT2_COLOR)
                self.screen.blit(stat_surface, (SCREEN_WIDTH - 250, SCREEN_HEIGHT - 120 + i * 25))
        
        # Control instructions
        stats_label = "ON " if self.show_stats else "OFF"
        rules_label = "ON " if self.show_rules else "OFF"
        controls = [
            "Controls:",
            f"↑/↓  Speed: {self.sim_speed}x",
            "R    Restart",
            "P    Pause/Resume",
            f"S    Stats: {stats_label}",
            f"E    Rules: {rules_label}",
            "L    Save progress",
            "ESC  Quit"
        ]
        for i, text in enumerate(controls):
            control_surface = self.small_font.render(text, True, (200, 200, 100))
            self.screen.blit(control_surface, (SCREEN_WIDTH - 220, 20 + i * 22))

        # Live rules editor panel
        if self.show_rules:
            panel_x, panel_y = SCREEN_WIDTH // 2 - 180, SCREEN_HEIGHT // 2 - 130
            pygame.draw.rect(self.screen, (20, 20, 50),
                             (panel_x - 10, panel_y - 10, 380, 30 + len(RULE_KEYS) * 26))
            pygame.draw.rect(self.screen, (100, 100, 200),
                             (panel_x - 10, panel_y - 10, 380, 30 + len(RULE_KEYS) * 26), 2)
            header = self.small_font.render("LIVE RULES  (1-8 select  +/- adjust)", True, (200, 200, 255))
            self.screen.blit(header, (panel_x, panel_y))
            for idx, (key, label) in enumerate(zip(RULE_KEYS, RULE_LABELS)):
                val = globals()[key]
                colour = (255, 255, 100) if idx == self.selected_rule else (200, 200, 200)
                prefix = "▶ " if idx == self.selected_rule else "  "
                row = self.small_font.render(f"{prefix}{idx+1}. {label:<18} {val:+.0f}", True, colour)
                self.screen.blit(row, (panel_x, panel_y + 26 + idx * 26))

        # Paused indicator
        if self.paused:
            paused_surface = self.font.render("PAUSED - Learning disabled", True, (255, 200, 100))
            self.screen.blit(paused_surface, (SCREEN_WIDTH//2 - 200, SCREEN_HEIGHT//2))
        
    
    def run(self):
        clock = pygame.time.Clock()
        running = True
        
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        # Restart episode
                        self.reset_game()
                    elif event.key == pygame.K_p:
                        # Pause/resume learning
                        self.paused = not self.paused
                        print(f"Learning {'paused' if self.paused else 'resumed'}")
                    elif event.key == pygame.K_s:
                        # Toggle stats display
                        self.show_stats = not self.show_stats
                    elif event.key == pygame.K_l:
                        # Save learning progress
                        self.agent_x.q_agent.save_q_table()
                        self.agent_y.q_agent.save_q_table()
                        print("Learning progress saved for both agents!")
                    elif event.key == pygame.K_UP:
                        self.sim_speed = min(self.sim_speed + 1, 20)
                        print(f"Speed: {self.sim_speed}x")
                    elif event.key == pygame.K_DOWN:
                        self.sim_speed = max(self.sim_speed - 1, 1)
                        print(f"Speed: {self.sim_speed}x")
                    elif event.key == pygame.K_e:
                        self.show_rules = not self.show_rules
                    # Number keys 1-8 select a rule
                    elif pygame.K_1 <= event.key <= pygame.K_8:
                        self.selected_rule = event.key - pygame.K_1
                    # + / = increases selected rule value
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                        key = RULE_KEYS[self.selected_rule]
                        globals()[key] += RULE_STEPS[self.selected_rule]
                        save_config()
                        print(f"{RULE_LABELS[self.selected_rule]} = {globals()[key]}")
                    # - decreases selected rule value
                    elif event.key == pygame.K_MINUS:
                        key = RULE_KEYS[self.selected_rule]
                        globals()[key] -= RULE_STEPS[self.selected_rule]
                        save_config()
                        print(f"{RULE_LABELS[self.selected_rule]} = {globals()[key]}")

            if not self.paused:
                for _ in range(self.sim_speed):
                    self.update()
                    # Instant restart on failure or success
                    if self.game_over or self.success:
                        self.reset_game()
                        break  # restart fresh this frame

            self.draw()
            pygame.display.flip()
            clock.tick(60)
        
        # Save final Q-tables
        self.agent_x.q_agent.save_q_table()
        self.agent_y.q_agent.save_q_table()
        return "quit"

def main():
    game = ORTHOTwoAgents()
    game.run()
    
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
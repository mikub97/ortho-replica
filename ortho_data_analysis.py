import pygame
import sys
import random
import math
import numpy as np
import pickle
import os
import csv
import time
from datetime import datetime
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
AGENT1_COLOR = (255, 100, 100)
AGENT2_COLOR = (100, 200, 255)

# Q-Learning parameters
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.95
EXPLORATION_RATE = 0.4
EXPLORATION_DECAY = 0.995
MIN_EXPLORATION = 0.05

# Data logging
LOG_DIR = "ortho_logs"
os.makedirs(LOG_DIR, exist_ok=True)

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

class DataLogger:
    def __init__(self):
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.episode_data = []
        self.step_data = []
        
        # Create CSV files
        self.episode_file = os.path.join(LOG_DIR, f"episodes_{self.session_id}.csv")
        self.steps_file = os.path.join(LOG_DIR, f"steps_{self.session_id}.csv")
        
        # Write headers
        with open(self.episode_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'episode', 'success', 'duration_ms', 'moves', 
                'agent1_reward', 'agent2_reward', 'coordination_score',
                'agent1_exploration', 'agent2_exploration',
                'agent1_states', 'agent2_states', 'timestamp'
            ])
        
        with open(self.steps_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'episode', 'step', 'ball_x', 'ball_y', 
                'path_center_x', 'path_center_y', 'segment',
                'agent1_action', 'agent2_action',
                'agent1_reward', 'agent2_reward',
                'on_path', 'distance_to_path', 'coordination_needed',
                'timestamp_ms'
            ])
    
    def log_episode(self, episode, success, duration_ms, moves, 
                   agent1_reward, agent2_reward, coordination_score,
                   agent1_exploration, agent2_exploration,
                   agent1_states, agent2_states):
        """Log episode summary"""
        self.episode_data.append({
            'episode': episode,
            'success': success,
            'duration_ms': duration_ms,
            'moves': moves,
            'agent1_reward': agent1_reward,
            'agent2_reward': agent2_reward,
            'coordination_score': coordination_score,
            'agent1_exploration': agent1_exploration,
            'agent2_exploration': agent2_exploration,
            'agent1_states': agent1_states,
            'agent2_states': agent2_states,
            'timestamp': datetime.now().isoformat()
        })
        
        with open(self.episode_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                episode, success, duration_ms, moves,
                agent1_reward, agent2_reward, coordination_score,
                agent1_exploration, agent2_exploration,
                agent1_states, agent2_states,
                datetime.now().isoformat()
            ])
    
    def log_step(self, episode, step, ball_x, ball_y, path_x, path_y, segment,
                agent1_action, agent2_action, agent1_reward, agent2_reward,
                on_path, distance_to_path, coordination_needed):
        """Log individual step data"""
        self.step_data.append({
            'episode': episode,
            'step': step,
            'ball_x': ball_x,
            'ball_y': ball_y,
            'path_center_x': path_x,
            'path_center_y': path_y,
            'segment': segment,
            'agent1_action': agent1_action,
            'agent2_action': agent2_action,
            'agent1_reward': agent1_reward,
            'agent2_reward': agent2_reward,
            'on_path': on_path,
            'distance_to_path': distance_to_path,
            'coordination_needed': coordination_needed,
            'timestamp_ms': pygame.time.get_ticks()
        })
        
        with open(self.steps_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                episode, step, ball_x, ball_y,
                path_x, path_y, segment,
                agent1_action, agent2_action,
                agent1_reward, agent2_reward,
                on_path, distance_to_path, coordination_needed,
                pygame.time.get_ticks()
            ])
    
    def get_summary(self):
        """Get session summary statistics"""
        if not self.episode_data:
            return {}
        
        successes = sum(1 for ep in self.episode_data if ep['success'])
        total_episodes = len(self.episode_data)
        success_rate = successes / total_episodes if total_episodes > 0 else 0
        
        avg_duration = np.mean([ep['duration_ms'] for ep in self.episode_data])
        avg_moves = np.mean([ep['moves'] for ep in self.episode_data])
        avg_coordination = np.mean([ep['coordination_score'] for ep in self.episode_data])
        
        return {
            'session_id': self.session_id,
            'total_episodes': total_episodes,
            'successes': successes,
            'success_rate': success_rate,
            'avg_duration_ms': avg_duration,
            'avg_moves': avg_moves,
            'avg_coordination': avg_coordination,
            'episode_file': self.episode_file,
            'steps_file': self.steps_file
        }

class MultiAgentQLearning:
    def __init__(self, state_size, action_size, agent_id):
        self.q_table = defaultdict(lambda: np.zeros(action_size))
        self.learning_rate = LEARNING_RATE
        self.discount_factor = DISCOUNT_FACTOR
        self.exploration_rate = EXPLORATION_RATE
        self.min_exploration = MIN_EXPLORATION
        self.action_size = action_size
        self.agent_id = agent_id
        
        self.load_q_table()
    
    def get_state_key(self, state):
        ball_x, ball_y, path_x, path_y, progress, other_action = state
        disc_x = int(ball_x / 60)
        disc_y = int(ball_y / 60)
        disc_path_x = int(path_x / 60)
        disc_path_y = int(path_y / 60)
        disc_progress = min(4, int(progress * 5))
        return (disc_x, disc_y, disc_path_x, disc_path_y, disc_progress, other_action)
    
    def choose_action(self, state):
        state_key = self.get_state_key(state)
        if random.random() < self.exploration_rate:
            return random.randint(0, self.action_size - 1)
        else:
            return np.argmax(self.q_table[state_key])
    
    def learn(self, state, action, reward, next_state, done):
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)
        current_q = self.q_table[state_key][action]
        
        if done:
            target = reward
        else:
            target = reward + self.discount_factor * np.max(self.q_table[next_state_key])
        
        self.q_table[state_key][action] = current_q + self.learning_rate * (target - current_q)
        self.exploration_rate = max(self.min_exploration, self.exploration_rate * EXPLORATION_DECAY)
    
    def save_q_table(self):
        filename = f'ortho_agent{self.agent_id}_q_table.pkl'
        with open(filename, 'wb') as f:
            regular_dict = dict(self.q_table)
            pickle.dump(regular_dict, f)
    
    def load_q_table(self):
        filename = f'ortho_agent{self.agent_id}_q_table.pkl'
        if os.path.exists(filename):
            try:
                with open(filename, 'rb') as f:
                    loaded_dict = pickle.load(f)
                    self.q_table = defaultdict(lambda: np.zeros(self.action_size), loaded_dict)
            except:
                pass

class CoordinatingAgent:
    def __init__(self, agent_id, axis):
        self.agent_id = agent_id
        self.axis = axis
        self.q_agent = MultiAgentQLearning(state_size=6, action_size=3, agent_id=agent_id)
        self.speed = 4
        self.last_state = None
        self.last_action = None
        self.last_other_action = 2
        self.total_reward = 0
        self.episode_reward = 0
        self.episodes = 0
        self.successes = 0
        self.coordination_score = 0
    
    def get_state(self, ball_x, ball_y, path_x, path_y, current_segment, 
                  total_segments, other_agent_action):
        segment_progress = current_segment / max(total_segments, 1)
        return (ball_x, ball_y, path_x, path_y, segment_progress, other_agent_action)
    
    def get_reward(self, on_path, reached_goal, game_over, distance_to_path_center, 
                   other_agent_action, coordination_needed):
        reward = 0
        
        if reached_goal:
            reward = 100
            self.successes += 1
            if coordination_needed:
                reward += 20
        elif game_over:
            reward = -50
        elif on_path:
            reward = 2
            center_bonus = max(0, 2 - distance_to_path_center / (PATH_WIDTH/4))
            reward += center_bonus
            if coordination_needed and other_agent_action != 2:
                reward += 1
        
        if coordination_needed and other_agent_action != 2:
            self.coordination_score += 1
        
        return reward
    
    def update(self, ball_x, ball_y, path_x, path_y, current_segment, 
               total_segments, other_agent_action, on_path, reached_goal, game_over, 
               distance_to_path_center, coordination_needed):
        current_state = self.get_state(ball_x, ball_y, path_x, path_y, 
                                      current_segment, total_segments, other_agent_action)
        action = self.q_agent.choose_action(current_state)
        
        if self.axis == 'x':
            if action == 0:
                move = -self.speed
            elif action == 1:
                move = self.speed
            else:
                move = 0
        else:
            if action == 0:
                move = -self.speed
            elif action == 1:
                move = self.speed
            else:
                move = 0
        
        if self.last_state is not None and self.last_action is not None:
            reward = self.get_reward(on_path, reached_goal, game_over, 
                                    distance_to_path_center, other_agent_action, 
                                    coordination_needed)
            self.episode_reward += reward
            self.total_reward += reward
            self.q_agent.learn(self.last_state, self.last_action, reward, 
                             current_state, game_over or reached_goal)
        
        self.last_state = current_state
        self.last_action = action
        self.last_other_action = other_agent_action
        
        return move, action
    
    def reset_episode(self):
        if self.last_state is not None and self.last_action is not None:
            self.q_agent.learn(self.last_state, self.last_action, 0, 
                             self.last_state, True)
        
        self.last_state = None
        self.last_action = None
        self.last_other_action = 2
        episode_reward = self.episode_reward
        coordination_score = self.coordination_score
        self.episode_reward = 0
        self.coordination_score = 0
        self.episodes += 1
        
        if self.episodes % 10 == 0:
            self.q_agent.save_q_table()
        
        return episode_reward, coordination_score
    
    def get_stats(self):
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

class ORTHODataAnalysis:
    def __init__(self, headless=False, max_duration_minutes=10):
        self.headless = headless
        self.max_duration_ms = max_duration_minutes * 60 * 1000
        
        if not headless:
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption("ORTHO Data Analysis - Automated Play")
        
        self.path_segments = MazeGenerator.generate_simple_maze()
        self.data_logger = DataLogger()
        
        self.reset_game()
        
        self.agent_x = CoordinatingAgent(agent_id=1, axis='x')
        self.agent_y = CoordinatingAgent(agent_id=2, axis='y')
        
        self.game_over = False
        self.success = False
        
        if not headless:
            self.font = pygame.font.SysFont(None, 36)
            self.small_font = pygame.font.SysFont(None, 24)
        
        self.goal_pos = self.path_segments[-1]["end"]
        self.start_time = pygame.time.get_ticks()
        self.session_start_time = pygame.time.get_ticks()
        
        # Statistics
        self.total_episodes = 0
        self.total_successes = 0
    
    def reset_game(self):
        self.ball_x, self.ball_y = self.path_segments[0]["start"]
        self.current_segment = 0
        self.moves = 0
        self.episode_start_time = pygame.time.get_ticks()
        self.game_over = False
        self.success = False
        
        # Log previous episode if it exists
        if hasattr(self, 'agent_x') and hasattr(self, 'agent_y'):
            agent1_reward, agent1_coord = self.agent_x.reset_episode()
            agent2_reward, agent2_coord = self.agent_y.reset_episode()
            
            if self.total_episodes > 0:  # Don't log the initial reset
                episode_duration = pygame.time.get_ticks() - self.episode_start_time
                self.data_logger.log_episode(
                    episode=self.total_episodes,
                    success=1 if self.last_success else 0,
                    duration_ms=episode_duration,
                    moves=self.last_moves,
                    agent1_reward=agent1_reward,
                    agent2_reward=agent2_reward,
                    coordination_score=(agent1_coord + agent2_coord) / 2,
                    agent1_exploration=self.agent_x.q_agent.exploration_rate,
                    agent2_exploration=self.agent_y.q_agent.exploration_rate,
                    agent1_states=len(self.agent_x.q_agent.q_table),
                    agent2_states=len(self.agent_y.q_agent.q_table)
                )
        
        self.total_episodes += 1
    
    def get_current_path_center(self):
        if self.current_segment >= len(self.path_segments):
            return self.ball_x, self.ball_y
            
        segment = self.path_segments[self.current_segment]
        start_x, start_y = segment["start"]
        end_x, end_y = segment["end"]
        
        if segment["dir"] == Direction.HORIZONTAL:
            segment_length = abs(end_x - start_x)
            progress = (self.ball_x - min(start_x, end_x)) / max(segment_length, 1)
            path_x = start_x + (end_x - start_x) * progress
            path_y = start_y
        else:
            segment_length = abs(end_y - start_y)
            progress = (self.ball_y - min(start
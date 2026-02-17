import pygame
import sys
import random
import math
import numpy as np
import pickle
import os
from enum import Enum
from collections import defaultdict

# Initialize PyGame
pygame.init()

# Constants
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 1200
MAZE_SIZE = 1200
BALL_RADIUS = 15
PATH_WIDTH = 40
WALL_COLOR = (50, 50, 80)
PATH_COLOR = (255, 255, 100)
BALL_COLOR = (255, 255, 255)
BACKGROUND_COLOR = (30, 30, 40)
GOAL_COLOR = (0, 255, 0)
TEXT_COLOR = (220, 220, 255)
AI_COLOR = (255, 100, 100)
PLAYER_COLOR = (100, 200, 255)

# Q-Learning parameters
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.95
EXPLORATION_RATE = 0.3
EXPLORATION_DECAY = 0.995
MIN_EXPLORATION = 0.01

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

class QLearningAgent:
    def __init__(self, state_size, action_size):
        self.q_table = defaultdict(lambda: np.zeros(action_size))
        self.learning_rate = LEARNING_RATE
        self.discount_factor = DISCOUNT_FACTOR
        self.exploration_rate = EXPLORATION_RATE
        self.min_exploration = MIN_EXPLORATION
        self.action_size = action_size
        
        # Load existing Q-table if available
        self.load_q_table()
    
    def get_state_key(self, state):
        """Convert state to a hashable key for Q-table"""
        # Discretize state for simpler learning
        ball_x, ball_y, path_center_y, segment_progress = state
        
        # Discretize positions (reduce state space)
        disc_x = int(ball_x / 50)  # 24 possible x positions
        disc_y = int(ball_y / 50)  # 24 possible y positions
        disc_path = int(path_center_y / 50)
        disc_progress = min(4, int(segment_progress * 5))
        
        return (disc_x, disc_y, disc_path, disc_progress)
    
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
        with open('ortho_q_table.pkl', 'wb') as f:
            # Convert defaultdict to regular dict for pickling
            regular_dict = dict(self.q_table)
            pickle.dump(regular_dict, f)
        print(f"Q-table saved with {len(self.q_table)} states")
    
    def load_q_table(self):
        """Load Q-table from file"""
        if os.path.exists('ortho_q_table.pkl'):
            try:
                with open('ortho_q_table.pkl', 'rb') as f:
                    loaded_dict = pickle.load(f)
                    self.q_table = defaultdict(lambda: np.zeros(self.action_size), loaded_dict)
                print(f"Q-table loaded with {len(self.q_table)} states")
            except:
                print("Could not load Q-table, starting fresh")
        else:
            print("No existing Q-table found, starting fresh")

class UnsupervisedAIAgent:
    def __init__(self):
        # State: (ball_x, ball_y, path_center_y, segment_progress)
        # Actions: 0=up, 1=down, 2=stay
        self.agent = QLearningAgent(state_size=4, action_size=3)
        
        # Movement parameters
        self.speed = 4
        self.last_state = None
        self.last_action = None
        self.total_reward = 0
        self.episode_reward = 0
        
        # Statistics
        self.episodes = 0
        self.successes = 0
    
    def get_state(self, ball_x, ball_y, path_center_y, current_segment, total_segments):
        """Get current state representation"""
        segment_progress = current_segment / max(total_segments, 1)
        return (ball_x, ball_y, path_center_y, segment_progress)
    
    def get_reward(self, on_path, reached_goal, game_over, distance_to_path):
        """Calculate reward for current state"""
        reward = 0
        
        if reached_goal:
            reward = 100  # Big reward for success
            self.successes += 1
        elif game_over:
            reward = -50  # Penalty for failure
        elif on_path:
            reward = 1  # Small reward for staying on path
            # Additional reward for being close to path center
            reward += max(0, 1 - distance_to_path / (PATH_WIDTH/2))
        else:
            reward = -1  # Small penalty for being off path
        
        return reward
    
    def update(self, ball_x, ball_y, path_center_y, current_segment, total_segments, 
               on_path, reached_goal, game_over, distance_to_path):
        """Update agent and return y-axis movement"""
        
        # Get current state
        current_state = self.get_state(ball_x, ball_y, path_center_y, current_segment, total_segments)
        
        # Choose action
        action = self.agent.choose_action(current_state)
        
        # Convert action to movement
        if action == 0:  # Up
            move_y = -self.speed
        elif action == 1:  # Down
            move_y = self.speed
        else:  # Stay
            move_y = 0
        
        # Calculate new y position
        new_y = ball_y + move_y
        
        # Learn from previous step if available
        if self.last_state is not None and self.last_action is not None:
            reward = self.get_reward(on_path, reached_goal, game_over, distance_to_path)
            self.episode_reward += reward
            self.total_reward += reward
            
            # Learn from experience
            self.agent.learn(self.last_state, self.last_action, reward, current_state, game_over or reached_goal)
        
        # Store for next learning step
        self.last_state = current_state
        self.last_action = action
        
        return new_y
    
    def reset_episode(self):
        """Reset episode statistics"""
        if self.last_state is not None and self.last_action is not None:
            # Final learning step with terminal state
            self.agent.learn(self.last_state, self.last_action, 0, self.last_state, True)
        
        self.last_state = None
        self.last_action = None
        self.episode_reward = 0
        self.episodes += 1
        
        # Save Q-table periodically
        if self.episodes % 10 == 0:
            self.agent.save_q_table()
    
    def get_stats(self):
        """Get agent statistics"""
        success_rate = self.successes / max(self.episodes, 1)
        return {
            'episodes': self.episodes,
            'successes': self.successes,
            'success_rate': success_rate,
            'exploration_rate': self.agent.exploration_rate,
            'states_learned': len(self.agent.q_table),
            'total_reward': self.total_reward
        }

class ORTHOGameUnsupervised:
    def __init__(self, maze_type="simple"):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("ORTHO with Unsupervised Learning Agent")
        
        # Generate maze
        self.path_segments = MazeGenerator.generate_simple_maze()
        
        # Initialize positions
        self.reset_game()
        
        # Unsupervised learning agent
        self.ai_agent = UnsupervisedAIAgent()
        
        # Game state
        self.game_over = False
        self.success = False
        
        # Font for UI
        self.font = pygame.font.SysFont(None, 36)
        self.small_font = pygame.font.SysFont(None, 24)
        
        # Goal position
        self.goal_pos = self.path_segments[-1]["end"]
        
        # Statistics display
        self.show_stats = True
    
    def reset_game(self):
        """Reset game to initial state"""
        self.ball_x, self.ball_y = self.path_segments[0]["start"]
        self.current_segment = 0
        self.moves = 0
        self.start_time = pygame.time.get_ticks()
        self.game_over = False
        self.success = False
        
        # Reset AI agent for new episode
        if hasattr(self, 'ai_agent'):
            self.ai_agent.reset_episode()
    
    def get_current_path_center(self):
        """Get the center y-coordinate of the current path segment"""
        if self.current_segment >= len(self.path_segments):
            return self.ball_y
            
        segment = self.path_segments[self.current_segment]
        start_x, start_y = segment["start"]
        end_x, end_y = segment["end"]
        
        if segment["dir"] == Direction.HORIZONTAL:
            return start_y
        else:
            segment_length = abs(end_y - start_y)
            progress = (self.ball_y - min(start_y, end_y)) / max(segment_length, 1)
            return start_y + (end_y - start_y) * progress
    
    def get_distance_to_path_center(self):
        """Calculate distance from ball to path center"""
        path_center_y = self.get_current_path_center()
        return abs(self.ball_y - path_center_y)
    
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
    
    def check_goal(self):
        """Check if ball has reached the goal"""
        distance = math.sqrt((self.ball_x - self.goal_pos[0])**2 + 
                           (self.ball_y - self.goal_pos[1])**2)
        return distance < 30
    
    def handle_input(self):
        """Handle mouse input for x-axis control"""
        mouse_x, _ = pygame.mouse.get_pos()
        
        # Smooth movement toward mouse
        target_x = mouse_x
        current_x = self.ball_x
        dx = target_x - current_x
        
        if abs(dx) > 1:
            move_x = dx * 0.3  # Reduced sensitivity for better control
            new_x = current_x + move_x
            
            # Check if new position is valid
            if self.is_on_path(new_x, self.ball_y):
                self.ball_x = new_x
                self.moves += 1
            else:
                self.game_over = True
    
    def update(self):
        if self.game_over or self.success:
            return
            
        # Player controls x-axis
        self.handle_input()
        
        # Get current state information for AI
        path_center_y = self.get_current_path_center()
        distance_to_path = self.get_distance_to_path_center()
        on_path = self.is_on_path(self.ball_x, self.ball_y)
        
        # AI controls y-axis using unsupervised learning
        new_y = self.ai_agent.update(
            self.ball_x, self.ball_y, path_center_y,
            self.current_segment, len(self.path_segments),
            on_path, False, False, distance_to_path
        )
        
        # Update ball position with AI's move
        if self.is_on_path(self.ball_x, new_y):
            self.ball_y = new_y
            self.moves += 1
        else:
            self.game_over = True
            return
        
        # Update segment
        self.update_segment()
        
        # Check for goal
        if self.check_goal():
            self.success = True
            # Give final reward for success
            self.ai_agent.update(
                self.ball_x, self.ball_y, path_center_y,
                self.current_segment, len(self.path_segments),
                True, True, False, 0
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
        
        # Draw control indicators
        # Player control (X-axis)
        pygame.draw.line(self.screen, PLAYER_COLOR, 
                        (int(self.ball_x), int(self.ball_y) - 30),
                        (int(self.ball_x), int(self.ball_y) + 30), 3)
        
        # AI control (Y-axis)
        pygame.draw.line(self.screen, AI_COLOR,
                        (int(self.ball_x) - 30, int(self.ball_y)),
                        (int(self.ball_x) + 30, int(self.ball_y)), 3)
        
        # Draw UI
        time_elapsed = (pygame.time.get_ticks() - self.start_time) // 1000
        
        # Instructions
        instructions = [
            "ORTHO with Unsupervised Learning Agent",
            "You: X-axis (horizontal) with mouse",
            "AI: Y-axis (vertical) - learns as it plays!",
            "Guide white ball through yellow path to green goal"
        ]
        
        for i, text in enumerate(instructions):
            text_surface = self.small_font.render(text, True, TEXT_COLOR)
            self.screen.blit(text_surface, (20, 20 + i * 25))
        
        # Game stats
        stats_text = f"Moves: {self.moves} | Time: {time_elapsed}s | Segment: {self.current_segment + 1}/{len(self.path_segments)}"
        stats_surface = self.font.render(stats_text, True, TEXT_COLOR)
        self.screen.blit(stats_surface, (20, SCREEN_HEIGHT - 120))
        
        # AI learning stats
        if self.show_stats:
            ai_stats = self.ai_agent.get_stats()
            stats_lines = [
                f"Episodes: {ai_stats['episodes']}",
                f"Success Rate: {ai_stats['success_rate']:.1%}",
                f"Exploration: {ai_stats['exploration_rate']:.3f}",
                f"States Learned: {ai_stats['states_learned']}",
                f"Total Reward: {ai_stats['total_reward']:.1f}"
            ]
            
            for i, line in enumerate(stats_lines):
                stat_surface = self.small_font.render(line, True, TEXT_COLOR)
                self.screen.blit(stat_surface, (SCREEN_WIDTH - 250, 20 + i * 25))
        
        # Game state messages
        if self.game_over:
            game_over_surface = self.font.render("GAME OVER - Ball fell off path!", True, (255, 100, 100))
            self.screen.blit(game_over_surface, (SCREEN_WIDTH//2 - 200, SCREEN_HEIGHT//2))
            
            restart_text = "Press R to restart (AI learns from failure!)"
            restart_surface = self.small_font.render(restart_text, True, TEXT_COLOR)
            self.screen.blit(restart_surface, (SCREEN_WIDTH//2 - 180, SCREEN_HEIGHT//2 + 50))
        
        if self.success:
            success_surface = self.font.render(f"SUCCESS! Completed in {time_elapsed}s with {self.moves} moves", 
                                             True, (100, 255, 100))
            self.screen.blit(success_surface, (SCREEN_WIDTH//2 - 250, SCREEN_HEIGHT//2))
            
            restart_text = "Press R to restart (AI learns from success!)"
            restart_surface = self.small_font.render(restart_text, True, TEXT_COLOR)
            self.screen.blit(restart_surface, (SCREEN_WIDTH//2 - 180, SCREEN_HEIGHT//2 + 50))
            
            # Show AI episode reward
            episode_reward = self.ai_agent.episode_reward
            reward_text = f"AI Episode Reward: {episode_reward:.1f}"
            reward_surface = self.small_font.render(reward_text, True, (200, 255, 200))
            self.screen.blit(reward_surface, (SCREEN_WIDTH//2 - 150, SCREEN_HEIGHT//2 + 100))
    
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
                        # Restart game
                        self.reset_game()
                    elif event.key == pygame.K_s:
                        # Toggle stats display
                        self.show_stats = not self.show_stats
                    elif event.key == pygame.K_l:
                        # Save learning progress
                        self.ai_agent.agent.save_q_table()
                        print("Learning progress saved!")
            
            self.update()
            self.draw()
            pygame.display.flip()
            clock.tick(60)
        
        # Save final Q-table
        self.ai_agent.agent.save_q_table()
        return "quit"

def main():
    game = ORTHOGameUnsupervised()
    game.run()
    
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()

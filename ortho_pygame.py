import pygame
import sys
import random
import math
from enum import Enum

# Initialize Pygame
pygame.init()

# Constants
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 1200
MAZE_SIZE = 1200
BALL_RADIUS = 15
PATH_WIDTH = 40
WALL_COLOR = (50, 50, 80)
PATH_COLOR = (255, 255, 100)  # Yellow pathway
BALL_COLOR = (255, 255, 255)  # White ball
BACKGROUND_COLOR = (30, 30, 40)
AI_SPEED = 3
MOUSE_SENSITIVITY = 0.5
GOAL_COLOR = (0, 255, 0)
TEXT_COLOR = (220, 220, 255)

class Direction(Enum):
    HORIZONTAL = 1
    VERTICAL = 2
    BOTH = 3

class MazeGenerator:
    @staticmethod
    def generate_simple_maze():
        """Generate a simple maze for Level 1 (similar to the paper screenshot)"""
        # Create a simple winding path from start to goal
        path_segments = [
            # Start at left middle, go right
            {"start": (100, 600), "end": (400, 600), "dir": Direction.HORIZONTAL},
            # Go down
            {"start": (400, 600), "end": (400, 800), "dir": Direction.VERTICAL},
            # Go right
            {"start": (400, 800), "end": (700, 800), "dir": Direction.HORIZONTAL},
            # Go up
            {"start": (700, 800), "end": (700, 400), "dir": Direction.VERTICAL},
            # Go right to goal
            {"start": (700, 400), "end": (1100, 400), "dir": Direction.HORIZONTAL},
        ]
        
        return path_segments
    
    @staticmethod
    def generate_random_maze():
        """Generate a random maze with winding paths"""
        path_segments = []
        current_x = 100
        current_y = random.randint(300, 900)
        
        # Generate 5-8 random segments
        num_segments = random.randint(5, 8)
        
        for i in range(num_segments):
            # Alternate between horizontal and vertical movements
            if i % 2 == 0:
                # Horizontal movement
                length = random.randint(200, 400)
                end_x = min(current_x + length, SCREEN_WIDTH - 100)
                path_segments.append({
                    "start": (current_x, current_y),
                    "end": (end_x, current_y),
                    "dir": Direction.HORIZONTAL
                })
                current_x = end_x
            else:
                # Vertical movement
                length = random.randint(200, 400)
                # Ensure we stay within bounds
                if random.choice([True, False]):
                    end_y = min(current_y + length, SCREEN_HEIGHT - 100)
                else:
                    end_y = max(current_y - length, 100)
                path_segments.append({
                    "start": (current_x, current_y),
                    "end": (current_x, end_y),
                    "dir": Direction.VERTICAL
                })
                current_y = end_y
        
        return path_segments

class AIAgent:
    def __init__(self, target_y, speed=AI_SPEED):
        self.target_y = target_y
        self.current_y = target_y
        self.speed = speed
        self.error_threshold = 2
        
    def update(self, ball_y, path_center_y):
        """Simple PID-like controller to follow the path center"""
        error = path_center_y - ball_y
        
        # Move toward target with some smoothing
        if abs(error) > self.error_threshold:
            move = min(self.speed, abs(error)) * (1 if error > 0 else -1)
            self.current_y += move
            
        return self.current_y
    
    def get_position(self):
        return self.current_y

class ORTHOGame:
    def __init__(self, maze_type="simple"):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("ORTHO Replica - Level 1")
        
        # Generate maze
        if maze_type == "simple":
            self.path_segments = MazeGenerator.generate_simple_maze()
        else:
            self.path_segments = MazeGenerator.generate_random_maze()
        
        # Ball position (start at beginning of first segment)
        self.ball_x, self.ball_y = self.path_segments[0]["start"]
        
        # AI agent for y-axis
        self.ai_agent = AIAgent(self.ball_y)
        
        # Game state
        self.game_over = False
        self.success = False
        self.current_segment = 0
        self.moves = 0
        self.start_time = pygame.time.get_ticks()
        
        # Font for UI
        self.font = pygame.font.SysFont(None, 36)
        self.small_font = pygame.font.SysFont(None, 24)
        
        # Goal position (end of last segment)
        self.goal_pos = self.path_segments[-1]["end"]
        
    def get_current_path_center(self):
        """Get the center y-coordinate of the current path segment"""
        if self.current_segment >= len(self.path_segments):
            return self.ball_y
            
        segment = self.path_segments[self.current_segment]
        start_x, start_y = segment["start"]
        end_x, end_y = segment["end"]
        
        # For horizontal segments, path center y is constant
        if segment["dir"] == Direction.HORIZONTAL:
            return start_y
        # For vertical segments, interpolate between start and end
        else:
            segment_length = abs(end_y - start_y)
            progress = (self.ball_y - min(start_y, end_y)) / max(segment_length, 1)
            return start_y + (end_y - start_y) * progress
    
    def is_on_path(self, x, y):
        """Check if position is on the path"""
        for segment in self.path_segments:
            start_x, start_y = segment["start"]
            end_x, end_y = segment["end"]
            
            if segment["dir"] == Direction.HORIZONTAL:
                # Check if within horizontal segment bounds
                min_x = min(start_x, end_x) - PATH_WIDTH/2
                max_x = max(start_x, end_x) + PATH_WIDTH/2
                min_y = start_y - PATH_WIDTH/2
                max_y = start_y + PATH_WIDTH/2
                
                if min_x <= x <= max_x and min_y <= y <= max_y:
                    return True
            else:  # VERTICAL
                # Check if within vertical segment bounds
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
        
        # Check if we've reached the end of current segment
        if segment["dir"] == Direction.HORIZONTAL:
            if abs(self.ball_x - end_x) < 20:
                self.current_segment += 1
        else:  # VERTICAL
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
        
        # Smooth mouse movement
        target_x = mouse_x
        current_x = self.ball_x
        
        # Move toward mouse position
        dx = target_x - current_x
        if abs(dx) > 1:
            move_x = dx * MOUSE_SENSITIVITY
            new_x = current_x + move_x
            
            # Check if new position is on path
            if self.is_on_path(new_x, self.ball_y):
                self.ball_x = new_x
                self.moves += 1
            else:
                # Game over if off path
                self.game_over = True
    
    def update(self):
        if self.game_over or self.success:
            return
            
        # Handle player input (x-axis)
        self.handle_input()
        
        # Update AI agent (y-axis)
        path_center_y = self.get_current_path_center()
        self.ball_y = self.ai_agent.update(self.ball_y, path_center_y)
        self.moves += 1
        
        # Check if still on path
        if not self.is_on_path(self.ball_x, self.ball_y):
            self.game_over = True
            return
            
        # Update current segment
        self.update_segment()
        
        # Check for goal
        if self.check_goal():
            self.success = True
    
    def draw(self):
        self.screen.fill(BACKGROUND_COLOR)
        
        # Draw maze paths
        for segment in self.path_segments:
            start_x, start_y = segment["start"]
            end_x, end_y = segment["end"]
            
            if segment["dir"] == Direction.HORIZONTAL:
                # Draw horizontal path
                rect = pygame.Rect(
                    min(start_x, end_x) - PATH_WIDTH/2,
                    start_y - PATH_WIDTH/2,
                    abs(end_x - start_x) + PATH_WIDTH,
                    PATH_WIDTH
                )
                pygame.draw.rect(self.screen, PATH_COLOR, rect)
            else:  # VERTICAL
                # Draw vertical path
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
        # X-axis control (player - mouse)
        pygame.draw.line(self.screen, (100, 200, 255), 
                        (int(self.ball_x), int(self.ball_y) - 30),
                        (int(self.ball_x), int(self.ball_y) + 30), 3)
        
        # Y-axis control (AI)
        pygame.draw.line(self.screen, (255, 100, 100),
                        (int(self.ball_x) - 30, int(self.ball_y)),
                        (int(self.ball_x) + 30, int(self.ball_y)), 3)
        
        # Draw UI
        time_elapsed = (pygame.time.get_ticks() - self.start_time) // 1000
        
        # Instructions
        instructions = [
            "ORTHO Replica - Level 1",
            "You control X-axis (horizontal) with mouse",
            "AI controls Y-axis (vertical)",
            "Guide the white ball through yellow path to green goal"
        ]
        
        for i, text in enumerate(instructions):
            text_surface = self.small_font.render(text, True, TEXT_COLOR)
            self.screen.blit(text_surface, (20, 20 + i * 25))
        
        # Stats
        stats_text = f"Moves: {self.moves} | Time: {time_elapsed}s | Segment: {self.current_segment + 1}/{len(self.path_segments)}"
        stats_surface = self.font.render(stats_text, True, TEXT_COLOR)
        self.screen.blit(stats_surface, (20, SCREEN_HEIGHT - 60))
        
        # Game state messages
        if self.game_over:
            game_over_surface = self.font.render("GAME OVER - Ball fell off path!", True, (255, 100, 100))
            self.screen.blit(game_over_surface, (SCREEN_WIDTH//2 - 200, SCREEN_HEIGHT//2))
            
            restart_text = "Press R to restart or ESC to quit"
            restart_surface = self.small_font.render(restart_text, True, TEXT_COLOR)
            self.screen.blit(restart_surface, (SCREEN_WIDTH//2 - 150, SCREEN_HEIGHT//2 + 50))
        
        if self.success:
            success_surface = self.font.render(f"SUCCESS! Completed in {time_elapsed}s with {self.moves} moves", 
                                             True, (100, 255, 100))
            self.screen.blit(success_surface, (SCREEN_WIDTH//2 - 250, SCREEN_HEIGHT//2))
            
            restart_text = "Press R to restart or ESC to quit"
            restart_surface = self.small_font.render(restart_text, True, TEXT_COLOR)
            self.screen.blit(restart_surface, (SCREEN_WIDTH//2 - 150, SCREEN_HEIGHT//2 + 50))
    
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
                        return "restart"
                    elif event.key == pygame.K_s:
                        # Switch to simple maze
                        return "simple"
                    elif event.key == pygame.K_d:
                        # Switch to random maze
                        return "random"
            
            self.update()
            self.draw()
            pygame.display.flip()
            clock.tick(60)
        
        return "quit"

def main():
    maze_type = "simple"  # Start with simple maze
    
    while True:
        game = ORTHOGame(maze_type)
        result = game.run()
        
        if result == "quit":
            break
        elif result == "simple":
            maze_type = "simple"
        elif result == "random":
            maze_type = "random"
        elif result == "restart":
            continue  # Keep same maze type
    
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
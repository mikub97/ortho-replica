import pygame
import sys
import math

# Initialize PyGame
pygame.init()

# Constants
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 1200
PATH_WIDTH = 40
PATH_COLOR = (255, 255, 100)  # Yellow
BACKGROUND_COLOR = (30, 30, 40)
TEXT_COLOR = (220, 220, 255)
START_COLOR = (100, 255, 100)  # Green start
GOAL_COLOR = (255, 100, 100)   # Red goal
BALL_COLOR = (255, 255, 255)   # White ball
GRID_COLOR = (60, 60, 80)
AXIS_COLOR = (100, 150, 255)

class Direction:
    HORIZONTAL = 1
    VERTICAL = 2

def generate_ortho_path():
    """Generate the ORTHO Level 1 path from the paper"""
    path_segments = [
        # Start at left middle, go right
        {"start": (100, 600), "end": (400, 600), "dir": Direction.HORIZONTAL, "label": "Segment 1: Horizontal"},
        # Go down
        {"start": (400, 600), "end": (400, 800), "dir": Direction.VERTICAL, "label": "Segment 2: Vertical"},
        # Go right
        {"start": (400, 800), "end": (700, 800), "dir": Direction.HORIZONTAL, "label": "Segment 3: Horizontal"},
        # Go up
        {"start": (700, 800), "end": (700, 400), "dir": Direction.VERTICAL, "label": "Segment 4: Vertical"},
        # Go right to goal
        {"start": (700, 400), "end": (1100, 400), "dir": Direction.HORIZONTAL, "label": "Segment 5: Horizontal"},
    ]
    return path_segments

def draw_coordinate_system(screen):
    """Draw Cartesian coordinate system"""
    # Draw grid
    grid_size = 100
    for x in range(0, SCREEN_WIDTH, grid_size):
        pygame.draw.line(screen, GRID_COLOR, (x, 0), (x, SCREEN_HEIGHT), 1)
    for y in range(0, SCREEN_HEIGHT, grid_size):
        pygame.draw.line(screen, GRID_COLOR, (0, y), (SCREEN_WIDTH, y), 1)
    
    # Draw axes
    pygame.draw.line(screen, AXIS_COLOR, (0, SCREEN_HEIGHT//2), (SCREEN_WIDTH, SCREEN_HEIGHT//2), 3)  # X-axis
    pygame.draw.line(screen, AXIS_COLOR, (SCREEN_WIDTH//2, 0), (SCREEN_WIDTH//2, SCREEN_HEIGHT), 3)  # Y-axis
    
    # Draw axis labels
    font = pygame.font.SysFont(None, 36)
    x_label = font.render("X-axis (controlled by Player/Agent 1)", True, (100, 200, 255))
    y_label = font.render("Y-axis (controlled by Player/Agent 2)", True, (255, 100, 100))
    
    screen.blit(x_label, (SCREEN_WIDTH//2 + 20, SCREEN_HEIGHT//2 + 20))
    
    # Rotate Y-axis label
    rotated_y = pygame.transform.rotate(y_label, 90)
    screen.blit(rotated_y, (SCREEN_WIDTH//2 + 20, SCREEN_HEIGHT//2 - 200))

def draw_path_visualization(screen, path_segments, show_ball=False, ball_pos=None, show_controls=False):
    """Draw the ORTHO path with annotations"""
    font = pygame.font.SysFont(None, 36)
    small_font = pygame.font.SysFont(None, 28)
    
    # Draw each path segment
    for i, segment in enumerate(path_segments):
        start_x, start_y = segment["start"]
        end_x, end_y = segment["end"]
        
        # Draw the path segment
        if segment["dir"] == Direction.HORIZONTAL:
            # Horizontal path
            rect = pygame.Rect(
                min(start_x, end_x) - PATH_WIDTH/2,
                start_y - PATH_WIDTH/2,
                abs(end_x - start_x) + PATH_WIDTH,
                PATH_WIDTH
            )
            pygame.draw.rect(screen, PATH_COLOR, rect)
            
            # Draw direction arrow
            arrow_x = (start_x + end_x) // 2
            arrow_y = start_y
            pygame.draw.line(screen, (255, 200, 100), (arrow_x - 20, arrow_y), (arrow_x + 20, arrow_y), 3)
            pygame.draw.polygon(screen, (255, 200, 100), [
                (arrow_x + 20, arrow_y),
                (arrow_x + 10, arrow_y - 10),
                (arrow_x + 10, arrow_y + 10)
            ])
        else:
            # Vertical path
            rect = pygame.Rect(
                start_x - PATH_WIDTH/2,
                min(start_y, end_y) - PATH_WIDTH/2,
                PATH_WIDTH,
                abs(end_y - start_y) + PATH_WIDTH
            )
            pygame.draw.rect(screen, PATH_COLOR, rect)
            
            # Draw direction arrow
            arrow_x = start_x
            arrow_y = (start_y + end_y) // 2
            pygame.draw.line(screen, (255, 200, 100), (arrow_x, arrow_y - 20), (arrow_x, arrow_y + 20), 3)
            pygame.draw.polygon(screen, (255, 200, 100), [
                (arrow_x, arrow_y + 20),
                (arrow_x - 10, arrow_y + 10),
                (arrow_x + 10, arrow_y + 10)
            ])
        
        # Draw segment label
        label = small_font.render(segment["label"], True, TEXT_COLOR)
        label_x = (start_x + end_x) // 2 - label.get_width() // 2
        label_y = (start_y + end_y) // 2 - label.get_height() // 2
        
        # Offset labels to avoid overlap
        if segment["dir"] == Direction.HORIZONTAL:
            label_y -= 50
        else:
            label_x += 60
        
        screen.blit(label, (label_x, label_y))
        
        # Draw segment number
        seg_num = font.render(f"{i+1}", True, (255, 255, 255))
        screen.blit(seg_num, (start_x - 20, start_y - 20))
    
    # Draw start and goal
    start_pos = path_segments[0]["start"]
    goal_pos = path_segments[-1]["end"]
    
    pygame.draw.circle(screen, START_COLOR, start_pos, 30)
    pygame.draw.circle(screen, GOAL_COLOR, goal_pos, 30)
    
    # Draw start/goal labels
    start_label = font.render("START", True, START_COLOR)
    goal_label = font.render("GOAL", True, GOAL_COLOR)
    
    screen.blit(start_label, (start_pos[0] - 40, start_pos[1] - 60))
    screen.blit(goal_label, (goal_pos[0] - 30, goal_pos[1] - 60))
    
    # Draw ball if requested
    if show_ball and ball_pos:
        ball_x, ball_y = ball_pos
        pygame.draw.circle(screen, BALL_COLOR, (int(ball_x), int(ball_y)), 20)
        
        # Draw control lines
        if show_controls:
            # X-axis control (horizontal)
            pygame.draw.line(screen, (100, 200, 255), 
                            (int(ball_x), int(ball_y) - 40),
                            (int(ball_x), int(ball_y) + 40), 4)
            
            # Y-axis control (vertical)
            pygame.draw.line(screen, (255, 100, 100),
                            (int(ball_x) - 40, int(ball_y)),
                            (int(ball_x) + 40, int(ball_y)), 4)
            
            # Draw control labels
            x_ctrl = small_font.render("X-control", True, (100, 200, 255))
            y_ctrl = small_font.render("Y-control", True, (255, 100, 100))
            
            screen.blit(x_ctrl, (ball_x + 50, ball_y - 60))
            screen.blit(y_ctrl, (ball_x + 50, ball_y - 30))

def draw_explanation(screen, page):
    """Draw explanatory text"""
    font = pygame.font.SysFont(None, 32)
    small_font = pygame.font.SysFont(None, 28)
    
    if page == 0:
        # Page 1: Basic path visualization
        lines = [
            "ORTHO Game Path - Level 1",
            "",
            "This is the maze path from the research paper:",
            "1. Start at green circle (left middle)",
            "2. Follow yellow path segments",
            "3. Reach red goal circle",
            "",
            "Path consists of alternating segments:",
            "• Horizontal segments: Move right/left",
            "• Vertical segments: Move up/down",
            "",
            "Press SPACE to continue..."
        ]
    elif page == 1:
        # Page 2: Control explanation
        lines = [
            "ORTHO Control System",
            "",
            "Two independent controls:",
            "",
            "🔴 X-axis (horizontal movement):",
            "   Controlled by Player 1 or AI Agent 1",
            "   Moves ball left/right only",
            "",
            "🔵 Y-axis (vertical movement):",
            "   Controlled by Player 2 or AI Agent 2",
            "   Moves ball up/down only",
            "",
            "Diagonal movement requires",
            "COORDINATION of both controls!",
            "",
            "Press SPACE to continue..."
        ]
    elif page == 2:
        # Page 3: Challenge explanation
        lines = [
            "The ORTHO Challenge",
            "",
            "Why is this difficult?",
            "",
            "1. Narrow path (40px wide)",
            "   • Ball radius: 15px",
            "   • Little margin for error",
            "",
            "2. Coordination required:",
            "   • Horizontal segments: Need Y-control to stay centered",
            "   • Vertical segments: Need X-control to stay centered",
            "   • Corners: Need both controls simultaneously",
            "",
            "3. Game over if ball leaves path",
            "",
            "Press SPACE to see animated example..."
        ]
    else:
        # Page 4: Animated example
        lines = [
            "Animated Example",
            "",
            "Watch how coordination works:",
            "",
            "At corners, both X and Y controls",
            "must work together to turn.",
            "",
            "Failure happens when:",
            "• One control moves too fast",
            "• Controls aren't synchronized",
            "• Wrong direction chosen",
            "",
            "Press R to restart animation",
            "Press ESC to exit"
        ]
    
    # Draw text box
    text_box = pygame.Rect(50, 50, 500, 500)
    pygame.draw.rect(screen, (40, 40, 60), text_box)
    pygame.draw.rect(screen, (80, 80, 120), text_box, 3)
    
    # Draw text lines
    y_offset = 70
    for line in lines:
        if line.startswith("🔴") or line.startswith("🔵"):
            # Color code the control labels
            color = (255, 100, 100) if "🔴" in line else (100, 200, 255)
            text_surface = font.render(line, True, color)
        elif line.startswith("•") or line.startswith("1.") or line.startswith("2.") or line.startswith("3."):
            text_surface = small_font.render(line, True, (200, 200, 200))
        else:
            text_surface = font.render(line, True, TEXT_COLOR)
        
        screen.blit(text_surface, (70, y_offset))
        y_offset += 35 if line == "" else 40

def animate_ball_along_path(path_segments, progress):
    """Calculate ball position along path based on progress (0-1)"""
    total_length = 0
    segment_lengths = []
    
    # Calculate total path length and individual segment lengths
    for segment in path_segments:
        start_x, start_y = segment["start"]
        end_x, end_y = segment["end"]
        
        if segment["dir"] == Direction.HORIZONTAL:
            length = abs(end_x - start_x)
        else:
            length = abs(end_y - start_y)
        
        segment_lengths.append(length)
        total_length += length
    
    # Find which segment we're in
    target_distance = progress * total_length
    current_distance = 0
    
    for i, (segment, seg_length) in enumerate(zip(path_segments, segment_lengths)):
        if current_distance + seg_length >= target_distance:
            # We're in this segment
            segment_progress = (target_distance - current_distance) / seg_length
            
            start_x, start_y = segment["start"]
            end_x, end_y = segment["end"]
            
            if segment["dir"] == Direction.HORIZONTAL:
                ball_x = start_x + (end_x - start_x) * segment_progress
                ball_y = start_y
            else:
                ball_x = start_x
                ball_y = start_y + (end_y - start_y) * segment_progress
            
            return (ball_x, ball_y), i
        
        current_distance += seg_length
    
    # If we reach the end
    return path_segments[-1]["end"], len(path_segments) - 1

def main():
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("ORTHO Path Visualization")
    
    clock = pygame.time.Clock()
    path_segments = generate_ortho_path()
    
    # Animation state
    current_page = 0
    animation_progress = 0
    animation_speed = 0.001
    show_ball = False
    show_controls = False
    running = True
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    current_page = (current_page + 1) % 4
                    animation_progress = 0
                    show_ball = (current_page == 3)
                    show_controls = (current_page >= 1)
                elif event.key == pygame.K_r and current_page == 3:
                    animation_progress = 0
        
        # Update animation progress
        if current_page == 3:
            animation_progress += animation_speed
            if animation_progress > 1:
                animation_progress = 0
        
        # Clear screen
        screen.fill(BACKGROUND_COLOR)
        
        # Draw coordinate system (on all pages)
        draw_coordinate_system(screen)
        
        # Draw path
        draw_path_visualization(screen, path_segments, 
                               show_ball=show_ball, 
                               ball_pos=animate_ball_along_path(path_segments, animation_progress)[0] if show_ball else None,
                               show_controls=show_controls)
        
        # Draw explanation
        draw_explanation(screen, current_page)
        
        # Update display
        pygame.display.flip()
        clock.tick(60)
    
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
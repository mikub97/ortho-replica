# ORTHO PyGame Replica - Level 1

A replica of the ORTHO museum exhibit game where you collaborate with an AI agent to navigate a ball through a maze.

## Game Concept
Based on the research paper "It Takes Two to OЯTHO: A Tabletop Action‑Based Embodied Design for the Cartesian System":
- **You control the X-axis** (horizontal movement) with your mouse
- **AI controls the Y-axis** (vertical movement) automatically
- **Collaborate** to guide the white ball through yellow pathways
- **Reach the green goal** without falling off the path

## Features
1. **Two maze types:**
   - Simple maze (similar to paper screenshot) - Press 'S'
   - Randomly generated maze - Press 'D'
   
2. **Game mechanics:**
   - 1200x1200 pixel game area
   - Yellow pathway (40px wide)
   - White ball controlled collaboratively
   - Green goal at end of maze
   - Game over if ball leaves path

3. **Controls:**
   - Mouse: Control X-axis (horizontal movement)
   - AI: Automatically controls Y-axis (vertical movement)
   - R: Restart game
   - S: Switch to simple maze
   - D: Switch to random maze
   - ESC: Quit game

4. **UI displays:**
   - Move count
   - Time elapsed
   - Current segment progress
   - Game state messages

## How to Run
```bash
python3 ortho_pygame.py
```

## Requirements
- Python 3.x
- PyGame library: `pip install pygame`

## Educational Value
This demonstrates the core ORTHO concept: understanding Cartesian coordinates through collaborative control. You experience:
- X and Y axes as separate control dimensions
- Need for coordination to move diagonally
- Spatial reasoning in 2D coordinate system
- The challenge that inspired the original museum exhibit

## Based on Research
The game replicates Level 1 from the ORTHO exhibit at Copernicus Science Centre, Warsaw, as described in:
Potega vel Żabik, K., Abrahamson, D., & Iłowiecka‑Tańska, I. (2024). It Takes Two to OЯTHO: A Tabletop Action‑Based Embodied Design for the Cartesian System. *Digital Experiences in Mathematics Education*, 10, 189–201.
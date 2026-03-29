# main.py
import tkinter as tk
import matplotlib.patches as patches
import Robot as rob
import Obstacle as obs_set
from Obstacle import PatrolObstacle, RandomHuman
from MultiRobotGUI import RobotSimulatorGUI_TwoAgents

# Sampling time
dt = 0.1

# ==========================================
# 1. INITIALIZE 2 ROBOTS
# ==========================================
# Red Robot (Stationed at the Kitchen door to pick up food)
robot1 = rob.Differential_Robot(L=0.5, robot_length=1.5, robot_width=1, wheel_length=0.2, wheel_width=0.05)
robot1.x, robot1.y, robot1.theta = -5.0, 10.0, -1.57 

# Blue Robot (Stationed at Reception to welcome guests)
robot2 = rob.Differential_Robot(L=0.5, robot_length=1.5, robot_width=1, wheel_length=0.2, wheel_width=0.05)
robot2.x, robot2.y, robot2.theta = -12.0, -10.0, 0.0 

robots = [robot1, robot2]

# ==========================================
# 2. DESIGN RESTAURANT MAP
# ==========================================
static_obstacles = obs_set.Obstacle()
table_labels = []    
table_positions = {} 
color_table = 'saddlebrown'
wall_color = 'black'

# --- A. SURROUNDING WALLS ---
static_obstacles.add(patches.Rectangle((-20, -20), 1, 40, color=wall_color)) # Tường Trái
static_obstacles.add(patches.Rectangle((-20, -20), 40, 1, color=wall_color)) # Tường Dưới
static_obstacles.add(patches.Rectangle((19, -20), 1, 40, color=wall_color))  # Tường Phải
static_obstacles.add(patches.Rectangle((-20, 19), 40, 1, color=wall_color))  # Tường Trên

# --- B. VIP ROOM (PRIVATE AREA) ---
# Vertical wall separating VIP room (top right corner)
static_obstacles.add(patches.Rectangle((5, 5), 1, 15, color=wall_color)) 
# Horizontal wall at the bottom (leave entrance open)
static_obstacles.add(patches.Rectangle((5, 5), 10, 1, color=wall_color)) # Đoạn 1
# Entrance to VIP room between x=15 and x=19

# Large VIP table inside
static_obstacles.add(patches.Rectangle((8, 10), 4, 6, color='#8e44ad')) # Màu tím sang trọng
table_labels.append((10, 13, "VIP Room"))
table_positions["VIP"] = (10, 8.0) # Robot docks in front of the table

# --- C. KITCHEN AREA (OPEN SPACE) ---
# Kitchen counter (L-shaped)
static_obstacles.add(patches.Rectangle((-19, 14), 10, 1, color='gray')) 
static_obstacles.add(patches.Rectangle((-10, 14), 1, 5, color='gray'))
table_labels.append((-15, 16, "KITCHEN"))
table_positions["Kitchen"] = (-12, 13) # Pickup point

# --- D. RECEPTION DESK (NEAR ENTRANCE) ---
static_obstacles.add(patches.Rectangle((-18, -15), 1, 6, color='teal')) # Bàn lễ tân dọc
table_labels.append((-16, -12, "Reception"))
table_positions["Reception"] = (-16, -14)

# --- E. INDIVIDUAL GUEST TABLES (MAIN HALL) ---
# List of tables: (x, y, name)
hall_tables = [
    (-5, 0, "T1"), (2, 0, "T2"),
    (-5, -8, "T3"), (2, -8, "T4"),
    (10, -5, "T5"), (10, -12, "T6") # Right-hand side lower area
]

for (x, y, name) in hall_tables:
    static_obstacles.add(patches.Rectangle((x, y), 2.5, 2.5, color=color_table))
    # Docking point (left side of table)
    dock_x, dock_y = x - 1.0, y + 1.25
    table_positions[name] = (dock_x, dock_y)
    table_labels.append((x+1.25, y+1.25, name))
    table_labels.append((dock_x, dock_y, "x"))

# ==========================================
# 3. STAFF & GUESTS (RANDOM MOVEMENT)
# ==========================================
dynamic_obstacles = []

# 1. VIP Staff (could patrol in fixed path for realism)
# dynamic_obstacles.append(PatrolObstacle(14, 18, 14, 8, 0.4, 0.5, color='#FFD700'))

# 2. Chef (wanders inside kitchen)
# Starting position (-15, 13) inside kitchen
# static_obstacles: passed in so chef knows kitchen walls and doesn’t walk through them
chef = RandomHuman(-15, 13, 0.4, 0.8, static_obstacles, color='#FF4500')
dynamic_obstacles.append(chef)

# 3. Guests in hall (wander randomly)
# Guest 1: starts in middle of hall
guest1 = RandomHuman(0, 0, 0.4, 1.0, static_obstacles, color='#00FFFF')
dynamic_obstacles.append(guest1)

# Guest 2: starts in left corridor
guest2 = RandomHuman(-5, -5, 0.4, 0.8, static_obstacles, color='lime')
dynamic_obstacles.append(guest2)

# Guest 3: starts near entrance
guest3 = RandomHuman(5, -10, 0.4, 1.2, static_obstacles, color='magenta')
dynamic_obstacles.append(guest3)
guest4 = RandomHuman(2, 12, 0.4, 1.2, static_obstacles, color='magenta')
dynamic_obstacles.append(guest4)
guest_vip = RandomHuman(14, 18, 0.4, 0.5, static_obstacles, color='#FFD700')
dynamic_obstacles.append(guest_vip)

# ==========================================
# 4. COMBINE OBSTACLES
# ==========================================
all_obstacles = obs_set.Obstacle()
for o in static_obstacles.obs: all_obstacles.add(o)

# NOTE: Removed static hitbox loop here to avoid position update errors

# ==========================================
# 5. RUN
# ==========================================
root = tk.Tk()
root.title("Restaurant Simulator - VIP Room Edition")
app = RobotSimulatorGUI_TwoAgents(root, robots, all_obstacles, dynamic_obstacles, dt=dt, 
                                  table_labels=table_labels, table_positions=table_positions)
root.mainloop()
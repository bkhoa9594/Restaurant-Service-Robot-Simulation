# MultiRobotGUI.py
import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation
from matplotlib.path import Path

# Import các thuật toán
from DWA_planner import DWA_Planner
from BugPlanner import BugPlanner
from AStarPlanner import AStarPlanner
from DijkstraPlanner import DijkstraPlanner

class RobotSimulatorGUI_TwoAgents:
    def __init__(self, root, robots, obstacles, dynamic_obstacles, dt=0.1, table_labels=None, table_positions=None):
        self.root = root
        self.robots = robots 
        self.obstacles = obstacles
        self.dynamic_obstacles = dynamic_obstacles
        self.dt = dt
        self.table_labels = table_labels if table_labels else []
        self.table_positions = table_positions if table_positions else {}
        
        self.map_xlim = (-20, 20)
        self.map_ylim = (-20, 20)

        # Reset robot orientation
        self.robots[0].theta = 0.0
        self.robots[1].theta = 1.57

        # Save original human speeds to restore after being caught
        self.human_original_speeds = [p.v for p in self.dynamic_obstacles]

        # Init Planners
        self.planners_dwa = []
        self.planners_astar = []
        self.planners_dijkstra = []
        self.planners_bug = []

        print("Initializing Interface...")
        for r in self.robots:
            dwa = DWA_Planner(r, self.obstacles, dt=self.dt, predict_time=1.0)
            dwa.v_sample_res = 0.2; dwa.w_sample_res = 0.2
            self.planners_dwa.append(dwa)
            
            astar = AStarPlanner(self.map_xlim, self.map_ylim, self.obstacles, r, grid_res=0.5)
            self.planners_astar.append(astar)
            
            dij = DijkstraPlanner(self.map_xlim, self.map_ylim, self.obstacles, r, grid_res=0.5)
            self.planners_dijkstra.append(dij)
            
            bug = BugPlanner(r, lambda x,y,t: self.check_collision_generic(x,y,t,r), dt=self.dt)
            self.planners_bug.append(bug)

        self.current_mode = "astar" 
        self.destinations = [None, None]
        self.global_paths = [None, None]
        self.path_indices = [0, 0]
        self.mission_queues = [[], []] 
        self.draft_sequence = [] 

        self.following_targets = [None, None] 
        self.replan_timers = [0.0, 0.0] 

        self.history_x = [[], []]
        self.history_y = [[], []]

        # --- GRAPHICS SETUP ---
        plt.style.use('dark_background')
        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        self.ax.set_facecolor('#2c3e50') 
        self.fig.patch.set_facecolor('#2c3e50')
        self.ax.set_xlim(-20, 20)
        self.ax.set_ylim(-20, 20)
        self.ax.set_aspect('equal')
        self.ax.grid(True, color='#7f8c8d', linestyle='--', linewidth=0.5, alpha=0.3)

        # Draw static obstacles
        for obs in self.obstacles.obs:
            if isinstance(obs, patches.Rectangle):
                rect_x, rect_y = obs.get_xy()
                w, h = obs.get_width(), obs.get_height()
                shadow = patches.Rectangle((rect_x+0.2, rect_y-0.2), w, h, color='#1a252f', alpha=0.5, zorder=0)
                self.ax.add_patch(shadow)
                obs.set_facecolor('#34495e')
                obs.set_edgecolor('#bdc3c7')
                obs.set_linewidth(1)
                obs.set_zorder(1)
                self.ax.add_patch(obs)

        # Draw stick figures (humans)
        for dyn in self.dynamic_obstacles:
            if hasattr(dyn, 'draw'):
                dyn.draw(self.ax)

        # Draw text labels
        for (cx, cy, text_str) in self.table_labels:
            if text_str == "x":
                self.ax.add_patch(patches.Circle((cx, cy), 0.3, color='#2ecc71', alpha=0.3, zorder=2))
                self.ax.text(cx, cy, "P", color='#2ecc71', fontsize=8, fontweight='bold', ha='center', va='center', zorder=20)
            else:
                self.ax.text(cx, cy, text_str, color='#ecf0f1', fontsize=9, fontweight='bold', ha='center', va='center', zorder=20)

        # Robot Visuals
        self.robot_visuals = []
        self.path_lines = []
        self.global_lines = []
        self.markers = [None, None]
        
        # [NEW] List storing wheel velocity vectors 
        # Structure: [[line_left, line_right], [line_left, line_right]]
        self.wheel_vectors = [] 
        
        robot_colors = ['#e74c3c', '#3498DB']
        path_colors = ['#fab1a0', '#74b9ff']
        rob_len = self.robots[0].robot_length
        rob_wid = self.robots[0].robot_width

        for i, r in enumerate(self.robots):
            # Shadow
            shadow = patches.Rectangle((0,0), rob_len, rob_wid, color='#1a252f', alpha=0.6, zorder=10)
            self.ax.add_patch(shadow)
            self.robot_visuals.append(shadow)

            # Body
            r.robot_body.set_facecolor(robot_colors[i])
            r.robot_body.set_edgecolor('white')
            r.robot_body.set_linewidth(1.5)
            r.robot_body.set_zorder(15)

            r.left_wheel.set_facecolor('#2d3436')
            r.left_wheel.set_edgecolor('white')
            r.left_wheel.set_zorder(16)
            r.right_wheel.set_facecolor('#2d3436')
            r.right_wheel.set_edgecolor('white')
            r.right_wheel.set_zorder(16)
            r.heading_arrow.set_color('white')
            r.heading_arrow.set_zorder(17)

            self.ax.add_patch(r.robot_body)
            self.ax.add_patch(r.left_wheel)
            self.ax.add_patch(r.right_wheel)
            self.ax.add_patch(r.heading_arrow)
            
            # Trail
            trail, = self.ax.plot([], [], color=robot_colors[i], linewidth=2, alpha=0.6, zorder=5)
            self.path_lines.append(trail)
            g_path, = self.ax.plot([], [], color=path_colors[i], linestyle='-', linewidth=2.5, alpha=0.9, zorder=12)
            self.global_lines.append(g_path)

            # [NEW] Initialize 2 velocity vectors (Left Wheel, Right Wheel) 
            # Yellow color, high zorder to overlay
            vec_l, = self.ax.plot([], [], color='yellow', linewidth=2.5, zorder=25)
            vec_r, = self.ax.plot([], [], color='yellow', linewidth=2.5, zorder=25)
            self.wheel_vectors.append([vec_l, vec_r])

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().grid(row=0, column=0, rowspan=15, sticky='nsew', padx=10, pady=10)
        self.canvas.draw()

        self._create_controls()
        self._create_status_display()
        self.set_mode(self.current_mode)

        self.root.bind('<space>', lambda e: self.stop_all())
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.ani = FuncAnimation(self.fig, self.update, interval=50, cache_frame_data=False, blit=False)

    def _create_controls(self):
        style = ttk.Style()
        style.theme_use('clam')
        
        btn_frame = ttk.Frame(self.root)
        btn_frame.grid(row=0, column=1, sticky='n', padx=10, pady=10)

        ttk.Label(btn_frame, text="COMMAND CENTER", font=("Segoe UI", 12, "bold"), foreground="#2c3e50").grid(row=0, column=0, columnspan=3, pady=(0,15))
        
        btn_stop = tk.Button(btn_frame, text="EMERGENCY STOP", bg="#c0392b", fg="white", font=("Arial", 10, "bold"), relief="flat", command=self.stop_all)
        btn_stop.grid(row=1, column=0, columnspan=3, sticky='ew', pady=5)

        # Mode
        mode_frame = ttk.LabelFrame(btn_frame, text="Navigation Mode")
        mode_frame.grid(row=2, column=0, columnspan=3, pady=5, sticky="ew")
        self.var_mode = tk.StringVar(value="astar")
        modes = [("DWA", "dwa"), ("A*", "astar"), ("Dijkstra", "dijkstra")]
        for text, mode in modes:
            ttk.Radiobutton(mode_frame, text=text, variable=self.var_mode, value=mode, command=lambda: self.set_mode(self.var_mode.get())).pack(anchor='w', padx=10)

        # Control Panel
        order_frame = ttk.LabelFrame(btn_frame, text="Control Panel")
        order_frame.grid(row=3, column=0, columnspan=3, pady=5, sticky="ew")

        f_select = ttk.Frame(order_frame)
        f_select.pack(fill='x', padx=5, pady=5)
        ttk.Label(f_select, text="Agent:", font=("Arial", 9, "bold")).pack(side='left')
        self.var_robot_select = tk.IntVar(value=0)
        ttk.Radiobutton(f_select, text="RED", variable=self.var_robot_select, value=0, command=self.clear_draft).pack(side='left', padx=10)
        ttk.Radiobutton(f_select, text="BLUE", variable=self.var_robot_select, value=1, command=self.clear_draft).pack(side='left', padx=10)
        
        # Follow Panel
        follow_frame = ttk.LabelFrame(btn_frame, text="Human Following")
        follow_frame.grid(row=4, column=0, columnspan=3, pady=5, sticky="ew")

        # Human list 
        self.human_names = [
            "1. Chef (Orange)", 
            "2. Guest 1 (Cyan)", 
            "3. Guest 2 (Lime)", 
            "4. Guest 3 (Magenta)", 
            "5. Guest 4 (Magenta)", 
            "6. VIP Guest (Gold)"
        ]
        
        self.cb_humans = ttk.Combobox(follow_frame, values=self.human_names, state="readonly")
        self.cb_humans.current(0)
        self.cb_humans.pack(fill='x', padx=5, pady=2)
        tk.Button(follow_frame, text="🏃 START / RESUME FOLLOW", bg="#e67e22", fg="white", font=("Arial", 9, "bold"), relief="flat", command=self.command_follow_human).pack(fill='x', padx=5, pady=2)
        
        # Draft Menu
        f_grid = ttk.Frame(order_frame)
        f_grid.pack(fill='x', padx=5, pady=5)
        locs = sorted(list(self.table_positions.keys()))
        cols = 3
        for i, loc_name in enumerate(locs):
            r = i // cols
            c = i % cols
            tk.Button(f_grid, text=loc_name, width=6, bg="#ecf0f1", relief="flat", command=lambda name=loc_name: self.add_to_draft(name)).grid(row=r, column=c, padx=2, pady=2)
        
        tk.Button(order_frame, text="▶ EXECUTE", bg="#27ae60", fg="white", font=("Arial", 9, "bold"), relief="flat", command=self.execute_draft).pack(fill='x', padx=5, pady=5)

        self.lbl_draft = tk.Label(order_frame, text="(Empty)", fg="#8e44ad", font=("Consolas", 8), wraplength=180)
        self.lbl_draft.pack(fill='x')

        # [NEW] TELEMETRY PANEL (Display velocity)
        tele_frame = ttk.LabelFrame(btn_frame, text="Real-time Telemetry")
        tele_frame.grid(row=6, column=0, columnspan=3, pady=10, sticky="ew")
        
        # Label for red Robot 
        self.lbl_vel_red = tk.Label(tele_frame, text="R: v=0.0 w=0.0", fg="#c0392b", font=("Consolas", 9, "bold"), justify="left")
        self.lbl_vel_red.pack(anchor='w', padx=5)
        
        # Label for blue Robot 
        self.lbl_vel_blue = tk.Label(tele_frame, text="B: v=0.0 w=0.0", fg="#2980b9", font=("Consolas", 9, "bold"), justify="left")
        self.lbl_vel_blue.pack(anchor='w', padx=5)

        self.lbl_traffic = tk.Label(btn_frame, text="", fg="#e67e22", font=("Arial", 10, "bold"))
        self.lbl_traffic.grid(row=7, column=0, columnspan=3, pady=5)

    def _create_status_display(self):
        status_frame = ttk.LabelFrame(self.root, text="System Log", padding=10)
        status_frame.grid(row=1, column=1, sticky='nw', padx=10, pady=10)
        self.lbl_mode = ttk.Label(status_frame, text="Mode: A*", foreground="red", font=("Arial", 10))
        self.lbl_mode.pack(anchor='w')
        self.lbl_status = ttk.Label(status_frame, text="System Ready.", foreground="blue", wraplength=150)
        self.lbl_status.pack(anchor='w', pady=5)

    def command_follow_human(self):
        robot_idx = self.var_robot_select.get()
        human_idx = self.cb_humans.current()
        if 0 <= human_idx < len(self.dynamic_obstacles):
            target_human = self.dynamic_obstacles[human_idx]
            self.following_targets[robot_idx] = target_human
            self.mission_queues[robot_idx] = []
            self.global_paths[robot_idx] = None
            self.draft_sequence = []
            self.replan_timers[robot_idx] = 0.0 
            r_name = "RED" if robot_idx == 0 else "BLUE"
            h_name = self.human_names[human_idx]
            self.lbl_status.config(text=f"{r_name} -> {h_name}")
        else:
            self.lbl_status.config(text="Error: Human list mismatch!")

    def add_to_draft(self, loc_name):
        self.following_targets[self.var_robot_select.get()] = None 
        utility_locations = ["Kitchen", "Door", "Reception"]
        if loc_name not in utility_locations:
            self.draft_sequence.append(loc_name)
            self.draft_sequence.append("Reception")
            self.draft_sequence.append("Kitchen")
            self.draft_sequence.append(loc_name)
        else:
            self.draft_sequence.append(loc_name)
        self.lbl_draft.config(text=" -> ".join(self.draft_sequence))
    
    def clear_draft(self):
        self.draft_sequence = []
        self.lbl_draft.config(text="(Empty)")

    def execute_draft(self):
        robot_idx = self.var_robot_select.get()
        if not self.draft_sequence:
            self.lbl_status.config(text="Sequence is empty!")
            return
        queue = []
        for name in self.draft_sequence:
            if name in self.table_positions:
                queue.append(self.table_positions[name])
        self.mission_queues[robot_idx] = queue
        target = self.mission_queues[robot_idx].pop(0)
        self._set_goal_logic(robot_idx, target)
        r_name = "RED" if robot_idx == 0 else "BLUE"
        self.lbl_status.config(text=f"{r_name} Started Service Sequence.")
        self.clear_draft()

    def set_mode(self, mode):
        self.current_mode = mode
        self.lbl_mode.config(text=f"Mode: {mode.upper()}")

    def on_click(self, event):
        if event.inaxes != self.ax: return
        idx = self.var_robot_select.get()
        if event.button == 1:
            self.following_targets[idx] = None 
            self.mission_queues[idx] = [] 
            self._set_goal_logic(idx, (event.xdata, event.ydata))

    def _set_goal_logic(self, idx, target):
        self.destinations[idx] = target
        self.global_paths[idx] = None
        self.path_indices[idx] = 0
        if self.markers[idx]: self.markers[idx].remove()
        color = '#e74c3c' if idx == 0 else '#3498DB'
        self.markers[idx] = self.ax.plot(target[0], target[1], marker='*', color=color, markersize=18, markeredgecolor='white', zorder=12)[0]
        if self.current_mode in ["astar", "dijkstra"]:
            self.lbl_status.config(text="Calculating Route...")
            self.canvas.draw()
            other_robot = self.robots[1-idx]
            temp_obs = patches.Circle((other_robot.x, other_robot.y), radius=0.8)
            self.obstacles.add(temp_obs)
            planner = self.planners_astar[idx] if self.current_mode == "astar" else self.planners_dijkstra[idx]
            path = planner.plan((self.robots[idx].x, self.robots[idx].y), target)
            self.obstacles.remove(temp_obs)
            if path is not None:
                self.global_paths[idx] = path
                self.global_lines[idx].set_data(path[:, 0], path[:, 1])
                self.lbl_status.config(text="Route Confirmed.")
            else:
                self.lbl_status.config(text="Path Blocked!")
                self.destinations[idx] = None
        else:
             self.global_lines[idx].set_data([], [])
        self.canvas.draw_idle()

    def update(self, frame):
        for i, dyn in enumerate(self.dynamic_obstacles):
            dyn.v = self.human_original_speeds[i]
        for i in range(2):
            robot = self.robots[i]
            target = self.following_targets[i]
            if target is not None:
                dist = np.hypot(robot.x - target.x, robot.y - target.y)
                if dist < 1.5: target.v = 0.0
        for dyn in self.dynamic_obstacles:
            dyn.update(self.dt)
        
        dist_r0_r1 = np.hypot(self.robots[0].x - self.robots[1].x, self.robots[0].y - self.robots[1].y)
        YIELD_DIST = 2.0 
        traffic_msg = ""

        for i in range(2):
            robot = self.robots[i]
            other = self.robots[1-i]
            human_target = self.following_targets[i]
            if human_target is None: goal = self.destinations[i]
            else: goal = None 

            is_yielding = False
            if i == 1 and dist_r0_r1 < YIELD_DIST and self.destinations[0] is not None:
                is_yielding = True
                traffic_msg = "⚠️ PRIORITY PROTOCOL ACTIVE"
            
            if is_yielding:
                robot.v_l = 0; robot.v_r = 0
            else:
                temp_obstacles = []
                temp_obstacles.append(patches.Circle((other.x, other.y), radius=0.8))
                for dyn in self.dynamic_obstacles:
                    if dyn == human_target: continue 
                    r_obs = dyn.r + 0.5
                    temp_obstacles.append(patches.Circle((dyn.x, dyn.y), radius=r_obs))
                for obs in temp_obstacles: self.obstacles.add(obs)

                try:
                    if human_target is not None:
                        dist_to_human = np.hypot(robot.x - human_target.x, robot.y - human_target.y)
                        if dist_to_human < 1.5:
                            robot.v_l, robot.v_r = 0, 0
                            self.global_lines[i].set_data([], [])
                            self.replan_timers[i] = 0.0
                        else:
                            self.replan_timers[i] -= self.dt
                            need_plan = False
                            if self.replan_timers[i] <= 0: need_plan = True
                            if self.global_paths[i] is None: need_plan = True
                            
                            if need_plan:
                                planner_astar = self.planners_astar[i]
                                path_to_human = planner_astar.plan((robot.x, robot.y), (human_target.x, human_target.y))
                                if path_to_human is not None:
                                    self.global_paths[i] = path_to_human
                                    self.path_indices[i] = 0
                                    dynamic_interval = np.clip(dist_to_human * 0.4, 0.5, 5.0)
                                    self.replan_timers[i] = dynamic_interval
                                    self.global_lines[i].set_data(path_to_human[:, 0], path_to_human[:, 1])
                                    self.global_lines[i].set_color('lime')
                                    if self.markers[i]: self.markers[i].set_data([human_target.x], [human_target.y])
                            if self.global_paths[i] is not None:
                                path = self.global_paths[i]
                                idx_wp = self.path_indices[i]
                                if idx_wp < len(path):
                                    wp = path[idx_wp]
                                    if np.hypot(wp[0]-robot.x, wp[1]-robot.y) < 1.0: self.path_indices[i] += 1
                                    robot.v_l, robot.v_r = self.planners_dwa[i].plan(wp)
                                else: robot.v_l, robot.v_r = 0, 0 
                    
                    elif goal is not None:
                        arrived = False
                        if self.global_paths[i] is not None:
                            path = self.global_paths[i]
                            idx_wp = self.path_indices[i]
                            if idx_wp < len(path):
                                wp = path[idx_wp]
                                if np.hypot(wp[0]-robot.x, wp[1]-robot.y) < 1.0: self.path_indices[i] += 1
                                robot.v_l, robot.v_r = self.planners_dwa[i].plan(wp)
                            else: arrived = True
                        elif self.current_mode == "bug":
                            robot.v_l, robot.v_r = self.planners_bug[i].plan(goal)
                            if np.hypot(goal[0]-robot.x, goal[1]-robot.y) < 0.5: arrived = True
                        else: 
                            dist = np.hypot(goal[0]-robot.x, goal[1]-robot.y)
                            if dist < 0.5: arrived = True
                            else: robot.v_l, robot.v_r = self.planners_dwa[i].plan(goal)
                        
                        if arrived:
                            robot.v_l = 0; robot.v_r = 0
                            if len(self.mission_queues[i]) > 0:
                                next_target = self.mission_queues[i].pop(0)
                                self._set_goal_logic(i, next_target)
                            else: self.destinations[i] = None
                except Exception as e:
                    print(f"Lỗi: {e}")
                    robot.v_l = 0; robot.v_r = 0

                for obs in temp_obstacles:
                    if obs in self.obstacles.obs: self.obstacles.remove(obs)
                
                robot.update_pose(self.dt)
            
            # --- [UPDATE GRAPHICS] ---
            robot.update_graphics(self.ax)
            shadow = self.robot_visuals[i]
            shadow.set_xy((robot.robot_body.get_x() + 0.2, robot.robot_body.get_y() - 0.2))
            shadow.set_angle(robot.robot_body.get_angle())

            self.history_x[i].append(robot.x)
            self.history_y[i].append(robot.y)
            if len(self.history_x[i]) > 200: self.history_x[i].pop(0); self.history_y[i].pop(0)
            self.path_lines[i].set_data(self.history_x[i], self.history_y[i])

            # =================================================================
            # [NEW] DRAW VELOCITY VECTORS AT BOTH WHEELS            
            # =================================================================
            # Get geometric parameters
            cx, cy = robot.x, robot.y
            theta = robot.theta
            width = robot.robot_width # Distance between two wheels (vehicle width)
            half_w = width / 2.0
            scale_vec = 1.0 # Scaling factor for vectors to make them easier to see

            # 1. Compute coordinates of the Left Wheel center
            # Formula: x - (w/2)*sin(theta), y + (w/2)*cos(theta)
            lx = cx - half_w * np.sin(theta)
            ly = cy + half_w * np.cos(theta)
            
            # 2. Compute coordinates of the Right Wheel center
            # Formula: x + (w/2)*sin(theta), y - (w/2)*cos(theta)
            rx = cx + half_w * np.sin(theta)
            ry = cy - half_w * np.cos(theta)

            # 3. Compute the end points of the velocity vectors (based on v_l and v_r)
            # Vectors point in the direction of theta
            lx_end = lx + robot.v_l * scale_vec * np.cos(theta)
            ly_end = ly + robot.v_l * scale_vec * np.sin(theta)

            rx_end = rx + robot.v_r * scale_vec * np.cos(theta)
            ry_end = ry + robot.v_r * scale_vec * np.sin(theta)

            # 4. Update the plotted lines
            self.wheel_vectors[i][0].set_data([lx, lx_end], [ly, ly_end]) # Left Vector
            self.wheel_vectors[i][1].set_data([rx, rx_end], [ry, ry_end]) # Right Vector

            # =================================================================
            # [NEW] UPDATE TELEMETRY PANEL WITH REAL-TIME VELOCITY DATA
            # =================================================================
            # Compute average linear velocity and angular velocity
            v_linear = (robot.v_l + robot.v_r) / 2.0
            omega = (robot.v_r - robot.v_l) / robot.L
            
            info_str = f"v={v_linear:.2f} w={omega:.2f} | L={robot.v_l:.2f} R={robot.v_r:.2f}"
            
            if i == 0: # Red robot 
                self.lbl_vel_red.config(text=f"RED:  {info_str}")
            else:      # Blue robot 
                self.lbl_vel_blue.config(text=f"BLUE: {info_str}")

        self.lbl_traffic.config(text=traffic_msg)
        return []

    def stop_all(self):
        for i in range(2):
            self.robots[i].v_l = 0; self.robots[i].v_r = 0
            self.destinations[i] = None; self.global_paths[i] = None
            self.mission_queues[i] = []
            self.following_targets[i] = None 
            self.global_lines[i].set_data([], [])
            if self.markers[i]: self.markers[i].remove(); self.markers[i] = None
        self.lbl_status.config(text="EMERGENCY STOP.")

    def check_collision_generic(self, x, y, theta, robot_instance):
        robot_corners = robot_instance.get_robot_corners(x, y, theta)
        robot_path = Path(robot_corners)
        for obs in self.obstacles.obs:
            if isinstance(obs, patches.Rectangle):
                bbox = obs.get_bbox()
                rect_corners = np.array([[bbox.xmin, bbox.ymin], [bbox.xmin, bbox.ymax], [bbox.xmax, bbox.ymax], [bbox.xmax, bbox.ymin], [bbox.xmin, bbox.ymin]])
                if robot_path.intersects_path(Path(rect_corners), filled=True): return True
            elif isinstance(obs, patches.Circle):
                if np.any([np.linalg.norm(c - obs.center) <= obs.radius for c in robot_corners]): return True
        return False
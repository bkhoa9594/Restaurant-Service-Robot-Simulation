import math

class BugPlanner:
    def __init__(
        self,
        robot,
        check_collision_fn,
        dt=0.1,
        v_nominal=1.0,
        k_ang=2.0,
        omega_max=1.0,
        # Escaping parameters:
        back_time=0.7,
        v_back=-0.5, # Adjusted from PDF OCR error (-8.7) to realistic value
        turn_angle_deg=90.0,
        omega_turn=1.0,
        turn_dir=+1,
    ):
        # robot: instance Differential_Robot
        # check_collision_fn: callback function from GUI: check_collision(x, y, theta) -> bool
        # dt: timestep
        # turn_dir: +1 = turn left, -1 = turn right
        
        self.robot = robot
        self.check_collision = check_collision_fn
        self.dt = float(dt)
        
        # Go-to-goal params
        self.v_nominal = float(v_nominal)
        self.k_ang = float(k_ang)
        self.omega_max = float(omega_max)
        
        # Escape params
        self.v_back = float(v_back)
        self.back_time = float(back_time)
        self.turn_angle_deg = float(turn_angle_deg)
        self.omega_turn = float(omega_turn)
        self.turn_dir = 1 if turn_dir >= 0 else -1
        
        # Calculate the steps for backing & turning
        self.back_steps_total = max(1, int(round(self.back_time / self.dt)))
        turn_angle_rad = math.radians(self.turn_angle_deg)
        self.turn_steps_total = max(
            1,
            int(round(turn_angle_rad / (abs(self.omega_turn) * self.dt)))
        )
        
        # escaping state
        self.state = "normal"  # "normal", "escape_back", "escape_turn"
        self.back_steps_remaining = 0
        self.turn_steps_remaining = 0

    # Public API
    def plan(self, goal):
        # goal: (x_g, y_g) in world frame.
        # return: (v_l, v_r)
        
        if goal is None:
            return 0.0, 0.0

        # If escaping mode: back or turn
        if self.state == "escape_back":
            return self._step_escape_back()
        
        if self.state == "escape_turn":
            return self._step_escape_turn()
            
        # ---- Normal mode: go-to-goal ----
        x_g, y_g = goal
        dx = x_g - self.robot.x
        dy = y_g - self.robot.y
        dist = math.hypot(dx, dy)
        
        # Stop when destination reached
        if dist < 0.3:
            return 0.0, 0.0
            
        # goal's deviation
        theta_goal = math.atan2(dy, dx)
        heading_error = self._normalize_angle(theta_goal - self.robot.theta)
        
        # heading angle P controller
        omega_cmd = self.k_ang * heading_error
        omega_cmd = max(min(omega_cmd, self.omega_max), -self.omega_max)
        
        # Decelerate when having important heading error
        v_cmd = self.v_nominal * max(0.0, 1.0 - abs(heading_error))
        
        # Predict next pose
        x_next = self.robot.x + v_cmd * math.cos(self.robot.theta) * self.dt
        y_next = self.robot.y + v_cmd * math.sin(self.robot.theta) * self.dt
        theta_next = self.robot.theta + omega_cmd * self.dt
        
        # If collision at the next step -> enter escape mode: back + turn
        if self.check_collision(x_next, y_next, theta_next):
            self._start_escape_sequence()
            # First step: Go back
            return self._step_escape_back()
            
        # No collision -> go-to-goal
        return self._cmd_to_wheels(v_cmd, omega_cmd)

    # Escape sequence
    def _start_escape_sequence(self):
        self.state = "escape_back"
        self.back_steps_remaining = self.back_steps_total
        self.turn_steps_remaining = self.turn_steps_total

    def _step_escape_back(self):
        v_l = self.v_back
        v_r = self.v_back
        self.back_steps_remaining -= 1
        
        if self.back_steps_remaining <= 0:
            self.state = "escape_turn"
            
        return v_l, v_r

    def _step_escape_turn(self):
        omega = self.turn_dir * self.omega_turn
        v = 0.0 # turn around
        v_l, v_r = self._cmd_to_wheels(v, omega)
        
        self.turn_steps_remaining -= 1
        if self.turn_steps_remaining <= 0:
            # Stop escape mode
            self.state = "normal"
            
        return v_l, v_r

    # Helpers
    def _cmd_to_wheels(self, v, omega):
        v_l = v - (self.robot.L / 2.0) * omega
        v_r = v + (self.robot.L / 2.0) * omega
        return v_l, v_r

    @staticmethod
    def _normalize_angle(angle):
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
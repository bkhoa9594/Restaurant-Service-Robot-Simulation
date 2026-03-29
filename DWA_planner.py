# DWA_planner.py
import numpy as np
from matplotlib import patches

class DWA_Planner:
    def __init__(self, robot, obstacles, dt=0.1, predict_time=2.0):
        self.robot = robot
        self.obstacles = obstacles
        self.dt = dt
        self.predict_time = predict_time

        # Các ràng buộc vật lý của Robot
        self.max_speed = 2.0        # Vận tốc dài tối đa (m/s)
        self.min_speed = -1.0       # Vận tốc lùi tối đa
        self.max_yawrate = 20.0     # Vận tốc góc tối đa (rad/s)
        self.max_accel = 0.5        # Gia tốc dài tối đa (m/s^2)
        self.max_dyawrate = 5.0     # Gia tốc góc tối đa (rad/s^2)

        # Độ phân giải lấy mẫu (Sample resolution)
        self.v_sample_res = 0.1     
        self.w_sample_res = 0.1     

        # Bán kính bao quanh robot (để tính va chạm)
        # Lấy kích thước lớn nhất chia đôi
        self.robot_radius = max(self.robot.robot_length, self.robot.robot_width) / 2.0

        # --- TRỌNG SỐ QUAN TRỌNG ---
        self.alpha = 0.5    # Trọng số hướng về đích (Heading)
        self.beta = 0.3     # Trọng số tránh vật cản (Distance) - Tăng lên để né tốt hơn
        self.gamma = 0.05   # Trọng số vận tốc (Velocity) - Ưu tiên chạy nhanh

    def plan(self, goal):
        """
        Tính toán vận tốc (v_l, v_r) tốt nhất để đến goal mà không va chạm.
        """
        x = self.robot.x
        y = self.robot.y
        theta = self.robot.theta

        # 1. Tính vận tốc hiện tại (v, omega) từ vận tốc bánh xe
        # LƯU Ý: Sử dụng self.robot.v_l (chữ L thường)
        v_current = (self.robot.v_l + self.robot.v_r) / 2.0
        omega_current = (self.robot.v_r - self.robot.v_l) / self.robot.L

        # 2. Tính cửa sổ động (Dynamic Window)
        # Vs: Giới hạn tốc độ của xe
        Vs = [self.min_speed, self.max_speed, -self.max_yawrate, self.max_yawrate]
        
        # Vd: Giới hạn tốc độ do gia tốc (trong khoảng thời gian dt)
        Vd = [
            v_current - self.max_accel * self.dt,
            v_current + self.max_accel * self.dt,
            omega_current - self.max_dyawrate * self.dt,
            omega_current + self.max_dyawrate * self.dt
        ]

        # dw: Giao của Vs và Vd [v_min, v_max, w_min, w_max]
        dw = [
            max(Vs[0], Vd[0]),
            min(Vs[1], Vd[1]),
            max(Vs[2], Vd[2]),
            min(Vs[3], Vd[3])
        ]

        # 3. Lấy mẫu các cặp (v, w) trong không gian dw
        v_samples = np.arange(dw[0], dw[1] + self.v_sample_res, self.v_sample_res)
        w_samples = np.arange(dw[2], dw[3] + self.w_sample_res, self.w_sample_res)

        best_score = -np.inf
        best_v = 0.0
        best_w = 0.0

        # Tìm quỹ đạo tốt nhất
        for v in v_samples:
            for w in w_samples:
                # Dự đoán quỹ đạo
                traj = self.generate_trajectory(x, y, theta, v, w)
                
                # Tính điểm số
                to_goal_cost = self.calc_to_goal_cost(traj, goal)
                dist_cost = self.calc_obstacle_cost(traj)
                speed_cost = v # Khuyến khích đi nhanh hơn

                # Nếu dist_cost = 0 nghĩa là sẽ va chạm -> Bỏ qua ngay
                if dist_cost <= 0:
                    continue

                # Hàm mục tiêu: G = alpha*heading + beta*dist + gamma*velocity
                score = self.alpha * to_goal_cost + self.beta * dist_cost + self.gamma * speed_cost

                if score > best_score:
                    best_score = score
                    best_v = v
                    best_w = w

        # 4. Chuyển đổi lại thành vận tốc bánh xe (v_l, v_r)
        # v_l = v - (L/2)*w
        # v_r = v + (L/2)*w
        v_l = best_v - (self.robot.L / 2.0) * best_w
        v_r = best_v + (self.robot.L / 2.0) * best_w

        # Cắt bớt nếu vượt quá giới hạn phần cứng (Safety clip)
        v_l = np.clip(v_l, -self.max_speed, self.max_speed)
        v_r = np.clip(v_r, -self.max_speed, self.max_speed)

        return v_l, v_r

    def generate_trajectory(self, x_init, y_init, theta_init, v, w):
        """Mô phỏng quỹ đạo robot trong predict_time giây"""
        traj = []
        x = x_init
        y = y_init
        theta = theta_init
        time = 0.0
        
        while time <= self.predict_time:
            traj.append((x, y, theta))
            # Cập nhật vị trí (Mô hình Differential Drive đơn giản)
            x += v * np.cos(theta) * self.dt
            y += v * np.sin(theta) * self.dt
            theta += w * self.dt
            theta = self.normalize_angle(theta)
            time += self.dt
            
        return traj

    def calc_to_goal_cost(self, traj, goal):
        """Tính điểm dựa trên khoảng cách đến đích (càng gần càng tốt)"""
        x_goal, y_goal = goal
        x_end, y_end, _ = traj[-1]
        dist = np.hypot(x_goal - x_end, y_goal - y_end)
        # Nghịch đảo khoảng cách: càng gần đích, giá trị này càng lớn
        return 1.0 / (dist + 1e-2)

    def calc_obstacle_cost(self, traj):
        """Tính khoảng cách đến vật cản gần nhất trên quỹ đạo"""
        min_dist = float('inf')
        
        for (x, y, _) in traj:
            for obs in self.obstacles.obs:
                d = self.distance_to_obstacle((x, y), obs)
                
                # Nếu khoảng cách nhỏ hơn bán kính robot -> VA CHẠM
                if d <= self.robot_radius:
                    return 0.0 
                
                if d < min_dist:
                    min_dist = d
                    
        return min_dist

    def distance_to_obstacle(self, point, obs):
        """Tính khoảng cách từ điểm (point) đến biên của vật cản (obs)"""
        p = np.array(point)
        
        if isinstance(obs, patches.Circle):
            center = np.array(obs.center)
            # Khoảng cách từ điểm đến tâm trừ đi bán kính
            return np.linalg.norm(p - center) - obs.radius
            
        elif isinstance(obs, patches.Rectangle):
            bbox = obs.get_bbox()
            # Tìm điểm gần nhất trên hình chữ nhật (clamp)
            clamped_x = np.clip(p[0], bbox.xmin, bbox.xmax)
            clamped_y = np.clip(p[1], bbox.ymin, bbox.ymax)
            closest = np.array([clamped_x, clamped_y])
            return np.linalg.norm(p - closest)
        
        # Mặc định an toàn nếu không xác định được loại vật cản
        return float('inf')

    def normalize_angle(self, angle):
        """Chuẩn hóa góc về khoảng [-pi, pi]"""
        return (angle + np.pi) % (2 * np.pi) - np.pi
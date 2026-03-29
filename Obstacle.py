# Obstacle.py
import numpy as np
import matplotlib.patches as patches
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
import random
# 1. LỚP QUẢN LÝ DANH SÁCH VẬT CẢN
class Obstacle:
    def __init__(self):
        self.obs = []

    def add(self, new_obs):
        self.obs.append(new_obs)

    def clear(self):
        self.obs.clear()

    def remove(self, obs_to_remove):
        if obs_to_remove in self.obs:
            self.obs.remove(obs_to_remove)

# 2. LỚP NGƯỜI QUE (CẬP NHẬT MÀU SẮC)
class PatrolObstacle:
    def __init__(self, x_start, y_start, x_end, y_end, r, v, color='cyan'): # Thêm tham số color
        self.x_start = x_start
        self.y_start = y_start
        self.x_end = x_end
        self.y_end = y_end
        self.x = x_start
        self.y = y_start
        self.r = r  
        self.v = v  
        self.color = color # Lưu màu sắc
        
        self.target = np.array([x_end, y_end])
        self.current_pos = np.array([x_start, y_start], dtype=float)
        self.direction_vec = (self.target - self.current_pos)
        self.dist_total = np.linalg.norm(self.direction_vec)
        if self.dist_total > 0:
            self.direction_vec /= self.dist_total 
        
        self.forward = True
        self.head = None
        self.body = None
        self.arms = None
        self.leg_l = None
        self.leg_r = None

    def draw(self, ax):
        """Khởi tạo hình ảnh người que"""
        h = self.r * 3.0 
        w = self.r * 1.5 
        
        # Dùng self.color thay vì 'black'
        self.head = Circle((self.x, self.y + h/2), self.r*0.4, color=self.color, zorder=20)
        ax.add_patch(self.head)
        
        self.body = Line2D([], [], color=self.color, linewidth=2, zorder=20)
        self.arms = Line2D([], [], color=self.color, linewidth=2, zorder=20)
        self.leg_l = Line2D([], [], color=self.color, linewidth=2, zorder=20)
        self.leg_r = Line2D([], [], color=self.color, linewidth=2, zorder=20)
        
        ax.add_line(self.body)
        ax.add_line(self.arms)
        ax.add_line(self.leg_l)
        ax.add_line(self.leg_r)
        
        self._update_graphics()

    def update(self, dt):
        step = self.v * dt
        if self.forward:
            new_pos = self.current_pos + self.direction_vec * step
            if np.linalg.norm(new_pos - np.array([self.x_start, self.y_start])) >= self.dist_total:
                self.forward = False
        else:
            new_pos = self.current_pos - self.direction_vec * step
            if np.linalg.norm(new_pos - np.array([self.x_start, self.y_start])) <= 0.1:
                self.forward = True
                
        self.current_pos = new_pos
        self.x, self.y = self.current_pos
        self._update_graphics()

    def _update_graphics(self):
        if self.head is None: return

        cx, cy = self.x, self.y
        h = self.r * 3.0
        w = self.r * 1.2
        
        head_y = cy + h/3
        self.head.center = (cx, head_y)
        
        neck_y = head_y - self.r*0.4
        hip_y = cy - h/4
        self.body.set_data([cx, cx], [neck_y, hip_y])
        
        shoulder_y = neck_y - h/8
        self.arms.set_data([cx - w/2, cx + w/2], [shoulder_y, shoulder_y])
        
        step_off = np.sin(cx * 5) * (w/4) 
        foot_y = cy - h/2
        
        self.leg_l.set_data([cx, cx - w/3 + step_off], [hip_y, foot_y])
        self.leg_r.set_data([cx, cx + w/3 - step_off], [hip_y, foot_y])
class RandomHuman:
    def __init__(self, x, y, r, v, map_obstacles, color='cyan'):
        self.x = x
        self.y = y
        self.r = r  
        self.v = v  
        self.color = color 
        self.map_obstacles = map_obstacles # Danh sách tường, bàn ghế để né
        
        # Chọn hướng ngẫu nhiên ban đầu (theo radian)
        self.theta = random.uniform(-np.pi, np.pi)
        
        # Bộ đếm để thỉnh thoảng tự đổi hướng
        self.change_dir_timer = 0
        
        # Đồ họa (giống PatrolObstacle)
        self.head = None
        self.body = None
        self.arms = None
        self.leg_l = None
        self.leg_r = None

    def check_collision(self, x_next, y_next):
        """Kiểm tra xem vị trí tiếp theo có đâm vào vật cản tĩnh nào không"""
        # Kiểm tra biên bản đồ (giữ người trong khung -20 đến 20)
        if x_next < -19 or x_next > 19 or y_next < -19 or y_next > 19:
            return True

        # Kiểm tra va chạm với các vật cản (Bàn, Ghế, Tường)
        # Coi người là một điểm, cộng thêm chút lề (margin) 0.5m
        margin = 0.5
        for obs in self.map_obstacles.obs:
            if isinstance(obs, patches.Rectangle):
                bbox = obs.get_bbox()
                if (bbox.xmin - margin < x_next < bbox.xmax + margin) and \
                   (bbox.ymin - margin < y_next < bbox.ymax + margin):
                    return True
        return False

    def update(self, dt):
        # 1. Thỉnh thoảng tự đổi hướng cho tự nhiên (mỗi 50 frame ~ 5 giây)
        self.change_dir_timer += 1
        if self.change_dir_timer > 50:
            self.theta += random.uniform(-1.0, 1.0) # Lệch góc một chút
            self.change_dir_timer = 0

        # 2. Tính vị trí dự kiến
        step = self.v * dt
        dx = np.cos(self.theta) * step
        dy = np.sin(self.theta) * step
        
        next_x = self.x + dx
        next_y = self.y + dy

        # 3. Kiểm tra va chạm
        if not self.check_collision(next_x, next_y):
            # Nếu đường thoáng -> Đi tiếp
            self.x = next_x
            self.y = next_y
        else:
            # Nếu đụng tường -> Chọn hướng ngẫu nhiên khác hẳn để bật ra
            self.theta = random.uniform(-np.pi, np.pi)
            
        self._update_graphics()

    def draw(self, ax):
        """Vẽ người que (giống hệt PatrolObstacle)"""
        h = self.r * 3.0 
        w = self.r * 1.5 
        
        self.head = Circle((self.x, self.y + h/2), self.r*0.4, color=self.color, zorder=20)
        ax.add_patch(self.head)
        
        self.body = Line2D([], [], color=self.color, linewidth=2, zorder=20)
        self.arms = Line2D([], [], color=self.color, linewidth=2, zorder=20)
        self.leg_l = Line2D([], [], color=self.color, linewidth=2, zorder=20)
        self.leg_r = Line2D([], [], color=self.color, linewidth=2, zorder=20)
        
        ax.add_line(self.body)
        ax.add_line(self.arms)
        ax.add_line(self.leg_l)
        ax.add_line(self.leg_r)
        
        self._update_graphics()

    def _update_graphics(self):
        if self.head is None: return

        cx, cy = self.x, self.y
        h = self.r * 3.0
        w = self.r * 1.2
        
        head_y = cy + h/3
        self.head.center = (cx, head_y)
        
        neck_y = head_y - self.r*0.4
        hip_y = cy - h/4
        self.body.set_data([cx, cx], [neck_y, hip_y])
        
        shoulder_y = neck_y - h/8
        self.arms.set_data([cx - w/2, cx + w/2], [shoulder_y, shoulder_y])
        
        step_off = np.sin(cx * 5) * (w/4) 
        foot_y = cy - h/2
        
        self.leg_l.set_data([cx, cx - w/3 + step_off], [hip_y, foot_y])
        self.leg_r.set_data([cx, cx + w/3 - step_off], [hip_y, foot_y])
# dijkstra_planner.py
import math
import heapq
from AStarPlanner import AStarPlanner

class DijkstraPlanner(AStarPlanner):
    def _dijkstra_search(self, start, goal):
        occ = self.occ
        nx, ny = self.nx, self.ny
        
        open_set = []
        heapq.heappush(open_set, (0.0, start))
        
        came_from = {start: None}
        dist = {start: 0.0}
        
        while open_set:
            current_dist, current = heapq.heappop(open_set)
            
            if current == goal:
                path = []
                node = current
                while node is not None:
                    path.append(node)
                    node = came_from[node]
                path.reverse()
                return path
            
            if current_dist > dist.get(current, float("inf")):
                continue
                
            ci, cj = current
            for ni, nj in self._neighbors8(ci, cj):
                if not (0 <= ni < nx and 0 <= nj < ny):
                    continue
                if occ[ni, nj]:
                    continue
                    
                step = math.hypot(ni - ci, nj - cj)
                nd = current_dist + step
                neighbor = (ni, nj)
                
                if nd < dist.get(neighbor, float("inf")):
                    dist[neighbor] = nd
                    came_from[neighbor] = current
                    heapq.heappush(open_set, (nd, neighbor))
                    
        return None

    def plan(self, start_xy, goal_xy):
        self._build_occupancy_grid()
        start_ij = self._world_to_grid(*start_xy)
        goal_ij = self._world_to_grid(*goal_xy)
        
        path_ij = self._dijkstra_search(start_ij, goal_ij)
        
        if path_ij is None:
            return None
            
        path_xy = [self._grid_to_world(i, j) for (i, j) in path_ij]
        return self._to_numpy(path_xy)

    def _to_numpy(self, path_xy):
        import numpy as np
        return np.asarray(path_xy, dtype=float)
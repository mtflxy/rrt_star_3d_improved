import numpy as np
from typing import List, Union
from src.environments.obstacles import SphereObstacle, BoxObstacle, CylinderObstacle

class CollisionChecker:
    def __init__(self, obstacles: List[Union[SphereObstacle, BoxObstacle, CylinderObstacle]], safety_margin: float = 0.2):
        self.obstacles = obstacles
        self.safety_margin = safety_margin

    def is_point_free(self, point: np.ndarray) -> bool:
        for obs in self.obstacles:
            if obs.contains_point(point, margin=self.safety_margin):
                return False
        return True

    def is_segment_free(self, p1: np.ndarray, p2: np.ndarray, step: float = 0.5) -> bool:
        dist = np.linalg.norm(p2 - p1)
        if dist < 1e-6:
            return self.is_point_free(p1)
        direction = (p2 - p1) / dist
        steps = int(dist / step) + 1
        for i in range(steps + 1):
            point = p1 + min(i * step, dist) * direction
            if not self.is_point_free(point):
                return False
        return True

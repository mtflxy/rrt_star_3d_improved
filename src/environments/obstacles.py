import numpy as np
from abc import ABC, abstractmethod

class Obstacle(ABC):
    @abstractmethod
    def contains_point(self, point: np.ndarray, margin: float = 0.0) -> bool:
        pass

    @abstractmethod
    def distance_to_point(self, point: np.ndarray) -> float:
        pass

class SphereObstacle(Obstacle):
    def __init__(self, center: list, radius: float):
        self.center = np.array(center)
        self.radius = radius

    def contains_point(self, point: np.ndarray, margin: float = 0.0) -> bool:
        return np.linalg.norm(point - self.center) <= self.radius + margin

    def distance_to_point(self, point: np.ndarray) -> float:
        return np.linalg.norm(point - self.center) - self.radius

class BoxObstacle(Obstacle):
    def __init__(self, center: list, half_extents: list):
        self.center = np.array(center)
        self.half_extents = np.array(half_extents)

    def contains_point(self, point: np.ndarray, margin: float = 0.0) -> bool:
        delta = np.abs(point - self.center) - (self.half_extents + margin)
        return np.all(delta <= 0)

    def distance_to_point(self, point: np.ndarray) -> float:
        delta = np.abs(point - self.center) - self.half_extents
        if np.all(delta <= 0):
            return -np.min(np.abs(delta))
        return np.linalg.norm(np.maximum(delta, 0))

class CylinderObstacle(Obstacle):
    def __init__(self, center: list, radius: float, height: float, axis: str = 'z'):
        self.center = np.array(center)
        self.radius = radius
        self.height = height
        self.axis = axis.lower()

    def contains_point(self, point: np.ndarray, margin: float = 0.0) -> bool:
        if self.axis == 'z':
            d_radial = np.linalg.norm(point[:2] - self.center[:2])
            d_axial = np.abs(point[2] - self.center[2])
        elif self.axis == 'y':
            d_radial = np.linalg.norm(point[[0, 2]] - self.center[[0, 2]])
            d_axial = np.abs(point[1] - self.center[1])
        elif self.axis == 'x':
            d_radial = np.linalg.norm(point[1:] - self.center[1:])
            d_axial = np.abs(point[0] - self.center[0])
        else:
            raise ValueError("axis must be 'x', 'y', or 'z'")
        return d_radial <= self.radius + margin and d_axial <= self.height / 2 + margin

    def distance_to_point(self, point: np.ndarray) -> float:
        if self.axis == 'z':
            d_radial = np.linalg.norm(point[:2] - self.center[:2]) - self.radius
            d_axial = np.abs(point[2] - self.center[2]) - self.height / 2
        elif self.axis == 'y':
            d_radial = np.linalg.norm(point[[0, 2]] - self.center[[0, 2]]) - self.radius
            d_axial = np.abs(point[1] - self.center[1]) - self.height / 2
        elif self.axis == 'x':
            d_radial = np.linalg.norm(point[1:] - self.center[1:]) - self.radius
            d_axial = np.abs(point[0] - self.center[0]) - self.height / 2
        else:
            raise ValueError("axis must be 'x', 'y', or 'z'")
        if d_radial <= 0 and d_axial <= 0:
            return -min(-d_radial, -d_axial)
        if d_radial <= 0:
            return -d_axial
        if d_axial <= 0:
            return -d_radial
        return np.sqrt(d_radial ** 2 + d_axial ** 2)

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Union
from src.environments.obstacles import SphereObstacle, BoxObstacle, CylinderObstacle

class Sampler(ABC):
    @abstractmethod
    def sample(self, current_best_cost: float = None) -> np.ndarray:
        pass

class UniformSampler(Sampler):
    def __init__(self, bounds: np.ndarray):
        self.bounds = bounds

    def sample(self, current_best_cost: float = None) -> np.ndarray:
        x = np.random.uniform(self.bounds[0, 0], self.bounds[0, 1])
        y = np.random.uniform(self.bounds[1, 0], self.bounds[1, 1])
        z = np.random.uniform(self.bounds[2, 0], self.bounds[2, 1])
        return np.array([x, y, z])

class GoalBiasedSampler(Sampler):
    def __init__(self, bounds: np.ndarray, goal: np.ndarray, goal_bias: float = 0.1):
        self.uniform = UniformSampler(bounds)
        self.goal = goal
        self.goal_bias = goal_bias

    def sample(self, current_best_cost: float = None) -> np.ndarray:
        if np.random.random() < self.goal_bias:
            return self.goal.copy()
        return self.uniform.sample()

class MultiStrategySampler(Sampler):
    def __init__(self, bounds: np.ndarray, goal: np.ndarray,
                 obstacles: List[Union[SphereObstacle, BoxObstacle, CylinderObstacle]],
                 goal_bias: float = 0.1, apf_weight: float = 0.5,
                 fan_angle_deg: float = 60, fan_prob: float = 0.4):
        self.bounds = bounds
        self.goal = goal
        self.obstacles = obstacles
        self.goal_bias = goal_bias
        self.apf_weight = apf_weight
        self.fan_angle = np.radians(fan_angle_deg)
        self.fan_prob = fan_prob
        self.uniform = UniformSampler(bounds)
        self.best_path_found = False

    def sample(self, current_best_cost: float = None) -> np.ndarray:
        if np.random.random() < self.goal_bias:
            return self.goal.copy()

        if current_best_cost is not None and np.random.random() < self.fan_prob:
            return self._fan_sample(current_best_cost)

        base = self.uniform.sample()
        if self.apf_weight > 0:
            base = self._apply_apf_bias(base)
        return base

    def _fan_sample(self, c_best: float) -> np.ndarray:
        dir_to_goal = self.goal - self.uniform.sample()
        dir_to_goal = dir_to_goal / np.linalg.norm(dir_to_goal)
        z_axis = np.array([0, 0, 1])
        if np.abs(np.dot(dir_to_goal, z_axis)) > 0.99:
            basis_x = np.array([1, 0, 0])
            basis_y = np.array([0, 1, 0])
        else:
            basis_x = np.cross(dir_to_goal, z_axis)
            basis_x /= np.linalg.norm(basis_x)
            basis_y = np.cross(basis_x, dir_to_goal)
        theta = np.random.uniform(0, self.fan_angle)
        phi = np.random.uniform(0, 2 * np.pi)
        direction = (np.cos(theta) * dir_to_goal +
                     np.sin(theta) * np.cos(phi) * basis_x +
                     np.sin(theta) * np.sin(phi) * basis_y)
        t_max = self._max_distance_along_direction(self.goal, direction)
        t = np.random.uniform(0, t_max)
        return self.goal - t * direction

    def _max_distance_along_direction(self, origin, direction):
        t_min = 0
        t_max = np.inf
        for i in range(3):
            if direction[i] > 0:
                t_max = min(t_max, (self.bounds[i, 1] - origin[i]) / direction[i])
            elif direction[i] < 0:
                t_max = min(t_max, (self.bounds[i, 0] - origin[i]) / direction[i])
        return max(0, t_max)

    def _apply_apf_bias(self, point: np.ndarray) -> np.ndarray:
        force = np.zeros(3)
        attraction = self.goal - point
        dist_goal = np.linalg.norm(attraction)
        if dist_goal > 1e-6:
            force += 1.0 * attraction / dist_goal
        for obs in self.obstacles:
            if isinstance(obs, SphereObstacle):
                center = obs.center
                diff = point - center
                dist = np.linalg.norm(diff)
                influence = obs.radius + 10.0
                if dist < influence and dist > 1e-6:
                    rep_force = self.apf_weight * (1.0 / dist - 1.0 / influence) / (dist ** 2) * (diff / dist)
                    force += rep_force
        norm_f = np.linalg.norm(force)
        if norm_f > 2.0:
            force = force / norm_f * 2.0
        return point + force

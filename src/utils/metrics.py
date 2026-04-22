import numpy as np
from scipy.interpolate import splprep, splev
from typing import List
from src.core.node import Node
from src.core.collision import CollisionChecker

def path_length(path: List[np.ndarray]) -> float:
    if len(path) < 2:
        return 0.0
    return np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))

def path_smoothness(path: List[np.ndarray], num_points: int = 100) -> float:
    if path is None or len(path) < 4:
        return 0.0
    path_arr = np.array(path)
    if path_arr.shape[0] < 4:
        return 0.0
    try:
        path_arr = np.unique(path_arr, axis=0)
        if len(path_arr) < 4:
            return 0.0
        tck, u = splprep(path_arr.T, s=0, k=min(3, len(path_arr) - 1))
        u_new = np.linspace(0, 1, num_points)
        der1 = np.array(splev(u_new, tck, der=1)).T
        der2 = np.array(splev(u_new, tck, der=2)).T
        curvature = np.linalg.norm(np.cross(der1, der2), axis=1) / (np.linalg.norm(der1, axis=1) ** 3 + 1e-6)
        return np.mean(curvature)
    except Exception:
        return 0.0

def min_clearance(path: List[np.ndarray], collision_checker: CollisionChecker) -> float:
    if path is None or len(path) == 0:
        return float('inf')
    min_dist = float('inf')
    for point in path:
        for obs in collision_checker.obstacles:
            d = obs.distance_to_point(point)
            if d < min_dist:
                min_dist = d
    return min_dist

def node_utilization(planner) -> float:
    if planner.path is None:
        return 0.0
    return len(planner.path) / len(planner.nodes) if len(planner.nodes) > 0 else 0.0

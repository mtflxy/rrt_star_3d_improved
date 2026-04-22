import numpy as np

class Node:
    def __init__(self, x: float, y: float, z: float):
        self.x = x
        self.y = y
        self.z = z
        self.parent = None
        self.cost = 0.0
        self.children = []

    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    def distance_to(self, other: 'Node') -> float:
        return np.linalg.norm(self.position() - other.position())

    def __repr__(self):
        return f"Node({self.x:.2f}, {self.y:.2f}, {self.z:.2f})"

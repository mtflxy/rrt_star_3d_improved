from abc import ABC, abstractmethod
import numpy as np
import time
from src.core.node import Node
from src.core.collision import CollisionChecker

class RRTBase(ABC):
    def __init__(self, start, goal, bounds, obstacles, config):
        self.start = Node(*start)
        self.goal = Node(*goal)
        self.bounds = np.array(bounds)
        self.collision_checker = CollisionChecker(obstacles, config.get('safety_margin', 0.2))
        self.max_iter = config.get('max_iterations', 2000)
        self.goal_threshold = config.get('goal_threshold', 2.0)
        self.search_radius = config.get('search_radius', 8.0)
        self.step_size = config.get('step_size', 2.5)
        self.config = config

        self.nodes = [self.start]
        self.path = None
        self.time_elapsed = 0.0
        self.goal_node = None
        self.best_path_cost = float('inf')

    @abstractmethod
    def plan(self):
        pass

    def get_nearest_node(self, point: np.ndarray) -> Node:
        dists = [node.distance_to(Node(*point)) for node in self.nodes]
        return self.nodes[np.argmin(dists)]

    def steer(self, from_node: Node, to_point: np.ndarray) -> Node:
        vec = to_point - from_node.position()
        dist = np.linalg.norm(vec)
        if dist <= self.step_size:
            new_pos = to_point
        else:
            new_pos = from_node.position() + (vec / dist) * self.step_size
        new_node = Node(*new_pos)
        new_node.parent = from_node
        new_node.cost = from_node.cost + np.linalg.norm(new_pos - from_node.position())
        return new_node

    def get_near_nodes(self, node: Node) -> list:
        return [n for n in self.nodes if n.distance_to(node) < self.search_radius]

    def choose_parent(self, node: Node, near_nodes: list):
        for near in near_nodes:
            if self.collision_checker.is_segment_free(near.position(), node.position()):
                new_cost = near.cost + near.distance_to(node)
                if new_cost < node.cost:
                    node.parent = near
                    node.cost = new_cost

    def rewire(self, node: Node, near_nodes: list):
        for near in near_nodes:
            if near == node.parent:
                continue
            if self.collision_checker.is_segment_free(node.position(), near.position()):
                new_cost = node.cost + node.distance_to(near)
                if new_cost < near.cost:
                    near.parent = node
                    near.cost = new_cost

    def extract_path(self):
        if self.goal_node is None:
            return None
        path = []
        node = self.goal_node
        while node is not None:
            path.append(node.position())
            node = node.parent
        self.path = path[::-1]
        return self.path

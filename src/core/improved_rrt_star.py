import time
import numpy as np
from src.core.rrt_base import RRTBase
from src.core.sampler import MultiStrategySampler
from src.core.node import Node

class ImprovedRRTStar(RRTBase):
    def __init__(self, start, goal, bounds, obstacles, config):
        super().__init__(start, goal, bounds, obstacles, config)
        self.adaptive_config = config.get('adaptive_step', {})
        self.multi_config = config.get('multi_strategy', {})
        self.sampler = MultiStrategySampler(
            self.bounds, self.goal.position(), obstacles,
            goal_bias=self.multi_config.get('goal_bias', 0.1),
            apf_weight=self.multi_config.get('apf_weight', 0.5),
            fan_angle_deg=self.multi_config.get('fan_angle_deg', 60),
            fan_prob=self.multi_config.get('fan_prob', 0.4)
        )
        self.best_path_cost = None

    def plan(self):
        start_time = time.time()
        for _ in range(self.max_iter):
            sample = self.sampler.sample(self.best_path_cost)
            nearest = self.get_nearest_node(sample)
            new_node = self.steer(nearest, sample)

            if self.collision_checker.is_segment_free(nearest.position(), new_node.position()):
                near_nodes = self.get_near_nodes(new_node)
                self.choose_parent(new_node, near_nodes)
                self.nodes.append(new_node)
                self.rewire(new_node, near_nodes)

                if new_node.distance_to(self.goal) < self.goal_threshold:
                    goal_node = Node(*self.goal.position())
                    goal_node.parent = new_node
                    goal_node.cost = new_node.cost + new_node.distance_to(goal_node)
                    if self.collision_checker.is_segment_free(new_node.position(), goal_node.position()):
                        if self.goal_node is None or goal_node.cost < self.goal_node.cost:
                            self.goal_node = goal_node
                            self.best_path_cost = goal_node.cost
                            if goal_node not in self.nodes:
                                self.nodes.append(goal_node)
                            self.extract_path()
        self.time_elapsed = time.time() - start_time
        return self.path

    def steer(self, from_node: Node, to_point: np.ndarray) -> Node:
        vec = to_point - from_node.position()
        dist = np.linalg.norm(vec)
        step = self.compute_adaptive_step(from_node.position(), vec / (dist + 1e-6))
        if dist <= step:
            new_pos = to_point
        else:
            new_pos = from_node.position() + (vec / dist) * step
        new_node = Node(*new_pos)
        new_node.parent = from_node
        new_node.cost = from_node.cost + np.linalg.norm(new_pos - from_node.position())
        return new_node

    def compute_adaptive_step(self, pos: np.ndarray, direction: np.ndarray) -> float:
        if not self.adaptive_config.get('enable', False):
            return self.step_size
        min_step = self.adaptive_config.get('min_step', 0.8)
        max_step = self.adaptive_config.get('max_step', 4.0)
        influence_range = self.adaptive_config.get('obstacle_influence_range', 8.0)
        min_dist = influence_range
        for d in np.linspace(0.5, influence_range, 10):
            probe = pos + d * direction
            for obs in self.collision_checker.obstacles:
                dist = obs.distance_to_point(probe)
                if dist < min_dist:
                    min_dist = dist
        if min_dist <= 0:
            return min_step
        ratio = min(1.0, min_dist / influence_range)
        return min_step + (max_step - min_step) * ratio

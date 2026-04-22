import time
import numpy as np
from src.core.rrt_base import RRTBase
from src.core.sampler import GoalBiasedSampler
from src.core.node import Node

class RRTStar(RRTBase):
    def __init__(self, start, goal, bounds, obstacles, config):
        super().__init__(start, goal, bounds, obstacles, config)
        self.sampler = GoalBiasedSampler(self.bounds, self.goal.position(), config.get('goal_sample_rate', 0.1))

    def plan(self):
        start_time = time.time()
        for _ in range(self.max_iter):
            sample = self.sampler.sample()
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
                        self.goal_node = goal_node
                        self.nodes.append(goal_node)
                        self.best_path_cost = goal_node.cost
                        self.extract_path()
        self.time_elapsed = time.time() - start_time
        return self.path

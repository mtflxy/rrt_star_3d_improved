# -*- coding: utf-8 -*-
import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from core.node import Node
from core.collision import CollisionChecker
from core.sampler import UniformSampler, GoalBiasedSampler, MultiStrategySampler
from core.rrt_star import RRTStar
from core.improved_rrt_star import ImprovedRRTStar
from environments.obstacles import SphereObstacle, BoxObstacle, CylinderObstacle
from environments.world import World3D
from utils.metrics import path_length, path_smoothness
from utils.path_smoothing import shortcut_smoothing, bspline_smoothing


class TestNode:
    def test_node_creation(self):
        node = Node(1.0, 2.0, 3.0)
        assert node.x == 1.0
        assert node.y == 2.0
        assert node.z == 3.0
        assert node.parent is None
        assert node.cost == 0.0

    def test_position(self):
        node = Node(1.0, 2.0, 3.0)
        pos = node.position()
        assert np.array_equal(pos, np.array([1.0, 2.0, 3.0]))

    def test_distance_to(self):
        node1 = Node(0.0, 0.0, 0.0)
        node2 = Node(1.0, 1.0, 1.0)
        dist = node1.distance_to(node2)
        expected = np.sqrt(3)
        assert np.isclose(dist, expected)

    def test_node_with_parent(self):
        parent = Node(0.0, 0.0, 0.0)
        child = Node(1.0, 0.0, 0.0)
        child.parent = parent
        child.cost = 1.0
        assert child.parent == parent
        assert child.cost == 1.0


class TestObstacles:
    def test_sphere_contains_point(self):
        obs = SphereObstacle([0, 0, 0], 5.0)
        assert obs.contains_point(np.array([0, 0, 0]))
        assert obs.contains_point(np.array([3, 0, 0]))
        assert not obs.contains_point(np.array([10, 0, 0]))

    def test_sphere_distance_to_point(self):
        obs = SphereObstacle([0, 0, 0], 5.0)
        assert np.isclose(obs.distance_to_point(np.array([0, 0, 0])), -5.0)
        assert np.isclose(obs.distance_to_point(np.array([5, 0, 0])), 0.0)
        assert np.isclose(obs.distance_to_point(np.array([10, 0, 0])), 5.0)

    def test_box_contains_point(self):
        obs = BoxObstacle([0, 0, 0], [5, 5, 5])
        assert obs.contains_point(np.array([0, 0, 0]))
        assert obs.contains_point(np.array([3, 3, 3]))
        assert not obs.contains_point(np.array([10, 0, 0]))

    def test_box_distance_to_point(self):
        obs = BoxObstacle([0, 0, 0], [5, 5, 5])
        assert obs.distance_to_point(np.array([0, 0, 0])) < 0
        assert np.isclose(obs.distance_to_point(np.array([5, 0, 0])), 0.0)
        assert np.isclose(obs.distance_to_point(np.array([10, 0, 0])), 5.0)

    def test_cylinder_contains_point(self):
        obs = CylinderObstacle([0, 0, 0], 5.0, 10.0, 'z')
        assert obs.contains_point(np.array([0, 0, 0]))
        assert obs.contains_point(np.array([3, 0, 0]))
        assert not obs.contains_point(np.array([10, 0, 0]))
        assert not obs.contains_point(np.array([0, 0, 10]))

    def test_cylinder_distance_to_point(self):
        obs = CylinderObstacle([0, 0, 0], 5.0, 10.0, 'z')
        assert np.isclose(obs.distance_to_point(np.array([5, 0, 0])), 0.0)
        assert np.isclose(obs.distance_to_point(np.array([10, 0, 0])), 5.0)


class TestCollisionChecker:
    def setup_method(self):
        obstacles = [SphereObstacle([50, 50, 25], 10.0)]
        self.checker = CollisionChecker(obstacles, safety_margin=0.2)

    def test_point_free(self):
        assert self.checker.is_point_free(np.array([0, 0, 0]))
        assert self.checker.is_point_free(np.array([100, 100, 50]))

    def test_point_collision(self):
        assert not self.checker.is_point_free(np.array([50, 50, 25]))

    def test_segment_free(self):
        p1 = np.array([0, 0, 0])
        p2 = np.array([10, 10, 10])
        assert self.checker.is_segment_free(p1, p2)

    def test_segment_collision(self):
        p1 = np.array([40, 40, 20])
        p2 = np.array([60, 60, 30])
        assert not self.checker.is_segment_free(p1, p2)


class TestSamplers:
    def setup_method(self):
        self.bounds = np.array([[0, 100], [0, 100], [0, 50]])
        self.goal = np.array([90, 90, 40])
        self.obstacles = [SphereObstacle([50, 50, 25], 10.0)]

    def test_uniform_sampler(self):
        sampler = UniformSampler(self.bounds)
        sample = sampler.sample()
        assert len(sample) == 3
        assert self.bounds[0, 0] <= sample[0] <= self.bounds[0, 1]
        assert self.bounds[1, 0] <= sample[1] <= self.bounds[1, 1]
        assert self.bounds[2, 0] <= sample[2] <= self.bounds[2, 1]

    def test_goal_biased_sampler(self):
        sampler = GoalBiasedSampler(self.bounds, self.goal, goal_bias=1.0)
        sample = sampler.sample()
        assert np.array_equal(sample, self.goal)

    def test_multi_strategy_sampler(self):
        sampler = MultiStrategySampler(
            self.bounds, self.goal, self.obstacles,
            goal_bias=0.1, apf_weight=0.5,
            fan_angle_deg=60, fan_prob=0.4
        )
        sample = sampler.sample()
        assert len(sample) == 3


class TestRRTStar:
    def setup_method(self):
        self.config = {
            'max_iterations': 1000,
            'goal_sample_rate': 0.1,
            'search_radius': 8.0,
            'step_size': 2.5,
            'goal_threshold': 2.0,
            'safety_margin': 0.2
        }
        self.bounds = [[0, 100], [0, 100], [0, 50]]
        self.start = [10, 10, 10]
        self.goal = [90, 90, 40]
        self.obstacles = [SphereObstacle([50, 50, 25], 8.0)]

    def test_rrt_star_plan(self):
        planner = RRTStar(self.start, self.goal, self.bounds, self.obstacles, self.config)
        path = planner.plan()
        assert planner.time_elapsed >= 0
        assert len(planner.nodes) > 1


class TestImprovedRRTStar:
    def setup_method(self):
        self.config = {
            'max_iterations': 1000,
            'goal_sample_rate': 0.1,
            'search_radius': 8.0,
            'step_size': 2.5,
            'goal_threshold': 2.0,
            'safety_margin': 0.2,
            'adaptive_step': {
                'enable': True,
                'min_step': 0.8,
                'max_step': 4.0,
                'obstacle_influence_range': 8.0
            },
            'multi_strategy': {
                'enable': True,
                'goal_bias': 0.1,
                'apf_weight': 0.5,
                'fan_angle_deg': 60,
                'fan_prob': 0.4
            }
        }
        self.bounds = [[0, 100], [0, 100], [0, 50]]
        self.start = [10, 10, 10]
        self.goal = [90, 90, 40]
        self.obstacles = [SphereObstacle([50, 50, 25], 8.0)]

    def test_improved_rrt_star_plan(self):
        planner = ImprovedRRTStar(self.start, self.goal, self.bounds, self.obstacles, self.config)
        path = planner.plan()
        assert planner.time_elapsed >= 0
        assert len(planner.nodes) > 1


class TestMetrics:
    def test_path_length(self):
        path = [np.array([0, 0, 0]), np.array([1, 0, 0]), np.array([2, 0, 0])]
        length = path_length(path)
        assert np.isclose(length, 2.0)

    def test_path_length_empty(self):
        assert path_length([]) == 0.0
        assert path_length([np.array([0, 0, 0])]) == 0.0

    def test_path_smoothness(self):
        path = [np.array([i, i, i]) for i in range(10)]
        smoothness = path_smoothness(path)
        assert smoothness >= 0


class TestPathSmoothing:
    def test_shortcut_smoothing(self):
        path = [np.array([i, 0, 0]) for i in range(10)]
        checker = CollisionChecker([], safety_margin=0.2)
        smoothed = shortcut_smoothing(path, checker, max_iter=10)
        assert len(smoothed) >= 2

    def test_bspline_smoothing(self):
        path = [np.array([i, i, i]) for i in range(10)]
        smoothed = bspline_smoothing(path, num_points=50)
        assert len(smoothed) == 50

    def test_bspline_smoothing_short_path(self):
        path = [np.array([0, 0, 0]), np.array([1, 1, 1])]
        smoothed = bspline_smoothing(path)
        assert len(smoothed) == 2

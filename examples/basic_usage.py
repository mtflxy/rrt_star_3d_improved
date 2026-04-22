# -*- coding: utf-8 -*-
"""
示例脚本：演示如何使用改进的RRT*算法进行3D路径规划
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.improved_rrt_star import ImprovedRRTStar
from src.environments.obstacles import SphereObstacle, BoxObstacle, CylinderObstacle
from src.utils.metrics import path_length, path_smoothness, min_clearance
from src.visualization.plot_3d import plot_environment, plot_path, plot_tree, set_axes_equal
import matplotlib.pyplot as plt
import numpy as np


def example_basic_planning():
    print("=" * 60)
    print("示例1: 基本路径规划")
    print("=" * 60)

    bounds = [[0, 100], [0, 100], [0, 50]]
    start = [10, 10, 10]
    goal = [90, 90, 40]

    obstacles = [
        SphereObstacle([50, 50, 25], 10.0),
        BoxObstacle([30, 70, 20], [8, 8, 15]),
        CylinderObstacle([70, 30, 25], 8.0, 30.0, 'z')
    ]

    config = {
        'max_iterations': 2000,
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

    planner = ImprovedRRTStar(start, goal, bounds, obstacles, config)
    path = planner.plan()

    print(f"规划时间: {planner.time_elapsed:.3f}s")
    print(f"探索节点数: {len(planner.nodes)}")

    if path:
        print(f"路径找到! 路径点数: {len(path)}")
        print(f"路径长度: {path_length(path):.2f}")
        print(f"路径平滑度: {path_smoothness(path):.4f}")
        print(f"最小间隙: {min_clearance(path, planner.collision_checker):.2f}")

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        plot_environment(ax, bounds, obstacles)
        plot_tree(ax, planner.nodes, alpha=0.2)
        plot_path(ax, path, color='blue', linewidth=2, label='Path')
        ax.scatter(*start, color='green', s=100, marker='^', label='Start')
        ax.scatter(*goal, color='red', s=100, marker='*', label='Goal')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Improved RRT* - Basic Planning')
        ax.legend()
        set_axes_equal(ax)
        plt.show()
    else:
        print("未找到路径")


def example_complex_environment():
    print("\n" + "=" * 60)
    print("示例2: 复杂环境路径规划")
    print("=" * 60)

    bounds = [[0, 150], [0, 150], [0, 80]]
    start = [10, 10, 10]
    goal = [140, 140, 60]

    obstacles = [
        SphereObstacle([40, 40, 30], 12.0),
        SphereObstacle([80, 80, 40], 15.0),
        SphereObstacle([120, 50, 25], 10.0),
        BoxObstacle([60, 100, 35], [10, 10, 25]),
        BoxObstacle([100, 30, 40], [12, 12, 30]),
        CylinderObstacle([30, 120, 40], 8.0, 50.0, 'z'),
        CylinderObstacle([110, 110, 30], 10.0, 40.0, 'z')
    ]

    config = {
        'max_iterations': 3000,
        'goal_sample_rate': 0.1,
        'search_radius': 10.0,
        'step_size': 3.0,
        'goal_threshold': 2.5,
        'safety_margin': 0.3,
        'adaptive_step': {
            'enable': True,
            'min_step': 0.8,
            'max_step': 5.0,
            'obstacle_influence_range': 10.0
        },
        'multi_strategy': {
            'enable': True,
            'goal_bias': 0.15,
            'apf_weight': 0.6,
            'fan_angle_deg': 60,
            'fan_prob': 0.5
        }
    }

    planner = ImprovedRRTStar(start, goal, bounds, obstacles, config)
    path = planner.plan()

    print(f"规划时间: {planner.time_elapsed:.3f}s")
    print(f"探索节点数: {len(planner.nodes)}")

    if path:
        print(f"路径找到! 路径点数: {len(path)}")
        print(f"路径长度: {path_length(path):.2f}")
        print(f"路径平滑度: {path_smoothness(path):.4f}")
        print(f"最小间隙: {min_clearance(path, planner.collision_checker):.2f}")

        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        plot_environment(ax, bounds, obstacles)
        plot_tree(ax, planner.nodes, alpha=0.15)
        plot_path(ax, path, color='blue', linewidth=2.5, label='Path')
        ax.scatter(*start, color='green', s=150, marker='^', label='Start')
        ax.scatter(*goal, color='red', s=150, marker='*', label='Goal')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Improved RRT* - Complex Environment')
        ax.legend()
        set_axes_equal(ax)
        plt.show()
    else:
        print("未找到路径")


def example_narrow_passage():
    print("\n" + "=" * 60)
    print("示例3: 狭窄通道环境")
    print("=" * 60)

    bounds = [[0, 100], [0, 100], [0, 50]]
    start = [10, 50, 25]
    goal = [90, 50, 25]

    obstacles = [
        BoxObstacle([50, 30, 25], [5, 20, 25]),
        BoxObstacle([50, 70, 25], [5, 20, 25]),
        SphereObstacle([30, 50, 10], 5.0),
        SphereObstacle([70, 50, 40], 5.0)
    ]

    config = {
        'max_iterations': 5000,
        'goal_sample_rate': 0.2,
        'search_radius': 6.0,
        'step_size': 1.5,
        'goal_threshold': 1.5,
        'safety_margin': 0.2,
        'adaptive_step': {
            'enable': True,
            'min_step': 0.5,
            'max_step': 3.0,
            'obstacle_influence_range': 6.0
        },
        'multi_strategy': {
            'enable': True,
            'goal_bias': 0.2,
            'apf_weight': 0.7,
            'fan_angle_deg': 45,
            'fan_prob': 0.6
        }
    }

    planner = ImprovedRRTStar(start, goal, bounds, obstacles, config)
    path = planner.plan()

    print(f"规划时间: {planner.time_elapsed:.3f}s")
    print(f"探索节点数: {len(planner.nodes)}")

    if path:
        print(f"路径找到! 路径点数: {len(path)}")
        print(f"路径长度: {path_length(path):.2f}")
        print(f"路径平滑度: {path_smoothness(path):.4f}")
        print(f"最小间隙: {min_clearance(path, planner.collision_checker):.2f}")

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        plot_environment(ax, bounds, obstacles)
        plot_tree(ax, planner.nodes, alpha=0.2)
        plot_path(ax, path, color='blue', linewidth=2, label='Path')
        ax.scatter(*start, color='green', s=100, marker='^', label='Start')
        ax.scatter(*goal, color='red', s=100, marker='*', label='Goal')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Improved RRT* - Narrow Passage')
        ax.legend()
        set_axes_equal(ax)
        plt.show()
    else:
        print("未找到路径")


if __name__ == "__main__":
    example_basic_planning()
    example_complex_environment()
    example_narrow_passage()

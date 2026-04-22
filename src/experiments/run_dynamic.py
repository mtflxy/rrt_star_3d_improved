import argparse
import numpy as np
from pathlib import Path
from src.utils.config_loader import load_config
from src.environments.world import World3D
from src.core.rrt_star import RRTStar
from src.core.improved_rrt_star import ImprovedRRTStar
from src.utils.metrics import path_length, path_smoothness
from src.utils.path_smoothing import shortcut_smoothing, bspline_smoothing
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from src.visualization.plot_3d import plot_environment, plot_path

def smooth_path(planner, use_shortcut=True, use_bspline=True):
    if planner.path is None:
        return None

    path = planner.path
    if use_shortcut:
        path = shortcut_smoothing(path, planner.collision_checker, max_iter=50)
    if use_bspline and len(path) >= 4:
        path = bspline_smoothing(path, num_points=100, s=0.5)

    return path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--algo', type=str, choices=['standard', 'improved'], default='improved')
    args = parser.parse_args()

    config = load_config(args.config)
    world = World3D.from_yaml(args.config)
    start = config['start']
    goal = config['goal']

    if args.algo == 'standard':
        planner = RRTStar(start, goal, config['bounds'], world.obstacles, config)
    else:
        planner = ImprovedRRTStar(start, goal, config['bounds'], world.obstacles, config)

    print(f"Running {args.algo} RRT*...")
    path = planner.plan()

    if path:
        original_length = path_length(path)
        original_smoothness = path_smoothness(path)
        print(f"Original - Length: {original_length:.2f}, Smoothness: {original_smoothness:.4f}")

        smoothed_path = smooth_path(planner)
        if smoothed_path:
            smoothed_length = path_length(smoothed_path)
            smoothed_smoothness = path_smoothness(smoothed_path)
            print(f"Smoothed - Length: {smoothed_length:.2f}, Smoothness: {smoothed_smoothness:.4f}")

        fig = plt.figure(figsize=(15, 6))

        ax1 = fig.add_subplot(121, projection='3d')
        plot_environment(ax1, config['bounds'], world.obstacles)
        plot_path(ax1, path, color='blue', linewidth=2, label='Original')
        ax1.scatter(*start, color='green', s=100, label='Start')
        ax1.scatter(*goal, color='orange', s=100, label='Goal')
        ax1.set_title('Original Path')
        ax1.legend()

        ax2 = fig.add_subplot(122, projection='3d')
        plot_environment(ax2, config['bounds'], world.obstacles)
        if smoothed_path:
            plot_path(ax2, smoothed_path, color='red', linewidth=2, label='Smoothed')
        ax2.scatter(*start, color='green', s=100, label='Start')
        ax2.scatter(*goal, color='orange', s=100, label='Goal')
        ax2.set_title('Smoothed Path')
        ax2.legend()

        plt.tight_layout()
        plt.show()
    else:
        print("No path found.")

if __name__ == "__main__":
    main()

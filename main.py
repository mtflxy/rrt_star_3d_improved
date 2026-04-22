#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import sys
import json
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from src.utils.config_loader import load_config
from src.environments.world import World3D
from src.core.rrt_star import RRTStar
from src.core.improved_rrt_star import ImprovedRRTStar
from src.utils.metrics import path_length, path_smoothness, min_clearance, node_utilization
from src.utils.path_smoothing import bspline_smoothing
from src.utils.stats import mean_confidence_interval
from src.visualization.plot_3d import plot_environment, plot_path, plot_tree, set_axes_equal
from src.visualization.report_figures import plot_convergence, plot_metric_comparison, plot_box_comparison
import matplotlib.pyplot as plt
import numpy as np


def run_single_planner(algo_name, config_path, visualize=True, save_dir=None):
    config = load_config(config_path)
    world = World3D.from_yaml(config_path)
    start = config['start']
    goal = config['goal']

    if algo_name == 'standard':
        planner = RRTStar(start, goal, config['bounds'], world.obstacles, config)
    elif algo_name == 'improved':
        planner = ImprovedRRTStar(start, goal, config['bounds'], world.obstacles, config)
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

    print(f"\n{'='*60}")
    print(f"Running {algo_name} RRT*...")
    print(f"{'='*60}")
    
    path = planner.plan()

    print(f"Time: {planner.time_elapsed:.3f}s")
    print(f"Nodes explored: {len(planner.nodes)}")

    results = {
        'algorithm': algo_name,
        'time': planner.time_elapsed,
        'nodes': len(planner.nodes),
        'success': path is not None,
        'path_length': 0.0,
        'path_smoothness': 0.0,
        'min_clearance': 0.0,
        'path_cost': 0.0
    }

    if path:
        print(f"Path found with {len(path)} waypoints")
        print(f"Path cost: {planner.goal_node.cost:.2f}")
        
        path_len = path_length(path)
        path_smooth = path_smoothness(path)
        clearance = min_clearance(path, planner.collision_checker)
        utilization = node_utilization(planner)

        print(f"Path length: {path_len:.2f}")
        print(f"Path smoothness: {path_smooth:.4f}")
        print(f"Min clearance: {clearance:.2f}")
        print(f"Node utilization: {utilization:.4f}")

        results.update({
            'path_length': path_len,
            'path_smoothness': path_smooth,
            'min_clearance': clearance,
            'node_utilization': utilization,
            'path_cost': planner.goal_node.cost,
            'path_waypoints': len(path)
        })

        if visualize:
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(111, projection='3d')
            plot_environment(ax, config['bounds'], world.obstacles)
            plot_tree(ax, planner.nodes, alpha=0.2)
            plot_path(ax, path, color='blue', linewidth=2, label='Original Path')
            ax.scatter(*start, color='green', s=100, marker='^', label='Start')
            ax.scatter(*goal, color='red', s=100, marker='*', label='Goal')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(f'{algo_name.capitalize()} RRT* Result')
            ax.legend()
            set_axes_equal(ax)
            
            if save_dir:
                save_path = Path(save_dir) / f'{algo_name}_result.png'
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"Saved visualization to {save_path}")
            plt.show()

        if len(path) > 4:
            smoothed_path = bspline_smoothing(path, num_points=50)
            smooth_len = path_length(smoothed_path)
            smooth_smooth = path_smoothness(smoothed_path)
            
            print(f"\nSmoothed path:")
            print(f"Path length: {smooth_len:.2f}")
            print(f"Path smoothness: {smooth_smooth:.4f}")
            
            results.update({
                'smoothed_path_length': smooth_len,
                'smoothed_path_smoothness': smooth_smooth
            })

            if visualize:
                fig2 = plt.figure(figsize=(12, 8))
                ax2 = fig2.add_subplot(111, projection='3d')
                plot_environment(ax2, config['bounds'], world.obstacles)
                plot_path(ax2, path, color='blue', linewidth=1, label='Original')
                plot_path(ax2, smoothed_path, color='orange', linewidth=2, label='Smoothed')
                ax2.scatter(*start, color='green', s=100, marker='^', label='Start')
                ax2.scatter(*goal, color='red', s=100, marker='*', label='Goal')
                ax2.set_xlabel('X')
                ax2.set_ylabel('Y')
                ax2.set_zlabel('Z')
                ax2.set_title(f'{algo_name.capitalize()} RRT* - Path Smoothing')
                ax2.legend()
                set_axes_equal(ax2)
                
                if save_dir:
                    save_path = Path(save_dir) / f'{algo_name}_smoothed.png'
                    plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.show()
    else:
        print("No path found.")

    if save_dir:
        save_path = Path(save_dir) / f'{algo_name}_results.json'
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Saved results to {save_path}")

    return planner, results


def run_comparison(config_path, visualize=True, save_dir=None):
    config = load_config(config_path)
    world = World3D.from_yaml(config_path)
    start = config['start']
    goal = config['goal']

    print(f"\n{'='*60}")
    print(f"Running algorithm comparison...")
    print(f"{'='*60}")

    algorithms = {
        'standard': RRTStar(start, goal, config['bounds'], world.obstacles, config),
        'improved': ImprovedRRTStar(start, goal, config['bounds'], world.obstacles, config)
    }

    results = {}
    paths = {}

    for name, planner in algorithms.items():
        print(f"\n{'-'*40}")
        print(f"Running {name} RRT*...")
        print(f"{'-'*40}")
        
        path = planner.plan()
        paths[name] = path

        path_len = path_length(path) if path else 0.0
        path_smooth = path_smoothness(path) if path else 0.0
        clearance = min_clearance(path, planner.collision_checker) if path else 0.0

        results[name] = {
            'time': planner.time_elapsed,
            'nodes': len(planner.nodes),
            'success': path is not None,
            'path_length': path_len,
            'path_smoothness': path_smooth,
            'min_clearance': clearance,
            'path_cost': planner.goal_node.cost if planner.goal_node else 0.0
        }

        print(f"Time: {planner.time_elapsed:.3f}s")
        print(f"Nodes: {len(planner.nodes)}")
        print(f"Success: {path is not None}")
        if path:
            print(f"Path length: {path_len:.2f}")
            print(f"Smoothness: {path_smooth:.4f}")
            print(f"Clearance: {clearance:.2f}")

    if visualize and save_dir:
        metrics_dict = {}
        for name, res in results.items():
            metrics_dict[name] = res
        
        plot_metric_comparison(metrics_dict, save_path=str(Path(save_dir) / 'comparison.png'))
        print(f"Saved comparison chart to {Path(save_dir) / 'comparison.png'}")

    if save_dir:
        save_path = Path(save_dir) / 'comparison_results.json'
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Saved comparison results to {save_path}")

    return results


def run_multiple_times(algo_name, config_path, num_runs=10, save_dir=None):
    print(f"\n{'='*60}")
    print(f"Running {algo_name} RRT* {num_runs} times for statistics...")
    print(f"{'='*60}")

    times = []
    lengths = []
    smoothnesses = []
    clearances = []
    successes = 0

    for i in range(num_runs):
        config = load_config(config_path)
        world = World3D.from_yaml(config_path)
        start = config['start']
        goal = config['goal']

        if algo_name == 'standard':
            planner = RRTStar(start, goal, config['bounds'], world.obstacles, config)
        else:
            planner = ImprovedRRTStar(start, goal, config['bounds'], world.obstacles, config)

        path = planner.plan()

        times.append(planner.time_elapsed)
        
        if path:
            successes += 1
            lengths.append(path_length(path))
            smoothnesses.append(path_smoothness(path))
            clearances.append(min_clearance(path, planner.collision_checker))

    success_rate = successes / num_runs * 100
    
    print(f"\n{'='*60}")
    print(f"Statistics for {algo_name} RRT* ({num_runs} runs)")
    print(f"{'='*60}")
    print(f"Success rate: {success_rate:.1f}%")
    print(f"Time: {np.mean(times):.3f} ± {np.std(times):.3f}s")
    
    if successes > 0:
        time_ci = mean_confidence_interval(times)
        print(f"Time 95% CI: [{time_ci[0]:.3f}, {time_ci[1]:.3f}]")
        print(f"Path length: {np.mean(lengths):.2f} ± {np.std(lengths):.2f}")
        print(f"Smoothness: {np.mean(smoothnesses):.4f} ± {np.std(smoothnesses):.4f}")
        print(f"Clearance: {np.mean(clearances):.2f} ± {np.std(clearances):.2f}")

    stats = {
        'algorithm': algo_name,
        'num_runs': num_runs,
        'success_rate': success_rate,
        'time_mean': float(np.mean(times)),
        'time_std': float(np.std(times)),
        'path_length_mean': float(np.mean(lengths)) if lengths else 0.0,
        'path_length_std': float(np.std(lengths)) if lengths else 0.0,
        'smoothness_mean': float(np.mean(smoothnesses)) if smoothnesses else 0.0,
        'smoothness_std': float(np.std(smoothnesses)) if smoothnesses else 0.0,
        'clearance_mean': float(np.mean(clearances)) if clearances else 0.0,
        'clearance_std': float(np.std(clearances)) if clearances else 0.0
    }

    if save_dir:
        save_path = Path(save_dir) / f'{algo_name}_stats.json'
        with open(save_path, 'w') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print(f"Saved statistics to {save_path}")

    return stats


def main():
    parser = argparse.ArgumentParser(description='RRT* 3D Path Planning')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to config file')
    parser.add_argument('--algo', type=str, choices=['standard', 'improved', 'both'],
                       default='improved', help='Algorithm to use')
    parser.add_argument('--no-viz', action='store_true', help='Disable visualization')
    parser.add_argument('--save-dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--runs', type=int, default=1,
                       help='Number of runs for statistics')
    parser.add_argument('--mode', type=str, choices=['single', 'compare', 'stats'],
                       default='single', help='Run mode')

    args = parser.parse_args()

    save_dir = Path(args.save_dir) / datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results will be saved to: {save_dir}")

    try:
        if args.mode == 'single':
            if args.algo == 'both':
                run_single_planner('standard', args.config, 
                                  visualize=not args.no_viz, save_dir=save_dir)
                run_single_planner('improved', args.config, 
                                  visualize=not args.no_viz, save_dir=save_dir)
            else:
                run_single_planner(args.algo, args.config, 
                                  visualize=not args.no_viz, save_dir=save_dir)
        
        elif args.mode == 'compare':
            run_comparison(args.config, 
                          visualize=not args.no_viz, save_dir=save_dir)
        
        elif args.mode == 'stats':
            if args.algo == 'both':
                run_multiple_times('standard', args.config, 
                                  num_runs=args.runs, save_dir=save_dir)
                run_multiple_times('improved', args.config, 
                                  num_runs=args.runs, save_dir=save_dir)
            else:
                run_multiple_times(args.algo, args.config, 
                                  num_runs=args.runs, save_dir=save_dir)
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

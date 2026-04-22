import argparse
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from src.utils.config_loader import load_config
from src.environments.world import World3D
from src.core.rrt_star import RRTStar
from src.core.improved_rrt_star import ImprovedRRTStar
from src.utils.metrics import path_length, path_smoothness, min_clearance

def run_benchmark(config_path: str, num_runs: int = 30):
    config = load_config(config_path)
    world = World3D.from_yaml(config_path)
    start = config['start']
    goal = config['goal']

    planners = {
        'RRT*': RRTStar,
        'ImprovedRRT*': ImprovedRRTStar
    }

    results = {}
    for name, planner_class in planners.items():
        print(f"\nRunning {name}...")
        planner_results = []
        for i in tqdm(range(num_runs)):
            np.random.seed(i)
            planner = planner_class(start, goal, config['bounds'], world.obstacles, config)
            path = planner.plan()
            if path:
                planner_results.append({
                    'success': True,
                    'time': planner.time_elapsed,
                    'length': path_length(path),
                    'smoothness': path_smoothness(path),
                    'clearance': min_clearance(path, planner.collision_checker)
                })
            else:
                planner_results.append({'success': False})
        results[name] = planner_results

    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--runs', type=int, default=30)
    parser.add_argument('--output', type=str, default='data/results/benchmark.json')
    args = parser.parse_args()

    results = run_benchmark(args.config, args.runs)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 50)
    print("Benchmark Results Summary")
    print("=" * 50)
    for name, res in results.items():
        successes = [r for r in res if r.get('success', False)]
        if successes:
            print(f"\n{name}:")
            print(f"  Success Rate: {len(successes)}/{len(res)} ({100*len(successes)/len(res):.1f}%)")
            print(f"  Avg Time: {np.mean([r['time'] for r in successes]):.3f}s")
            print(f"  Avg Path Length: {np.mean([r['length'] for r in successes]):.2f}")
            print(f"  Avg Smoothness: {np.mean([r['smoothness'] for r in successes]):.4f}")

if __name__ == "__main__":
    main()

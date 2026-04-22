import argparse
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from src.utils.config_loader import load_config
from src.environments.world import World3D
from src.core.rrt_star import RRTStar
from src.core.improved_rrt_star import ImprovedRRTStar
from src.utils.logger import setup_logger
from src.utils.metrics import path_length, path_smoothness, min_clearance, node_utilization

def run_experiment(planner_class, config, world, start, goal, num_runs, seed_offset=0):
    results = []
    for run in tqdm(range(num_runs), desc=planner_class.__name__):
        np.random.seed(run + seed_offset)
        planner = planner_class(start, goal, config['bounds'], world.obstacles, config)
        path = planner.plan()
        if path:
            metrics = {
                'time': planner.time_elapsed,
                'length': path_length(path),
                'smoothness': path_smoothness(path),
                'clearance': min_clearance(path, planner.collision_checker),
                'node_util': node_utilization(planner),
                'success': True
            }
        else:
            metrics = {'success': False}
        results.append(metrics)
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--runs', type=int, default=50)
    parser.add_argument('--output', type=str, default='data/results/ablation.json')
    args = parser.parse_args()

    logger = setup_logger('ablation', 'data/logs/ablation.log')
    config = load_config(args.config)
    world = World3D.from_yaml(args.config)
    start = config['start']
    goal = config['goal']

    variants = {
        'RRT*': RRTStar,
        'ImprovedRRT*': ImprovedRRTStar
    }

    all_results = {}
    for name, cls in variants.items():
        cfg = config.copy()
        if name == 'RRT*':
            cfg['adaptive_step']['enable'] = False
            cfg['multi_strategy']['enable'] = False
        else:
            cfg['adaptive_step']['enable'] = True
            cfg['multi_strategy']['enable'] = True

        logger.info(f"Running {name}...")
        results = run_experiment(cls, cfg, world, start, goal, args.runs, seed_offset=hash(name) % 1000)
        all_results[name] = results

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Results saved to {args.output}")

    for name, res in all_results.items():
        successes = [r for r in res if r['success']]
        if successes:
            times = [r['time'] for r in successes]
            lengths = [r['length'] for r in successes]
            print(f"{name}: success={len(successes)}/{len(res)}, time={np.mean(times):.2f}+-{np.std(times):.2f}, length={np.mean(lengths):.2f}+-{np.std(lengths):.2f}")

if __name__ == "__main__":
    main()

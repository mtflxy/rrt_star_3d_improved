import argparse
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from src.utils.config_loader import load_config
from src.environments.world import World3D
from src.core.rrt_star import RRTStar
from src.core.improved_rrt_star import ImprovedRRTStar
from src.visualization.plot_3d import plot_environment, plot_path, plot_tree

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
    print(f"Time: {planner.time_elapsed:.3f}s")
    if path:
        print(f"Path length: {planner.goal_node.cost:.2f}")
    else:
        print("No path found.")

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    plot_environment(ax, config['bounds'], world.obstacles)
    plot_tree(ax, planner.nodes)
    if path:
        plot_path(ax, path, color='blue', linewidth=2)
    ax.scatter(*start, color='green', s=100, label='Start')
    ax.scatter(*goal, color='orange', s=100, label='Goal')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    plt.title(f"{args.algo.capitalize()} RRT*")
    plt.show()

if __name__ == "__main__":
    main()

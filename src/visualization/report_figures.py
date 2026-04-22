import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import List, Dict
import json

def plot_convergence(cost_history: List[float], save_path: str = None):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(cost_history, linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Best Path Cost')
    ax.set_title('Convergence Curve')
    ax.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_metric_comparison(metrics_dict: Dict, save_path: str = None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    metrics = ['time', 'length', 'smoothness', 'clearance']
    titles = ['Planning Time', 'Path Length', 'Smoothness', 'Min Clearance']

    for ax, metric, title in zip(axes.flat, metrics, titles):
        names = list(metrics_dict.keys())
        values = [metrics_dict[n].get(metric, 0) for n in names]
        colors = plt.cm.Set2(np.linspace(0, 1, len(names)))
        ax.bar(names, values, color=colors)
        ax.set_title(title)
        ax.set_ylabel('Value')
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_box_comparison(results_dict: Dict, metric: str, save_path: str = None):
    fig, ax = plt.subplots(figsize=(10, 6))
    data = []
    labels = []
    for name, results in results_dict.items():
        successes = [r[metric] for r in results if r.get('success', False)]
        if successes:
            data.append(successes)
            labels.append(name)

    if data:
        bp = ax.boxplot(data, labels=labels, patch_artist=True)
        colors = plt.cm.Set2(np.linspace(0, 1, len(data)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f'{metric.capitalize()} Comparison')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def save_results_to_json(results_dict: Dict, save_path: str):
    with open(save_path, 'w') as f:
        json.dump(results_dict, f, indent=2)


if __name__ == "__main__":
    np.random.seed(42)

    cost_history = [100 * np.exp(-0.02 * i) + np.random.randn() * 2 for i in range(100)]
    plot_convergence(cost_history, 'convergence.png')
    print("已保存 convergence.png")

    metrics_dict = {
        'RRT': {'time': 0.5, 'length': 45.2, 'smoothness': 0.8, 'clearance': 3.5},
        'RRT*': {'time': 1.2, 'length': 38.1, 'smoothness': 0.95, 'clearance': 5.2},
        'RRT*-Smart': {'time': 0.8, 'length': 36.5, 'smoothness': 0.98, 'clearance': 6.1},
    }
    plot_metric_comparison(metrics_dict, 'metric_comparison.png')
    print("已保存 metric_comparison.png")

    results_dict = {
        'RRT': [{'success': True, 'time': t} for t in np.random.rand(20)],
        'RRT*': [{'success': True, 'time': t} for t in np.random.rand(20) * 0.8],
        'RRT*-Smart': [{'success': True, 'time': t} for t in np.random.rand(20) * 0.6],
    }
    plot_box_comparison(results_dict, 'time', 'box_comparison.png')
    print("已保存 box_comparison.png")

    save_results_to_json({'test': 'data'}, 'results.json')
    print("已保存 results.json")
    print("\n所有图片已生成！")
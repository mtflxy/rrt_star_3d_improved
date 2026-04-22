import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from typing import List
from src.environments.obstacles import SphereObstacle, BoxObstacle, CylinderObstacle
from src.core.node import Node

def plot_environment(ax, bounds, obstacles, alpha=0.3):
    xmin, xmax = bounds[0]
    ymin, ymax = bounds[1]
    zmin, zmax = bounds[2]
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_zlim(zmin, zmax)
    for obs in obstacles:
        if isinstance(obs, SphereObstacle):
            u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
            x = obs.center[0] + obs.radius * np.cos(u) * np.sin(v)
            y = obs.center[1] + obs.radius * np.sin(u) * np.sin(v)
            z = obs.center[2] + obs.radius * np.cos(v)
            ax.plot_surface(x, y, z, color='red', alpha=alpha)
        elif isinstance(obs, BoxObstacle):
            cx, cy, cz = obs.center
            dx, dy, dz = obs.half_extents
            xx = [cx - dx, cx + dx]
            yy = [cy - dy, cy + dy]
            zz = [cz - dz, cz + dz]
            for i in range(2):
                for j in range(2):
                    for k in range(2):
                        pass
            vertices = [
                [cx - dx, cy - dy, cz - dz], [cx + dx, cy - dy, cz - dz],
                [cx + dx, cy + dy, cz - dz], [cx - dx, cy + dy, cz - dz],
                [cx - dx, cy - dy, cz + dz], [cx + dx, cy - dy, cz + dz],
                [cx + dx, cy + dy, cz + dz], [cx - dx, cy + dy, cz + dz]
            ]
            edges = [
                [0, 1], [1, 2], [2, 3], [3, 0],
                [4, 5], [5, 6], [6, 7], [7, 4],
                [0, 4], [1, 5], [2, 6], [3, 7]
            ]
            for edge in edges:
                ax.plot([vertices[edge[0]][0], vertices[edge[1]][0]],
                        [vertices[edge[0]][1], vertices[edge[1]][1]],
                        [vertices[edge[0]][2], vertices[edge[1]][2]], color='red', alpha=alpha)
        elif isinstance(obs, CylinderObstacle):
            z = np.linspace(cz - obs.height / 2, cz + obs.height / 2, 10) if hasattr(obs, 'height') else np.linspace(obs.center[2] - 10, obs.center[2] + 10, 10)
            theta = np.linspace(0, 2 * np.pi, 20)
            theta_grid, z_grid = np.meshgrid(theta, z)
            x_grid = obs.center[0] + obs.radius * np.cos(theta_grid)
            y_grid = obs.center[1] + obs.radius * np.sin(theta_grid)
            ax.plot_surface(x_grid, y_grid, z_grid, color='red', alpha=alpha)

def plot_path(ax, path, color='blue', linewidth=2, label='Path'):
    if path is None or len(path) == 0:
        return
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], path[:, 2], color=color, linewidth=linewidth, label=label)

def plot_tree(ax, nodes: List[Node], color='gray', alpha=0.3, linewidth=0.5):
    for node in nodes:
        if node.parent:
            ax.plot([node.x, node.parent.x], [node.y, node.parent.y], [node.z, node.parent.z],
                    color=color, alpha=alpha, linewidth=linewidth)

def set_axes_equal(ax):
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    x_range = x_limits[1] - x_limits[0]
    y_range = y_limits[1] - y_limits[0]
    z_range = z_limits[1] - z_limits[0]
    max_range = max(x_range, y_range, z_range) / 2.0
    mid_x = (x_limits[0] + x_limits[1]) / 2.0
    mid_y = (y_limits[0] + y_limits[1]) / 2.0
    mid_z = (z_limits[0] + z_limits[1]) / 2.0
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)


if __name__ == "__main__":
    bounds = [[0, 50], [0, 50], [0, 50]]
    obstacles = [
        SphereObstacle(center=[10, 10, 10], radius=4),
        SphereObstacle(center=[40, 40, 40], radius=5),
        SphereObstacle(center=[25, 25, 25], radius=3),
        BoxObstacle(center=[10, 40, 20], half_extents=[4, 3, 3]),
        BoxObstacle(center=[40, 10, 30], half_extents=[3, 4, 3]),
        BoxObstacle(center=[30, 30, 15], half_extents=[5, 5, 2]),
        CylinderObstacle(center=[20, 20, 40], radius=3, height=10),
        CylinderObstacle(center=[35, 35, 10], radius=4, height=8),
        CylinderObstacle(center=[15, 35, 35], radius=3, height=12),
        SphereObstacle(center=[45, 20, 25], radius=3),
        BoxObstacle(center=[25, 10, 45], half_extents=[3, 3, 4]),
    ]

    path = np.array([
        [0, 0, 0], [5, 5, 5], [8, 8, 8], [12, 15, 5], [18, 12, 8],
        [22, 18, 12], [28, 22, 18], [32, 28, 22], [38, 32, 28],
        [42, 38, 35], [45, 42, 40], [48, 45, 45], [50, 50, 50]
    ])

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('RRT* 3D Path Planning')

    plot_environment(ax, bounds, obstacles)
    plot_path(ax, path, color='green', linewidth=3)
    set_axes_equal(ax)

    plt.legend()
    plt.tight_layout()
    plt.savefig('rrt_star_3d.png', dpi=150, bbox_inches='tight')
    print("图片已保存至 rrt_star_3d.png")
    plt.close()
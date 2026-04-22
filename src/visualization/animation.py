import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from typing import List

def create_animation(nodes_history: List, path: List, bounds, save_path: str = None):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    def update(frame):
        ax.clear()
        ax.set_xlim(bounds[0])
        ax.set_ylim(bounds[1])
        ax.set_zlim(bounds[2])

        if frame < len(nodes_history):
            current_nodes = nodes_history[frame]
            for node in current_nodes:
                if node.parent:
                    ax.plot([node.x, node.parent.x], [node.y, node.parent.y], [node.z, node.parent.z],
                            color='gray', alpha=0.3, linewidth=0.5)
            ax.scatter([n.x for n in current_nodes], [n.y for n in current_nodes], [n.z for n in current_nodes],
                      color='blue', s=5, alpha=0.5)

        if path is not None and len(path) > 0:
            path_arr = np.array(path)
            ax.plot(path_arr[:, 0], path_arr[:, 1], path_arr[:, 2], color='green', linewidth=2)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        return []

    ani = FuncAnimation(fig, update, frames=len(nodes_history) + 10, interval=50, repeat=False)

    if save_path:
        ani.save(save_path, writer='pillow', fps=20)
    plt.show()


if __name__ == "__main__":
    class Node:
        def __init__(self, x, y, z, parent=None):
            self.x = x
            self.y = y
            self.z = z
            self.parent = parent

    np.random.seed(42)
    bounds = [[0, 50], [0, 50], [0, 50]]

    nodes_history = []
    nodes = []
    start = Node(0, 0, 0)
    nodes.append(start)
    nodes_history.append(nodes.copy())

    for i in range(1, 50):
        if i % 10 == 0:
            new_node = Node(np.random.rand() * 50, np.random.rand() * 50, np.random.rand() * 50, nodes[np.random.randint(0, len(nodes))])
        else:
            parent = nodes[np.random.randint(0, len(nodes))]
            new_node = Node(
                parent.x + np.random.randn() * 3,
                parent.y + np.random.randn() * 3,
                parent.z + np.random.randn() * 3,
                parent
            )
        new_node.x = np.clip(new_node.x, 0, 50)
        new_node.y = np.clip(new_node.y, 0, 50)
        new_node.z = np.clip(new_node.z, 0, 50)
        nodes.append(new_node)
        if i % 5 == 0:
            nodes_history.append(nodes.copy())

    path = np.array([[n.x, n.y, n.z] for n in nodes[::5]])

    print("正在生成动画...")
    create_animation(nodes_history, path, bounds, 'rrt_star_animation.gif')
    print("动画已保存至 rrt_star_animation.gif")
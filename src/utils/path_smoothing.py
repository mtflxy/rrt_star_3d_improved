import numpy as np
from scipy.interpolate import splprep, splev
from src.core.collision import CollisionChecker

def shortcut_smoothing(path, collision_checker, max_iter=100):
    if path is None or len(path) < 3:
        return path
    path = [np.array(p) for p in path]
    for _ in range(max_iter):
        i, j = np.random.randint(0, len(path)), np.random.randint(0, len(path))
        if i == j:
            continue
        if j < i:
            i, j = j, i
        if collision_checker.is_segment_free(path[i], path[j]):
            path = path[:i + 1] + path[j:]
    return path

def bspline_smoothing(path, num_points=100, s=1.0):
    if len(path) < 4:
        return path
    path = np.array(path)
    tck, u = splprep(path.T, s=s, k=min(3, len(path) - 1))
    u_new = np.linspace(0, 1, num_points)
    smooth = np.array(splev(u_new, tck)).T
    return [smooth[i] for i in range(len(smooth))]

import numpy as np
import yaml
from typing import List, Union
from src.environments.obstacles import SphereObstacle, BoxObstacle, CylinderObstacle

class World3D:
    def __init__(self, bounds: list, obstacles: List[Union[SphereObstacle, BoxObstacle, CylinderObstacle]]):
        self.bounds = np.array(bounds)
        self.obstacles = obstacles

    @classmethod
    def from_yaml(cls, path: str):
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        bounds = config['bounds']
        obstacles = []
        for obs_dict in config.get('obstacles', []):
            obs_type = obs_dict['type']
            if obs_type == 'sphere':
                obstacles.append(SphereObstacle(obs_dict['center'], obs_dict['radius']))
            elif obs_type == 'box':
                obstacles.append(BoxObstacle(obs_dict['center'], obs_dict['half_extents']))
            elif obs_type == 'cylinder':
                axis = obs_dict.get('axis', 'z')
                obstacles.append(CylinderObstacle(obs_dict['center'], obs_dict['radius'], obs_dict['height'], axis))
            else:
                raise ValueError(f"Unknown obstacle type: {obs_type}")
        return cls(bounds, obstacles)

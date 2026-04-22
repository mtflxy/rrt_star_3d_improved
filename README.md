# RRT* 3D Improved

Enhanced RRT* algorithm for 3D path planning with multi-strategy sampling and adaptive step size.

## Features

- **Multi-strategy Sampling**: Combines goal bias, artificial potential field guidance, and fan-shaped constraint sampling
- **Adaptive Step Size**: Dynamically adjusts step size based on obstacle proximity
- **3D Visualization**: Built-in 3D plotting and animation support
- **Multiple Environments**: Simple, complex, and maze-like 3D environments
- **Path Smoothing**: Shortcut and B-spline smoothing algorithms

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
python main.py --algo improved --config configs/default.yaml
```

## Project Structure

```
rrt_star_3d_improved/
├── configs/              # Environment configuration files
│   ├── default.yaml
│   ├── env_simple.yaml
│   ├── env_complex.yaml
│   └── env_maze.yaml
├── data/
│   ├── logs/            # Runtime logs
│   └── results/          # Experiment results
├── src/
│   ├── core/             # Core algorithm implementations
│   │   ├── node.py
│   │   ├── collision.py
│   │   ├── sampler.py
│   │   ├── rrt_base.py
│   │   ├── rrt_star.py
│   │   └── improved_rrt_star.py
│   ├── environments/      # Environment definitions
│   │   ├── obstacles.py
│   │   └── world.py
│   ├── utils/            # Utility functions
│   │   ├── config_loader.py
│   │   ├── logger.py
│   │   ├── metrics.py
│   │   ├── path_smoothing.py
│   │   └── stats.py
│   ├── visualization/     # Plotting and visualization
│   │   ├── plot_3d.py
│   │   ├── animation.py
│   │   └── report_figures.py
│   └── experiments/       # Experiment scripts
│       ├── run_single.py
│       ├── run_ablation.py
│       ├── run_benchmark.py
│       └── run_dynamic.py
├── tests/
├── main.py
└── requirements.txt
```

## Usage

### Single Run

```bash
python main.py --algo improved --config configs/default.yaml
```

### Run Experiments

```bash
python -m src.experiments.run_benchmark --config configs/default.yaml --runs 30
```

### Ablation Study

```bash
python -m src.experiments.run_ablation --config configs/default.yaml --runs 50
```

## Algorithms

### RRT* (Standard)
Basic RRT* algorithm with goal-biased sampling.

### Improved RRT* (This work)
Enhanced RRT* with:
1. **Multi-strategy Sampling**: Fuses goal biasing, artificial potential field (APF) guidance, and fan-shaped region sampling
2. **Adaptive Step Size**: Adjusts step size based on nearby obstacles to balance exploration and efficiency
3. **Enhanced Rewiring**: Improved tree rewiring for better path optimization

## Environment Configuration

Edit YAML files in `configs/` to customize:
- Bounds (x, y, z ranges)
- Start and goal positions
- Obstacle types: sphere, box, cylinder
- Algorithm parameters

## License

MIT

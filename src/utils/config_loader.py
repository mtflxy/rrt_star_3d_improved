import yaml
from pathlib import Path

def load_config(yaml_path: str) -> dict:
    if not Path(yaml_path).is_absolute():
        base_dir = Path(__file__).parent.parent.parent
        yaml_path = base_dir / yaml_path
    with open(yaml_path, 'r') as f:
        return yaml.safe_load(f)

def merge_configs(default: dict, env: dict) -> dict:
    merged = default.copy()
    merged.update(env)
    return merged

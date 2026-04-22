import numpy as np
from scipy import stats

def mean_confidence_interval(data, confidence=0.95):
    n = len(data)
    if n < 2:
        return np.mean(data), 0.0, 0.0, 0.0
    mean, sem = np.mean(data), stats.sem(data)
    margin = sem * stats.t.ppf((1 + confidence) / 2, n - 1)
    return mean, sem, margin, margin

def compare_algorithms(results_dict):
    comparison = {}
    for name, results in results_dict.items():
        successes = [r for r in results if r.get('success', False)]
        if successes:
            comparison[name] = {
                'success_rate': len(successes) / len(results),
                'avg_time': np.mean([r['time'] for r in successes]),
                'avg_length': np.mean([r.get('length', 0) for r in successes]),
                'avg_smoothness': np.mean([r.get('smoothness', 0) for r in successes]),
            }
    return comparison

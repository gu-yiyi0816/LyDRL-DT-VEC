import argparse
import os
import pickle

import numpy as np


KEY_MAP = {
    'Qlen_vehicles (Mb)': 'Qlen_users (Mb)',
    'Qlen_Edge (Mb)': 'Qlen_uav (Mb)',
    'Energy_vehicles (mW)': 'Energy_users (mW)',
    'Energy_Edge (mW)': 'Energy_uav (mW)',
    'Energy_sys (mW)': 'Energy_sys (mW)',
    'System_cost': 'system_cost',
    'VQlen_local (Mb)': 'VQlen_local (Mb)',
    'VQlen_remote (Mb)': 'VQlen_remote (Mb)',
    'Stability_ratio': 'Stability_ratio',
}


def pick_first_present(raw, keys):
    for key in keys:
        if key in raw:
            return np.asarray(raw[key], dtype=float)
    raise KeyError(f'Missing required key in raw pickle: one of {keys}')


def load_pickle(path):
    with open(path, 'rb') as handle:
        return pickle.load(handle)


def main():
    parser = argparse.ArgumentParser(description='Wrap a single-episode raw result into average_results.pickle format.')
    parser.add_argument('--input', required=True, help='Path to the raw single-episode KPI pickle.')
    parser.add_argument('--output', required=True, help='Path to write average_results.pickle.')
    parser.add_argument('--training-interval', type=int, default=None, help='Optional training interval metadata override.')
    args = parser.parse_args()

    raw = load_pickle(args.input)
    average = {}
    std = {}

    for raw_key, avg_key in KEY_MAP.items():
        if raw_key == 'System_cost':
            value = pick_first_present(raw, ['System_cost', 'system_cost'])
        else:
            if raw_key not in raw:
                raise KeyError(f'Missing required key in raw pickle: {raw_key}')
            value = np.asarray(raw[raw_key], dtype=float)
        average[avg_key] = value
        std[avg_key] = np.zeros_like(value, dtype=float)

    stability = np.asarray(raw['Stability_ratio'], dtype=float).reshape(-1)
    tail_mean = float(np.mean(stability[-100:])) if stability.size > 0 else float('nan')

    wrapped = {
        'average': average,
        'std': std,
        'num_episodes': 1,
        'runtime_stats': {
            'mean': float('nan'),
            'min': float('nan'),
            'max': float('nan'),
            'std': float('nan'),
        },
        'final_stability_ratio': {
            'mean': tail_mean,
            'std': 0.0,
            'values': [tail_mean] if np.isfinite(tail_mean) else [],
        },
        'all_cost_his': [average['system_cost'].reshape(-1)],
        'all_test_cost_his': [],
        'training_interval': args.training_interval,
        'experiment_duration': 0.0,
    }

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.output, 'wb') as handle:
        pickle.dump(wrapped, handle)

    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()

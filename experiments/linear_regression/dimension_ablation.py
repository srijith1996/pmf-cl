"""Model-dimension ablation for continual synthetic linear regression."""

import argparse
import csv
import pickle
import sys
import time
from argparse import Namespace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.linear_regression.baseline_comparison import (
    LinearRegressionContinualDataset,
    SimpleLinearBackbone,
    create_model,
    train_model,
)


DEFAULT_DIMENSIONS = [10, 25, 50, 100, 200]
METHODS = ['pmf_cl', 'sgd', 'er', 'der', 'si']
METHOD_NAMES = {
    'pmf_cl': 'PMF-CL', 'sgd': 'SGD', 'er': 'ER', 'der': 'DER', 'si': 'SI',
}
RESULTS_VERSION = 2


def make_args(method, epochs):
    return Namespace(
        lr=0.1,
        optimizer='sgd',
        optim_wd=0,
        optim_mom=0,
        optim_nesterov=False,
        buffer_size=500,
        minibatch_size=32,
        batch_size=32,
        label_perc=1.0,
        nowand=True,
        pmf_rank=None,
        model=method,
        n_epochs=epochs,
        debug_mode=False,
        alpha=0.1,
        c=0.001,
        xi=0.01,
    )


def generate_paired_dimension_family(seed, n_samples, max_dimension, n_tasks, noise_std):
    """Generate maximum-dimensional Gaussian ingredients to slice at each dimension."""
    rng = np.random.default_rng(seed)
    task_size = n_samples // n_tasks
    sample_counts = [task_size] * n_tasks
    sample_counts[-1] += n_samples - task_size * n_tasks
    return {
        'features': rng.standard_normal((n_samples, max_dimension)),
        'task_thetas': rng.standard_normal((n_tasks, max_dimension, 1)),
        'noise': [noise_std * rng.standard_normal((count, 1)) for count in sample_counts],
        'sample_counts': sample_counts,
    }


def instantiate_tasks(task_family, dimension):
    tasks = []
    offset = 0
    for theta, noise, count in zip(
        task_family['task_thetas'], task_family['noise'], task_family['sample_counts']
    ):
        X_task = task_family['features'][offset:offset + count, :dimension]
        theta_task = theta[:dimension]
        y_task = X_task @ theta_task + noise
        tasks.append((X_task, y_task, X_task, y_task))
        offset += count
    return tasks


def fit_hindsight(tasks):
    X_all = np.vstack([task[0] for task in tasks])
    y_all = np.vstack([task[1] for task in tasks])
    theta_star = np.linalg.lstsq(X_all, y_all, rcond=None)[0]
    return theta_star


def run_method(method, tasks, seed, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    args = make_args(method, epochs)
    dimension = tasks[0][0].shape[1]
    dataset = LinearRegressionContinualDataset(tasks, len(tasks))
    backbone = SimpleLinearBackbone(dimension, n_output=1)
    model = create_model(method, backbone, torch.nn.MSELoss(), args, dataset)
    model.to(torch.device('cpu'))

    start = time.perf_counter()
    for task_id, (X_task, y_task, _, _) in enumerate(tasks):
        dataset.set_task(task_id)
        model.meta_begin_task(dataset)
        train_model(model, X_task, y_task, method, epochs=args.n_epochs)
        model.meta_end_task(dataset)
    elapsed = time.perf_counter() - start
    if method == 'pmf_cl':
        theta = model.theta.detach().cpu().numpy()
    else:
        theta = model.net.linear.weight.detach().cpu().numpy().reshape(-1, 1)
    return theta, elapsed


def run_seed(seed, dimensions, n_samples, n_tasks, noise_std, epochs):
    family = generate_paired_dimension_family(
        seed, n_samples, max(dimensions), n_tasks, noise_std
    )
    results = {}
    for dimension in dimensions:
        tasks = instantiate_tasks(family, dimension)
        theta_star = fit_hindsight(tasks)
        results[dimension] = {}
        print(f'  d={dimension:<4}', end=' ', flush=True)
        for method in METHODS:
            theta, elapsed = run_method(method, tasks, seed, epochs)
            results[dimension][method] = {
                'parameter_mse': float(np.mean((theta - theta_star) ** 2)),
                'wall_clock_seconds': elapsed,
            }
            print(f'{METHOD_NAMES[method]}={elapsed:.2f}s', end=' ', flush=True)
        print()
    return results


def aggregate_results(all_results, dimensions):
    metrics = ('parameter_mse', 'wall_clock_seconds')
    stats = {
        'dimensions': dimensions,
        'methods': {
            method: {metric: {'mean': [], 'std': []} for metric in metrics}
            for method in METHODS
        },
    }
    for method in METHODS:
        for metric in metrics:
            for dimension in dimensions:
                values = [result[dimension][method][metric] for result in all_results]
                stats['methods'][method][metric]['mean'].append(float(np.mean(values)))
                stats['methods'][method][metric]['std'].append(float(np.std(values)))
    return stats


def warm_up_linear_algebra(max_dimension, task_samples):
    """Pay one-time PyTorch SVD/solve initialization outside measured regions."""
    rows = min(task_samples, max_dimension * 2)
    matrix = torch.randn(rows, max_dimension)
    torch.svd(matrix)
    identity = torch.eye(max_dimension)
    torch.linalg.solve(identity, torch.ones(max_dimension, 1))


def write_tables(stats, output_dir):
    rows = []
    for index, dimension in enumerate(stats['dimensions']):
        for method in METHODS:
            rows.append({
                'dimension': dimension,
                'method': METHOD_NAMES[method],
                'parameter_mse_mean': stats['methods'][method]['parameter_mse']['mean'][index],
                'parameter_mse_std': stats['methods'][method]['parameter_mse']['std'][index],
                'wall_clock_seconds_mean': stats['methods'][method]['wall_clock_seconds']['mean'][index],
                'wall_clock_seconds_std': stats['methods'][method]['wall_clock_seconds']['std'][index],
            })

    csv_path = output_dir / 'dimension_ablation_table.csv'
    with open(csv_path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    markdown_path = output_dir / 'dimension_ablation_table.md'
    with open(markdown_path, 'w') as handle:
        config = stats['_config']
        handle.write('# Model-Dimension Ablation\n\n')
        handle.write(
            f'Mean +/- standard deviation over {config["seeds"]} seeds, with '
            f'{config["n_tasks"]} tasks, {config["n_samples"]} total samples, '
            f'Gaussian task parameters, and noise standard deviation {config["noise_std"]}. '
            'Wall-clock time includes each method\'s task processing and end-task updates; '
            'it excludes data generation, hindsight fitting, and metric evaluation. '
            f'Runs used {config["threads"]} CPU threads.\n\n'
        )
        handle.write('| $d$ | Method | Parameter MSE to hindsight | Time (s) |\n')
        handle.write('|---:|:---|---:|---:|\n')
        for row in rows:
            handle.write(
                f'| {row["dimension"]} '
                f'| {row["method"]} '
                f'| {row["parameter_mse_mean"]:.3e} +/- {row["parameter_mse_std"]:.1e} '
                f'| {row["wall_clock_seconds_mean"]:.3f} +/- {row["wall_clock_seconds_std"]:.3f} |\n'
            )
    print(f'Saved: {csv_path}')
    print(f'Saved: {markdown_path}')


def create_plots(stats, output_dir):
    plots_dir = output_dir / 'plots_all_methods'
    plots_dir.mkdir(parents=True, exist_ok=True)
    dimensions = np.asarray(stats['dimensions'])
    plt.rcParams['text.usetex'] = False
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 9

    marker_map = {'pmf_cl': 'o', 'sgd': 's', 'er': '^', 'der': 'd', 'si': 'p'}
    color_map = {
        'pmf_cl': '#E31937', 'sgd': '#0000CD', 'er': '#228B22',
        'der': '#FF8C00', 'si': '#9370DB',
    }

    plt.figure(figsize=(3.5, 2.8))
    for method in METHODS:
        mean = np.asarray(stats['methods'][method]['parameter_mse']['mean'])
        std = np.asarray(stats['methods'][method]['parameter_mse']['std'])
        color = color_map[method]
        plt.plot(
            dimensions, mean, marker=marker_map[method], color=color,
            linewidth=1.5, label=METHOD_NAMES[method],
        )
        plt.fill_between(dimensions, np.maximum(0, mean - std), mean + std, color=color, alpha=0.2)
    plt.yscale('log')
    plt.xlabel(r'Model Dimension $d$')
    plt.ylabel(r'$\frac{1}{d}\Vert\theta_T-\theta^{\star}_{1:T}\Vert_2^2$')
    plt.xticks(dimensions)
    plt.grid(True, which='both', alpha=0.3, linewidth=0.5)
    plt.legend(fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3,
               columnspacing=0.8, handlelength=1.5)
    plt.subplots_adjust(left=0.16, bottom=0.15, right=0.96, top=0.78)
    plt.savefig(plots_dir / 'param_error_vs_dimension.png', dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(3.5, 2.8))
    for method in METHODS:
        mean = np.asarray(stats['methods'][method]['wall_clock_seconds']['mean'])
        std = np.asarray(stats['methods'][method]['wall_clock_seconds']['std'])
        color = color_map[method]
        plt.plot(
            dimensions, mean, marker=marker_map[method], color=color,
            linewidth=1.5, label=METHOD_NAMES[method],
        )
        plt.fill_between(dimensions, np.maximum(0, mean - std), mean + std, color=color, alpha=0.2)
    plt.xlabel(r'Model Dimension $d$')
    plt.ylabel(r'Wall-Clock Time $[\mathrm{s}]$')
    plt.xticks(dimensions)
    plt.grid(True, alpha=0.3, linewidth=0.5)
    plt.legend(fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3,
               columnspacing=0.8, handlelength=1.5)
    plt.subplots_adjust(left=0.16, bottom=0.15, right=0.96, top=0.78)
    plt.savefig(plots_dir / 'time_vs_dimension.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved plots to: {plots_dir}')


def parse_args():
    parser = argparse.ArgumentParser(description='Linear-regression model-dimension ablation.')
    parser.add_argument('--dimensions', type=int, nargs='+', default=DEFAULT_DIMENSIONS)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--seed-start', type=int, default=42)
    parser.add_argument('--n-samples', type=int, default=10000)
    parser.add_argument('--n-tasks', type=int, default=10)
    parser.add_argument('--noise-std', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=10,
                        help='Passes over each task, matching the existing synthetic baseline.')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--output-dir', type=Path,
                        default=REPO_ROOT / 'results' / 'linear_regression' / 'dimension_ablation')
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    dimensions = sorted(set(args.dimensions))
    config = {
        'version': RESULTS_VERSION,
        'dimensions': dimensions,
        'seeds': args.seeds,
        'seed_start': args.seed_start,
        'n_samples': args.n_samples,
        'n_tasks': args.n_tasks,
        'noise_std': args.noise_std,
        'epochs': args.epochs,
        'threads': args.threads,
    }
    stats_path = args.output_dir / 'dimension_ablation_stats.pkl'
    stats = None
    if stats_path.exists() and not args.force:
        with open(stats_path, 'rb') as handle:
            stats = pickle.load(handle)
        if stats.get('_config') != config:
            stats = None

    if stats is None:
        all_results = []
        task_samples = args.n_samples // args.n_tasks
        warm_up_linear_algebra(max(dimensions), task_samples)
        for seed_index, seed in enumerate(range(args.seed_start, args.seed_start + args.seeds)):
            print(f'Seed {seed_index + 1}/{args.seeds} (seed={seed})')
            offset = seed_index % len(dimensions)
            run_order = dimensions[offset:] + dimensions[:offset]
            all_results.append(
                run_seed(
                    seed, run_order, args.n_samples, args.n_tasks,
                    args.noise_std, args.epochs,
                )
            )
        stats = aggregate_results(all_results, dimensions)
        stats['_config'] = config
        stats['_all_results'] = all_results
        with open(stats_path, 'wb') as handle:
            pickle.dump(stats, handle)
        print(f'Saved: {stats_path}')
    else:
        print(f'Loaded: {stats_path}')

    write_tables(stats, args.output_dir)
    create_plots(stats, args.output_dir)


if __name__ == '__main__':
    main()

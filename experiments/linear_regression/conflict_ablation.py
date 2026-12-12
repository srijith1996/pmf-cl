"""Task-conflict ablation for the synthetic continual linear-regression benchmark."""

import argparse
import pickle
import sys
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
    evaluate_current_task_prediction_mse,
    format_method_name,
    train_model,
)


METHODS = ['pmf_cl', 'sgd', 'er', 'der', 'si']
DEFAULT_VARIANCES = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
RESULTS_VERSION = 1


def make_args(model_name):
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
        model=model_name,
        n_epochs=10,
        debug_mode=False,
        alpha=0.1,
        c=0.001,
        xi=0.01,
    )


def generate_paired_task_family(seed, n_samples, n_features, n_tasks):
    """Generate fixed random ingredients that are rescaled across conflict levels."""
    rng = np.random.default_rng(seed)
    task_size = n_samples // n_tasks
    sample_counts = [task_size] * n_tasks
    sample_counts[-1] += n_samples - task_size * n_tasks
    return {
        'theta_base': rng.standard_normal((n_features, 1)),
        'theta_deviations': rng.standard_normal((n_tasks, n_features, 1)),
        'features': [rng.standard_normal((count, n_features)) for count in sample_counts],
        'noise': [0.1 * rng.standard_normal((count, 1)) for count in sample_counts],
    }


def instantiate_tasks(task_family, variance):
    scale = np.sqrt(variance)
    task_thetas = [
        task_family['theta_base'] + scale * deviation
        for deviation in task_family['theta_deviations']
    ]
    tasks_data = []
    for X_task, noise, theta_task in zip(
        task_family['features'], task_family['noise'], task_thetas
    ):
        y_task = X_task @ theta_task + noise
        tasks_data.append((X_task, y_task, X_task, y_task))
    return task_thetas, tasks_data


def mean_pairwise_parameter_distance(task_thetas):
    distances = []
    dimension = task_thetas[0].shape[0]
    for left in range(len(task_thetas)):
        for right in range(left + 1, len(task_thetas)):
            distances.append(np.sum((task_thetas[left] - task_thetas[right]) ** 2) / dimension)
    return float(np.mean(distances))


def regression_forgetting(task_mse_history):
    """Final-minus-best MSE on prior tasks, analogous to classification forgetting."""
    prior_tasks = task_mse_history[:-1]
    if not prior_tasks:
        return 0.0
    return float(np.mean([history[-1] - min(history) for history in prior_tasks]))


def hindsight_cumulative_mse(tasks_data):
    X_all = np.vstack([task[0] for task in tasks_data])
    y_all = np.vstack([task[1] for task in tasks_data])
    theta_star = np.linalg.lstsq(X_all, y_all, rcond=None)[0]
    return float(np.mean((X_all @ theta_star - y_all) ** 2))


def run_method(method, tasks_data, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    args = make_args(method)
    dataset = LinearRegressionContinualDataset(tasks_data, len(tasks_data))
    backbone = SimpleLinearBackbone(tasks_data[0][0].shape[1], n_output=1)
    model = create_model(method, backbone, torch.nn.MSELoss(), args, dataset)
    model.to(torch.device('cpu'))
    task_mse_history = [[] for _ in tasks_data]

    for task_id, (X_task, y_task, _, _) in enumerate(tasks_data):
        dataset.set_task(task_id)
        model.meta_begin_task(dataset)
        train_model(model, X_task, y_task, method, epochs=args.n_epochs)
        model.meta_end_task(dataset)

        for eval_task_id in range(task_id + 1):
            X_eval, y_eval, _, _ = tasks_data[eval_task_id]
            task_mse_history[eval_task_id].append(
                evaluate_current_task_prediction_mse(
                    model, X_eval, y_eval, method, debug=False
                )
            )

    X_all = np.vstack([task[0] for task in tasks_data])
    y_all = np.vstack([task[1] for task in tasks_data])
    final_cumulative_mse = evaluate_current_task_prediction_mse(
        model, X_all, y_all, method, debug=False
    )
    return {
        'final_cumulative_mse': float(final_cumulative_mse),
        'forgetting': regression_forgetting(task_mse_history),
        'task_mse_history': task_mse_history,
    }


def run_seed(seed, variances, n_samples, n_features, n_tasks):
    task_family = generate_paired_task_family(seed, n_samples, n_features, n_tasks)
    seed_results = {}
    for variance in variances:
        print(f'  variance={variance:g}', end=' ', flush=True)
        task_thetas, tasks_data = instantiate_tasks(task_family, variance)
        hindsight_mse = hindsight_cumulative_mse(tasks_data)
        variance_results = {
            'empirical_pairwise_distance': mean_pairwise_parameter_distance(task_thetas),
            'hindsight_cumulative_mse': hindsight_mse,
            'methods': {},
        }
        for method in METHODS:
            print(format_method_name(method), end=' ', flush=True)
            method_result = run_method(method, tasks_data, seed)
            method_result['excess_cumulative_mse'] = max(
                0.0, method_result['final_cumulative_mse'] - hindsight_mse
            )
            variance_results['methods'][method] = method_result
        print()
        seed_results[variance] = variance_results
    return seed_results


def aggregate_results(all_results, variances):
    stats = {
        'variances': variances,
        'empirical_pairwise_distance': {'mean': [], 'std': []},
        'hindsight_cumulative_mse': {'mean': [], 'std': []},
        'methods': {
            method: {
                metric: {'mean': [], 'std': []}
                for metric in ('final_cumulative_mse', 'excess_cumulative_mse', 'forgetting')
            }
            for method in METHODS
        },
    }
    for variance in variances:
        for metric in ('empirical_pairwise_distance', 'hindsight_cumulative_mse'):
            values = [result[variance][metric] for result in all_results]
            stats[metric]['mean'].append(float(np.mean(values)))
            stats[metric]['std'].append(float(np.std(values)))
        for method in METHODS:
            for metric in ('final_cumulative_mse', 'excess_cumulative_mse', 'forgetting'):
                values = [result[variance]['methods'][method][metric] for result in all_results]
                stats['methods'][method][metric]['mean'].append(float(np.mean(values)))
                stats['methods'][method][metric]['std'].append(float(np.std(values)))
    return stats


def plot_metric(stats, metric, ylabel, filename, output_dir, include_hindsight=False, log_y=False):
    marker_map = {'pmf_cl': 'o', 'sgd': 's', 'er': '^', 'der': 'd', 'si': 'p'}
    color_map = {
        'pmf_cl': '#E31937', 'sgd': '#0000CD', 'er': '#228B22',
        'der': '#FF8C00', 'si': '#9370DB',
    }
    variances = np.asarray(stats['variances'])
    plt.figure(figsize=(3.3, 2.5))
    for method in METHODS:
        mean = np.asarray(stats['methods'][method][metric]['mean'])
        std = np.asarray(stats['methods'][method][metric]['std'])
        color = color_map[method]
        plt.plot(
            variances, mean, marker=marker_map[method], color=color,
            linewidth=1.5, label=format_method_name(method),
        )
        plt.fill_between(variances, np.maximum(0, mean - std), mean + std, color=color, alpha=0.2)
    if include_hindsight:
        mean = np.asarray(stats['hindsight_cumulative_mse']['mean'])
        std = np.asarray(stats['hindsight_cumulative_mse']['std'])
        plt.plot(variances, mean, color='black', linestyle='--', linewidth=1.4, label='Hindsight')
        plt.fill_between(variances, np.maximum(0, mean - std), mean + std, color='black', alpha=0.1)
    plt.xlabel(r'Task-Parameter Variance $\sigma^2$', fontsize=9)
    plt.ylabel(ylabel, fontsize=9)
    positive_variances = variances[variances > 0]
    linear_threshold = positive_variances.min() if positive_variances.size else 1.0
    plt.xscale('symlog', linthresh=linear_threshold, linscale=1.0)
    plt.xticks(variances, [f'{variance:g}' for variance in variances])
    if log_y:
        plt.yscale('log')
    plt.grid(True, which='both', axis='x', alpha=0.35, linewidth=0.5)
    plt.grid(True, which='major', axis='y', alpha=0.3, linewidth=0.5)
    plt.legend(fontsize=7, loc='best')
    plt.subplots_adjust(left=0.17, bottom=0.18, right=0.96, top=0.95)
    plot_path = output_dir / filename
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {plot_path}')


def create_plots(stats, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams['text.usetex'] = False
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 9
    plot_metric(
        stats, 'final_cumulative_mse',
        r'$\frac{1}{N_{1:T}}\sum_{t=1}^{T}\Vert X_t\theta_T-y_t\Vert_2^2$',
        'final_cumulative_pred_vs_variance.png', output_dir, include_hindsight=True,
    )
    plot_metric(
        stats, 'excess_cumulative_mse',
        r'$\mathcal{E}_{1:T}(\theta_T)-\mathcal{E}_{1:T}(\theta^{\star}_{1:T})$',
        'excess_cumulative_pred_vs_variance.png', output_dir, log_y=True,
    )
    plot_metric(
        stats, 'forgetting',
        r'$\frac{1}{T-1}\sum_{t<T}\left(e_{T,t}-\min_{j\geq t}e_{j,t}\right)$',
        'forgetting_vs_variance.png', output_dir,
    )


def parse_args():
    parser = argparse.ArgumentParser(description='Linear-regression task-conflict ablation.')
    parser.add_argument('--variances', type=float, nargs='+', default=DEFAULT_VARIANCES)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--seed-start', type=int, default=42)
    parser.add_argument('--n-samples', type=int, default=10000)
    parser.add_argument('--n-features', type=int, default=50)
    parser.add_argument('--n-tasks', type=int, default=10)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--output-dir', type=Path,
                        default=REPO_ROOT / 'results' / 'linear_regression' / 'conflict_ablation')
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = args.output_dir / 'conflict_ablation_stats.pkl'
    config = {
        'version': RESULTS_VERSION,
        'variances': args.variances,
        'seeds': args.seeds,
        'seed_start': args.seed_start,
        'n_samples': args.n_samples,
        'n_features': args.n_features,
        'n_tasks': args.n_tasks,
    }
    stats = None
    if stats_path.exists() and not args.force:
        with open(stats_path, 'rb') as handle:
            stats = pickle.load(handle)
        if stats.get('_config') != config:
            stats = None

    if stats is None:
        all_results = []
        for seed_index, seed in enumerate(range(args.seed_start, args.seed_start + args.seeds)):
            print(f'Seed {seed_index + 1}/{args.seeds} (seed={seed})')
            all_results.append(
                run_seed(seed, args.variances, args.n_samples, args.n_features, args.n_tasks)
            )
        stats = aggregate_results(all_results, args.variances)
        stats['_config'] = config
        stats['_all_results'] = all_results
        with open(stats_path, 'wb') as handle:
            pickle.dump(stats, handle)
        print(f'Saved: {stats_path}')
    else:
        print(f'Loaded: {stats_path}')

    create_plots(stats, args.output_dir / 'plots')


if __name__ == '__main__':
    main()

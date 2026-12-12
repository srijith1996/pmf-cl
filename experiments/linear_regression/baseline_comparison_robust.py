"""
Compare PMF-CL with continual-learning baselines on synthetic linear regression.
Runs experiments over multiple random seeds and computes mean/std statistics.
Plots robust curves with confidence bands and box/whisker plots for time/memory.
"""

import torch
import numpy as np
from sklearn.linear_model import LinearRegression
import argparse
import sys
import time
from argparse import Namespace
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import os
import pickle
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pmfcl import PmfCl
from pmfcl._mammoth import SI, Der, Er, Sgd
from pmfcl.memory_accounting import (
    MEMORY_ACCOUNTING_VERSION,
    MEMORY_FIELDS,
    assert_pmf_post_saturation_flat,
    bytes_to_mib,
    measure_method_memory,
)

from experiments.linear_regression.baseline_comparison import (
    generate_synthetic_data, LinearRegressionDataset, LinearRegressionContinualDataset,
    SimpleLinearBackbone, create_model, train_model, evaluate_theta_mse,
    evaluate_current_task_prediction_mse, evaluate_accumulated_prediction_mse,
    format_method_name
)

TASK_BOUNDARY_METRIC_VERSION = 1


def run_single_experiment(random_seed, n_samples=10000, n_features=50, n_tasks=10):
    """
    Run a single experiment with a given random seed.
    Returns dictionaries of results for all methods.
    """
    # Set random seeds for reproducibility
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    
    # Generate synthetic data with fixed seed
    X, y_raw, task_params = generate_synthetic_data(
        n_samples=n_samples, n_features=n_features, seed=random_seed
    )
    
    # Create task-specific data: each task has different true parameters
    task_size = n_samples // n_tasks
    tasks_thetas = [np.random.randn(n_features, 1) for _ in range(n_tasks)]
    
    X_list = []
    y_list = []
    
    for task_id in range(n_tasks):
        start_idx = task_id * task_size
        end_idx = (task_id + 1) * task_size if task_id < n_tasks - 1 else n_samples
        X_task = X[start_idx:end_idx]
        y_task = X_task @ tasks_thetas[task_id] + np.random.randn(end_idx - start_idx, 1) * 0.1
        X_list.append(X_task)
        y_list.append(y_task)
    
    X = np.vstack(X_list)
    y = np.vstack(y_list)
    
    # Use first task's theta as reference
    true_theta = tasks_thetas[0]
    
    # Create test set
    test_size = 5000
    X_test = np.random.randn(test_size, n_features)
    y_test = X_test @ true_theta + np.random.randn(test_size, 1) * 0.1
    
    # Task indices
    task_indices = [(i * task_size, (i + 1) * task_size) for i in range(n_tasks - 1)]
    task_indices.append(((n_tasks - 1) * task_size, n_samples))
    
    # Prepare task data for dataset
    tasks_data = []
    for start_idx, end_idx in task_indices:
        X_train = X[start_idx:end_idx]
        y_train = y[start_idx:end_idx]
        tasks_data.append((X_train, y_train, X_test, y_test))
    
    # Create arguments for all models
    base_args = Namespace(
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
        model='placeholder',
        n_epochs=10,
        debug_mode=False,
        alpha=0.1,
        c=0.001,
        xi=0.01,
    )
    
    methods = ['pmf_cl', 'sgd', 'er', 'der', 'si', 'oracle']
    
    # Track results
    param_mse_results = {method: [] for method in methods}
    current_task_pred_results = {method: [] for method in methods}
    accumulated_pred_results = {method: [] for method in methods}
    timings = {method: 0.0 for method in methods}
    memory_usage = {method: {field: 0 for field in MEMORY_FIELDS} for method in methods}
    memory_by_task = {method: [] for method in methods}
    pmf_saturated_by_task = []
    
    for method in methods:
        print(f"  {method.upper()}", end=" ", flush=True)
        
        try:
            # Create benchmark dataset
            dataset = LinearRegressionContinualDataset(tasks_data, n_tasks)
            
            # Create backbone and model
            backbone = SimpleLinearBackbone(n_features, n_output=1)
            loss_fn = torch.nn.MSELoss()
            
            # Create args copy
            args = Namespace(**vars(base_args))
            args.model = method
            
            # Create model
            model = create_model(method, backbone, loss_fn, args, dataset)
            model.to(torch.device('cpu'))
        
            is_oracle = (method == 'oracle')
            
            # START TIMING
            method_start = time.time()
            memory_accounting_time = 0.0
            evaluation_time = 0.0
            
            # Process each task
            for task_id, (start_idx, end_idx) in enumerate(task_indices):
                # For oracle, create a fresh model for each task
                if is_oracle:
                    backbone = SimpleLinearBackbone(n_features, n_output=1)
                    model = create_model(method, backbone, loss_fn, args, dataset)
                    model = model.to(torch.device('cpu'))
                
                # Set current task in dataset
                dataset.set_task(task_id)
                
                # Begin task
                model.meta_begin_task(dataset)
                
                # Get task data
                X_task = X[start_idx:end_idx]
                y_task = y[start_idx:end_idx]
                
                # Train on all methods
                train_model(model, X_task, y_task, method, epochs=10)
                
                # End task
                model.meta_end_task(dataset)
                accounting_start = time.time()
                memory_by_task[method].append(measure_method_memory(model, method, pmf_kind='linear'))
                if method == 'pmf_cl':
                    pmf_saturated_by_task.append(bool(model.rank_saturated))
                memory_accounting_time += time.time() - accounting_start

                # Evaluate the task-boundary model theta_k; exclude diagnostics from timing.
                evaluation_start = time.time()
                X_accum = X[:end_idx]
                y_accum = y[:end_idx]
                param_mse = evaluate_theta_mse(model, X_accum, y_accum, method, debug=False)
                param_mse_results[method].append(param_mse)

                # Metric 2: Current task prediction MSE
                X_task = X[start_idx:end_idx]
                y_task = y[start_idx:end_idx]
                current_task_pred_mse = evaluate_current_task_prediction_mse(
                    model, X_task, y_task, method, debug=False
                )
                current_task_pred_results[method].append(current_task_pred_mse)

                # Metric 3: Accumulated prediction MSE
                accumulated_pred_mse = evaluate_accumulated_prediction_mse(
                    model, X_accum, y_accum, method, debug=False
                )
                accumulated_pred_results[method].append(accumulated_pred_mse)
                evaluation_time += time.time() - evaluation_start

            # STOP TIMING
            method_time = time.time() - method_start - memory_accounting_time - evaluation_time

            timings[method] = method_time
            memory_usage[method] = memory_by_task[method][-1]
            if method == 'pmf_cl' and any(pmf_saturated_by_task):
                saturation_index = pmf_saturated_by_task.index(True)
                assert_pmf_post_saturation_flat(memory_by_task[method][saturation_index:])
            
        except Exception as e:
            print(f" FAILED", end=" ", flush=True)
            raise RuntimeError(f'{method} failed for seed {random_seed}') from e
    
    print()
    return {
        'param_mse': param_mse_results,
        'current_task_pred': current_task_pred_results,
        'accumulated_pred': accumulated_pred_results,
        'timings': timings,
        'memory': memory_usage,
        'memory_by_task': memory_by_task,
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Robust PMF-CL linear-regression comparison.')
    parser.add_argument('--force', action='store_true', help='Ignore cached statistics and rerun experiments.')
    parser.add_argument('--output-dir', type=Path,
                        default=REPO_ROOT / 'results' / 'linear_regression' / 'baseline_comparison',
                        help='Directory for cached statistics and plots.')
    return parser.parse_args()


def main():
    """Run experiments over multiple random seeds and create robust plots."""
    args = parse_args()
    
    print("=" * 100)
    print("ROBUST BASELINE COMPARISON: Running experiments over multiple random seeds")
    print("=" * 100)
    
    # Configuration
    n_seeds = 10
    random_seeds = list(range(42, 42 + n_seeds))  # Seeds 42-51
    n_samples = 10000
    n_features = 50
    n_tasks = 10
    
    methods = ['pmf_cl', 'sgd', 'er', 'der', 'si', 'oracle']
    
    # Check if cached statistics exist
    experiment_dir = args.output_dir
    stats_file = experiment_dir / 'robust_stats.pkl'
    if stats_file.exists() and not args.force:
        print(f"\nLoading cached statistics from: {stats_file}")
        with open(stats_file, 'rb') as f:
            stats = pickle.load(f)
        if (
            stats.get('_memory_accounting_version') != MEMORY_ACCOUNTING_VERSION
            or stats.get('_task_boundary_metric_version') != TASK_BOUNDARY_METRIC_VERSION
        ):
            print('Cached statistics use obsolete accounting or task-boundary metrics; rerunning.')
            stats = None
        else:
            print("Cached statistics loaded successfully!")
    else:
        stats = None

    if stats is None:
        # Storage for results from all seeds
        all_results = []
        
        print(f"\nRunning {n_seeds} experiments with random seeds: {random_seeds}")
        print("-" * 100)
        
        # Run experiments for each seed
        for seed_idx, seed in enumerate(random_seeds):
            print(f"Seed {seed_idx + 1}/{n_seeds} (seed={seed}):", end=" ", flush=True)
            results = run_single_experiment(seed, n_samples, n_features, n_tasks)
            all_results.append(results)
        
        print("\n" + "=" * 100)
        print("Computing statistics over random seeds...")
        print("=" * 100)
        
        # Compute mean and std for each method and metric
        stats = {
            'param_mse': {method: {'mean': [], 'std': []} for method in methods},
            'current_task_pred': {method: {'mean': [], 'std': []} for method in methods},
            'accumulated_pred': {method: {'mean': [], 'std': []} for method in methods},
            'timings': {method: [] for method in methods},
            'memory': {method: {field: [] for field in MEMORY_FIELDS} for method in methods},
            'memory_by_task': {
                method: {field: {'mean': [], 'std': []} for field in MEMORY_FIELDS}
                for method in methods
            },
            '_memory_accounting_version': MEMORY_ACCOUNTING_VERSION,
            '_task_boundary_metric_version': TASK_BOUNDARY_METRIC_VERSION,
        }
        
        # For each task
        n_tasks_executed = len(all_results[0]['param_mse']['pmf_cl'])
        
        for task_id in range(n_tasks_executed):
            for method in methods:
                # Collect values from all seeds for this task
                param_mse_values = [result['param_mse'][method][task_id] if result['param_mse'][method] else np.nan 
                                   for result in all_results]
                current_task_pred_values = [result['current_task_pred'][method][task_id] if result['current_task_pred'][method] else np.nan 
                                           for result in all_results]
                accumulated_pred_values = [result['accumulated_pred'][method][task_id] if result['accumulated_pred'][method] else np.nan 
                                          for result in all_results]
                
                # Filter out NaNs and infs
                param_mse_values = [v for v in param_mse_values if np.isfinite(v)]
                current_task_pred_values = [v for v in current_task_pred_values if np.isfinite(v)]
                accumulated_pred_values = [v for v in accumulated_pred_values if np.isfinite(v)]
                
                # Compute mean and std
                if param_mse_values:
                    stats['param_mse'][method]['mean'].append(np.mean(param_mse_values))
                    stats['param_mse'][method]['std'].append(np.std(param_mse_values))
                if current_task_pred_values:
                    stats['current_task_pred'][method]['mean'].append(np.mean(current_task_pred_values))
                    stats['current_task_pred'][method]['std'].append(np.std(current_task_pred_values))
                if accumulated_pred_values:
                    stats['accumulated_pred'][method]['mean'].append(np.mean(accumulated_pred_values))
                    stats['accumulated_pred'][method]['std'].append(np.std(accumulated_pred_values))
        
        # For timing and memory, collect all values per method
        for method in methods:
            timing_values = [result['timings'][method] for result in all_results if result['timings'][method] > 0]
            stats['timings'][method] = timing_values
            for field in MEMORY_FIELDS:
                stats['memory'][method][field] = [result['memory'][method][field] for result in all_results]
                for task_id in range(n_tasks_executed):
                    values = [result['memory_by_task'][method][task_id][field] for result in all_results]
                    stats['memory_by_task'][method][field]['mean'].append(float(np.mean(values)))
                    stats['memory_by_task'][method][field]['std'].append(float(np.std(values)))
        
        # Save statistics to file
        experiment_dir.mkdir(parents=True, exist_ok=True)
        with open(stats_file, 'wb') as f:
            pickle.dump(stats, f)
    print(f"Statistics saved to: {stats_file}")
    
    # Get number of tasks executed from stats
    n_tasks_executed = len(stats['param_mse']['pmf_cl']['mean'])
    
    # Create plots
    print("\n" + "=" * 100)
    print("Creating robust comparison plots...")
    print("=" * 100)
    
    plots_dir = experiment_dir / 'plots'
    os.makedirs(plots_dir, exist_ok=True)
    
    # Configure matplotlib
    plt.rcParams['text.usetex'] = False
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 9
    plt.rcParams['axes.labelsize'] = 9
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 8
    plt.rcParams['legend.fontsize'] = 8
    plt.rcParams['lines.linewidth'] = 1.5
    plt.rcParams['lines.markersize'] = 5
    
    # Define styles for methods (exclude oracle)
    marker_map = {'pmf_cl': 'o', 'sgd': 's', 'er': '^', 'der': 'd', 'si': 'p', 'oracle': '*'}
    color_map = {'pmf_cl': '#E31937', 'sgd': '#0000CD', 'er': '#228B22', 'der': '#FF8C00', 'si': '#9370DB', 'oracle': '#808080'}
    
    fig_width, fig_height = 3.3, 2.5
    
    # Methods to plot (excluding oracle)
    methods_to_plot = ['pmf_cl', 'sgd', 'er', 'der', 'si']
    
    # Plot 1: Parameter MSE with confidence bands
    plt.figure(figsize=(fig_width, fig_height))
    task_numbers = np.arange(1, n_tasks_executed + 1)
    
    for method in methods_to_plot:
        mean = np.array(stats['param_mse'][method]['mean'])
        std = np.array(stats['param_mse'][method]['std'])
        marker = marker_map.get(method, 'o')
        color = color_map.get(method, None)
        
        # Plot mean line
        plt.plot(task_numbers, mean, marker=marker, label=format_method_name(method), color=color, linewidth=1.5)
        # Plot confidence band (±1 std)
        plt.fill_between(task_numbers, mean - std, mean + std, color=color, alpha=0.2)
    
    plt.xlabel(r'Task Number $k$', fontsize=9)
    plt.ylabel(r'$\frac{1}{d}\Vert\theta_k-\theta^{\star}_{1:k}\Vert_2^2$', fontsize=9)
    plt.legend(fontsize=8, loc='best')
    plt.grid(True, alpha=0.3, linewidth=0.5)
    plt.yscale('log')
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.9)
    
    plot_path = os.path.join(plots_dir, 'param_error.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Parameter error plot saved to: {plot_path}")
    plt.close()
    
    # Plot 2: Current Task Prediction MSE with confidence bands
    plt.figure(figsize=(fig_width, fig_height))
    
    for method in methods_to_plot:
        mean = np.array(stats['current_task_pred'][method]['mean'])
        std = np.array(stats['current_task_pred'][method]['std'])
        marker = marker_map.get(method, 'o')
        color = color_map.get(method, None)
        
        plt.plot(task_numbers, mean, marker=marker, label=format_method_name(method), color=color, linewidth=1.5)
        plt.fill_between(task_numbers, mean - std, mean + std, color=color, alpha=0.2)
    
    plt.xlabel(r'Task Number $k$', fontsize=9)
    plt.ylabel(r'$\frac{1}{n_k}\Vert X_k\theta_k-y_k\Vert_2^2$', fontsize=9)
    plt.legend(fontsize=8, loc='best')
    plt.grid(True, alpha=0.3, linewidth=0.5)
    plt.yscale('log')
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.9)
    
    plot_path = os.path.join(plots_dir, 'task_pred.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Task prediction plot saved to: {plot_path}")
    plt.close()
    
    # Plot 3: Accumulated Prediction MSE with confidence bands
    plt.figure(figsize=(fig_width, fig_height))
    
    for method in methods_to_plot:
        mean = np.array(stats['accumulated_pred'][method]['mean'])
        std = np.array(stats['accumulated_pred'][method]['std'])
        marker = marker_map.get(method, 'o')
        color = color_map.get(method, None)
        
        plt.plot(task_numbers, mean, marker=marker, label=format_method_name(method), color=color, linewidth=1.5)
        plt.fill_between(task_numbers, mean - std, mean + std, color=color, alpha=0.2)
    
    plt.xlabel(r'Task Number $k$', fontsize=9)
    plt.ylabel(r'$\frac{1}{N_{1:k}}\sum_{t=1}^{k}\Vert X_t\theta_k-y_t\Vert_2^2$', fontsize=9)
    plt.legend(fontsize=8, loc='best')
    plt.grid(True, alpha=0.3, linewidth=0.5)
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.9)
    
    plot_path = os.path.join(plots_dir, 'cumulative_pred.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Cumulative prediction plot saved to: {plot_path}")
    plt.close()
    
    # Plot 4: Time Complexity Bar Plot (Mean values)
    plt.figure(figsize=(fig_width, fig_height))
    timing_means = [np.mean(stats['timings'][method]) for method in methods_to_plot]
    formatted_labels = [format_method_name(method) for method in methods_to_plot]
    colors_bar = [color_map.get(method, None) for method in methods_to_plot]
    
    bars = plt.bar(formatted_labels, timing_means, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.2)
    plt.xlabel(r'Method', fontsize=9)
    plt.ylabel(r'Total Execution Time (s)', fontsize=9)
    plt.xticks(fontsize=9)
    plt.yticks(fontsize=9)
    plt.grid(True, alpha=0.3, linewidth=0.5, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}s', ha='center', va='bottom', fontsize=8)
    
    plt.subplots_adjust(left=0.15, bottom=0.20, right=0.95, top=0.9)
    plot_path = os.path.join(plots_dir, 'time.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Time complexity plot saved to: {plot_path}")
    plt.close()
    
    # Plot 5: retained information and actual allocated tensor storage.
    plt.figure(figsize=(fig_width, fig_height))
    retained_means = [bytes_to_mib(np.mean(stats['memory'][method]['retained_cl_state_bytes'])) for method in methods_to_plot]
    live_means = [bytes_to_mib(np.mean(stats['memory'][method]['allocated_live_tensor_bytes'])) for method in methods_to_plot]
    unused_means = [bytes_to_mib(np.mean(stats['memory'][method]['allocated_unused_tensor_bytes'])) for method in methods_to_plot]
    x = np.arange(len(methods_to_plot))
    width = 0.36
    bars = plt.bar(x - width / 2, retained_means, width, color=colors_bar, alpha=0.75,
                   edgecolor='black', linewidth=0.8, label='Retained CL state')
    plt.bar(x + width / 2, live_means, width, color=colors_bar, alpha=0.35,
            edgecolor='black', linewidth=0.8, label='Allocated live tensors')
    plt.bar(x + width / 2, unused_means, width, bottom=live_means, color='white',
            edgecolor='black', linewidth=0.8, hatch='///', label='Allocated unused tensors')
    plt.xlabel(r'Method', fontsize=9)
    plt.ylabel(r'Retained CL State [MiB]', fontsize=9)
    plt.xticks(x, formatted_labels, fontsize=9)
    plt.yticks(fontsize=9)
    plt.grid(True, alpha=0.3, linewidth=0.5, axis='y')
    plt.legend(fontsize=5, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3,
               columnspacing=0.6, handlelength=1.5)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}' if height < 0.01 else f'{height:.3f}',
                ha='center', va='bottom', fontsize=7)
    
    plt.subplots_adjust(left=0.15, bottom=0.20, right=0.95, top=0.82)
    plot_path = os.path.join(plots_dir, 'memory.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Memory complexity plot saved to: {plot_path}")
    plt.close()

    # Paper plot: only information retained and used to mitigate forgetting.
    plt.figure(figsize=(fig_width, fig_height))
    bars = plt.bar(formatted_labels, retained_means, color=colors_bar, alpha=0.75,
                   edgecolor='black', linewidth=0.8)
    plt.xlabel(r'Method', fontsize=9)
    plt.ylabel(r'Retained CL State [MiB]', fontsize=9)
    plt.xticks(fontsize=9)
    plt.yticks(fontsize=9)
    plt.grid(True, alpha=0.3, linewidth=0.5, axis='y')
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.4f}' if height < 0.01 else f'{height:.3f}',
                 ha='center', va='bottom', fontsize=7)
    plt.subplots_adjust(left=0.15, bottom=0.20, right=0.95, top=0.9)
    paper_plot_path = os.path.join(plots_dir, 'memory_retained_cl_state.png')
    plt.savefig(paper_plot_path, dpi=300, bbox_inches='tight')
    print(f"Paper retained CL state plot saved to: {paper_plot_path}")
    plt.close()
    
    print("\n" + "=" * 100)
    print("Summary of Results:")
    print("=" * 100)
    
    print("\nFinal Task Parameter MSE (mean ± 1*std):")
    for method in methods_to_plot:
        if stats['param_mse'][method]['mean']:
            mean_val = stats['param_mse'][method]['mean'][-1]
            std_val = stats['param_mse'][method]['std'][-1]
            print(f"  {format_method_name(method):<10} {mean_val:.6e} ± {std_val:.6e}")
    
    print("\nExecution Time (mean ± std, in seconds):")
    for method in methods_to_plot:
        if stats['timings'][method]:
            mean_val = np.mean(stats['timings'][method])
            std_val = np.std(stats['timings'][method])
            print(f"  {format_method_name(method):<10} {mean_val:.4f} ± {std_val:.4f}")
    
    print("\nFinal retained CL state / allocated live / allocated unused (mean, MiB):")
    for method in methods_to_plot:
        values = [
            bytes_to_mib(np.mean(stats['memory'][method][field]))
            for field in ('retained_cl_state_bytes', 'allocated_live_tensor_bytes', 'allocated_unused_tensor_bytes')
        ]
        print(f"  {format_method_name(method):<10} {values[0]:.6f} / {values[1]:.6f} / {values[2]:.6f}")
    
    print("\n" + "=" * 100)
    print("Done!")
    print("=" * 100)


if __name__ == '__main__':
    main()

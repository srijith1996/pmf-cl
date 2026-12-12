"""
Shared code for the continual linear-regression experiments.

Defines the synthetic data, the Mammoth-compatible dataset and backbone, model
construction, training and evaluation used by the robust comparison and the
ablations. Running this file directly performs a single (unseeded) diagnostic
run comparing PMF-CL with SGD, ER, DER and SI; the paper figures come from
baseline_comparison_robust.py.
"""

import torch
import numpy as np
from sklearn.linear_model import LinearRegression
import sys
import time
from argparse import Namespace
from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pmfcl import PmfCl
from pmfcl._mammoth import SI, Der, Er, Sgd
from pmfcl.memory_accounting import MEMORY_FIELDS, bytes_to_mib, measure_method_memory


def generate_synthetic_data(n_samples=20000, n_features=100, seed=42):
    """Generate synthetic linear regression data."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # True theta
    true_theta = np.random.randn(n_features, 1)
    
    # Generate features
    X = np.random.randn(n_samples, n_features)
    
    # Generate labels: y = X @ theta + noise
    noise = np.random.randn(n_samples, 1) * 0.1
    y = X @ true_theta + noise
    
    return X, y, true_theta


class LinearRegressionDataset(Dataset):
    """Simple linear regression dataset."""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        # Keep y as 2D (n_samples, 1) - never squeeze
        if isinstance(y, np.ndarray):
            self.y = torch.from_numpy(y).float()
        else:
            self.y = torch.FloatTensor(y.numpy()) if hasattr(y, 'numpy') else torch.FloatTensor(y)
        # Ensure y is 2D
        if self.y.dim() == 1:
            self.y = self.y.unsqueeze(1)
        # Ensure dtype is float32  
        self.y = self.y.float()
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        # Return (input, target, not_aug_input) - keep target 2D to match model output (batch_size, 1)
        # and avoid DataLoader dtype casting issues
        return self.X[idx], self.y[idx], self.X[idx]


class LinearRegressionContinualDataset:
    """Simplified continual dataset for linear regression."""
    
    NAME = 'linear-regression'
    SETTING = 'domain-il'
    N_CLASSES_PER_TASK = 1
    N_TASKS = 10
    N_CLASSES = 1
    SIZE = (1,)
    
    def __init__(self, tasks_data, n_tasks):
        """
        Args:
            tasks_data: list of (X_train, y_train, X_test, y_test) tuples for each task
            n_tasks: number of tasks
        """
        self.tasks_data = tasks_data
        self.N_TASKS = n_tasks
        self.n_tasks = n_tasks
        self.train_loaders = []
        self.test_loaders = []
        self.train_loader = None
        self.test_loader = None
        
        # Create loaders for all tasks
        for X_train, y_train, X_test, y_test in tasks_data:
            train_dataset = LinearRegressionDataset(X_train, y_train)
            test_dataset = LinearRegressionDataset(X_test, y_test)
            
            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
            
            self.train_loaders.append(train_loader)
            self.test_loaders.append(test_loader)
        
        # Start with first task loader
        self.current_task_idx = 0
        self._update_current_loader()
        
        # Required attributes for Mammoth compatibility
        self.train_transform = None
        self.test_transform = None
        self.val_loaders = []
    
    def _update_current_loader(self):
        """Update train and test loaders for current task."""
        if self.current_task_idx < len(self.train_loaders):
            self.train_loader = self.train_loaders[self.current_task_idx]
            self.test_loader = self.test_loaders[self.current_task_idx]
    
    def set_task(self, task_idx):
        """Set current task."""
        self.current_task_idx = task_idx
        self._update_current_loader()

    def get_data_loaders(self):
        """Return train and test loaders."""
        return self.train_loader, self.test_loader
    
    def get_offsets(self, task):
        """Get class offsets for task (for classification compatibility)."""
        return 0, 1  # Single output task

    @staticmethod
    def get_transform():
        return None

    @staticmethod
    def get_loss():
        return torch.nn.MSELoss()


class SimpleLinearBackbone(torch.nn.Module):
    """Simple linear backbone with no activation, compatible with Mammoth models."""
    def __init__(self, n_features, n_output=1):
        super().__init__()
        self.linear = torch.nn.Linear(n_features, n_output, bias=False)
    
    def forward(self, x):
        # Handle both single samples and batches
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.linear(x)
    
    def get_params(self):
        """Get parameters for models like EWC that need this method."""
        params = torch.cat([p.view(-1) for p in self.parameters()])
        return params
    
    def set_params(self, new_params):
        """Set parameters for models like MER that need this method."""
        offset = 0
        for p in self.parameters():
            size = p.numel()
            p.data = new_params[offset:offset+size].view(p.shape)
            offset += size
    
    def get_grads(self):
        """Get gradients for models like EWC that need this method."""
        grads = torch.cat([p.grad.view(-1) for p in self.parameters() if p.grad is not None])
        return grads
    
    def set_grads(self, new_grads):
        """Set gradients for models like EWC that need this method."""
        offset = 0
        for p in self.parameters():
            if p.grad is not None:
                size = p.grad.numel()
                p.grad.data = new_grads[offset:offset+size].view(p.grad.shape)
                offset += size


def format_method_name(method):
    """Convert method name to proper format for display."""
    method_name_map = {
        'pmf_cl': 'PMF-CL',
        'sgd': 'SGD',
        'er': 'ER',
        'der': 'DER',
        'si': 'SI',
        'oracle': 'Oracle'
    }
    return method_name_map.get(method, method.upper())


def create_model(model_name, backbone, loss_fn, args, dataset):
    """Create a continual learning model."""
    
    if model_name == 'pmf_cl':
        return PmfCl(backbone, loss_fn, args, None, dataset=dataset)
    elif model_name == 'sgd':
        return Sgd(backbone, loss_fn, args, None, dataset=dataset)
    elif model_name == 'er':
        return Er(backbone, loss_fn, args, None, dataset=dataset)
    elif model_name == 'der':
        return Der(backbone, loss_fn, args, None, dataset=dataset)
    elif model_name == 'si':
        return SI(backbone, loss_fn, args, None, dataset=dataset)
    elif model_name == 'oracle':
        return Sgd(backbone, loss_fn, args, None, dataset=dataset)  # Oracle uses SGD but we'll train it differently
    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_model(model, X_task, y_task, model_name, epochs=1):
    """Train model on a task using the proper observe method."""
    X_tensor = torch.FloatTensor(X_task)
    # For regression: keep labels as (batch_size, 1) to match model output shape
    y_tensor = torch.FloatTensor(y_task)
    if y_tensor.dim() == 1:
        y_tensor = y_tensor.unsqueeze(1)
    
    # All models should use the observe method, which they override
    # Call observe for each sample or batch as the models expect
    model.train()
    
    # Get model device
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device('cpu')
    
    # Move tensors to same device as model
    X_tensor = X_tensor.to(device)
    y_tensor = y_tensor.to(device).float()  # Ensure float type for regression
    
    # Process data in batches through observe
    batch_size = 32 if model_name != 'mer' else 1  # MER requires batch_size=1
    for epoch in range(epochs):
        for i in range(0, len(X_tensor), batch_size):
            X_batch = X_tensor[i:i+batch_size]
            y_batch = y_tensor[i:i+batch_size].float()  # Shape: (batch_size, 1), ensure float
            
            # Call observe - models will handle the regression task
            model.observe(X_batch, y_batch, X_batch)


def evaluate_theta_mse(model, X_accum, y_accum, model_name, debug=False):
    """
    Compute MSE between learned parameters and reference parameters (OLS on accumulated data).
    For neural network models, we extract and compare the learned weights.
    X_accum, y_accum: accumulated data used to compute the reference theta
    """
    # Compute reference theta using OLS on accumulated data
    theta_ref = np.linalg.lstsq(X_accum, y_accum, rcond=None)[0]
    
    with torch.no_grad():
        if model_name == 'pmf_cl':
            # PMF-CL has explicit theta
            if model.theta is None:
                return float('inf')
            theta_learned = model.theta.cpu().numpy()
            # Compare parameters directly
            mse = np.mean((theta_learned - theta_ref) ** 2)
            if debug:
                print(f"      PMF-CL params (first 3): {theta_learned[:3].ravel()}")
                print(f"      Ref params (first 3): {theta_ref[:3].ravel()}")
        else:
            # For neural network models, extract learned weights
            if hasattr(model.net.linear, 'weight'):
                learned_weights = model.net.linear.weight.data.cpu().numpy()
                theta_learned = learned_weights.reshape(-1, 1)
                mse = np.mean((theta_learned - theta_ref) ** 2)
                if debug:
                    print(f"      Model learned weights (first 3): {theta_learned[:3].ravel()}")
                    print(f"      Ref weights (first 3): {theta_ref[:3].ravel()}")
            else:
                return float('inf')
    
    return mse


def evaluate_current_task_prediction_mse(model, X_data, y_data, model_name, debug=False):
    """
    Compute MSE of predictions on X_data using learned model against actual labels y_data.
    This measures how well the current learned model predicts on the actual task data.
    """
    X_data_tensor = torch.FloatTensor(X_data)
    y_data_tensor = torch.FloatTensor(y_data).squeeze()
    
    with torch.no_grad():
        if model_name == 'pmf_cl':
            # PMF-CL has explicit theta
            if model.theta is None:
                return float('inf')
            theta_learned = model.theta.cpu().numpy()
            # Predictions: X @ theta
            y_pred = X_data @ theta_learned
        else:
            # For neural network models
            y_pred = model(X_data_tensor).detach().cpu().numpy()
    
        y_pred = y_pred.squeeze()
        y_data = y_data.squeeze()
        
        if debug:
            print(f"      DEBUG {model_name}: y_pred[:3]={y_pred[:3]}, y_data[:3]={y_data[:3]}")
            print(f"      DEBUG {model_name}: y_pred stats - mean={y_pred.mean():.4f}, std={y_pred.std():.4f}")
            print(f"      DEBUG {model_name}: y_data stats - mean={y_data.mean():.4f}, std={y_data.std():.4f}")
        
        mse = np.mean((y_pred - y_data) ** 2)
    
    return mse


def evaluate_prediction_mse_on_labels(model, X_data, y_data, model_name, debug=False):
    """
    Compute MSE of predictions on X_data using learned model against actual labels y_data.
    This measures how well the current learned model predicts on the actual task data.
    """
    X_data_tensor = torch.FloatTensor(X_data)
    y_data_tensor = torch.FloatTensor(y_data).squeeze()
    
    with torch.no_grad():
        if model_name == 'pmf_cl':
            # PMF-CL has explicit theta
            if model.theta is None:
                return float('inf')
            theta_learned = model.theta.cpu().numpy()
            # Predictions: X @ theta
            y_pred = X_data @ theta_learned
        else:
            # For neural network models
            y_pred = model(X_data_tensor).detach().cpu().numpy()
    
        y_pred = y_pred.squeeze()
        y_data = y_data.squeeze()
        
        if debug:
            print(f"      DEBUG {model_name}: y_pred[:3]={y_pred[:3]}, y_data[:3]={y_data[:3]}")
            print(f"      DEBUG {model_name}: y_pred stats - mean={np.mean(y_pred):.4f}, std={np.std(y_pred):.4f}")
            print(f"      DEBUG {model_name}: y_data stats - mean={np.mean(y_data):.4f}, std={np.std(y_data):.4f}")
        
        mse = np.mean((y_pred - y_data) ** 2)
    
    return mse


def calculate_rehearsal_memory(model, model_name):
    """Return the compact retained CL-state representation in MiB."""
    from pmfcl.memory_accounting import bytes_to_mib, measure_method_memory

    breakdown = measure_method_memory(model, model_name, pmf_kind='linear')
    return bytes_to_mib(breakdown['retained_cl_state_bytes'])


def evaluate_accumulated_prediction_mse(model, X_accum, y_accum, model_name, debug=False):
    """
    Compute MSE of predictions on all accumulated data.
    This measures how well the model generalizes across all tasks seen so far.
    """
    X_accum_tensor = torch.FloatTensor(X_accum)
    y_accum_tensor = torch.FloatTensor(y_accum).squeeze()
    
    with torch.no_grad():
        if model_name == 'pmf_cl':
            # PMF-CL has explicit theta
            if model.theta is None:
                return float('inf')
            theta_learned = model.theta.cpu().numpy()
            # Predictions: X @ theta
            y_pred = X_accum @ theta_learned
        else:
            # For neural network models
            y_pred = model(X_accum_tensor).detach().cpu().numpy()
    
        y_pred = y_pred.squeeze()
        y_accum = y_accum.squeeze()
        
        if debug:
            print(f"      DEBUG {model_name} (accumulated): y_pred[:3]={y_pred[:3]}, y_accum[:3]={y_accum[:3]}")
            print(f"      DEBUG {model_name}: y_pred stats - mean={np.mean(y_pred):.4f}, std={np.std(y_pred):.4f}")
            print(f"      DEBUG {model_name}: y_accum stats - mean={np.mean(y_accum):.4f}, std={np.std(y_accum):.4f}")
        
        mse = np.mean((y_pred - y_accum) ** 2)
    
    return mse


def main():
    print("=" * 100)
    print("BASELINE COMPARISON: PMF-CL vs Other Continual Learning Methods")
    print("=" * 100)
    
    # Configuration
    n_samples = 10000
    n_features = 50
    n_tasks = 10
    task_size = n_samples // n_tasks
    
    print(f"\nDataset Configuration:")
    print(f"  Total samples: {n_samples}")
    print(f"  Features: {n_features}")
    print(f"  Tasks: {n_tasks} (1000 samples each)")
    
    # Generate data with DIFFERENT theta for each task (simulating task shift)
    print(f"\nGenerating synthetic linear regression data with task-specific parameters...")
    X = np.random.randn(n_samples, n_features)
    
    # Generate task-specific thetas - each task has different parameters
    tasks_thetas = [np.random.randn(n_features, 1) for _ in range(n_tasks)]
    
    # Generate y for each task
    y_list = []
    for task_id, (start_idx, end_idx) in enumerate([(i * task_size, (i + 1) * task_size) for i in range(n_tasks - 1)] + [((n_tasks - 1) * task_size, n_samples)]):
        X_task = X[start_idx:end_idx]
        noise = np.random.randn(end_idx - start_idx, 1) * 0.1
        y_task = X_task @ tasks_thetas[task_id] + noise
        y_list.append(y_task)
    
    y = np.vstack(y_list)
    
    # Use first task's theta as reference "global" theta (for evaluation purposes)
    true_theta = tasks_thetas[0]
    
    # Create test set using first task's parameters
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
        # Use global test set for all tasks
        tasks_data.append((X_train, y_train, X_test, y_test))
    
    # Create arguments for all models
    base_args = Namespace(
        lr=0.1,  # Increased learning rate for better convergence
        optimizer='sgd',
        optim_wd=0,
        optim_mom=0,
        optim_nesterov=False,
        buffer_size=500,
        minibatch_size=32,  # For replay-based methods
        batch_size=32,
        label_perc=1.0,
        nowand=True,
        pmf_rank=None,
        model='placeholder',
        n_epochs=10,  # Increased epochs for training
        debug_mode=False,
        # DER parameters
        alpha=0.1,  # DER backward loss weight
        # SI parameters (Synaptic Intelligence) - much smaller regularization for regression
        c=0.001,  # Very small regularization weight to avoid divergence
        xi=0.01,  # Larger regularization parameter to prevent division issues
    )
    
    # Methods to compare (in order of sophistication)
    # SGD: Pure finetuning baseline - shows catastrophic forgetting
    # ER: Experience Replay - naive mitigation via simple replay
    # DER: Dark Experience Replay - replay with backward loss matching
    # SI: Synaptic Intelligence - importance-weighted parameter regularization
    # Oracle: Upper bound - trains independently on each task
    # PMF-CL: Our specialized method - exploits linear structure
    methods = ['pmf_cl', 'sgd', 'er', 'der', 'si', 'oracle']
    
    # Track results: 3 metrics
    # 1. Parameter MSE: comparing learned theta_k to reference theta (OLS on accumulated data)
    # 2. Current task prediction MSE: y_pred vs y_true on current task
    # 3. Accumulated prediction MSE: y_pred vs y_true on all accumulated data
    param_mse_results = {method: [] for method in methods}
    current_task_pred_results = {method: [] for method in methods}
    accumulated_pred_results = {method: [] for method in methods}
    timings = {method: 0.0 for method in methods}
    memory_usage = {method: {field: 0 for field in MEMORY_FIELDS} for method in methods}
    
    for method in methods:
        print(f"\n" + "-" * 100)
        print(f"Testing: {method.upper()}")
        print("-" * 100)
        
        try:
            # Create benchmark dataset
            dataset = LinearRegressionContinualDataset(tasks_data, n_tasks)
            
            # Create backbone and model
            backbone = SimpleLinearBackbone(n_features, n_output=1)
            loss_fn = torch.nn.MSELoss()
            
            # Create args copy
            args = Namespace(**vars(base_args))
            args.model = method
            
            # Create model with proper dataset
            model = create_model(method, backbone, loss_fn, args, dataset)
            model.to(torch.device('cpu'))
        
            # For Oracle, we need special handling (fresh model per task)
            is_oracle = (method == 'oracle')
            
            # START TIMING: Only training operations
            method_start = time.time()
            evaluation_time = 0.0
            
            # Process each task
            for task_id, (start_idx, end_idx) in enumerate(task_indices):
                if task_id % 5 == 0 or task_id == len(task_indices) - 1:
                    print(f"  Processing task {task_id}/{len(task_indices)-1}")
                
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

                # Compute metrics for theta_k at the current task boundary (not timed).
                evaluation_start = time.time()
                debug_flag = (task_id == 0 or task_id == len(task_indices) - 1)
                X_accum = X[:end_idx]
                y_accum = y[:end_idx]
                param_mse = evaluate_theta_mse(model, X_accum, y_accum, method, debug=debug_flag)
                param_mse_results[method].append(param_mse)
                
                # Metric 2: Current task prediction MSE - y_pred vs y_true on current task data
                X_task = X[start_idx:end_idx]
                y_task = y[start_idx:end_idx]
                current_task_pred_mse = evaluate_current_task_prediction_mse(
                    model, X_task, y_task, method, debug=debug_flag
                )
                current_task_pred_results[method].append(current_task_pred_mse)
                
                # Metric 3: Accumulated prediction MSE - y_pred vs y_true on all accumulated data
                accumulated_pred_mse = evaluate_accumulated_prediction_mse(
                    model, X_accum, y_accum, method, debug=False
                )
                accumulated_pred_results[method].append(accumulated_pred_mse)
                
                # Debug: show all metrics
                if task_id % 5 == 0 or task_id == len(task_indices) - 1:
                    print(f"    Task {task_id} - Parameter MSE: {param_mse:.6f}, Current Task Pred MSE: {current_task_pred_mse:.6f}, Accumulated Pred MSE: {accumulated_pred_mse:.6f}")
                evaluation_time += time.time() - evaluation_start

            # STOP TIMING: Training only
            method_time = time.time() - method_start - evaluation_time
            
            memory_breakdown = measure_method_memory(model, method, pmf_kind='linear')
            
            timings[method] = method_time
            memory_usage[method] = memory_breakdown
            print(f"\nTotal time for {method}: {method_time:.2f}s (training only, excluding evaluations)")
            print(
                f"Retained CL state / allocated live / allocated unused for {method}: "
                f"{bytes_to_mib(memory_breakdown['retained_cl_state_bytes']):.6f} / "
                f"{bytes_to_mib(memory_breakdown['allocated_live_tensor_bytes']):.6f} / "
                f"{bytes_to_mib(memory_breakdown['allocated_unused_tensor_bytes']):.6f} MiB"
            )
            print(f"Final Parameter MSE: {param_mse_results[method][-1]:.6f}")
        except Exception as e:
            print(f"  ERROR: Failed to run {method} - {str(e)[:150]}")
            import traceback
            traceback.print_exc()
            print(f"  Skipping {method}...")
            continue
    
    # Create comparison plots
    import os
    plots_dir = REPO_ROOT / 'results' / 'linear_regression' / 'baseline_comparison_single_seed' / 'plots'
    os.makedirs(plots_dir, exist_ok=True)
    
    print(f"\n" + "=" * 100)
    print("Creating comparison plots...")
    print("=" * 100)
    
    # Configure matplotlib for mathtext rendering and ICML two-column format
    plt.rcParams['text.usetex'] = False  # Use mathtext instead (no system LaTeX required)
    plt.rcParams['mathtext.fontset'] = 'stix'  # Use STIX fonts for better math rendering
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 9
    plt.rcParams['axes.labelsize'] = 9
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 8
    plt.rcParams['legend.fontsize'] = 8
    plt.rcParams['lines.linewidth'] = 1.5
    plt.rcParams['lines.markersize'] = 5
    
    # Define marker and color styles for different methods
    marker_map = {'pmf_cl': 'o', 'sgd': 's', 'er': '^', 'der': 'd', 'si': 'p', 'oracle': '*'}
    color_map = {'pmf_cl': '#E31937', 'sgd': '#0000CD', 'er': '#228B22', 'der': '#FF8C00', 'si': '#9370DB', 'oracle': '#808080'}
    
    # ICML two-column figure size (3.4 inches wide for single column, ~2.5 inches tall)
    fig_width = 3.4
    fig_height = 2.5
    
    # Plot 1: Parameter MSE (learned theta vs reference theta from accumulated data)
    plt.figure(figsize=(fig_width, fig_height))
    
    for method in methods:
        if not param_mse_results[method] or method == 'oracle':  # Skip methods that were not tested or oracle
            continue
        mse_values = param_mse_results[method]
        task_numbers = np.arange(1, len(mse_values) + 1)
        marker = marker_map.get(method, 'o')
        color = color_map.get(method, None)
        plt.plot(task_numbers, mse_values, marker=marker, label=method.upper(), color=color)
    
    plt.xlabel(r'Task Number $k$', fontsize=9)
    plt.ylabel(r'$\frac{1}{d}\Vert\theta_k-\theta^{\star}_{1:k}\Vert_2^2$', fontsize=9)
    plt.legend(fontsize=8, loc='best')
    plt.grid(True, alpha=0.3, linewidth=0.5)
    plt.yscale('log')
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.9)
    
    # Save plot
    plot_path_1 = os.path.join(plots_dir, 'param_error.png')
    plt.savefig(plot_path_1, dpi=300, bbox_inches='tight')
    print(f"Parameter MSE plot saved to: {plot_path_1}")
    
    # Plot 2: Current Task Prediction MSE
    plt.figure(figsize=(fig_width, fig_height))
    
    for method in methods:
        if not current_task_pred_results[method] or method == 'oracle':  # Skip methods that were not tested or oracle
            continue
        mse_values = current_task_pred_results[method]
        task_numbers = np.arange(1, len(mse_values) + 1)
        marker = marker_map.get(method, 'o')
        color = color_map.get(method, None)
        plt.plot(task_numbers, mse_values, marker=marker, label=method.upper(), color=color)
    
    plt.xlabel(r'Task Number $k$', fontsize=9)
    plt.ylabel(r'$\frac{1}{n_k}\Vert X_k\theta_k-y_k\Vert_2^2$', fontsize=9)
    plt.legend(fontsize=8, loc='best')
    plt.grid(True, alpha=0.3, linewidth=0.5)
    plt.yscale('log')
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.9)
    
    # Save plot
    plot_path_2 = os.path.join(plots_dir, 'task_pred.png')
    plt.savefig(plot_path_2, dpi=300, bbox_inches='tight')
    print(f"Current task prediction plot saved to: {plot_path_2}")
    
    # Plot 3: Accumulated Prediction MSE
    plt.figure(figsize=(fig_width, fig_height))
    
    for method in methods:
        if not accumulated_pred_results[method] or method == 'oracle':  # Skip methods that were not tested or oracle
            continue
        mse_values = accumulated_pred_results[method]
        task_numbers = np.arange(1, len(mse_values) + 1)
        marker = marker_map.get(method, 'o')
        color = color_map.get(method, None)
        plt.plot(task_numbers, mse_values, marker=marker, label=method.upper(), color=color)
    
    plt.xlabel(r'Task Number $k$', fontsize=9)
    plt.ylabel(r'$\frac{1}{N_{1:k}}\sum_{t=1}^{k}\Vert X_t\theta_k-y_t\Vert_2^2$', fontsize=9)
    plt.legend(fontsize=8, loc='best')
    plt.grid(True, alpha=0.3, linewidth=0.5)
    plt.yscale('log')
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.9)
    
    # Save plot
    plot_path_3 = os.path.join(plots_dir, 'cumulative_pred.png')
    plt.savefig(plot_path_3, dpi=300, bbox_inches='tight')
    print(f"Accumulated prediction plot saved to: {plot_path_3}")
    
    # Plot 4: Time Complexity Bar Chart
    plt.figure(figsize=(fig_width, fig_height))
    methods_with_results = [m for m in methods if param_mse_results[m] and m != 'oracle']
    time_values = [timings[m] for m in methods_with_results]
    colors_bar = [color_map.get(m, None) for m in methods_with_results]
    formatted_methods = [format_method_name(m) for m in methods_with_results]
    
    bars = plt.bar(formatted_methods, time_values, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.2)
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
    plot_path_4 = os.path.join(plots_dir, 'time.png')
    plt.savefig(plot_path_4, dpi=300, bbox_inches='tight')
    print(f"Time complexity plot saved to: {plot_path_4}")
    
    # Plot 5: single-seed memory diagnostic. The robust script produces the paper figure.
    plt.figure(figsize=(fig_width, fig_height))
    retained_values = [bytes_to_mib(memory_usage[m]['retained_cl_state_bytes']) for m in methods_with_results]
    live_values = [bytes_to_mib(memory_usage[m]['allocated_live_tensor_bytes']) for m in methods_with_results]
    unused_values = [bytes_to_mib(memory_usage[m]['allocated_unused_tensor_bytes']) for m in methods_with_results]
    x = np.arange(len(methods_with_results))
    width = 0.36
    bars = plt.bar(x - width / 2, retained_values, width, color=colors_bar, alpha=0.75,
                   edgecolor='black', linewidth=0.8, label='Retained CL state')
    plt.bar(x + width / 2, live_values, width, color=colors_bar, alpha=0.35,
            edgecolor='black', linewidth=0.8, label='Allocated live tensors')
    plt.bar(x + width / 2, unused_values, width, bottom=live_values, color='white',
            edgecolor='black', linewidth=0.8, hatch='///', label='Allocated unused tensors')
    plt.xlabel(r'Method', fontsize=9)
    plt.ylabel(r'Retained CL State [MiB]', fontsize=9)
    plt.xticks(x, formatted_methods, fontsize=9)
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
    plot_path_5 = os.path.join(plots_dir, 'memory_single_seed.png')
    plt.savefig(plot_path_5, dpi=300, bbox_inches='tight')
    print(f"Single-seed memory diagnostic saved to: {plot_path_5}")
    
    # Print summary tables
    print(f"\n" + "=" * 100)
    print("SUMMARY TABLE - PARAMETER MSE (θ_k vs Reference θ on Accumulated Data)")
    print("=" * 100)
    print(f"{'Method':<10} {'Initial MSE':<15} {'Final MSE':<15} {'Time (s)':<12}")
    print("-" * 52)
    for method in methods:
        if not param_mse_results[method]:
            print(f"{method:<10} {'SKIPPED':<15} {'SKIPPED':<15} {'N/A':<12}")
        else:
            initial_mse = param_mse_results[method][0]
            final_mse = param_mse_results[method][-1]
            time_taken = timings[method]
            print(f"{method:<10} {initial_mse:<15.6e} {final_mse:<15.6e} {time_taken:<12.2f}")
    
    print(f"\n" + "=" * 100)
    print("SUMMARY TABLE - PREDICTION MSE (on Current Task)")
    print("=" * 100)
    print(f"{'Method':<10} {'Initial Pred MSE':<20} {'Final Pred MSE':<20}")
    print("-" * 50)
    for method in methods:
        if not current_task_pred_results[method]:
            print(f"{method:<10} {'SKIPPED':<20} {'SKIPPED':<20}")
        else:
            initial_pred_mse = current_task_pred_results[method][0]
            final_pred_mse = current_task_pred_results[method][-1]
            print(f"{method:<10} {initial_pred_mse:<20.6e} {final_pred_mse:<20.6e}")
    
    print(f"\n" + "=" * 100)
    print("SUMMARY TABLE - PREDICTION MSE (on All Accumulated Data)")
    print("=" * 100)
    print(f"{'Method':<10} {'Initial Pred MSE':<20} {'Final Pred MSE':<20}")
    print("-" * 50)
    for method in methods:
        if not accumulated_pred_results[method]:
            print(f"{method:<10} {'SKIPPED':<20} {'SKIPPED':<20}")
        else:
            initial_pred_mse = accumulated_pred_results[method][0]
            final_pred_mse = accumulated_pred_results[method][-1]
            print(f"{method:<10} {initial_pred_mse:<20.6e} {final_pred_mse:<20.6e}")
    
    print(f"\n" + "=" * 100)
    print("SUMMARY TABLE - TIME AND MEMORY COMPLEXITY")
    print("=" * 100)
    print(f"{'Method':<10} {'Time (s)':<12} {'Time/Task (ms)':<18} {'Retained CL State (MiB)':<24}")
    print("-" * 76)
    for method in methods:
        if not param_mse_results[method]:
            print(f"{method:<10} {'SKIPPED':<12} {'N/A':<18} {'N/A':<24}")
        else:
            time_total = timings[method]
            num_tasks = len(param_mse_results[method])
            time_per_task = (time_total / num_tasks) * 1000  # Convert to milliseconds
            retained_mib = bytes_to_mib(memory_usage[method]['retained_cl_state_bytes'])
            print(f"{method:<10} {time_total:<12.2f} {time_per_task:<18.2f} {retained_mib:<24.6f}")
    
    # Efficiency ranking
    print(f"\n" + "=" * 100)
    print("EFFICIENCY RANKING (Lower values = Better)")
    print("=" * 100)
    
    valid_methods_results = [
        (m, timings[m], bytes_to_mib(memory_usage[m]['retained_cl_state_bytes']))
        for m in methods if param_mse_results[m]
    ]
    
    if valid_methods_results:
        # Sort by time
        print("\n--- By Total Time ---")
        sorted_by_time = sorted(valid_methods_results, key=lambda x: x[1])
        for rank, (method, time_val, _) in enumerate(sorted_by_time, 1):
            print(f"{rank}. {method.upper():<10} {time_val:>8.2f} seconds")
        
        # Sort by memory
        print("\n--- By Retained CL State ---")
        sorted_by_memory = sorted(valid_methods_results, key=lambda x: x[2])
        for rank, (method, _, mem_val) in enumerate(sorted_by_memory, 1):
            print(f"{rank}. {method.upper():<10} {mem_val:>10.6f} MiB")
    
    # Find best method
    valid_methods = [m for m in methods if param_mse_results[m]]
    if valid_methods:
        best_method = min(valid_methods, key=lambda m: param_mse_results[m][-1])
        best_mse = param_mse_results[best_method][-1]
        print(f"\nBest final parameter MSE: {best_method.upper()} with {best_mse:.6e}")
    
    plt.show()


if __name__ == '__main__':
    main()

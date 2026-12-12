"""
Baseline comparison for classification on Sequential MNIST.

This mirrors the linear-regression comparison plots on Sequential MNIST. All
methods use the same bias-free linear classifier so parameter error can be
measured against the regularized true hindsight optimum for each observed task
prefix.
"""

import argparse
import copy
import os
import pickle
import sys
import time
from argparse import Namespace
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pmfcl._mammoth import SI, Der, Er, EwcOn, Sgd
from pmfcl.pmf_cl_logistic import PmfClLogistic, assert_zero_sum_gauge, center_softmax_theta
from pmfcl.memory_accounting import (
    MEMORY_ACCOUNTING_VERSION,
    MEMORY_FIELDS,
    assert_pmf_post_saturation_flat,
    bytes_to_mib,
    measure_method_memory,
)


REFERENCE_BUNDLE_CACHE = {}


class SequentialMNISTComparisonDataset:
    """Minimal Sequential MNIST dataset facade for Mammoth baseline models."""

    NAME = 'seq-mnist-comparison'
    SETTING = 'class-il'
    N_CLASSES_PER_TASK = 2
    N_TASKS = 5
    N_CLASSES = 10
    SIZE = (28, 28)

    def __init__(self, args, train_dataset, test_dataset):
        self.args = args
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.n_tasks = self.N_TASKS
        self.train_loaders = []
        self.test_loaders = []
        self.val_loaders = []
        self.train_loader = None
        self.test_loader = None
        self.current_task_idx = 0
        self.train_transform = None
        self.test_transform = None
        self._build_loaders()
        self.set_task(0)

    def _targets(self, dataset):
        targets = dataset.targets
        if isinstance(targets, torch.Tensor):
            return targets.cpu().numpy()
        return np.asarray(targets)

    def _build_loaders(self):
        train_targets = self._targets(self.train_dataset)
        test_targets = self._targets(self.test_dataset)

        for task_id in range(self.N_TASKS):
            start_class, end_class = self.get_offsets(task_id)
            train_idx = np.where((train_targets >= start_class) & (train_targets < end_class))[0]
            test_idx = np.where((test_targets >= start_class) & (test_targets < end_class))[0]

            if self.args.max_train_per_task is not None:
                train_idx = train_idx[:self.args.max_train_per_task]
            if self.args.max_test_per_task is not None:
                test_idx = test_idx[:self.args.max_test_per_task]

            train_subset = MammothTaskSubset(self.train_dataset, train_idx.tolist())
            test_subset = MammothTaskSubset(self.test_dataset, test_idx.tolist())

            generator = torch.Generator().manual_seed(self.args.seed + task_id)
            self.train_loaders.append(DataLoader(
                train_subset,
                batch_size=self.args.batch_size,
                shuffle=True,
                num_workers=self.args.num_workers,
                generator=generator,
            ))
            self.test_loaders.append(DataLoader(
                test_subset,
                batch_size=self.args.batch_size,
                shuffle=False,
                num_workers=self.args.num_workers,
            ))

    def set_task(self, task_idx):
        self.current_task_idx = task_idx
        self.train_loader = self.train_loaders[task_idx]
        self.test_loader = self.test_loaders[task_idx]

    def get_data_loaders(self):
        return self.train_loader, self.test_loader

    def get_offsets(self, task_idx=None):
        task_idx = self.current_task_idx if task_idx is None else task_idx
        start_class = self.N_CLASSES_PER_TASK * task_idx
        return start_class, start_class + self.N_CLASSES_PER_TASK

    @staticmethod
    def get_transform():
        return None

    @staticmethod
    def get_loss():
        return F.cross_entropy

    @staticmethod
    def get_normalization_transform():
        return None


class MammothTaskSubset(Dataset):
    """Task subset that returns Mammoth-style triples."""

    def __init__(self, dataset, indexes):
        self.dataset = dataset
        self.indexes = indexes

    def __len__(self):
        return len(self.indexes)

    def __getitem__(self, item):
        image, label = self.dataset[self.indexes[item]]
        return image, label, image


class LinearMNISTBackbone(torch.nn.Module):
    """Bias-free linear classifier with Mammoth parameter helpers."""

    def __init__(self, input_size=28 * 28, output_size=10):
        super().__init__()
        self.linear = torch.nn.Linear(input_size, output_size, bias=False)

    def forward(self, x):
        return self.linear(x.view(x.size(0), -1))

    def get_params(self):
        return torch.nn.utils.parameters_to_vector(self.parameters())

    def set_params(self, new_params):
        torch.nn.utils.vector_to_parameters(new_params, self.parameters())

    def get_grads(self):
        return torch.cat([p.grad.view(-1) for p in self.parameters()])

    def set_grads(self, new_grads):
        offset = 0
        for parameter in self.parameters():
            size = parameter.numel()
            parameter.grad = new_grads[offset:offset + size].view_as(parameter).clone()
            offset += size


def make_args(cli_args, model_name):
    buffer_size = {
        'er': cli_args.er_buffer_size,
        'der': cli_args.der_buffer_size,
    }.get(model_name) or cli_args.buffer_size
    n_epochs = {
        'er': cli_args.er_epochs,
        'der': cli_args.der_epochs,
        'si': cli_args.si_epochs,
        'ewc_on': cli_args.ewc_epochs,
    }.get(model_name) or cli_args.epochs
    lr = {'si': cli_args.si_lr, 'ewc_on': cli_args.ewc_lr}.get(model_name, cli_args.lr)
    weight_decay = {
        'si': cli_args.si_weight_decay,
        'ewc_on': cli_args.ewc_weight_decay,
    }.get(model_name, cli_args.weight_decay)
    batch_size = cli_args.ewc_batch_size if model_name == 'ewc_on' else cli_args.batch_size
    return Namespace(
        lr=lr,
        optimizer='sgd',
        optim_wd=weight_decay,
        optim_mom=0.0,
        optim_nesterov=False,
        buffer_size=buffer_size,
        minibatch_size=cli_args.minibatch_size,
        batch_size=batch_size,
        label_perc=1.0,
        nowand=True,
        model=model_name,
        n_epochs=n_epochs,
        debug_mode=False,
        alpha=cli_args.der_alpha,
        c=cli_args.si_c,
        xi=cli_args.si_xi,
        e_lambda=cli_args.ewc_lambda,
        gamma=cli_args.ewc_gamma,
        seed=0,
        num_workers=cli_args.num_workers,
        max_train_per_task=cli_args.max_train_per_task,
        max_test_per_task=cli_args.max_test_per_task,
        joint=0,
        custom_task_order=None,
        custom_class_order=None,
        permute_classes=False,
        class_order=None,
        label_perc_by_class=1.0,
        validation=None,
        validation_mode='current',
        noise_rate=0.0,
        pmf_rank=cli_args.pmf_rank,
        pmf_lr=cli_args.pmf_lr,
        pmf_epochs=cli_args.pmf_epochs,
        pmf_l2=cli_args.pmf_l2,
        pmf_alpha=cli_args.pmf_alpha,
    )


def format_method_name(method):
    return {
        'pmf_cl_logistic': 'PMF-CL',
        'sgd': 'SGD',
        'er': 'ER',
        'der': 'DER',
        'si': 'SI',
        'ewc_on': 'Online EWC',
    }.get(method, method.upper())


def create_model(method, args, dataset):
    backbone = LinearMNISTBackbone(28 * 28, dataset.N_CLASSES)
    if method == 'pmf_cl_logistic':
        return PmfClLogistic(backbone, F.cross_entropy, args, None, dataset=dataset)
    if method == 'sgd':
        return Sgd(backbone, F.cross_entropy, args, None, dataset=dataset)
    if method == 'er':
        return Er(backbone, F.cross_entropy, args, None, dataset=dataset)
    if method == 'der':
        return Der(backbone, F.cross_entropy, args, None, dataset=dataset)
    if method == 'si':
        return SI(backbone, F.cross_entropy, args, None, dataset=dataset)
    if method == 'ewc_on':
        return EwcOn(backbone, F.cross_entropy, args, None, dataset=dataset)
    raise ValueError(f'Unknown method: {method}')


def train_on_current_task(model, train_loader, device, epochs, rel_tol=None, min_epochs=1):
    """Train one task, optionally stopping replay once epoch updates converge."""
    model.train()
    previous_epoch_loss = None
    history = []
    for epoch in range(epochs):
        epoch_losses = []
        params_before = None
        if rel_tol is not None:
            params_before = torch.nn.utils.parameters_to_vector(model.net.parameters()).detach().clone()
        for inputs, labels, not_aug_inputs in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            not_aug_inputs = not_aug_inputs.to(device)
            loss = model.meta_observe(inputs, labels, not_aug_inputs, epoch=epoch)
            if loss is not None and np.isfinite(loss):
                epoch_losses.append(float(loss))

        epoch_loss = float(np.mean(epoch_losses)) if epoch_losses else float('nan')
        parameter_relative_change = float('inf')
        loss_relative_change = float('inf')
        if rel_tol is not None:
            params_after = torch.nn.utils.parameters_to_vector(model.net.parameters()).detach()
            parameter_relative_change = (
                torch.linalg.vector_norm(params_after - params_before)
                / max(1.0, torch.linalg.vector_norm(params_before).item())
            ).item()
            if previous_epoch_loss is not None and np.isfinite(epoch_loss):
                loss_relative_change = abs(previous_epoch_loss - epoch_loss) / max(1.0, abs(previous_epoch_loss))
        history.append({
            'epoch': epoch + 1,
            'mean_loss': epoch_loss,
            'parameter_relative_change': parameter_relative_change,
            'loss_relative_change': loss_relative_change,
        })
        if (
            rel_tol is not None
            and epoch + 1 >= min_epochs
            and min(parameter_relative_change, loss_relative_change) <= rel_tol
        ):
            break
        previous_epoch_loss = epoch_loss
    return history


@torch.no_grad()
def evaluate_accuracy(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0

    for inputs, labels, _ in data_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        logits = model(inputs)
        loss_sum += F.cross_entropy(logits, labels, reduction='sum').item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.numel()

    accuracy = correct / total if total > 0 else 0.0
    loss = loss_sum / total if total > 0 else float('nan')
    return accuracy, loss


def calculate_rehearsal_memory(model):
    method = 'der' if hasattr(getattr(model, 'buffer', None), 'logits') else 'er'
    return bytes_to_mib(measure_method_memory(model, method)['retained_cl_state_bytes'])


def calculate_pmf_memory(model):
    return bytes_to_mib(
        measure_method_memory(model, 'pmf_cl_logistic', pmf_kind='logistic')['retained_cl_state_bytes']
    )


def extract_linear_theta(model, method):
    """Return classifier parameters as a (features, classes) tensor."""
    if method == 'pmf_cl_logistic':
        if model.theta is None:
            return None
        return model.theta.detach().cpu()
    return model.net.linear.weight.detach().cpu().t()


def parameter_mse(model, method, theta_reference):
    theta = extract_linear_theta(model, method)
    if theta is None:
        return float('inf')
    theta = center_softmax_theta(theta)
    theta_reference = center_softmax_theta(theta_reference.cpu())
    return torch.mean((theta - theta_reference) ** 2).item()


def regularized_logistic_objective(theta, X, y, l2):
    return F.cross_entropy(X @ theta, y) + 0.5 * l2 * theta.pow(2).sum()


def fit_logistic_optimum(X, y, n_classes, l2, device, name, theta_init=None,
                         max_iter=200, rel_tol=1e-8, grad_tol=1e-5, lr=1.0):
    """Full-batch L-BFGS in the identifiable zero-sum softmax gauge."""
    X = X.to(device=device, dtype=torch.float64)
    y = y.to(device=device)
    if theta_init is None:
        phi = torch.zeros(X.shape[1], n_classes - 1, device=device, dtype=torch.float64, requires_grad=True)
    else:
        theta_centered = center_softmax_theta(theta_init.to(device=device, dtype=torch.float64))
        phi = theta_centered[:, :-1].detach().clone().requires_grad_(True)

    optimizer = torch.optim.LBFGS([phi], lr=lr, max_iter=1, history_size=100, line_search_fn='strong_wolfe')
    previous_loss = None
    rel_change = float('inf')
    grad_rms = float('inf')
    loss_value = float('inf')
    iterations = 0

    def theta_from_phi():
        return torch.cat([phi, -phi.sum(dim=1, keepdim=True)], dim=1)

    def objective():
        theta = theta_from_phi()
        return regularized_logistic_objective(theta, X, y, l2)

    def diagnostic_gradient_rms(theta_value):
        theta_for_grad = theta_value.detach().clone().requires_grad_(True)
        loss = regularized_logistic_objective(theta_for_grad, X, y, l2)
        loss.backward()
        projected_grad = center_softmax_theta(theta_for_grad.grad)
        return projected_grad.norm().item() / (theta_for_grad.numel() ** 0.5)

    for iterations in range(1, max_iter + 1):
        def closure():
            optimizer.zero_grad()
            # Optimize an explicit coordinate chart for the identifiable
            # subspace orthogonal to the all-ones class vector. The
            # rank-deficient class-centering matrix is never inverted.
            loss = objective()
            loss.backward()
            return loss

        optimizer.step(closure)
        loss_value = float(objective().item())
        grad_rms = diagnostic_gradient_rms(theta_from_phi())
        if previous_loss is not None:
            rel_change = abs(previous_loss - loss_value) / max(1.0, abs(previous_loss))
        previous_loss = loss_value
        if rel_change < rel_tol and grad_rms < grad_tol:
            break

    theta_result = center_softmax_theta(theta_from_phi().detach().cpu())
    assert_zero_sum_gauge(theta_result)
    gauge_residual = torch.max(torch.abs(theta_result.mean(dim=1))).item()
    converged = rel_change < rel_tol and grad_rms < grad_tol
    fit_info = {
        'name': name,
        'objective': loss_value,
        'gradient_rms': grad_rms,
        'iterations': iterations,
        'relative_objective_change': rel_change,
        'gauge_residual': gauge_residual,
        'converged': converged,
    }
    if converged:
        print(
            f'    {name} converged: objective={loss_value:.10f}, gradient_rms={grad_rms:.3e}, '
            f'iterations={iterations}, rel_change={rel_change:.3e}, gauge={gauge_residual:.3e}'
        )
    else:
        print(
            f'    WARNING unconverged fit: name={name}, final_objective={loss_value:.10f}, '
            f'gradient_rms={grad_rms:.3e}, relative_objective_change={rel_change:.3e}, '
            f'iterations={iterations}, gauge_residual={gauge_residual:.3e}'
        )
    return theta_result, fit_info


def polish_logistic_optimum_with_adam(X, y, n_classes, l2, device, name, theta_init,
                                      max_iter=2000, rel_tol=1e-8, grad_tol=1e-5, lr=0.01):
    """Deterministic full-batch Adam fallback for L-BFGS edge cases."""
    X = X.to(device=device, dtype=torch.float64)
    y = y.to(device=device)
    theta_centered = center_softmax_theta(theta_init.to(device=device, dtype=torch.float64))
    phi = theta_centered[:, :-1].detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([phi], lr=lr)

    def theta_from_phi():
        return torch.cat([phi, -phi.sum(dim=1, keepdim=True)], dim=1)

    def objective():
        return regularized_logistic_objective(theta_from_phi(), X, y, l2)

    def diagnostic_gradient_rms(theta_value):
        theta_for_grad = theta_value.detach().clone().requires_grad_(True)
        loss = regularized_logistic_objective(theta_for_grad, X, y, l2)
        loss.backward()
        projected_grad = center_softmax_theta(theta_for_grad.grad)
        return projected_grad.norm().item() / (theta_for_grad.numel() ** 0.5)

    previous_loss = None
    rel_change = float('inf')
    grad_rms = float('inf')
    loss_value = float('inf')
    iterations = 0
    for iterations in range(1, max_iter + 1):
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        optimizer.step()

        if iterations == 1 or iterations % 25 == 0:
            loss_value = float(objective().item())
            grad_rms = diagnostic_gradient_rms(theta_from_phi())
            if previous_loss is not None:
                rel_change = abs(previous_loss - loss_value) / max(1.0, abs(previous_loss))
            previous_loss = loss_value
            if rel_change < rel_tol and grad_rms < grad_tol:
                break

    loss_value = float(objective().item())
    grad_rms = diagnostic_gradient_rms(theta_from_phi())
    if previous_loss is not None:
        rel_change = abs(previous_loss - loss_value) / max(1.0, abs(previous_loss))
    theta_result = center_softmax_theta(theta_from_phi().detach().cpu())
    assert_zero_sum_gauge(theta_result)
    gauge_residual = torch.max(torch.abs(theta_result.mean(dim=1))).item()
    converged = rel_change < rel_tol and grad_rms < grad_tol
    fit_info = {
        'name': name,
        'objective': loss_value,
        'gradient_rms': grad_rms,
        'iterations': iterations,
        'relative_objective_change': rel_change,
        'gauge_residual': gauge_residual,
        'converged': converged,
        'optimizer': 'adam_polish',
    }
    if converged:
        print(
            f'    {name} Adam polish converged: objective={loss_value:.10f}, '
            f'gradient_rms={grad_rms:.3e}, iterations={iterations}, '
            f'rel_change={rel_change:.3e}, gauge={gauge_residual:.3e}'
        )
    else:
        print(
            f'    WARNING unconverged Adam polish: name={name}, final_objective={loss_value:.10f}, '
            f'gradient_rms={grad_rms:.3e}, relative_objective_change={rel_change:.3e}, '
            f'iterations={iterations}, gauge_residual={gauge_residual:.3e}'
        )
    return theta_result, fit_info


def collect_task_tensors(dataset):
    task_tensors = []
    for train_loader in dataset.train_loaders:
        xs = []
        ys = []
        for inputs, labels, _ in train_loader:
            xs.append(inputs.view(inputs.size(0), -1).double())
            ys.append(labels.long())
        task_tensors.append((torch.cat(xs, dim=0), torch.cat(ys, dim=0)))
    return task_tensors


def task_curvature_from_svd(X, l2, device):
    _, S_i, V_i = torch.svd(X.to(dtype=torch.float64))
    data_curvature = 0.5 / X.shape[0] * V_i @ torch.diag(S_i ** 2) @ V_i.t()
    return data_curvature.to(device) + l2 * torch.eye(X.shape[1], device=device, dtype=torch.float64)


def solve_qub_prefix(task_curvatures, theta_minima, task_sizes, prefix_k, cli_args, device):
    total_samples = sum(task_sizes[:prefix_k])
    A = None
    b = None
    for task_index in range(prefix_k):
        pmf_alpha = getattr(cli_args, 'pmf_alpha', None)
        if pmf_alpha is None or prefix_k == 1:
            alpha = task_sizes[task_index] / total_samples
        elif task_index == prefix_k - 1:
            alpha = pmf_alpha
        else:
            previous_samples = total_samples - task_sizes[prefix_k - 1]
            alpha = (1.0 - pmf_alpha) * task_sizes[task_index] / previous_samples
        C_t = task_curvatures[task_index].to(device)
        theta_min = center_softmax_theta(theta_minima[task_index].to(device))
        assert_zero_sum_gauge(theta_min)
        A_term = alpha * C_t
        b_term = alpha * C_t @ theta_min
        A = A_term if A is None else A + A_term
        b = b_term if b is None else b + b_term

    eye = torch.eye(A.shape[0], device=device, dtype=A.dtype)
    try:
        theta = torch.linalg.solve(A + 1e-6 * eye, b)
    except RuntimeError:
        theta = torch.linalg.lstsq(A, b).solution
    theta = center_softmax_theta(theta.detach().cpu())
    assert_zero_sum_gauge(theta)
    return theta


def qub_value(theta, theta_min, task_curvature, min_loss):
    theta = center_softmax_theta(theta)
    theta_min = center_softmax_theta(theta_min)
    assert_zero_sum_gauge(theta)
    assert_zero_sum_gauge(theta_min)
    diff = theta - theta_min
    return min_loss + 0.5 * torch.trace(diff.t() @ task_curvature.cpu() @ diff)


def build_reference_solutions(dataset, cli_args, device):
    task_tensors = collect_task_tensors(dataset)
    l2 = float(cli_args.pmf_l2)
    max_iter = int(cli_args.pmf_epochs)
    lbfgs_lr = float(cli_args.pmf_lr)

    theta_minima = []
    task_curvatures = []
    task_sizes = []
    true_loss_at_minima = []
    fit_diagnostics = []
    fit_attempt_diagnostics = []
    for task_id, (X_t, y_t) in enumerate(task_tensors):
        theta_min, fit_info = fit_logistic_optimum(
            X_t, y_t, dataset.N_CLASSES, l2, device,
            f'task {task_id + 1} local optimum', max_iter=max_iter, lr=lbfgs_lr
        )
        fit_attempt_diagnostics.append(fit_info)
        if not fit_info['converged']:
            theta_min, fit_info = polish_logistic_optimum_with_adam(
                X_t, y_t, dataset.N_CLASSES, l2, device,
                f'task {task_id + 1} local optimum Adam polish',
                theta_min, max_iter=max(2000, max_iter * 2)
            )
            fit_info['name'] = f'task {task_id + 1} local optimum'
            fit_info['used_adam_polish'] = True
            fit_attempt_diagnostics.append(fit_info)
        else:
            fit_info['used_adam_polish'] = False
        true_loss_at_min = float(regularized_logistic_objective(theta_min, X_t, y_t, l2).item())
        C_t = task_curvature_from_svd(X_t, l2, device)
        generator = torch.Generator().manual_seed(cli_args.seed_start + task_id)
        for sample_id in range(5):
            perturbation = center_softmax_theta(
                torch.randn(theta_min.shape, generator=generator, dtype=torch.float64)
            ) * 0.05
            theta_probe = center_softmax_theta(theta_min + perturbation)
            probe_loss = float(regularized_logistic_objective(theta_probe, X_t, y_t, l2).item())
            probe_qub = float(qub_value(theta_probe, theta_min, C_t, true_loss_at_min).item())
            gap = probe_qub - probe_loss
            print(
                f'    QUB upper-bound task {task_id + 1} sample {sample_id + 1}: '
                f'true_loss={probe_loss:.10f}, qub={probe_qub:.10f}, gap={gap:.3e}'
            )
            assert gap >= -1e-6
        theta_minima.append(theta_min)
        task_curvatures.append(C_t.cpu())
        task_sizes.append(X_t.shape[0])
        true_loss_at_minima.append(true_loss_at_min)
        fit_diagnostics.append(fit_info)

    true_references = []
    qub_references = []
    theta_init = None
    for prefix_k in range(1, dataset.N_TASKS + 1):
        X_prefix = torch.cat([task_tensors[i][0] for i in range(prefix_k)], dim=0)
        y_prefix = torch.cat([task_tensors[i][1] for i in range(prefix_k)], dim=0)
        theta_true, fit_info = fit_logistic_optimum(
            X_prefix, y_prefix, dataset.N_CLASSES, l2, device,
            f'true hindsight prefix {prefix_k}', theta_init=theta_init, max_iter=min(max_iter, 100),
            lr=lbfgs_lr
        )
        fit_attempt_diagnostics.append(fit_info)
        if not fit_info['converged'] and theta_init is not None:
            print(
                f'    Retrying true hindsight prefix {prefix_k} from zero initialization after '
                'warm-start L-BFGS failed to satisfy the RMS-gradient criterion.'
            )
            theta_true, fit_info = fit_logistic_optimum(
                X_prefix, y_prefix, dataset.N_CLASSES, l2, device,
                f'true hindsight prefix {prefix_k} zero-start fallback',
                theta_init=None, max_iter=max_iter, lr=lbfgs_lr
            )
            fit_info['name'] = f'true hindsight prefix {prefix_k}'
            fit_info['used_zero_start_fallback'] = True
            fit_info['used_adam_polish'] = False
            fit_attempt_diagnostics.append(fit_info)
            if not fit_info['converged']:
                theta_true, fit_info = polish_logistic_optimum_with_adam(
                    X_prefix, y_prefix, dataset.N_CLASSES, l2, device,
                    f'true hindsight prefix {prefix_k} Adam polish',
                    theta_true, max_iter=max(2000, max_iter * 2)
                )
                fit_info['name'] = f'true hindsight prefix {prefix_k}'
                fit_info['used_zero_start_fallback'] = True
                fit_info['used_adam_polish'] = True
                fit_attempt_diagnostics.append(fit_info)
        else:
            fit_info['used_zero_start_fallback'] = False
            fit_info['used_adam_polish'] = False
        theta_init = theta_true
        theta_qub = solve_qub_prefix(task_curvatures, theta_minima, task_sizes, prefix_k, cli_args, device)
        true_references.append(theta_true)
        qub_references.append(theta_qub)
        fit_diagnostics.append(fit_info)
        qub_to_true = torch.mean(
            (center_softmax_theta(theta_qub) - center_softmax_theta(theta_true)) ** 2
        ).item()
        print(f'    offline_qub_to_true_hindsight_mse prefix {prefix_k}: {qub_to_true:.6e}')

    return {
        'true_references': true_references,
        'qub_references': qub_references,
        'theta_minima': theta_minima,
        'task_curvatures': task_curvatures,
        'task_sizes': task_sizes,
        'task_tensors': task_tensors,
        'true_loss_at_minima': true_loss_at_minima,
        'fit_diagnostics': fit_diagnostics,
        'fit_attempt_diagnostics': fit_attempt_diagnostics,
    }


def reference_cache_key(cli_args, device):
    return (
        str(device),
        cli_args.batch_size,
        cli_args.max_train_per_task,
        cli_args.pmf_l2,
        cli_args.pmf_alpha,
        cli_args.pmf_lr,
        cli_args.pmf_epochs,
    )


def empty_qub_diagnostics():
    diagnostics = {}
    for solution_name in ['sequential_pmf', 'offline_qub', 'true_hindsight']:
        diagnostics[solution_name] = {
            'true_task_loss': [],
            'qub_task_value': [],
            'qub_gap': [],
            'scalarized_true_loss': [],
            'scalarized_qub_value': [],
            'scalarized_qub_gap': [],
        }
    return diagnostics


def append_qub_diagnostics(results, solution_name, theta, prefix_k, reference_bundle, pmf_l2):
    theta = center_softmax_theta(theta.detach().cpu().double())
    assert_zero_sum_gauge(theta)
    task_sizes = reference_bundle['task_sizes']
    total_samples = sum(task_sizes[:prefix_k])

    true_task_losses = []
    qub_task_values = []
    qub_gaps = []
    scalarized_true_loss = 0.0
    scalarized_qub_value = 0.0

    for task_index in range(prefix_k):
        X_t, y_t = reference_bundle['task_tensors'][task_index]
        true_loss = float(regularized_logistic_objective(theta, X_t, y_t, pmf_l2).item())
        surrogate_value = float(qub_value(
            theta,
            reference_bundle['theta_minima'][task_index],
            reference_bundle['task_curvatures'][task_index],
            reference_bundle['true_loss_at_minima'][task_index],
        ).item())
        qub_gap = surrogate_value - true_loss
        assert qub_gap >= -1e-6, (
            f'QUB bound failed for {solution_name}, prefix {prefix_k}, task {task_index + 1}: '
            f'gap={qub_gap:.6e}'
        )

        weight = task_sizes[task_index] / total_samples
        scalarized_true_loss += weight * true_loss
        scalarized_qub_value += weight * surrogate_value
        true_task_losses.append(true_loss)
        qub_task_values.append(surrogate_value)
        qub_gaps.append(qub_gap)

    scalarized_qub_gap = scalarized_qub_value - scalarized_true_loss
    assert scalarized_qub_gap >= -1e-6, (
        f'Scalarized QUB bound failed for {solution_name}, prefix {prefix_k}: '
        f'gap={scalarized_qub_gap:.6e}'
    )

    diagnostics = results['qub_diagnostics'][solution_name]
    diagnostics['true_task_loss'].append(true_task_losses)
    diagnostics['qub_task_value'].append(qub_task_values)
    diagnostics['qub_gap'].append(qub_gaps)
    diagnostics['scalarized_true_loss'].append(scalarized_true_loss)
    diagnostics['scalarized_qub_value'].append(scalarized_qub_value)
    diagnostics['scalarized_qub_gap'].append(scalarized_qub_gap)


def run_single_experiment(cli_args, seed, methods=None):
    torch.manual_seed(seed)
    np.random.seed(seed)

    transform = transforms.ToTensor()
    data_root = getattr(cli_args, 'data_root', None) or REPO_ROOT / 'data'
    train_dataset = MNIST(str(data_root), train=True, download=True, transform=transform)
    test_dataset = MNIST(str(data_root), train=False, download=True, transform=transform)

    reference_args = make_args(cli_args, 'reference')
    reference_args.seed = seed
    reference_dataset = SequentialMNISTComparisonDataset(reference_args, train_dataset, test_dataset)
    device = torch.device(cli_args.device)
    cache_key = reference_cache_key(cli_args, device)
    if cache_key not in REFERENCE_BUNDLE_CACHE:
        REFERENCE_BUNDLE_CACHE[cache_key] = build_reference_solutions(reference_dataset, cli_args, device)
    else:
        print('    Reusing cached converged reference and offline-QUB bundle.')
    reference_bundle = REFERENCE_BUNDLE_CACHE[cache_key]
    theta_true_reference = reference_bundle['true_references']
    theta_qub_reference = reference_bundle['qub_references']

    methods = methods or ['pmf_cl_logistic', 'sgd', 'er', 'der', 'si']
    results = {
        'param_error': {method: [] for method in methods},
        'sequential_to_offline_qub_mse': {'pmf_cl_logistic': []},
        'offline_qub_to_true_hindsight_mse': {'pmf_cl_logistic': []},
        'qub_diagnostics': empty_qub_diagnostics(),
        'fit_diagnostics': reference_bundle['fit_diagnostics'],
        'fit_attempt_diagnostics': reference_bundle['fit_attempt_diagnostics'],
        'forgetting': {method: [] for method in methods},
        'current_task_acc': {method: [] for method in methods},
        'accumulated_acc': {method: [] for method in methods},
        'current_task_loss': {method: [] for method in methods},
        'accumulated_loss': {method: [] for method in methods},
        'timings': {method: 0.0 for method in methods},
        'memory': {method: {field: 0 for field in MEMORY_FIELDS} for method in methods},
        'memory_by_task': {method: [] for method in methods},
        'epochs_used': {method: [] for method in methods},
        'training_convergence': {method: [] for method in methods},
    }

    for method in methods:
        print(f'  {format_method_name(method)}', end=' ', flush=True)
        args = make_args(cli_args, method)
        args.seed = seed
        dataset = SequentialMNISTComparisonDataset(args, train_dataset, test_dataset)

        best_acc = np.zeros(dataset.N_TASKS)
        final_model = None
        method_start = time.time()
        memory_accounting_time = 0.0
        pmf_saturated_by_task = []

        for task_id in range(dataset.N_TASKS):
            dataset.set_task(task_id)
            model = create_model(method, args, dataset) if task_id == 0 else final_model
            model.to(device)
            model.meta_begin_task(dataset)
            replay_rel_tol = cli_args.replay_rel_tol if method in {'er', 'der'} else None
            training_history = train_on_current_task(
                model,
                dataset.train_loader,
                device,
                args.n_epochs,
                rel_tol=replay_rel_tol,
                min_epochs=cli_args.replay_min_epochs,
            )
            results['epochs_used'][method].append(len(training_history))
            results['training_convergence'][method].append(training_history)
            model.meta_end_task(dataset)
            final_model = model
            accounting_start = time.time()
            results['memory_by_task'][method].append(
                measure_method_memory(final_model, method, pmf_kind='logistic')
            )
            if method == 'pmf_cl_logistic':
                pmf_saturated_by_task.append(bool(final_model.rank_saturated))
            memory_accounting_time += time.time() - accounting_start
            if method == 'pmf_cl_logistic':
                model_task_info = final_model.current_task_info or final_model.task_data[-1]
                theta_min_model = center_softmax_theta(model_task_info['theta_min'].detach().cpu().double())
                theta_min_reference = center_softmax_theta(reference_bundle['theta_minima'][task_id].double())
                task_min_mse = torch.mean((theta_min_model - theta_min_reference) ** 2).item()
                assert task_min_mse < cli_args.task_min_match_tolerance, (
                    f'PMF-CL task minimizer does not match reference minimizer at task {task_id + 1}: '
                    f'MSE={task_min_mse:.6e}, tolerance={cli_args.task_min_match_tolerance:.6e}'
                )

            task_accs = []
            task_losses = []
            for eval_task_id in range(task_id + 1):
                acc, loss = evaluate_accuracy(final_model, dataset.test_loaders[eval_task_id], device)
                task_accs.append(acc)
                task_losses.append(loss)
                best_acc[eval_task_id] = max(best_acc[eval_task_id], acc)

            current_acc = task_accs[-1]
            current_loss = task_losses[-1]
            accumulated_acc = float(np.mean(task_accs))
            accumulated_loss = float(np.mean(task_losses))
            forgetting = 0.0 if task_id == 0 else float(np.mean(best_acc[:task_id] - np.array(task_accs[:task_id])))

            results['param_error'][method].append(parameter_mse(final_model, method, theta_true_reference[task_id]))
            if method == 'pmf_cl_logistic':
                theta_model = center_softmax_theta(final_model.theta.detach().cpu().double())
                theta_qub = center_softmax_theta(theta_qub_reference[task_id].double())
                theta_true = center_softmax_theta(theta_true_reference[task_id].double())
                assert_zero_sum_gauge(theta_model)
                assert_zero_sum_gauge(theta_qub)
                sequential_to_qub = torch.mean((theta_model - theta_qub) ** 2).item()
                qub_to_true = torch.mean((theta_qub - theta_true) ** 2).item()
                qub_match_tolerance = cli_args.qub_match_tolerance
                assert sequential_to_qub < qub_match_tolerance, (
                    f'PMF-CL recursion does not match the offline QUB solution at '
                    f'prefix {task_id + 1}: MSE={sequential_to_qub:.6e}, '
                    f'tolerance={qub_match_tolerance:.6e}'
                )
                results['sequential_to_offline_qub_mse']['pmf_cl_logistic'].append(sequential_to_qub)
                results['offline_qub_to_true_hindsight_mse']['pmf_cl_logistic'].append(qub_to_true)
                append_qub_diagnostics(results, 'sequential_pmf', theta_model, task_id + 1, reference_bundle, cli_args.pmf_l2)
                append_qub_diagnostics(results, 'offline_qub', theta_qub, task_id + 1, reference_bundle, cli_args.pmf_l2)
                append_qub_diagnostics(results, 'true_hindsight', theta_true, task_id + 1, reference_bundle, cli_args.pmf_l2)
                print(
                    f'\n    prefix {task_id + 1}: sequential_to_offline_qub_mse={sequential_to_qub:.6e}, '
                    f'offline_qub_to_true_hindsight_mse={qub_to_true:.6e}',
                    end=' ',
                    flush=True,
                )
            results['current_task_acc'][method].append(current_acc)
            results['accumulated_acc'][method].append(accumulated_acc)
            results['current_task_loss'][method].append(current_loss)
            results['accumulated_loss'][method].append(accumulated_loss)
            results['forgetting'][method].append(forgetting)

        results['timings'][method] = time.time() - method_start - memory_accounting_time
        results['memory'][method] = results['memory_by_task'][method][-1]
        if method == 'pmf_cl_logistic' and any(pmf_saturated_by_task):
            saturation_index = pmf_saturated_by_task.index(True)
            assert_pmf_post_saturation_flat(results['memory_by_task'][method][saturation_index:])

    print()
    return results


def aggregate_results(all_results, methods):
    stats = {
        'param_error': {method: {'mean': [], 'std': []} for method in methods},
        'sequential_to_offline_qub_mse': {'pmf_cl_logistic': {'mean': [], 'std': []}},
        'offline_qub_to_true_hindsight_mse': {'pmf_cl_logistic': {'mean': [], 'std': []}},
        'qub_diagnostics': empty_qub_diagnostics(),
        'fit_diagnostics': [result['fit_diagnostics'] for result in all_results],
        'fit_attempt_diagnostics': [result['fit_attempt_diagnostics'] for result in all_results],
        'forgetting': {method: {'mean': [], 'std': []} for method in methods},
        'current_task_acc': {method: {'mean': [], 'std': []} for method in methods},
        'accumulated_acc': {method: {'mean': [], 'std': []} for method in methods},
        'current_task_loss': {method: {'mean': [], 'std': []} for method in methods},
        'accumulated_loss': {method: {'mean': [], 'std': []} for method in methods},
        'timings': {method: [] for method in methods},
        'memory': {method: {field: [] for field in MEMORY_FIELDS} for method in methods},
        'memory_by_task': {
            method: {field: {'mean': [], 'std': []} for field in MEMORY_FIELDS}
            for method in methods
        },
        'epochs_used': {method: {'mean': [], 'std': []} for method in methods},
    }

    n_tasks = len(all_results[0]['forgetting'][methods[0]])
    for task_id in range(n_tasks):
        for metric in ['param_error', 'forgetting', 'current_task_acc', 'accumulated_acc', 'current_task_loss', 'accumulated_loss']:
            for method in methods:
                values = [result[metric][method][task_id] for result in all_results]
                values = [value for value in values if np.isfinite(value)]
                stats[metric][method]['mean'].append(float(np.mean(values)))
                stats[metric][method]['std'].append(float(np.std(values)))
        for metric in ['sequential_to_offline_qub_mse', 'offline_qub_to_true_hindsight_mse']:
            values = [result[metric]['pmf_cl_logistic'][task_id] for result in all_results]
            stats[metric]['pmf_cl_logistic']['mean'].append(float(np.mean(values)))
            stats[metric]['pmf_cl_logistic']['std'].append(float(np.std(values)))
        for solution_name in ['sequential_pmf', 'offline_qub', 'true_hindsight']:
            for metric in ['scalarized_true_loss', 'scalarized_qub_value', 'scalarized_qub_gap']:
                values = [
                    result['qub_diagnostics'][solution_name][metric][task_id]
                    for result in all_results
                ]
                stats['qub_diagnostics'][solution_name][metric].append({
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                })
            for metric in ['true_task_loss', 'qub_task_value', 'qub_gap']:
                values = [
                    result['qub_diagnostics'][solution_name][metric][task_id]
                    for result in all_results
                ]
                by_task = []
                for inner_task_id in range(task_id + 1):
                    task_values = [prefix_values[inner_task_id] for prefix_values in values]
                    by_task.append({
                        'mean': float(np.mean(task_values)),
                        'std': float(np.std(task_values)),
                    })
                stats['qub_diagnostics'][solution_name][metric].append(by_task)

    for method in methods:
        stats['timings'][method] = [result['timings'][method] for result in all_results]
        for field in MEMORY_FIELDS:
            stats['memory'][method][field] = [result['memory'][method][field] for result in all_results]
            for task_id in range(n_tasks):
                values = [result['memory_by_task'][method][task_id][field] for result in all_results]
                stats['memory_by_task'][method][field]['mean'].append(float(np.mean(values)))
                stats['memory_by_task'][method][field]['std'].append(float(np.std(values)))
        for task_id in range(n_tasks):
            values = [result['epochs_used'][method][task_id] for result in all_results]
            stats['epochs_used'][method]['mean'].append(float(np.mean(values)))
            stats['epochs_used'][method]['std'].append(float(np.std(values)))

    return stats


def cache_config(cli_args):
    return {
        'seeds': cli_args.seeds,
        'seed_start': cli_args.seed_start,
        'epochs': cli_args.epochs,
        'er_epochs': cli_args.er_epochs,
        'der_epochs': cli_args.der_epochs,
        'si_epochs': cli_args.si_epochs,
        'batch_size': cli_args.batch_size,
        'buffer_size': cli_args.buffer_size,
        'er_buffer_size': cli_args.er_buffer_size,
        'der_buffer_size': cli_args.der_buffer_size,
        'replay_rel_tol': cli_args.replay_rel_tol,
        'replay_min_epochs': cli_args.replay_min_epochs,
        'minibatch_size': cli_args.minibatch_size,
        'lr': cli_args.lr,
        'weight_decay': cli_args.weight_decay,
        'der_alpha': cli_args.der_alpha,
        'si_c': cli_args.si_c,
        'si_xi': cli_args.si_xi,
        'si_lr': cli_args.si_lr,
        'si_weight_decay': cli_args.si_weight_decay,
        'pmf_rank': cli_args.pmf_rank,
        'pmf_lr': cli_args.pmf_lr,
        'pmf_epochs': cli_args.pmf_epochs,
        'pmf_l2': cli_args.pmf_l2,
        'pmf_alpha': cli_args.pmf_alpha,
        'qub_match_tolerance': cli_args.qub_match_tolerance,
        'task_min_match_tolerance': cli_args.task_min_match_tolerance,
        'pmf_logistic_correction_version': 4,
        'memory_accounting_version': MEMORY_ACCOUNTING_VERSION,
        'max_train_per_task': cli_args.max_train_per_task,
        'max_test_per_task': cli_args.max_test_per_task,
    }


def cache_configs_match(cached, requested):
    """Accept pre-budget-control caches when all new overrides use defaults."""
    if cached is None:
        return False
    normalized = dict(cached)
    for key in ('er_epochs', 'der_epochs', 'er_buffer_size', 'der_buffer_size'):
        normalized.setdefault(key, None)
    normalized.setdefault('si_epochs', None)
    normalized.setdefault('si_lr', 0.03)
    normalized.setdefault('si_weight_decay', 1e-4)
    normalized.setdefault('replay_rel_tol', None)
    normalized.setdefault('replay_min_epochs', 1)
    return normalized == requested


def non_si_cache_configs_match(cached, requested):
    """Check whether a cached run can safely have only its SI records refreshed."""
    if cached is None:
        return False
    normalized = dict(cached)
    for key in ('er_epochs', 'der_epochs', 'er_buffer_size', 'der_buffer_size'):
        normalized.setdefault(key, None)
    normalized.setdefault('replay_rel_tol', None)
    normalized.setdefault('replay_min_epochs', 1)
    si_keys = {'si_epochs', 'si_lr', 'si_weight_decay', 'si_c', 'si_xi'}
    return (
        {key: value for key, value in normalized.items() if key not in si_keys}
        == {key: value for key, value in requested.items() if key not in si_keys}
    )


def replace_method_results(all_results, replacements, method):
    """Replace one method's per-seed records while preserving all other methods."""
    if len(all_results) != len(replacements):
        raise ValueError('Cached and replacement seed counts must match.')
    method_metrics = [
        'param_error', 'forgetting', 'current_task_acc', 'accumulated_acc',
        'current_task_loss', 'accumulated_loss', 'timings', 'memory',
        'memory_by_task', 'epochs_used', 'training_convergence',
    ]
    for cached_result, replacement in zip(all_results, replacements):
        for metric in method_metrics:
            cached_result.setdefault(metric, {})[method] = replacement[metric][method]


def plot_line_metric(stats, methods, metric, ylabel, filename, plots_dir, higher_is_better=True):
    marker_map = {'pmf_cl_logistic': 'o', 'sgd': 's', 'er': '^', 'der': 'd', 'si': 'p', 'ewc_on': 'X'}
    color_map = {'pmf_cl_logistic': '#E31937', 'sgd': '#0000CD', 'er': '#228B22', 'der': '#FF8C00', 'si': '#9370DB', 'ewc_on': '#008B8B'}
    task_numbers = np.arange(1, len(stats[metric][methods[0]]['mean']) + 1)

    many_methods = len(methods) > 5
    plt.figure(figsize=(3.5, 2.8) if many_methods else (3.3, 2.5))
    for method in methods:
        mean = np.array(stats[metric][method]['mean'])
        std = np.array(stats[metric][method]['std'])
        color = color_map[method]
        plt.plot(task_numbers, mean, marker=marker_map[method], label=format_method_name(method), color=color, linewidth=1.5)
        lower = np.maximum(0, mean - std) if higher_is_better else mean - std
        upper = np.minimum(1, mean + std) if higher_is_better else mean + std
        plt.fill_between(task_numbers, lower, upper, color=color, alpha=0.2)

    plt.xlabel(r'Task Number $k$', fontsize=9)
    plt.ylabel(ylabel, fontsize=9)
    if many_methods:
        plt.legend(fontsize=6, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3,
                   columnspacing=0.8, handlelength=1.5)
    else:
        plt.legend(fontsize=8, loc='best')
    plt.grid(True, alpha=0.3, linewidth=0.5)
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.78 if many_methods else 0.9)
    plot_path = plots_dir / filename
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'{ylabel} plot saved to: {plot_path}')


def plot_bar_metric(stats, methods, metric, ylabel, filename, plots_dir, suffix):
    color_map = {'pmf_cl_logistic': '#E31937', 'sgd': '#0000CD', 'er': '#228B22', 'der': '#FF8C00', 'si': '#9370DB', 'ewc_on': '#008B8B'}
    labels = [format_method_name(method) for method in methods]
    values = [np.mean(stats[metric][method]) for method in methods]
    colors = [color_map[method] for method in methods]

    many_methods = len(methods) > 5
    plt.figure(figsize=(3.8, 2.7) if many_methods else (3.3, 2.5))
    bars = plt.bar(labels, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.2)
    plt.xlabel(r'Method', fontsize=9)
    plt.ylabel(ylabel, fontsize=9)
    if many_methods:
        plt.xticks(rotation=25, ha='right', fontsize=8)
    plt.grid(True, alpha=0.3, linewidth=0.5, axis='y')
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, height, f'{height:.2f}{suffix}',
                 ha='center', va='bottom', fontsize=8)
    plt.subplots_adjust(left=0.15, bottom=0.28 if many_methods else 0.20, right=0.95, top=0.9)
    plot_path = plots_dir / filename
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'{ylabel} plot saved to: {plot_path}')


def plot_memory_breakdown(stats, methods, plots_dir):
    color_map = {'pmf_cl_logistic': '#E31937', 'sgd': '#0000CD', 'er': '#228B22', 'der': '#FF8C00', 'si': '#9370DB', 'ewc_on': '#008B8B'}
    labels = [format_method_name(method) for method in methods]
    colors = [color_map[method] for method in methods]
    retained = [bytes_to_mib(np.mean(stats['memory'][method]['retained_cl_state_bytes'])) for method in methods]
    live = [bytes_to_mib(np.mean(stats['memory'][method]['allocated_live_tensor_bytes'])) for method in methods]
    unused = [bytes_to_mib(np.mean(stats['memory'][method]['allocated_unused_tensor_bytes'])) for method in methods]
    x = np.arange(len(methods))
    width = 0.36

    many_methods = len(methods) > 5
    plt.figure(figsize=(3.8, 2.7) if many_methods else (3.3, 2.5))
    bars = plt.bar(x - width / 2, retained, width, color=colors, alpha=0.75,
                   edgecolor='black', linewidth=0.8, label='Retained CL state')
    plt.bar(x + width / 2, live, width, color=colors, alpha=0.35,
            edgecolor='black', linewidth=0.8, label='Allocated live tensors')
    plt.bar(x + width / 2, unused, width, bottom=live, color='white',
            edgecolor='black', linewidth=0.8, hatch='///', label='Allocated unused tensors')
    plt.xlabel(r'Method', fontsize=9)
    plt.ylabel(r'Retained CL State [MiB]', fontsize=9)
    plt.xticks(x, labels, fontsize=8 if many_methods else 9,
               rotation=25 if many_methods else 0, ha='right' if many_methods else 'center')
    plt.grid(True, alpha=0.3, linewidth=0.5, axis='y')
    plt.legend(fontsize=5, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3,
               columnspacing=0.6, handlelength=1.5)
    for bar in bars:
        height = bar.get_height()
        label = f'{height:.4f}' if height < 0.01 else f'{height:.2f}'
        plt.text(bar.get_x() + bar.get_width() / 2.0, height, label,
                 ha='center', va='bottom', fontsize=7)
    plt.subplots_adjust(left=0.17, bottom=0.28 if many_methods else 0.20, right=0.95, top=0.82)
    plot_path = plots_dir / 'memory.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Retained CL state plot saved to: {plot_path}')


def plot_retained_memory(stats, methods, plots_dir):
    color_map = {'pmf_cl_logistic': '#E31937', 'sgd': '#0000CD', 'er': '#228B22', 'der': '#FF8C00', 'si': '#9370DB', 'ewc_on': '#008B8B'}
    labels = [format_method_name(method) for method in methods]
    values = [bytes_to_mib(np.mean(stats['memory'][method]['retained_cl_state_bytes'])) for method in methods]
    colors = [color_map[method] for method in methods]

    many_methods = len(methods) > 5
    plt.figure(figsize=(3.8, 2.7) if many_methods else (3.3, 2.5))
    bars = plt.bar(labels, values, color=colors, alpha=0.75, edgecolor='black', linewidth=0.8)
    plt.xlabel(r'Method', fontsize=9)
    plt.ylabel(r'Retained CL State [MiB]', fontsize=9)
    if many_methods:
        plt.xticks(rotation=25, ha='right', fontsize=8)
    plt.grid(True, alpha=0.3, linewidth=0.5, axis='y')
    for bar in bars:
        height = bar.get_height()
        label = f'{height:.4f}' if height < 0.01 else f'{height:.2f}'
        plt.text(bar.get_x() + bar.get_width() / 2.0, height, label,
                 ha='center', va='bottom', fontsize=7)
    plt.subplots_adjust(left=0.17, bottom=0.28 if many_methods else 0.20, right=0.95, top=0.9)
    plot_path = plots_dir / 'memory_retained_cl_state.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Paper retained CL state plot saved to: {plot_path}')


def plot_single_pmf_metric(stats, metric, ylabel, filename, plots_dir, log_if_wide=True):
    task_numbers = np.arange(1, len(stats[metric]['pmf_cl_logistic']['mean']) + 1)
    mean = np.array(stats[metric]['pmf_cl_logistic']['mean'])
    std = np.array(stats[metric]['pmf_cl_logistic']['std'])

    plt.figure(figsize=(3.3, 2.5))
    plt.plot(task_numbers, mean, marker='o', color='#E31937', linewidth=1.5)
    plt.fill_between(task_numbers, np.maximum(0, mean - std), mean + std, color='#E31937', alpha=0.2)
    positive = mean[mean > 0]
    if log_if_wide and positive.size > 0 and positive.max() / positive.min() > 100:
        plt.yscale('log')
    plt.xlabel(r'Task Prefix $k$', fontsize=9)
    plt.ylabel(ylabel, fontsize=9)
    plt.grid(True, alpha=0.3, linewidth=0.5)
    plt.subplots_adjust(left=0.18, bottom=0.15, right=0.95, top=0.9)
    plot_path = plots_dir / filename
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'{ylabel} plot saved to: {plot_path}')


def plot_scalarized_qub_diagnostic(
        stats, metric, ylabel, filename, plots_dir, log_scale=False, curve_alpha=1.0):
    labels = {
        'sequential_pmf': 'Sequential PMF-CL',
        'offline_qub': 'Offline QUB optimum',
        'true_hindsight': 'True hindsight optimum',
    }
    color_map = {
        'sequential_pmf': '#E31937',
        'offline_qub': '#0000CD',
        'true_hindsight': '#228B22',
    }
    task_numbers = np.arange(1, len(stats['qub_diagnostics']['sequential_pmf'][metric]) + 1)

    plt.figure(figsize=(3.3, 2.5))
    for solution_name in ['sequential_pmf', 'offline_qub', 'true_hindsight']:
        entries = stats['qub_diagnostics'][solution_name][metric]
        mean = np.array([entry['mean'] for entry in entries])
        std = np.array([entry['std'] for entry in entries])
        color = color_map[solution_name]
        plt.plot(
            task_numbers,
            mean,
            marker='o',
            label=labels[solution_name],
            color=color,
            linewidth=1.5,
            alpha=curve_alpha,
        )
        plt.fill_between(task_numbers, np.maximum(0, mean - std), mean + std, color=color, alpha=0.2)
    if log_scale:
        plt.yscale('log')
    plt.xlabel(r'Task Prefix $k$', fontsize=9)
    plt.ylabel(ylabel, fontsize=9)
    plt.legend(fontsize=7, loc='best')
    plt.grid(True, alpha=0.3, linewidth=0.5)
    plt.subplots_adjust(left=0.18, bottom=0.15, right=0.95, top=0.9)
    plot_path = plots_dir / filename
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'{ylabel} plot saved to: {plot_path}')


def create_plots(stats, output_dir, methods=None, plots_subdir='plots'):
    methods = methods or ['pmf_cl_logistic', 'sgd', 'er', 'der', 'si']
    plots_dir = output_dir / plots_subdir
    plots_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams['text.usetex'] = False
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 9

    plot_line_metric(
        stats,
        methods,
        'param_error',
        r'$\frac{1}{dC}\Vert\Theta_k-\Theta_{1:k}^{\mathrm{true}}\Vert_F^2$',
        'param_error.png',
        plots_dir,
        higher_is_better=False,
    )
    plot_line_metric(
        stats,
        methods,
        'forgetting',
        r'$\frac{1}{k-1}\sum_{t<k}(a_t^{\max}-a_{k,t})$',
        'forgetting.png',
        plots_dir,
        higher_is_better=False,
    )
    plot_line_metric(
        stats, methods, 'current_task_acc', r'$a_{k,k}$', 'task_acc.png', plots_dir
    )
    plot_line_metric(
        stats,
        methods,
        'accumulated_acc',
        r'$\frac{1}{k}\sum_{t=1}^{k}a_{k,t}$',
        'cumulative_acc.png',
        plots_dir,
    )
    plot_bar_metric(
        stats, methods, 'timings', r'$T_{\mathrm{total}}\;[\mathrm{s}]$', 'time.png', plots_dir, 's'
    )
    plot_memory_breakdown(stats, methods, plots_dir)
    plot_retained_memory(stats, methods, plots_dir)
    plot_single_pmf_metric(
        stats,
        'sequential_to_offline_qub_mse',
        r'$\frac{1}{dC}\Vert\Theta_k^{\mathrm{seq}}-\Theta_{1:k}^{\mathrm{QUB}}\Vert_F^2$',
        'sequential_to_offline_qub_mse.png',
        plots_dir,
    )
    plot_single_pmf_metric(
        stats,
        'offline_qub_to_true_hindsight_mse',
        r'$\frac{1}{dC}\Vert\Theta_{1:k}^{\mathrm{QUB}}-\Theta_{1:k}^{\mathrm{true}}\Vert_F^2$',
        'offline_qub_to_true_hindsight_mse.png',
        plots_dir,
    )
    plot_scalarized_qub_diagnostic(
        stats,
        'scalarized_qub_gap',
        r'$Q_{1:k}(\Theta)-L_{1:k}^{\lambda}(\Theta)$',
        'scalarized_qub_gap.png',
        plots_dir,
        log_scale=True,
    )
    plot_scalarized_qub_diagnostic(
        stats,
        'scalarized_true_loss',
        r'$L_{1:k}^{\alpha}(\Theta)$',
        'scalarized_true_loss.png',
        plots_dir,
        curve_alpha=0.65,
    )
    plot_scalarized_qub_diagnostic(
        stats,
        'scalarized_qub_value',
        r'$Q_{1:k}(\Theta)$',
        'scalarized_qub_value.png',
        plots_dir,
    )


def create_ewc_comparison_plots(stats, output_dir):
    """Plot the focused PMF-CL versus default Online EWC comparison."""
    methods = ['pmf_cl_logistic', 'ewc_on']
    plots_dir = output_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams['text.usetex'] = False
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 9

    plot_line_metric(
        stats, methods, 'param_error',
        r'$\frac{1}{dC}\Vert\Theta_k-\Theta_{1:k}^{\mathrm{true}}\Vert_F^2$',
        'param_error.png', plots_dir, higher_is_better=False,
    )
    plot_line_metric(
        stats, methods, 'forgetting',
        r'$\frac{1}{k-1}\sum_{t<k}(a_t^{\max}-a_{k,t})$',
        'forgetting.png', plots_dir, higher_is_better=False,
    )
    plot_line_metric(stats, methods, 'current_task_acc', r'$a_{k,k}$', 'task_acc.png', plots_dir)
    plot_line_metric(
        stats, methods, 'accumulated_acc',
        r'$\frac{1}{k}\sum_{t=1}^{k}a_{k,t}$',
        'cumulative_acc.png', plots_dir,
    )
    plot_bar_metric(
        stats, methods, 'timings', r'$T_{\mathrm{total}}\;[\mathrm{s}]$',
        'time.png', plots_dir, 's',
    )
    plot_memory_breakdown(stats, methods, plots_dir)
    plot_retained_memory(stats, methods, plots_dir)


def run_ewc_comparison(cli_args):
    """Merge fresh Online EWC runs with an existing validated PMF-CL cache."""
    source = cli_args.ewc_comparison_source
    if not source.exists():
        raise FileNotFoundError(f'PMF-CL comparison cache not found: {source}')
    with open(source, 'rb') as f:
        source_stats = pickle.load(f)
    if '_all_results' not in source_stats:
        raise RuntimeError('PMF-CL comparison cache lacks per-seed results.')

    source_config = source_stats.get('_config', {})
    expected_seeds = list(range(cli_args.seed_start, cli_args.seed_start + cli_args.seeds))
    if source_config.get('seeds') != cli_args.seeds or source_config.get('seed_start') != cli_args.seed_start:
        raise RuntimeError('Requested seeds do not match the PMF-CL comparison cache.')
    if len(source_stats['_all_results']) != len(expected_seeds):
        raise RuntimeError('PMF-CL comparison cache has an unexpected number of per-seed records.')

    print('Focused Sequential MNIST comparison: PMF-CL versus Online EWC')
    print(f'PMF-CL source: {source}')
    print(
        'Online EWC defaults: '
        f'lr={cli_args.ewc_lr}, e_lambda={cli_args.ewc_lambda}, '
        f'gamma={cli_args.ewc_gamma}, batch_size={cli_args.ewc_batch_size}, '
        f'n_epochs={cli_args.ewc_epochs}'
    )
    ewc_results = []
    for seed_idx, seed in enumerate(expected_seeds):
        print(f'Online EWC seed {seed_idx + 1}/{len(expected_seeds)} (seed={seed}):', end=' ', flush=True)
        ewc_results.append(run_single_experiment(cli_args, seed, methods=['ewc_on']))

    merged_results = copy.deepcopy(source_stats['_all_results'])
    replace_method_results(merged_results, ewc_results, 'ewc_on')
    methods = ['pmf_cl_logistic', 'ewc_on']
    stats = aggregate_results(merged_results, methods)
    stats['_all_results'] = merged_results
    stats['_config'] = {
        'pmf_source': str(source.resolve()),
        'seeds': cli_args.seeds,
        'seed_start': cli_args.seed_start,
        'ewc_lr': cli_args.ewc_lr,
        'ewc_lambda': cli_args.ewc_lambda,
        'ewc_gamma': cli_args.ewc_gamma,
        'ewc_batch_size': cli_args.ewc_batch_size,
        'ewc_epochs': cli_args.ewc_epochs,
        'ewc_weight_decay': cli_args.ewc_weight_decay,
    }
    stats_file = cli_args.output_dir / 'seq_mnist_pmf_ewc_stats.pkl'
    with open(stats_file, 'wb') as f:
        pickle.dump(stats, f)
    create_ewc_comparison_plots(stats, cli_args.output_dir)

    print(f'Statistics saved to: {stats_file}')
    print('\nFinal comparison (mean +/- std):')
    for method in methods:
        accuracy = stats['accumulated_acc'][method]
        forgetting = stats['forgetting'][method]
        timing = stats['timings'][method]
        memory = stats['memory'][method]['retained_cl_state_bytes']
        print(
            f'  {format_method_name(method):<10} '
            f'acc={accuracy["mean"][-1]:.4f} +/- {accuracy["std"][-1]:.4f}, '
            f'forget={forgetting["mean"][-1]:.4f} +/- {forgetting["std"][-1]:.4f}, '
            f'time={np.mean(timing):.2f}s, retained={bytes_to_mib(np.mean(memory)):.6f} MiB'
        )


def parse_args():
    parser = argparse.ArgumentParser(description='Sequential MNIST baseline comparison with PMF-CL logistic.')
    parser.add_argument('--seeds', type=int, default=10, help='Number of random seeds.')
    parser.add_argument('--seed-start', type=int, default=42, help='First random seed.')
    parser.add_argument('--epochs', type=int, default=1, help='Training epochs per task.')
    parser.add_argument('--er-epochs', type=int, default=None,
                        help='Optional ER-specific epochs per task.')
    parser.add_argument('--der-epochs', type=int, default=None,
                        help='Optional DER-specific epochs per task.')
    parser.add_argument('--si-epochs', type=int, default=1,
                        help='SI-specific epochs per task.')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--buffer-size', type=int, default=500)
    parser.add_argument('--er-buffer-size', type=int, default=None,
                        help='Optional ER-specific replay capacity.')
    parser.add_argument('--der-buffer-size', type=int, default=None,
                        help='Optional DER-specific replay capacity.')
    parser.add_argument('--replay-rel-tol', type=float, default=None,
                        help='Stop ER/DER when relative epoch loss or parameter change reaches this tolerance.')
    parser.add_argument('--replay-min-epochs', type=int, default=1,
                        help='Minimum ER/DER epochs before convergence stopping.')
    parser.add_argument('--minibatch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.03)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--der-alpha', type=float, default=0.1)
    parser.add_argument('--si-c', type=float, default=1.0)
    parser.add_argument('--si-xi', type=float, default=0.9)
    parser.add_argument('--si-lr', type=float, default=0.1)
    parser.add_argument('--si-weight-decay', type=float, default=0.0)
    parser.add_argument('--ewc-lr', type=float, default=0.03,
                        help='Online EWC learning rate (Mammoth Sequential MNIST default).')
    parser.add_argument('--ewc-lambda', type=float, default=90.0,
                        help='Online EWC penalty (Mammoth Sequential MNIST default).')
    parser.add_argument('--ewc-gamma', type=float, default=1.0,
                        help='Online EWC Fisher decay (Mammoth Sequential MNIST default).')
    parser.add_argument('--ewc-batch-size', type=int, default=10,
                        help='Online EWC batch size (Mammoth Sequential MNIST default).')
    parser.add_argument('--ewc-epochs', type=int, default=1,
                        help='Online EWC epochs per task (Mammoth Sequential MNIST default).')
    parser.add_argument('--ewc-weight-decay', type=float, default=0.0,
                        help='Online EWC optimizer weight decay.')
    parser.add_argument('--pmf-rank', type=int, default=None)
    parser.add_argument('--pmf-lr', type=float, default=1.0,
                        help='L-BFGS learning rate for PMF-CL and all logistic reference fits.')
    parser.add_argument('--pmf-epochs', type=int, default=1000,
                        help='Maximum L-BFGS iterations for PMF-CL and all logistic reference fits.')
    parser.add_argument('--pmf-l2', type=float, default=1e-4)
    parser.add_argument('--pmf-alpha', type=float, default=None)
    parser.add_argument(
        '--qub-match-tolerance',
        type=float,
        default=1e-8,
        help='Maximum permitted MSE between sequential PMF-CL and the offline QUB solution.',
    )
    parser.add_argument(
        '--task-min-match-tolerance',
        type=float,
        default=1e-8,
        help='Maximum permitted MSE between PMF-CL task minima and reference task minima.',
    )
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--max-train-per-task', type=int, default=None,
                        help='Optional cap for quick smoke runs.')
    parser.add_argument('--max-test-per-task', type=int, default=None,
                        help='Optional cap for quick smoke runs.')
    parser.add_argument('--output-dir', type=Path,
                        default=REPO_ROOT / 'results' / 'classification' / 'seq_mnist_comparison')
    parser.add_argument('--data-root', type=Path, default=REPO_ROOT / 'data',
                        help='Where torchvision downloads MNIST.')
    parser.add_argument('--force', action='store_true', help='Ignore cached stats and rerun experiments.')
    parser.add_argument('--refresh-si', action='store_true',
                        help='Rerun only SI and merge it into compatible cached per-seed results.')
    parser.add_argument('--ewc-comparison-source', type=Path, default=None,
                        help='Run Online EWC and compare it with PMF-CL records from this cache.')
    return parser.parse_args()


def main():
    cli_args = parse_args()
    cli_args.output_dir.mkdir(parents=True, exist_ok=True)
    if cli_args.ewc_comparison_source is not None:
        run_ewc_comparison(cli_args)
        return
    stats_file = cli_args.output_dir / 'seq_mnist_baseline_stats_corrected.pkl'
    methods = ['pmf_cl_logistic', 'sgd', 'er', 'der', 'si']

    config = cache_config(cli_args)
    stats = None
    if stats_file.exists() and not cli_args.force:
        print(f'Loading cached statistics from: {stats_file}')
        with open(stats_file, 'rb') as f:
            stats = pickle.load(f)
        configs_match = cache_configs_match(stats.get('_config'), config)
        refresh_compatible = cli_args.refresh_si and non_si_cache_configs_match(stats.get('_config'), config)
        if not configs_match and not refresh_compatible:
            print('Cached statistics were produced with a different configuration; rerunning.')
            stats = None

    if stats is not None and cli_args.refresh_si:
        if '_all_results' not in stats:
            raise RuntimeError('Cannot refresh SI because the cache lacks per-seed results.')
        seeds = list(range(cli_args.seed_start, cli_args.seed_start + cli_args.seeds))
        if len(stats['_all_results']) != len(seeds):
            raise RuntimeError('Cannot refresh SI because the cached seed count differs.')
        print(f'Refreshing SI only for seeds: {seeds}')
        si_results = []
        for seed_idx, seed in enumerate(seeds):
            print(f'SI seed {seed_idx + 1}/{len(seeds)} (seed={seed}):', end=' ', flush=True)
            si_results.append(run_single_experiment(cli_args, seed, methods=['si']))
        merged_results = stats['_all_results']
        replace_method_results(merged_results, si_results, 'si')
        for result in merged_results:
            epochs_used = result.setdefault('epochs_used', {})
            training_convergence = result.setdefault('training_convergence', {})
            n_tasks = len(result['forgetting']['si'])
            for method in methods:
                epochs_used.setdefault(method, [make_args(cli_args, method).n_epochs] * n_tasks)
                training_convergence.setdefault(method, [])
        stats = aggregate_results(merged_results, methods)
        stats['_config'] = config
        stats['_all_results'] = merged_results
        with open(stats_file, 'wb') as f:
            pickle.dump(stats, f)
        print(f'Refreshed statistics saved to: {stats_file}')

    if stats is None:
        all_results = []
        seeds = list(range(cli_args.seed_start, cli_args.seed_start + cli_args.seeds))
        print('Sequential MNIST baseline comparison with PMF-CL logistic')
        print(f'Seeds: {seeds}')
        for seed_idx, seed in enumerate(seeds):
            print(f'Seed {seed_idx + 1}/{len(seeds)} (seed={seed}):', end=' ', flush=True)
            all_results.append(run_single_experiment(cli_args, seed))

        all_fit_diagnostics = [
            info
            for result in all_results
            for info in result['fit_diagnostics']
        ]
        unconverged = [info for info in all_fit_diagnostics if not info['converged']]
        assert not unconverged, (
            'Unconverged logistic optima encountered; refusing to aggregate results: '
            + '; '.join(
                f"{info['name']} objective={info['objective']:.10f} "
                f"gradient_rms={info['gradient_rms']:.3e} "
                f"rel_change={info['relative_objective_change']:.3e} "
                f"iterations={info['iterations']} "
                f"gauge={info['gauge_residual']:.3e}"
                for info in unconverged[:5]
            )
        )
        stats = aggregate_results(all_results, methods)
        stats['_config'] = config
        stats['_all_results'] = all_results
        with open(stats_file, 'wb') as f:
            pickle.dump(stats, f)
        print(f'Statistics saved to: {stats_file}')

    create_plots(stats, cli_args.output_dir)

    print('\nFinal cumulative accuracy (mean +/- std):')
    for method in methods:
        mean = stats['accumulated_acc'][method]['mean'][-1]
        std = stats['accumulated_acc'][method]['std'][-1]
        print(f'  {format_method_name(method):<8} {mean:.4f} +/- {std:.4f}')

    print('\nFinal parameter MSE to true hindsight optimum up to task k (mean +/- std):')
    for method in methods:
        mean = stats['param_error'][method]['mean'][-1]
        std = stats['param_error'][method]['std'][-1]
        print(f'  {format_method_name(method):<8} {mean:.6e} +/- {std:.6e}')

    print('\nFinal PMF-CL QUB validation MSE (mean +/- std):')
    for metric in ['sequential_to_offline_qub_mse', 'offline_qub_to_true_hindsight_mse']:
        mean = stats[metric]['pmf_cl_logistic']['mean'][-1]
        std = stats[metric]['pmf_cl_logistic']['std'][-1]
        print(f'  {metric:<38} {mean:.6e} +/- {std:.6e}')

    print('\nFinal retained CL state / allocated live / allocated unused (mean, MiB):')
    for method in methods:
        values = [
            bytes_to_mib(np.mean(stats['memory'][method][field]))
            for field in ('retained_cl_state_bytes', 'allocated_live_tensor_bytes', 'allocated_unused_tensor_bytes')
        ]
        print(f'  {format_method_name(method):<8} {values[0]:.6f} / {values[1]:.6f} / {values[2]:.6f}')

    if 'epochs_used' in stats:
        print('\nMean epochs used per task:')
        for method in methods:
            values = stats['epochs_used'][method]['mean']
            print(f'  {format_method_name(method):<8} {values} (total={sum(values):.2f})')

    print(
        '\nCaveat: PMF-CL fits each task-local objective to L-BFGS convergence, while '
        'SGD uses the common epoch setting and replay methods and SI may use their '
        f'method-specific settings (ER={make_args(cli_args, "er").n_epochs}, '
        f'DER={make_args(cli_args, "der").n_epochs}, SI={make_args(cli_args, "si").n_epochs}). '
        'Treat this as a validation experiment, '
        'not a definitive tuned performance comparison.'
    )


if __name__ == '__main__':
    main()

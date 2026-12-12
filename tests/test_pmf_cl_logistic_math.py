from types import SimpleNamespace

import torch
import torch.nn.functional as F

from pmfcl.pmf_cl_logistic import PmfClLogistic, assert_zero_sum_gauge, center_softmax_theta


def _make_uninitialized_model(pmf_rank=None, pmf_alpha=None, pmf_l2=1e-3):
    model = object.__new__(PmfClLogistic)
    model.args = SimpleNamespace(
        pmf_rank=pmf_rank,
        pmf_lr=1.0,
        pmf_epochs=1000,
        pmf_l2=pmf_l2,
        pmf_alpha=pmf_alpha,
    )
    model.device = torch.device("cpu")
    model.num_classes = 3
    model.N_CLASSES = 3
    model.task_data = []
    model.task_sizes = []
    model.theta = None
    model.cumulative_rank = 0
    model.rank_saturated = False
    model.A_matrix = None
    model.b_vector = None
    model.current_task_info = None
    model._current_task = 0
    return model


def _task_info(X, theta_min):
    _, S, V = torch.svd(X)
    rank = (S > 1e-10 * S[0]).sum().item()
    S_r = S[:rank]
    V_r = V[:, :rank]
    theta_min = center_softmax_theta(theta_min)
    assert_zero_sum_gauge(theta_min)
    return {
        "S": S_r,
        "V": V_r,
        "theta_min": theta_min,
        "rank": rank,
    }


def _task_curvature(X, pmf_l2):
    _, S, V = torch.svd(X)
    return (
        0.5 / X.shape[0] * V @ torch.diag(S ** 2) @ V.t()
        + pmf_l2 * torch.eye(X.shape[1], dtype=X.dtype, device=X.device)
    )


def _global_surrogate_solution(tasks, pmf_l2):
    total_samples = sum(X.shape[0] for X, _ in tasks)
    A = None
    b = None
    for X, theta_min in tasks:
        alpha = X.shape[0] / total_samples
        theta_min = center_softmax_theta(theta_min)
        curvature = _task_curvature(X, pmf_l2)
        A_term = alpha * curvature
        b_term = alpha * curvature @ theta_min
        A = A_term if A is None else A + A_term
        b = b_term if b is None else b + b_term
    return center_softmax_theta(
        torch.linalg.solve(A + 1e-6 * torch.eye(A.shape[0], dtype=A.dtype, device=A.device), b)
    )


def _regularized_objective(theta, X, y, pmf_l2):
    return F.cross_entropy(X @ theta, y) + 0.5 * pmf_l2 * theta.pow(2).sum()


def test_task_minimizer_reports_rms_gradient_metric():
    torch.manual_seed(10)
    model = _make_uninitialized_model(pmf_l2=1e-2)
    X = torch.randn(25, 4, dtype=torch.float64)
    y = torch.randint(0, 3, (25,))

    theta = model._fit_task_minimizer(X, y)
    theta_for_grad = theta.detach().clone().requires_grad_(True)
    loss = _regularized_objective(theta_for_grad, X, y, model.args.pmf_l2)
    loss.backward()
    projected_grad = center_softmax_theta(theta_for_grad.grad)
    expected_rms = projected_grad.norm().item() / (theta.numel() ** 0.5)
    old_per_parameter_metric = projected_grad.norm().item() / theta.numel()

    assert abs(model.last_task_minimizer_info["gradient_rms"] - expected_rms) < 1e-10
    assert abs(model.last_task_minimizer_info["gradient_rms"] - old_per_parameter_metric) > 1e-8


def test_pmf_cl_logistic_qub_matches_global_surrogate_with_unequal_task_sizes():
    torch.manual_seed(0)
    pmf_l2 = 1e-3
    model = _make_uninitialized_model(pmf_l2=pmf_l2)

    tasks = []
    for n_samples in [30, 90]:
        X = torch.randn(n_samples, 5, dtype=torch.float64)
        theta_min = center_softmax_theta(torch.randn(5, 3, dtype=torch.float64))
        tasks.append((X, theta_min))
        model.task_data.append(_task_info(X, theta_min))
        model.task_sizes.append(n_samples)

    model._current_task = len(tasks) - 1
    model._update_parameters()

    theta_ref = _global_surrogate_solution(tasks, pmf_l2)

    assert torch.allclose(model.theta, theta_ref, atol=1e-5, rtol=1e-5)
    assert_zero_sum_gauge(model.theta)


def test_pmf_cl_logistic_incremental_prefixes_match_global_surrogate():
    torch.manual_seed(1)
    pmf_l2 = 1e-3
    model = _make_uninitialized_model(pmf_l2=pmf_l2)

    tasks = []
    for task_id, n_samples in enumerate([30, 70, 110]):
        X = torch.randn(n_samples, 5, dtype=torch.float64)
        theta_min = center_softmax_theta(torch.randn(5, 3, dtype=torch.float64))
        tasks.append((X, theta_min))

        task_info = _task_info(X, theta_min)
        model._current_task = task_id
        model.task_sizes.append(n_samples)
        model.cumulative_rank += task_info["rank"]
        model.task_data.append(task_info)

        if not model.rank_saturated and model.cumulative_rank >= X.shape[1]:
            model.rank_saturated = True
            model.current_task_info = task_info
        elif model.rank_saturated:
            model.current_task_info = task_info

        model._update_parameters()

        theta_ref = _global_surrogate_solution(tasks[:task_id + 1], pmf_l2)
        assert torch.allclose(model.theta, theta_ref, atol=1e-8, rtol=1e-8)
        assert_zero_sum_gauge(model.theta)
        assert_zero_sum_gauge(theta_ref)

    assert model.rank_saturated


def test_bohning_qub_upper_bounds_regularized_task_loss_at_multiple_scales():
    torch.manual_seed(2)
    pmf_l2 = 1e-2
    X = torch.randn(40, 5, dtype=torch.float64)
    y = torch.randint(0, 3, (40,))
    theta_min = torch.zeros(5, 3, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([theta_min], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")

    def objective(theta):
        return F.cross_entropy(X @ theta, y) + 0.5 * pmf_l2 * theta.pow(2).sum()

    def closure():
        optimizer.zero_grad()
        with torch.no_grad():
            theta_min.copy_(center_softmax_theta(theta_min))
        loss = objective(theta_min)
        loss.backward()
        theta_min.grad.copy_(center_softmax_theta(theta_min.grad))
        return loss

    optimizer.step(closure)
    theta_min = center_softmax_theta(theta_min.detach())
    assert_zero_sum_gauge(theta_min)

    min_loss = objective(theta_min)
    curvature = _task_curvature(X, pmf_l2)
    for scale in [0.05, 0.5, 2.0]:
        for _ in range(10):
            theta_probe = center_softmax_theta(theta_min + scale * torch.randn_like(theta_min))
            diff = theta_probe - theta_min
            qub = min_loss + 0.5 * torch.trace(diff.t() @ curvature @ diff)
            true_loss = objective(theta_probe)
            assert qub.item() >= true_loss.item() - 1e-6


def test_l2_changes_task_minimizer_curvature_and_offline_solution():
    torch.manual_seed(3)
    X = torch.randn(40, 5, dtype=torch.float64)
    y = torch.randint(0, 3, (40,))

    low_l2_model = _make_uninitialized_model(pmf_l2=1e-4)
    high_l2_model = _make_uninitialized_model(pmf_l2=1e-2)
    theta_low = low_l2_model._fit_task_minimizer(X, y)
    theta_high = high_l2_model._fit_task_minimizer(X, y)
    assert not torch.allclose(theta_low, theta_high, atol=1e-4, rtol=1e-4)
    assert_zero_sum_gauge(theta_low)
    assert_zero_sum_gauge(theta_high)

    tasks_low = []
    tasks_high = []
    for n_samples in [20, 50, 80]:
        X_task = torch.randn(n_samples, 5, dtype=torch.float64)
        theta_min = center_softmax_theta(torch.randn(5, 3, dtype=torch.float64))
        tasks_low.append((X_task, theta_min))
        tasks_high.append((X_task, theta_min))

    curvature_low = _task_curvature(tasks_low[0][0], 1e-4)
    curvature_high = _task_curvature(tasks_high[0][0], 1e-2)
    assert not torch.allclose(curvature_low, curvature_high)

    theta_qub_low = _global_surrogate_solution(tasks_low, 1e-4)
    theta_qub_high = _global_surrogate_solution(tasks_high, 1e-2)
    assert not torch.allclose(theta_qub_low, theta_qub_high, atol=1e-4, rtol=1e-4)
    assert_zero_sum_gauge(theta_qub_low)
    assert_zero_sum_gauge(theta_qub_high)


def test_pmf_cl_logistic_forward_returns_logits():
    model = _make_uninitialized_model()
    model.theta = center_softmax_theta(torch.randn(4, 3))

    logits = model.forward(torch.randn(2, 1, 2, 2))

    assert logits.shape == (2, 3)

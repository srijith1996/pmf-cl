from types import SimpleNamespace

import torch

from pmfcl.pmf_cl import PmfCl


def _make_uninitialized_model(pmf_rank=None):
    model = object.__new__(PmfCl)
    model.args = SimpleNamespace(pmf_rank=pmf_rank)
    model.device = torch.device("cpu")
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


def _task_info(X, y):
    U, S, V = torch.svd(X)
    rank = (S > 1e-10 * S[0]).sum().item()
    U_r = U[:, :rank]
    S_r = S[:rank]
    V_r = V[:, :rank]
    y_tilde = torch.diag(1.0 / (S_r + 1e-8)) @ U_r.t() @ y
    return {"S": S_r, "V": V_r, "y_tilde": y_tilde, "rank": rank}


def test_pmf_cl_matches_global_ols_with_unequal_task_sizes():
    torch.manual_seed(0)
    model = _make_uninitialized_model()

    tasks = []
    for n_samples in [20, 100]:
        X = torch.randn(n_samples, 5)
        theta = torch.randn(5, 1)
        y = X @ theta + 0.01 * torch.randn(n_samples, 1)
        tasks.append((X, y))
        model.task_data.append(_task_info(X, y))
        model.task_sizes.append(n_samples)

    model._current_task = len(tasks) - 1
    model._update_parameters()

    X_all = torch.cat([X for X, _ in tasks], dim=0)
    y_all = torch.cat([y for _, y in tasks], dim=0)
    theta_ref = torch.linalg.lstsq(X_all, y_all).solution

    assert torch.allclose(model.theta, theta_ref, atol=1e-5, rtol=1e-5)


def test_pmf_cl_incremental_path_matches_global_ols_with_unequal_task_sizes():
    torch.manual_seed(1)
    model = _make_uninitialized_model()

    tasks = []
    for task_id, n_samples in enumerate([20, 100]):
        X = torch.randn(n_samples, 5)
        theta = torch.randn(5, 1)
        y = X @ theta + 0.01 * torch.randn(n_samples, 1)
        tasks.append((X, y))

        model._current_task = task_id
        model.current_task_data = [X]
        model.current_task_targets = [y]
        model.end_task(dataset=None)

    X_all = torch.cat([X for X, _ in tasks], dim=0)
    y_all = torch.cat([y for _, y in tasks], dim=0)
    theta_ref = torch.linalg.lstsq(X_all, y_all).solution

    assert model.rank_saturated
    assert torch.allclose(model.theta, theta_ref, atol=1e-5, rtol=1e-5)


def test_pmf_rank_does_not_trigger_saturation_before_feature_dimension():
    torch.manual_seed(0)
    model = _make_uninitialized_model(pmf_rank=2)
    model.current_task_data = [torch.randn(3, 5)]
    model.current_task_targets = [torch.randn(3, 1)]

    model.end_task(dataset=None)

    assert model.cumulative_rank == 2
    assert not model.rank_saturated

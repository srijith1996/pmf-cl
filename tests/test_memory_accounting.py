from types import SimpleNamespace

import torch

from pmfcl.memory_accounting import (
    SAMPLE_COUNT_BYTES,
    assert_pmf_post_saturation_flat,
    measure_method_memory,
    stiefel_dof,
    symmetric_dof,
)


def _linear_pmf():
    shared = torch.ones(2)
    return SimpleNamespace(
        rank_saturated=True,
        A_matrix=torch.ones(4, 4),
        b_vector=torch.ones(4, 1),
        theta=torch.ones(4, 1),
        task_sizes=[10, 12],
        task_data=[{'S': shared, 'V': torch.ones(4, 2), 'y_tilde': torch.ones(2, 1)}],
        current_task_info={'S': shared},
        net=torch.nn.Linear(4, 1, bias=False),
    )


def test_compact_degrees_of_freedom():
    assert symmetric_dof(4) == 10
    assert stiefel_dof(4, 2) == 5


def test_saturated_linear_excludes_theta_and_stale_b():
    model = _linear_pmf()
    measured = measure_method_memory(model, 'pmf_cl', 'linear')
    assert measured['retained_cl_state_bytes'] == 10 * 4 + SAMPLE_COUNT_BYTES
    assert measured['allocated_live_tensor_bytes'] == 4 * 4 * 4
    assert measured['excluded_predictor_bytes'] == 4 * 4
    assert measured['allocated_unused_tensor_bytes'] > model.b_vector.numel() * 4


def test_saturated_logistic_uses_compact_b_and_ignores_stale_tasks():
    model = SimpleNamespace(
        rank_saturated=True,
        A_matrix=torch.ones(4, 4, dtype=torch.float64),
        b_vector=torch.ones(4, 3, dtype=torch.float64),
        theta=torch.ones(4, 3, dtype=torch.float64),
        task_sizes=[10, 12],
        task_data=[],
        current_task_info=None,
        net=torch.nn.Linear(4, 3, bias=False).double(),
        args=SimpleNamespace(pmf_alpha=None),
    )
    first = measure_method_memory(model, 'pmf_cl_logistic', 'logistic')
    assert first['retained_cl_state_bytes'] == (10 + 4 * 2) * 8 + SAMPLE_COUNT_BYTES
    assert first['allocated_live_tensor_bytes'] == (16 + 12) * 8
    model.task_sizes.append(11)
    model.task_data.append({'S': torch.ones(2), 'V': torch.ones(4, 2), 'theta_min': torch.ones(4, 3)})
    second = measure_method_memory(model, 'pmf_cl_logistic', 'logistic')
    assert second['retained_cl_state_bytes'] == first['retained_cl_state_bytes']
    assert second['allocated_live_tensor_bytes'] == first['allocated_live_tensor_bytes']
    assert second['allocated_unused_tensor_bytes'] > first['allocated_unused_tensor_bytes']
    assert_pmf_post_saturation_flat([first, second])


def test_fixed_alpha_logistic_does_not_retain_sample_count():
    model = SimpleNamespace(
        rank_saturated=True,
        A_matrix=torch.ones(2, 2, dtype=torch.float64),
        b_vector=torch.ones(2, 3, dtype=torch.float64),
        theta=torch.ones(2, 3, dtype=torch.float64),
        task_sizes=[10, 20],
        task_data=[],
        current_task_info=None,
        net=torch.nn.Linear(2, 3, bias=False).double(),
        args=SimpleNamespace(pmf_alpha=0.25),
    )
    measured = measure_method_memory(model, 'pmf_cl_logistic', 'logistic')
    assert measured['retained_cl_state_bytes'] == (symmetric_dof(2) + 2 * 2) * 8


def test_pre_saturation_linear_uses_intrinsic_dof_dtypes_and_backing_storage():
    full_basis = torch.ones(5, 4, dtype=torch.float64)
    task_info = {
        'S': torch.ones(2, dtype=torch.float32),
        'V': full_basis[:, :2],
        'y_tilde': torch.ones(2, 1, dtype=torch.float16),
        'rank': 2,
    }
    model = SimpleNamespace(
        rank_saturated=False,
        A_matrix=None,
        b_vector=None,
        theta=torch.ones(5, 1),
        task_sizes=[10],
        task_data=[task_info],
        current_task_info=None,
        net=torch.nn.Linear(5, 1, bias=False),
    )
    measured = measure_method_memory(model, 'pmf_cl', 'linear')
    expected = stiefel_dof(5, 2) * 8 + 2 * 4 + 2 * 1 * 2 + SAMPLE_COUNT_BYTES
    assert measured['retained_cl_state_bytes'] == expected
    assert measured['allocated_live_tensor_bytes'] == full_basis.numel() * 8 + 2 * 4 + 2 * 1 * 2


def test_pre_saturation_logistic_counts_zero_sum_task_minimum():
    task_info = {
        'S': torch.ones(2, dtype=torch.float64),
        'V': torch.ones(4, 2, dtype=torch.float32),
        'theta_min': torch.ones(4, 3, dtype=torch.float64),
        'rank': 2,
    }
    model = SimpleNamespace(
        rank_saturated=False,
        A_matrix=None,
        b_vector=None,
        theta=torch.ones(4, 3, dtype=torch.float64),
        task_sizes=[12],
        task_data=[task_info],
        current_task_info=None,
        net=torch.nn.Linear(4, 3, bias=False).double(),
        args=SimpleNamespace(pmf_alpha=None),
    )
    measured = measure_method_memory(model, 'pmf_cl_logistic', 'logistic')
    expected = stiefel_dof(4, 2) * 4 + 2 * 8 + 4 * 2 * 8 + SAMPLE_COUNT_BYTES
    assert measured['retained_cl_state_bytes'] == expected


class _Buffer:
    def __init__(self):
        self.examples = torch.ones(5, 4)
        self.labels = torch.ones(5, dtype=torch.long)
        self.logits = torch.ones(5, 3)
        self.num_seen_examples = 3

    def __len__(self):
        return 3


def test_replay_fields_match_algorithm_contracts():
    model = SimpleNamespace(buffer=_Buffer())
    er = measure_method_memory(model, 'er')
    der = measure_method_memory(model, 'der')
    assert er['retained_cl_state_bytes'] == 3 * 4 * 4 + 3 * 8 + SAMPLE_COUNT_BYTES
    assert der['retained_cl_state_bytes'] == 3 * 4 * 4 + 3 * 3 * 4 + SAMPLE_COUNT_BYTES
    assert er['allocated_live_tensor_bytes'] == 5 * 4 * 4 + 5 * 8
    assert der['allocated_live_tensor_bytes'] == 5 * 4 * 4 + 5 * 3 * 4


def test_si_counts_checkpoint_and_importance_at_post_task_boundary():
    model = SimpleNamespace(
        checkpoint=torch.ones(7),
        big_omega=torch.ones(7),
        small_omega=0,
        net=torch.nn.Linear(7, 1, bias=False),
    )
    measured = measure_method_memory(model, 'si')
    assert measured['retained_cl_state_bytes'] == 14 * 4
    assert measured['allocated_live_tensor_bytes'] == 14 * 4
    assert measured['excluded_predictor_bytes'] == 7 * 4


def test_online_ewc_counts_checkpoint_and_consolidated_fisher():
    model = SimpleNamespace(
        checkpoint=torch.ones(7),
        fish=torch.ones(7),
        net=torch.nn.Linear(7, 1, bias=False),
    )
    measured = measure_method_memory(model, 'ewc_on')
    assert measured['retained_cl_state_bytes'] == 14 * 4
    assert measured['allocated_live_tensor_bytes'] == 14 * 4
    assert measured['excluded_predictor_bytes'] == 7 * 4


def test_sequential_sgd_has_zero_cl_state_beyond_predictor():
    model = SimpleNamespace(net=torch.nn.Linear(5, 2, bias=False))
    measured = measure_method_memory(model, 'sgd')
    assert measured['retained_cl_state_bytes'] == 0
    assert measured['allocated_live_tensor_bytes'] == 0
    assert measured['excluded_predictor_bytes'] == 10 * 4

import numpy as np

from experiments.linear_regression.conflict_ablation import (
    generate_paired_task_family,
    instantiate_tasks,
    mean_pairwise_parameter_distance,
    regression_forgetting,
)


def test_conflict_variance_rescales_the_same_task_directions():
    family = generate_paired_task_family(seed=7, n_samples=60, n_features=5, n_tasks=3)
    theta_zero, _ = instantiate_tasks(family, variance=0.0)
    theta_quarter, _ = instantiate_tasks(family, variance=0.25)
    theta_one, _ = instantiate_tasks(family, variance=1.0)

    assert all(np.array_equal(theta, theta_zero[0]) for theta in theta_zero)
    for task_id in range(3):
        quarter_delta = theta_quarter[task_id] - theta_zero[task_id]
        one_delta = theta_one[task_id] - theta_zero[task_id]
        assert np.allclose(quarter_delta, 0.5 * one_delta)
    assert np.isclose(
        mean_pairwise_parameter_distance(theta_quarter),
        0.25 * mean_pairwise_parameter_distance(theta_one),
    )


def test_regression_forgetting_is_final_minus_best_on_prior_tasks():
    histories = [[1.0, 2.0, 3.0], [4.0, 2.0], [0.5]]
    assert np.isclose(regression_forgetting(histories), ((3.0 - 1.0) + (2.0 - 2.0)) / 2)

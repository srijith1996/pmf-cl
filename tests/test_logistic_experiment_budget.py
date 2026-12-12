from argparse import Namespace

import torch

from experiments.classification.seq_mnist_comparison import (
    make_args,
    replace_method_results,
    train_on_current_task,
)


class _DummyModel:
    def __init__(self, update_parameter):
        self.net = torch.nn.Linear(1, 1, bias=False)
        self.update_parameter = update_parameter
        self.steps = 0

    def train(self):
        self.net.train()

    def meta_observe(self, inputs, labels, not_aug_inputs, epoch=None):
        self.steps += 1
        if self.update_parameter:
            with torch.no_grad():
                self.net.weight.add_(1.0)
        return 100.0 - self.steps


def _one_batch_loader():
    value = torch.ones(1, 1)
    return [(value, torch.zeros(1, dtype=torch.long), value)]


def test_replay_convergence_can_stop_after_minimum_one_epoch():
    model = _DummyModel(update_parameter=False)
    history = train_on_current_task(
        model,
        _one_batch_loader(),
        torch.device('cpu'),
        epochs=8,
        rel_tol=1e-3,
        min_epochs=1,
    )
    assert len(history) == 1
    assert history[-1]['parameter_relative_change'] == 0.0


def test_replay_convergence_respects_epoch_cap_when_not_converged():
    model = _DummyModel(update_parameter=True)
    history = train_on_current_task(
        model,
        _one_batch_loader(),
        torch.device('cpu'),
        epochs=3,
        rel_tol=1e-6,
        min_epochs=1,
    )
    assert len(history) == 3
    assert history[-1]['parameter_relative_change'] > 1e-6
    assert history[-1]['loss_relative_change'] > 1e-6


def test_si_uses_method_specific_recommended_configuration():
    cli_args = Namespace(
        er_buffer_size=None, der_buffer_size=None, buffer_size=500,
        er_epochs=None, der_epochs=None, si_epochs=6, epochs=1,
        si_lr=0.1, lr=0.03, si_weight_decay=0.0, weight_decay=1e-4,
        minibatch_size=32, batch_size=64, der_alpha=0.1, si_c=1.0, si_xi=0.9,
        num_workers=0, max_train_per_task=None, max_test_per_task=None,
        pmf_rank=None, pmf_lr=1.0, pmf_epochs=1000, pmf_l2=1e-4, pmf_alpha=None,
        ewc_epochs=1, ewc_lr=0.03, ewc_weight_decay=0.0, ewc_batch_size=10,
        ewc_lambda=90.0, ewc_gamma=1.0,
    )

    si_args = make_args(cli_args, 'si')
    sgd_args = make_args(cli_args, 'sgd')

    assert si_args.n_epochs == 6
    assert si_args.lr == 0.1
    assert si_args.optim_wd == 0.0
    assert si_args.c == 1.0
    assert si_args.xi == 0.9
    assert sgd_args.n_epochs == 1
    assert sgd_args.lr == 0.03
    assert sgd_args.optim_wd == 1e-4


def test_method_refresh_replaces_only_requested_method():
    cached = [{metric: {'sgd': f'{metric}-sgd', 'si': f'{metric}-old'} for metric in (
        'param_error', 'forgetting', 'current_task_acc', 'accumulated_acc',
        'current_task_loss', 'accumulated_loss', 'timings', 'memory',
        'memory_by_task', 'epochs_used', 'training_convergence',
    )}]
    replacement = [{metric: {'si': f'{metric}-new'} for metric in cached[0]}]

    replace_method_results(cached, replacement, 'si')

    for metric in cached[0]:
        assert cached[0][metric]['si'] == f'{metric}-new'
        assert cached[0][metric]['sgd'] == f'{metric}-sgd'

    try:
        replace_method_results(cached, [], 'si')
    except ValueError:
        pass
    else:
        raise AssertionError('Mismatched seed counts must be rejected.')

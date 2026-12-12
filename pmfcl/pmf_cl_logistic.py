import torch
import torch.nn.functional as F
from argparse import ArgumentParser

from pmfcl._mammoth import ContinualModel


def center_softmax_theta(theta):
    """Project softmax parameters to the identifiable zero-sum class gauge."""
    return theta - theta.mean(dim=1, keepdim=True)


def assert_zero_sum_gauge(theta):
    assert torch.max(torch.abs(theta.mean(dim=1))).item() < 1e-5


class PmfClLogistic(ContinualModel):
    """PMF-CL for multi-class logistic regression with a linear model."""

    NAME = 'pmf_cl_logistic'
    COMPATIBILITY = ['class-il', 'domain-il', 'task-il', 'general-continual']

    @staticmethod
    def get_parser(parser: ArgumentParser) -> ArgumentParser:
        parser.add_argument('--pmf_rank', type=int, default=None,
                            help='Rank for truncated SVD (None = full rank)')
        parser.add_argument('--pmf_lr', type=float, default=1.0,
                            help='L-BFGS learning rate used to fit each task-local logistic minimizer')
        parser.add_argument('--pmf_epochs', type=int, default=1000,
                            help='Maximum L-BFGS iterations for each task-local logistic minimizer')
        parser.add_argument('--pmf_l2', type=float, default=0.0,
                            help='L2 regularization for each task-local logistic minimizer')
        parser.add_argument('--pmf_alpha', type=float, default=None,
                            help='Optional preference for the current task. None uses sample-proportional ERM weights.')
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        super(PmfClLogistic, self).__init__(backbone, loss, args, transform, dataset=dataset)

        self.task_data = []
        self.task_sizes = []

        self.theta = None
        self.cumulative_rank = 0
        self.rank_saturated = False
        self.A_matrix = None
        self.b_vector = None
        self.current_task_info = None

    def begin_task(self, dataset):
        """Initialize task-specific storage."""
        if self.current_task == 0:
            self.theta = None
        self.current_task_data = []
        self.current_task_targets = []

    def observe(self, inputs, labels, not_aug_inputs, epoch=None, **kwargs):
        """Process batch and accumulate task data for the closed-form PMF-CL update."""
        batch_flat = inputs.view(inputs.size(0), -1).detach()

        self.current_task_data.append(batch_flat.cpu())
        self.current_task_targets.append(labels.detach().long().cpu())

        return 0.0

    def end_task(self, dataset):
        """Fit the task-local logistic minimizer and update PMF-CL parameters."""
        if not self.current_task_data:
            return

        X_t = torch.cat(self.current_task_data, dim=0).double()
        y_t = torch.cat(self.current_task_targets, dim=0).long()
        n_t = X_t.shape[0]

        self.task_sizes.append(n_t)

        U, S, V = torch.svd(X_t)
        rank = self._effective_rank(S)

        S_r = S[:rank]
        V_r = V[:, :rank]

        theta_min = self._fit_task_minimizer(X_t.to(self.device), y_t.to(self.device)).cpu()
        theta_min = center_softmax_theta(theta_min)
        assert_zero_sum_gauge(theta_min)

        feature_dim = X_t.shape[1]
        self.cumulative_rank += rank

        task_info = {
            'S': S_r,
            'V': V_r,
            'theta_min': theta_min,
            'rank': rank,
            'fit_info': getattr(self, 'last_task_minimizer_info', None),
        }
        self.task_data.append(task_info)

        if not self.rank_saturated and self.cumulative_rank >= feature_dim:
            self.rank_saturated = True
            self.current_task_info = task_info
        elif self.rank_saturated:
            self.current_task_info = task_info

        self._update_parameters()

        self.current_task_data = []
        self.current_task_targets = []

    def _effective_rank(self, singular_values):
        if self.args.pmf_rank is not None:
            rank = min(self.args.pmf_rank, len(singular_values))
        else:
            threshold = 1e-10 * singular_values[0] if len(singular_values) > 0 else 1e-10
            rank = (singular_values > threshold).sum().item()
        return max(1, rank)

    def _num_output_classes(self, labels=None):
        if hasattr(self, 'num_classes') and self.num_classes is not None:
            return self.num_classes
        if hasattr(self, 'N_CLASSES') and self.N_CLASSES is not None:
            return self.N_CLASSES
        if labels is not None and labels.numel() > 0:
            return int(labels.max().item()) + 1
        return 2

    def _fit_task_minimizer(self, X_t, y_t):
        """Compute theta_t^min for the current task's multinomial logistic loss."""
        n_features = X_t.shape[1]
        n_classes = self._num_output_classes(y_t)
        phi = torch.zeros(n_features, n_classes - 1, device=X_t.device, dtype=torch.float64, requires_grad=True)
        X_t = X_t.to(dtype=torch.float64)
        pmf_l2 = float(getattr(self.args, 'pmf_l2', 0.0))
        max_iter = int(getattr(self.args, 'pmf_epochs', 200))
        rel_tol = float(getattr(self.args, 'pmf_rel_tol', 1e-8))
        grad_tol = float(getattr(self.args, 'pmf_grad_tol', 1e-5))
        optimizer = torch.optim.LBFGS(
            [phi],
            lr=float(getattr(self.args, 'pmf_lr', 1.0)),
            max_iter=1,
            history_size=100,
            line_search_fn='strong_wolfe',
        )

        def theta_from_phi():
            return torch.cat([phi, -phi.sum(dim=1, keepdim=True)], dim=1)

        def objective():
            theta = theta_from_phi()
            return F.cross_entropy(X_t @ theta, y_t) + 0.5 * pmf_l2 * theta.pow(2).sum()

        def diagnostic_gradient_rms(theta_value):
            theta_for_grad = theta_value.detach().clone().requires_grad_(True)
            loss = F.cross_entropy(X_t @ theta_for_grad, y_t) + 0.5 * pmf_l2 * theta_for_grad.pow(2).sum()
            loss.backward()
            projected_grad = center_softmax_theta(theta_for_grad.grad)
            return projected_grad.norm().item() / (theta_for_grad.numel() ** 0.5)

        previous_loss = None
        rel_change = float('inf')
        grad_rms = float('inf')
        loss_value = float('inf')
        iterations = 0
        for iterations in range(1, max_iter + 1):
            def closure():
                optimizer.zero_grad()
                # Optimize an explicit coordinate chart for the identifiable
                # subspace orthogonal to the all-ones class vector. The
                # rank-deficient class-centering matrix is never inverted.
                loss = objective()
                loss.backward()
                return loss

            loss_tensor = optimizer.step(closure)
            loss_value = float(loss_tensor.item())

            optimizer.zero_grad()
            current_loss = objective()
            theta_current = theta_from_phi()
            grad_rms = diagnostic_gradient_rms(theta_current)
            optimizer.zero_grad()
            loss_value = float(current_loss.item())
            if previous_loss is not None:
                rel_change = abs(previous_loss - loss_value) / max(1.0, abs(previous_loss))
            previous_loss = loss_value
            if rel_change < rel_tol and grad_rms < grad_tol:
                break

        optimizer_name = 'lbfgs'
        if not (rel_change < rel_tol and grad_rms < grad_tol):
            adam_optimizer = torch.optim.Adam([phi], lr=0.01)
            previous_loss = None
            adam_max_iter = max(2000, max_iter * 2)
            for adam_iter in range(1, adam_max_iter + 1):
                adam_optimizer.zero_grad()
                adam_loss = objective()
                adam_loss.backward()
                adam_optimizer.step()
                if adam_iter == 1 or adam_iter % 25 == 0:
                    current_loss = objective()
                    grad_rms = diagnostic_gradient_rms(theta_from_phi())
                    loss_value = float(current_loss.item())
                    if previous_loss is not None:
                        rel_change = abs(previous_loss - loss_value) / max(1.0, abs(previous_loss))
                    previous_loss = loss_value
                    if rel_change < rel_tol and grad_rms < grad_tol:
                        iterations = adam_iter
                        optimizer_name = 'adam_polish'
                        break
            else:
                iterations = adam_max_iter
                optimizer_name = 'adam_polish'
            final_loss = objective()
            final_loss_value = float(final_loss.item())
            grad_rms = diagnostic_gradient_rms(theta_from_phi())
            if previous_loss is not None:
                rel_change = abs(previous_loss - final_loss_value) / max(1.0, abs(previous_loss))
            loss_value = final_loss_value

        theta_result = center_softmax_theta(theta_from_phi().detach())
        assert_zero_sum_gauge(theta_result)
        gauge_residual = torch.max(torch.abs(theta_result.mean(dim=1))).item()
        converged = rel_change < rel_tol and grad_rms < grad_tol
        if not converged:
            print(
                f'PMF-CL TASK MINIMIZER WARNING: name=task-local minimizer, '
                f'final_objective={loss_value:.10f}, gradient_rms={grad_rms:.3e}, '
                f'relative_objective_change={rel_change:.3e}, iterations={iterations}, '
                f'gauge_residual={gauge_residual:.3e}, optimizer={optimizer_name}'
            )
        else:
            print(
                f'PMF-CL task minimizer converged: loss={loss_value:.10f}, '
                f'gradient_rms={grad_rms:.3e}, iterations={iterations}, optimizer={optimizer_name}, '
                f'rel_change={rel_change:.3e}, gauge={gauge_residual:.3e}'
            )
        self.last_task_minimizer_info = {
            'name': 'task-local minimizer',
            'objective': loss_value,
            'gradient_rms': grad_rms,
            'iterations': iterations,
            'relative_objective_change': rel_change,
            'gauge_residual': gauge_residual,
            'converged': converged,
            'optimizer': optimizer_name,
        }
        return theta_result

    def _preference(self, task_index, n_tasks, total_samples):
        if self.args.pmf_alpha is None or n_tasks == 1:
            return self.task_sizes[task_index] / total_samples

        current_alpha = self.args.pmf_alpha
        if task_index == n_tasks - 1:
            return current_alpha

        previous_samples = total_samples - self.task_sizes[-1]
        if previous_samples <= 0:
            return 1.0 - current_alpha
        return (1.0 - current_alpha) * self.task_sizes[task_index] / previous_samples

    def _solve(self, A_matrix, b_vector):
        eye = torch.eye(A_matrix.shape[0], device=A_matrix.device, dtype=A_matrix.dtype)
        try:
            return torch.linalg.solve(A_matrix + 1e-6 * eye, b_vector)
        except RuntimeError:
            result = torch.linalg.lstsq(A_matrix, b_vector)
            return result.solution

    def _task_quadratic_terms(self, task_info, task_size, alpha):
        S_i = task_info['S'].to(self.device)
        V_i = task_info['V'].to(self.device)
        theta_min_i = center_softmax_theta(task_info['theta_min'].to(self.device))
        assert_zero_sum_gauge(theta_min_i)

        data_curvature = 0.5 / task_size * V_i @ torch.diag(S_i ** 2) @ V_i.t()
        task_curvature = data_curvature + float(getattr(self.args, 'pmf_l2', 0.0)) * torch.eye(
            data_curvature.shape[0], device=self.device, dtype=data_curvature.dtype
        )
        A_term = alpha * task_curvature
        b_term = alpha * task_curvature @ theta_min_i
        return A_term, b_term

    def _update_parameters(self):
        """Update linear classifier parameters using the QUB PMF-CL recursion."""
        k = self.current_task + 1
        total_samples = sum(self.task_sizes)

        if not self.rank_saturated or self.A_matrix is None:
            A_matrix = None
            b_vector = None

            for i in range(k):
                alpha_i = self._preference(i, k, total_samples)
                A_term, b_term = self._task_quadratic_terms(self.task_data[i], self.task_sizes[i], alpha_i)
                A_matrix = A_term if A_matrix is None else A_matrix + A_term
                b_vector = b_term if b_vector is None else b_vector + b_term

            self.A_matrix = A_matrix
            self.b_vector = b_vector
            self.theta = center_softmax_theta(self._solve(self.A_matrix, self.b_vector))
            assert_zero_sum_gauge(self.theta)

            if self.rank_saturated:
                self.task_data = []
        else:
            N_k_minus_1 = total_samples - self.task_sizes[-1]
            N_k = total_samples

            if self.args.pmf_alpha is None:
                self.A_matrix = (N_k_minus_1 / N_k) * self.A_matrix
                self.b_vector = (N_k_minus_1 / N_k) * self.b_vector
                alpha_k = self.task_sizes[-1] / N_k
            else:
                self.A_matrix = (1.0 - self.args.pmf_alpha) * self.A_matrix
                self.b_vector = (1.0 - self.args.pmf_alpha) * self.b_vector
                alpha_k = self.args.pmf_alpha

            A_term, b_term = self._task_quadratic_terms(self.current_task_info, self.task_sizes[-1], alpha_k)
            self.A_matrix = self.A_matrix + A_term
            self.b_vector = self.b_vector + b_term

            self.theta = center_softmax_theta(self._solve(self.A_matrix, self.b_vector))
            assert_zero_sum_gauge(self.theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning class logits."""
        n_classes = self._num_output_classes()
        if self.theta is None:
            return torch.zeros(x.shape[0], n_classes, device=x.device)

        x_flat = x.view(x.size(0), -1)
        return x_flat @ self.theta.to(device=x.device, dtype=x_flat.dtype)

from argparse import ArgumentParser

import torch

from pmfcl._mammoth import ContinualModel


class PmfCl(ContinualModel):
    """PMF-CL: Pareto-minimal forgetting continual learning."""
    
    NAME = 'pmf_cl'
    COMPATIBILITY = ['class-il', 'domain-il', 'task-il', 'general-continual']

    @staticmethod
    def get_parser(parser: ArgumentParser) -> ArgumentParser:
        parser.add_argument('--pmf_rank', type=int, default=None,
                          help='Rank for truncated SVD (None = full rank)')
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        super(PmfCl, self).__init__(backbone, loss, args, transform, dataset=dataset)
        
        self.task_data = []  # Store (S, V, y_tilde) for each task (before rank saturation)
        self.task_sizes = []  # Store n_t (number of samples per task)
        
        self.theta = None  # Current regression parameters
        self.cumulative_rank = 0  # Sum of ranks across all tasks
        self.rank_saturated = False  # True once cumulative rank >= d
        self.A_matrix = None  # Accumulated A_matrix after first build
        self.b_vector = None  # Accumulated b_vector after first build
        self.current_task_info = None  # Single task info variable (used after saturation)

    def begin_task(self, dataset):
        """Initialize task-specific storage."""
        if self.current_task == 0:
            self.theta = None
        self.current_task_data = []
        self.current_task_targets = []

    def observe(self, inputs, labels, not_aug_inputs, epoch=None, **kwargs):
        """Process batch and accumulate task data."""
        # For linear regression, we work with flattened inputs
        batch_flat = inputs.view(inputs.size(0), -1).detach()
        targets = labels.float().unsqueeze(1) if labels.dim() == 1 else labels
        
        self.current_task_data.append(batch_flat.cpu())
        self.current_task_targets.append(targets.cpu())
        
        # dummy loss
        loss = torch.tensor(0.0)
        return loss.item()

    def end_task(self, dataset):
        """Finalize task after processing all batches."""
        if not self.current_task_data:
            return
        
        # Concatenate all batches for this task
        X_t = torch.cat(self.current_task_data, dim=0)
        y_t = torch.cat(self.current_task_targets, dim=0)
        n_t = X_t.shape[0]
        
        self.task_sizes.append(n_t)
        
        # Always compute SVD on current task's data only
        # (y_tilde must be computed from U corresponding to current task)
        U, S, V = torch.svd(X_t)
        
        # Compute rank based on non-zero singular values
        if self.args.pmf_rank is not None:
            rank = min(self.args.pmf_rank, len(S))
        else:
            # Threshold for numerical zero
            threshold = 1e-10 * S[0] if len(S) > 0 else 1e-10
            rank = (S > threshold).sum().item()
        rank = max(1, rank)  # At least rank 1
        
        U_r = U[:, :rank]
        S_r = S[:rank]
        V_r = V[:, :rank]
        
        # Compute augmented labels: y_tilde = (Sigma^c)^{-1} U^T y
        Sigma_inv = torch.diag(1.0 / (S_r + 1e-8))
        y_tilde = Sigma_inv @ U_r.t() @ y_t
        
        feature_dim = X_t.shape[1]  # d = feature dimension
        self.cumulative_rank += rank
        
        # Store task data for reconstruction
        self.task_data.append({
            'S': S_r,
            'V': V_r,
            'y_tilde': y_tilde,
            'rank': rank
        })
        
        # Check if we reached rank saturation (transition point)
        if not self.rank_saturated and self.cumulative_rank >= feature_dim:
            self.rank_saturated = True
            # Save current task info for future incremental updates
            self.current_task_info = {
                'S': S_r,
                'V': V_r,
                'y_tilde': y_tilde
            }
        elif self.rank_saturated:
            # Update current task info for new tasks after saturation
            self.current_task_info = {
                'S': S_r,
                'V': V_r,
                'y_tilde': y_tilde
            }
        
        # Update parameters using all tasks
        self._update_parameters()
        
        self.current_task_data = []
        self.current_task_targets = []

    def _update_parameters(self):
        """Update regression parameters according to PMF-CL algorithm."""
        k = self.current_task + 1
        total_samples = sum(self.task_sizes)
        
        # Before saturation or at first saturation: rebuild A_matrix from scratch
        if not self.rank_saturated or self.A_matrix is None:
            # Build A_matrix from all tasks
            A_matrix = None
            b_vector = None
            
            for i in range(k):
                task_info = self.task_data[i]
                S_i = task_info['S'].to(self.device)
                V_i = task_info['V'].to(self.device)
                y_tilde_i = task_info['y_tilde'].to(self.device)
                
                # Compute alpha_i = n_i / N_k (current total samples)
                alpha_i = self.task_sizes[i] / total_samples
                
                task_scale = 1.0 / self.task_sizes[i]
                Sigma2 = torch.diag(S_i ** 2)
                term = alpha_i * task_scale * V_i @ Sigma2 @ V_i.t()
                
                if A_matrix is None:
                    A_matrix = term
                else:
                    A_matrix = A_matrix + term
                
                b_term = alpha_i * task_scale * V_i @ Sigma2 @ y_tilde_i
                
                if b_vector is None:
                    b_vector = b_term
                else:
                    b_vector = b_vector + b_term
            
            self.A_matrix = A_matrix
            self.b_vector = b_vector
            
            # Solve: A_matrix theta = b_vector
            try:
                self.theta = torch.linalg.solve(self.A_matrix + 1e-6 * torch.eye(self.A_matrix.shape[0], device=self.device), self.b_vector)
            except RuntimeError:
                # Fallback to least squares if singular
                result = torch.linalg.lstsq(self.A_matrix, self.b_vector)
                self.theta = result.solution
            
            # After first saturation update, delete task_data to save memory
            if self.rank_saturated:
                self.task_data = []
        else:
            # After rank saturation: update A_matrix using recursive formula and solve incremental problem
            # N_k = total samples (including current task)
            # N_{k-1} = total samples before current task
            N_k_minus_1 = total_samples - self.task_sizes[-1]
            N_k = total_samples
            
            # Scale previous A_matrix: A_k = (N_{k-1}/N_k) * A_{k-1}
            self.A_matrix = (N_k_minus_1 / N_k) * self.A_matrix
            
            # Add current task contribution
            alpha_k = self.task_sizes[-1] / N_k
            
            S_k = self.current_task_info['S'].to(self.device)
            V_k = self.current_task_info['V'].to(self.device)
            y_tilde_k = self.current_task_info['y_tilde'].to(self.device)
            
            Sigma2_k = torch.diag(S_k ** 2)
            
            task_scale = 1.0 / self.task_sizes[-1]
            
            # A_k += alpha_k^(k) * (1 / n_k) * V_k * Sigma_k^2 * V_k^T
            self.A_matrix = self.A_matrix + alpha_k * task_scale * V_k @ Sigma2_k @ V_k.t()
            
            # Compute b_k fresh for current task only:
            # b_k = alpha_k^(k) * (1 / n_k) * V_k * Sigma_k^2 * (y_tilde_k - V_k^T * theta_{k-1})
            residual = y_tilde_k - V_k.t() @ self.theta
            b_k = alpha_k * task_scale * V_k @ Sigma2_k @ residual
            
            # Solve: A_k * delta_theta_k = b_k
            try:
                delta_theta = torch.linalg.solve(self.A_matrix + 1e-6 * torch.eye(self.A_matrix.shape[0], device=self.device), b_k)
            except RuntimeError:
                # Fallback to least squares if singular
                result = torch.linalg.lstsq(self.A_matrix, b_k)
                delta_theta = result.solution
            
            # Update: theta_k = theta_{k-1} + delta_theta_k
            self.theta = self.theta + delta_theta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using learned linear parameters."""
        if self.theta is None:
            return torch.zeros(x.shape[0], 1, device=x.device)
        
        x_flat = x.view(x.size(0), -1)
        return x_flat @ self.theta

import numpy as np
from typing import Tuple, Optional, Callable, Union

from .types import (
    ManifoldConfig,
    DecompositionMethod,
    ProjectionResult,
    CorrectionResult,
    HAS_TORCH,
    ArrayType
)

if HAS_TORCH:
    import torch

class ManifoldOperator:
    def __init__(self, config: Optional[ManifoldConfig] = None):
        self.config = config or ManifoldConfig()

    def compute_null_space(
        self,
        jacobian: ArrayType,
        method: Optional[DecompositionMethod] = None
    ) -> ArrayType:
        """
        Args:
        Returns:
            null_space_basis: N_c, shape (state_dim, null_dim)
                             null_dim = state_dim - rank(J_c)
        """
        method = method or self.config.decomposition_method
        if isinstance(method, str):
            try:
                method = DecompositionMethod(method)
            except ValueError:
                method = DecompositionMethod.SVD
        is_torch = HAS_TORCH and isinstance(jacobian, torch.Tensor)
        if is_torch:
            return self._compute_null_space_torch(jacobian, method)
        else:
            return self._compute_null_space_numpy(np.asarray(jacobian), method)

    def _compute_null_space_numpy(
        self,
        jacobian: np.ndarray,
        method: DecompositionMethod
    ) -> np.ndarray:
        if method == DecompositionMethod.SVD:
            return self._null_space_svd_numpy(jacobian)
        elif method == DecompositionMethod.QR:
            return self._null_space_qr_numpy(jacobian)
        elif method == DecompositionMethod.RCEF:
            return self._null_space_rcef_numpy(jacobian)
        else:
            raise ValueError(f"Unknown method: {method}")

    def _compute_null_space_torch(
        self,
        jacobian: 'torch.Tensor',
        method: DecompositionMethod
    ) -> 'torch.Tensor':
        if method == DecompositionMethod.SVD:
            return self._null_space_svd_torch(jacobian)
        elif method == DecompositionMethod.QR:
            return self._null_space_qr_torch(jacobian)
        elif method == DecompositionMethod.RCEF:
            return self._null_space_rcef_torch(jacobian)
        else:
            raise ValueError(f"Unknown method: {method}")

    def _null_space_svd_numpy(self, jacobian: np.ndarray) -> np.ndarray:
        U, S, Vh = np.linalg.svd(jacobian, full_matrices=True)
        rank = np.sum(S > self.config.numerical_eps)
        return Vh[rank:, :].T

    def _null_space_qr_numpy(self, jacobian: np.ndarray) -> np.ndarray:
        m, n = jacobian.shape
        Q, R = np.linalg.qr(jacobian.T, mode='complete')
        diag_R = np.abs(np.diag(R[:min(n, m), :]))
        rank = np.sum(diag_R > self.config.numerical_eps)
        return Q[:, rank:]

    def _null_space_rcef_numpy(self, jacobian: np.ndarray) -> np.ndarray:
        null_space = self._null_space_svd_numpy(jacobian)
        if null_space.shape[1] == 0:
            return null_space
        Q, R = np.linalg.qr(null_space)
        signs = np.sign(np.diag(R))
        signs[signs == 0] = 1
        return Q * signs

    def _null_space_svd_torch(self, jacobian: 'torch.Tensor') -> 'torch.Tensor':
        U, S, Vh = torch.linalg.svd(jacobian, full_matrices=True)
        rank = torch.sum(S > self.config.numerical_eps).item()
        return Vh[rank:, :].T

    def _null_space_qr_torch(self, jacobian: 'torch.Tensor') -> 'torch.Tensor':
        m, n = jacobian.shape
        Q, R = torch.linalg.qr(jacobian.T, mode='complete')
        diag_R = torch.abs(torch.diag(R[:min(n, m), :]))
        rank = torch.sum(diag_R > self.config.numerical_eps).item()
        return Q[:, rank:]

    def _null_space_rcef_torch(self, jacobian: 'torch.Tensor') -> 'torch.Tensor':
        null_space = self._null_space_svd_torch(jacobian)
        if null_space.shape[1] == 0:
            return null_space
        Q, R = torch.linalg.qr(null_space)
        signs = torch.sign(torch.diag(R))
        signs[signs == 0] = 1
        return Q * signs.unsqueeze(0)

    def project_to_tangent(
        self,
        gradient: ArrayType,
        null_space_basis: ArrayType
    ) -> ProjectionResult:
        """
        g_projected = N_c @ (N_c^T @ g)
        Args:
            null_space_basis: N_c, shape (state_dim, null_dim)
        Returns:
            ProjectionResult
        """
        is_torch = HAS_TORCH and isinstance(gradient, torch.Tensor)
        if null_space_basis.shape[1] == 0:
            if is_torch:
                return ProjectionResult(
                    projected_gradient=torch.zeros_like(gradient),
                    null_space_basis=null_space_basis,
                    tangent_component=torch.tensor([], device=gradient.device)
                )
            else:
                return ProjectionResult(
                    projected_gradient=np.zeros_like(gradient),
                    null_space_basis=null_space_basis,
                    tangent_component=np.array([])
                )
        alpha = null_space_basis.T @ gradient
        projected = null_space_basis @ alpha
        return ProjectionResult(
            projected_gradient=projected,
            null_space_basis=null_space_basis,
            tangent_component=alpha
        )

    def tangent_step(
        self,
        state: ArrayType,
        projected_gradient: ArrayType,
        step_size: float
    ) -> ArrayType:
        """s' = s + η * g_projected"""
        return state + step_size * projected_gradient

    def manifold_correction(
        self,
        state: ArrayType,
        constraint_fn: Callable[[ArrayType], Tuple[ArrayType, ArrayType]],
        max_iters: Optional[int] = None,
        tolerance: Optional[float] = None
    ) -> CorrectionResult:
        """
        Args:
            constraint_fn: state -> (residual, jacobian)
        Returns:
            CorrectionResult
        """
        max_iters = max_iters or self.config.correction_max_iters
        tolerance = tolerance or self.config.correction_tolerance
        K_c = self.config.correction_gain
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        if is_torch:
            current = state.clone()
        else:
            current = state.copy()
        for i in range(max_iters):
            residual, jacobian = constraint_fn(current)
            if is_torch:
                violation = torch.norm(residual).item()
            else:
                violation = float(np.linalg.norm(residual))
            if violation < tolerance:
                return CorrectionResult(
                    corrected_state=current,
                    num_iterations=i + 1,
                    final_violation=violation,
                    converged=True
                )
            # Newton-Raphson: Δs = -J_c^† @ (K_c * c)
            if is_torch:
                jacobian_pinv = torch.linalg.pinv(jacobian)
                correction = jacobian_pinv @ (K_c * residual)
            else:
                jacobian_pinv = np.linalg.pinv(jacobian)
                correction = jacobian_pinv @ (K_c * residual)
            current = current - correction
        residual, _ = constraint_fn(current)
        if is_torch:
            final_violation = torch.norm(residual).item()
        else:
            final_violation = float(np.linalg.norm(residual))
        return CorrectionResult(
            corrected_state=current,
            num_iterations=max_iters,
            final_violation=final_violation,
            converged=False
        )

    def compute_pseudo_inverse(
        self,
        jacobian: ArrayType,
        damping: float = 0.0
    ) -> ArrayType:
        is_torch = HAS_TORCH and isinstance(jacobian, torch.Tensor)
        if damping > 0:
            JJT = jacobian @ jacobian.T
            m = JJT.shape[0]
            if is_torch:
                JJT_damped = JJT + damping * torch.eye(m, device=jacobian.device)
                return jacobian.T @ torch.linalg.inv(JJT_damped)
            else:
                JJT_damped = JJT + damping * np.eye(m)
                return jacobian.T @ np.linalg.inv(JJT_damped)
        else:
            if is_torch:
                return torch.linalg.pinv(jacobian)
            else:
                return np.linalg.pinv(jacobian)

def compute_null_space(
    jacobian: ArrayType,
    method: str = 'svd',
    eps: float = 1e-8
) -> ArrayType:
    config = ManifoldConfig(
        decomposition_method=DecompositionMethod(method),
        numerical_eps=eps
    )
    op = ManifoldOperator(config)
    return op.compute_null_space(jacobian)

def project_gradient(
    gradient: ArrayType,
    constraint_jacobian: ArrayType,
    method: str = 'svd'
) -> ProjectionResult:
    """
    Args:
        gradient: ∇J_danger
        constraint_jacobian: J_c
    """
    config = ManifoldConfig(decomposition_method=DecompositionMethod(method))
    op = ManifoldOperator(config)
    null_space = op.compute_null_space(constraint_jacobian)
    return op.project_to_tangent(gradient, null_space)

def project_to_manifold(
    state: ArrayType,
    constraint_fn: Callable[[ArrayType], Tuple[ArrayType, ArrayType]],
    max_iters: int = 10,
    tolerance: float = 1e-6
) -> CorrectionResult:
    config = ManifoldConfig(
        correction_max_iters=max_iters,
        correction_tolerance=tolerance
    )
    op = ManifoldOperator(config)
    return op.manifold_correction(state, constraint_fn)

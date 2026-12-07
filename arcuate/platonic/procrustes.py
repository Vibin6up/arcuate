"""Platonic representation alignment and Woodbury null-space memory editing.

Implements centered Procrustes, PCA-reduced Procrustes, regularized whitened
Procrustes (Divergent Labs Eq. 02), linear affine chain composition, exact
Woodbury push-through null-space imprinting (Divergent Labs Eq. 04), and
geometric diagnostics (participation ratio, linear CKA, cosine retrieval).

All internal SVD, eigendecomposition, and linear system solves run in
``torch.float64`` for numerical stability.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

_PASSTHROUGH_DTYPES = (torch.float32, torch.bfloat16, torch.float64)


def _resolve_dtype(requested: torch.dtype | None, reference: torch.Tensor) -> torch.dtype:
    """Resolve output dtype from explicit request or reference tensor dtype."""
    if requested is not None:
        return requested
    if reference.dtype in _PASSTHROUGH_DTYPES:
        return reference.dtype
    return torch.float64


def _validate_paired_2d(X: torch.Tensor, Y: torch.Tensor) -> None:
    """Validate that X and Y are non-empty 2D matrices with matching row counts."""
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got X.ndim={X.ndim}, Y.ndim={Y.ndim}")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"Sample count mismatch: X has {X.shape[0]}, Y has {Y.shape[0]}")
    if X.shape[0] == 0:
        raise ValueError("Cannot fit alignment on empty tensors (N=0)")


@dataclass
class PlatonicMap:
    """Affine Procrustes alignment map between spaces A and B.

    Attributes:
        mu_a: Source mean vector of shape ``[d_a]``.
        mu_b: Target mean vector of shape ``[d_b]``.
        rotation: Semi-orthogonal matrix ``[d_a, d_b]`` in ambient space, or
            orthogonal ``[r, r]`` matrix in PCA space when ``pca_a`` and
            ``pca_b`` are set.
        scale: Scalar Frobenius spread ratio.
        pca_a: Optional source PCA basis of shape ``[d_a, r]``.
        pca_b: Optional target PCA basis of shape ``[d_b, r]``.
        rank_pca: Optional PCA truncation rank ``r``.
    """

    mu_a: torch.Tensor
    mu_b: torch.Tensor
    rotation: torch.Tensor
    scale: float
    pca_a: torch.Tensor | None = None
    pca_b: torch.Tensor | None = None
    rank_pca: int | None = None

    @property
    def operator(self) -> torch.Tensor:
        """Unscaled linear alignment matrix ``[d_a, d_b]``."""
        if self.pca_a is not None and self.pca_b is not None:
            return self.pca_a @ self.rotation @ self.pca_b.T
        return self.rotation

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> PlatonicMap:
        """Return a copy with tensors moved/cast to ``device`` and ``dtype``."""
        return PlatonicMap(
            mu_a=self.mu_a.to(device=device, dtype=dtype),
            mu_b=self.mu_b.to(device=device, dtype=dtype),
            rotation=self.rotation.to(device=device, dtype=dtype),
            scale=self.scale,
            pca_a=None if self.pca_a is None else self.pca_a.to(device=device, dtype=dtype),
            pca_b=None if self.pca_b is None else self.pca_b.to(device=device, dtype=dtype),
            rank_pca=self.rank_pca,
        )

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``x`` (``[..., d_a]``) into space B (``[..., d_b]``)."""
        orig_dtype = x.dtype
        dev = x.device
        xc = x.to(dtype=torch.float64) - self.mu_a.to(device=dev, dtype=torch.float64)
        if self.pca_a is not None and self.pca_b is not None:
            pca_a = self.pca_a.to(device=dev, dtype=torch.float64)
            rot = self.rotation.to(device=dev, dtype=torch.float64)
            pca_b = self.pca_b.to(device=dev, dtype=torch.float64)
            mapped = ((xc @ pca_a) @ rot) @ pca_b.T
        else:
            rot = self.rotation.to(device=dev, dtype=torch.float64)
            mapped = xc @ rot
        out = self.mu_b.to(device=dev, dtype=torch.float64) + float(self.scale) * mapped
        return out.to(dtype=orig_dtype)


@dataclass
class WhitenedPlatonicMap:
    """Whitened Procrustes composite affine map between spaces A and B.

    Attributes:
        mu_a: Source mean vector of shape ``[d_a]``.
        mu_b: Target mean vector of shape ``[d_b]``.
        operator: Composite linear operator ``M`` of shape ``[d_a, d_b]`` with
            scale folded in.
        alpha: Whitening exponent used during fitting.
        gamma: Relative Tikhonov regularization factor used during fitting.
        scale: Scalar spread ratio folded into ``operator``.
        rank: Optional SVD truncation rank used during fitting.
    """

    mu_a: torch.Tensor
    mu_b: torch.Tensor
    operator: torch.Tensor
    alpha: float
    gamma: float
    scale: float
    rank: int | None = None

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> WhitenedPlatonicMap:
        """Return a copy with tensors moved/cast to ``device`` and ``dtype``."""
        return WhitenedPlatonicMap(
            mu_a=self.mu_a.to(device=device, dtype=dtype),
            mu_b=self.mu_b.to(device=device, dtype=dtype),
            operator=self.operator.to(device=device, dtype=dtype),
            alpha=self.alpha,
            gamma=self.gamma,
            scale=self.scale,
            rank=self.rank,
        )

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``x`` (``[..., d_a]``) into space B (``[..., d_b]``)."""
        orig_dtype = x.dtype
        dev = x.device
        xc = x.to(dtype=torch.float64) - self.mu_a.to(device=dev, dtype=torch.float64)
        op = self.operator.to(device=dev, dtype=torch.float64)
        out = self.mu_b.to(device=dev, dtype=torch.float64) + xc @ op
        return out.to(dtype=orig_dtype)


def participation_ratio(X: torch.Tensor) -> float:
    """Compute effective dimensionality (participation ratio) of centered ``X``.

    Args:
        X: Activation matrix of shape ``[N, D]``.

    Returns:
        Participation ratio ``(sum(s^2))^2 / (sum(s^4) + 1e-12)``.
    """
    if X.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got X.ndim={X.ndim}")
    if X.shape[0] == 0:
        raise ValueError("Cannot compute participation_ratio on empty tensor (N=0)")
    x64 = X.to(dtype=torch.float64)
    xc = x64 - x64.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    s2 = s * s
    pr = (s2.sum() ** 2) / ((s2 * s2).sum() + 1e-12)
    return float(pr.item())


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Compute linear Centered Kernel Alignment (CKA) between ``X`` and ``Y``.

    Args:
        X: Matrix of shape ``[N, d_a]``.
        Y: Matrix of shape ``[N, d_b]``.

    Returns:
        Scalar linear CKA similarity in ``[0.0, 1.0]``.
    """
    _validate_paired_2d(X, Y)
    x64 = X.to(dtype=torch.float64)
    y64 = Y.to(dtype=torch.float64)
    xc = x64 - x64.mean(dim=0, keepdim=True)
    yc = y64 - y64.mean(dim=0, keepdim=True)

    n_samples, d_a = xc.shape
    d_b = yc.shape[1]
    if n_samples < min(d_a, d_b):
        k_x = xc @ xc.T
        k_y = yc @ yc.T
        num = (k_x * k_y).sum()
        denom = torch.linalg.norm(k_x) * torch.linalg.norm(k_y) + 1e-12
    else:
        cross = xc.T @ yc
        num = (cross * cross).sum()
        denom = torch.linalg.norm(xc.T @ xc) * torch.linalg.norm(yc.T @ yc) + 1e-12

    cka = float((num / denom).item())
    return max(0.0, min(1.0, cka))


def fit_centered_procrustes(
    X: torch.Tensor,
    Y: torch.Tensor,
    rank_pca: int | None = None,
    dtype: torch.dtype | None = None,
) -> PlatonicMap:
    """Fit centered orthogonal/semi-orthogonal Procrustes map ``X -> Y``.

    Args:
        X: Source activations of shape ``[N, d_a]``.
        Y: Target activations of shape ``[N, d_b]``.
        rank_pca: If provided and strictly less than ``min(N, d_a, d_b)``,
            project both spaces onto their top ``rank_pca`` principal axes
            and solve Procrustes inside the ``r``-dimensional subspace.
        dtype: Optional output dtype for stored map tensors. Defaults to
            ``X.dtype`` (for float32/bfloat16/float64).

    Returns:
        Fitted :class:`PlatonicMap`.
    """
    _validate_paired_2d(X, Y)
    if rank_pca is not None and rank_pca <= 0:
        raise ValueError(f"rank_pca must be positive, got {rank_pca}")

    out_dtype = _resolve_dtype(dtype, X)
    x64 = X.to(dtype=torch.float64)
    y64 = Y.to(dtype=torch.float64)

    mu_a = x64.mean(dim=0)
    mu_b = y64.mean(dim=0)
    xc = x64 - mu_a
    yc = y64 - mu_b

    n_samples, d_a = xc.shape
    d_b = yc.shape[1]

    if rank_pca is not None and rank_pca < min(n_samples, d_a, d_b):
        _, _, vha = torch.linalg.svd(xc, full_matrices=False)
        _, _, vhb = torch.linalg.svd(yc, full_matrices=False)
        pca_a = vha[:rank_pca, :].T
        pca_b = vhb[:rank_pca, :].T
        xc_r = xc @ pca_a
        yc_r = yc @ pca_b
        u, _, vh = torch.linalg.svd(xc_r.T @ yc_r, full_matrices=False)
        rot = u @ vh
        scale = float((torch.linalg.norm(yc_r) / (torch.linalg.norm(xc_r) + 1e-12)).item())
        return PlatonicMap(
            mu_a=mu_a.to(dtype=out_dtype),
            mu_b=mu_b.to(dtype=out_dtype),
            rotation=rot.to(dtype=out_dtype),
            scale=scale,
            pca_a=pca_a.to(dtype=out_dtype),
            pca_b=pca_b.to(dtype=out_dtype),
            rank_pca=rank_pca,
        )

    u, _, vh = torch.linalg.svd(xc.T @ yc, full_matrices=False)
    rot = u @ vh
    scale = float((torch.linalg.norm(yc) / (torch.linalg.norm(xc) + 1e-12)).item())
    return PlatonicMap(
        mu_a=mu_a.to(dtype=out_dtype),
        mu_b=mu_b.to(dtype=out_dtype),
        rotation=rot.to(dtype=out_dtype),
        scale=scale,
        pca_a=None,
        pca_b=None,
        rank_pca=rank_pca,
    )


def fit_whitened_procrustes(
    X: torch.Tensor,
    Y: torch.Tensor,
    alpha: float = 0.5,
    gamma: float = 1e-2,
    rank: int | None = None,
    dtype: torch.dtype | None = None,
) -> WhitenedPlatonicMap:
    """Fit regularized whitened Procrustes map ``X -> Y`` (Divergent Labs Eq. 02).

    Args:
        X: Source activations of shape ``[N, d_a]``.
        Y: Target activations of shape ``[N, d_b]``.
        alpha: Whitening exponent. ``0.0`` recovers centered PCA Procrustes;
            ``1.0`` applies full regularized covariance whitening.
        gamma: Relative Tikhonov floor scaled by mean squared singular value.
        rank: Optional truncation rank on the thin SVDs of ``Xc`` and ``Yc``.
        dtype: Optional output dtype for stored map tensors.

    Returns:
        Fitted :class:`WhitenedPlatonicMap`.
    """
    _validate_paired_2d(X, Y)
    if rank is not None and rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    if gamma < 0.0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")

    out_dtype = _resolve_dtype(dtype, X)
    x64 = X.to(dtype=torch.float64)
    y64 = Y.to(dtype=torch.float64)

    mu_a = x64.mean(dim=0)
    mu_b = y64.mean(dim=0)
    xc = x64 - mu_a
    yc = y64 - mu_b

    _, sigma_a, vha = torch.linalg.svd(xc, full_matrices=False)
    _, sigma_b, vhb = torch.linalg.svd(yc, full_matrices=False)
    v_a = vha.T
    v_b = vhb.T

    if rank is not None:
        r_a = min(rank, sigma_a.numel())
        r_b = min(rank, sigma_b.numel())
        sigma_a = sigma_a[:r_a]
        v_a = v_a[:, :r_a]
        sigma_b = sigma_b[:r_b]
        v_b = v_b[:, :r_b]

    var_a = sigma_a * sigma_a
    var_b = sigma_b * sigma_b
    gamma_a = (gamma * var_a.mean()).clamp_min(1e-12)
    gamma_b = (gamma * var_b.mean()).clamp_min(1e-12)

    w_a = (var_a + gamma_a).pow(-0.5 * alpha)
    w_b_inv = (var_b + gamma_b).pow(-0.5 * alpha)
    w_b_pos = (var_b + gamma_b).pow(0.5 * alpha)

    x_tilde = (xc @ v_a) * w_a
    y_tilde = (yc @ v_b) * w_b_inv

    u, _, vh = torch.linalg.svd(x_tilde.T @ y_tilde, full_matrices=False)
    rot = u @ vh

    # ||Xc @ M_unscaled||_F == ||(X_tilde @ R) * w_b_pos||_F because V_b has orthonormal columns.
    mapped_norm = torch.linalg.norm((x_tilde @ rot) * w_b_pos)
    scale = float((torch.linalg.norm(yc) / (mapped_norm + 1e-12)).item())
    operator = (scale * (((v_a * w_a) @ rot) * w_b_pos)) @ v_b.T

    return WhitenedPlatonicMap(
        mu_a=mu_a.to(dtype=out_dtype),
        mu_b=mu_b.to(dtype=out_dtype),
        operator=operator.to(dtype=out_dtype),
        alpha=float(alpha),
        gamma=float(gamma),
        scale=scale,
        rank=rank,
    )


def _effective_linear_operator(m: PlatonicMap | WhitenedPlatonicMap) -> torch.Tensor:
    """Return ``float64`` linear matrix ``M`` such that ``y = mu_b + (x - mu_a) @ M``."""
    if isinstance(m, PlatonicMap):
        return float(m.scale) * m.operator.to(dtype=torch.float64)
    return m.operator.to(dtype=torch.float64)


def compose_platonic_chain(
    map_ab: PlatonicMap | WhitenedPlatonicMap,
    map_bc: PlatonicMap | WhitenedPlatonicMap,
    dtype: torch.dtype | None = None,
) -> WhitenedPlatonicMap:
    """Compose ``A -> B`` and ``B -> C`` affine maps into a single ``A -> C`` map.

    Composes ``y = mu_b_ab + (x - mu_a) @ M_ab`` and
    ``z = mu_c + (y - mu_b_bc) @ M_bc`` into
    ``z = mu_c_eff + (x - mu_a) @ (M_ab @ M_bc)``.
    """
    if map_ab.mu_b.shape != map_bc.mu_a.shape:
        raise ValueError(
            f"Chain dimension mismatch: map_ab.mu_b={tuple(map_ab.mu_b.shape)} "
            f"vs map_bc.mu_a={tuple(map_bc.mu_a.shape)}"
        )

    out_dtype = _resolve_dtype(dtype, map_ab.mu_a)
    m_ab = _effective_linear_operator(map_ab)
    m_bc = _effective_linear_operator(map_bc).to(device=m_ab.device)
    if m_ab.shape[1] != m_bc.shape[0]:
        raise ValueError(
            f"Operator shape mismatch: {tuple(m_ab.shape)} vs {tuple(m_bc.shape)}"
        )

    m_ac = m_ab @ m_bc
    mu_b_ab = map_ab.mu_b.to(device=m_ab.device, dtype=torch.float64)
    mu_b_bc = map_bc.mu_a.to(device=m_ab.device, dtype=torch.float64)
    mu_c = map_bc.mu_b.to(device=m_ab.device, dtype=torch.float64)
    mu_c_eff = mu_c + (mu_b_ab - mu_b_bc) @ m_bc

    alpha = getattr(map_bc, "alpha", getattr(map_ab, "alpha", 0.0))
    gamma = getattr(map_bc, "gamma", getattr(map_ab, "gamma", 0.0))

    return WhitenedPlatonicMap(
        mu_a=map_ab.mu_a.to(device=m_ab.device, dtype=out_dtype),
        mu_b=mu_c_eff.to(dtype=out_dtype),
        operator=m_ac.to(dtype=out_dtype),
        alpha=float(alpha),
        gamma=float(gamma),
        scale=float(map_ab.scale * map_bc.scale),
    )


def woodbury_nullspace_imprint(
    K_edit: torch.Tensor,
    R_target_gap: torch.Tensor,
    K_bg: torch.Tensor | None = None,
    lam: float = 10.0,
    mu: float = 1e-1,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute exact Woodbury push-through weight update (Divergent Labs Eq. 04).

    Solves the null-space-constrained least-squares objective:
    ``min_dW ||dW K_edit - R_target_gap||_F^2 + (lam / N_bg) ||dW K_bg||_F^2 + mu ||dW||_F^2``
    via the exact Woodbury push-through identity without forming ``d_ff x d_ff`` matrices.

    Args:
        K_edit: Edit key matrix of shape ``[d_ff, m]``.
        R_target_gap: Residual target gap matrix of shape ``[d_out, m]``.
        K_bg: Optional background key matrix of shape ``[d_ff, N_bg]``.
        lam: Background null-space penalty weight.
        mu: Ridge damping parameter (must be positive).
        dtype: Optional output dtype; defaults to ``K_edit.dtype`` when
            ``float32``, ``bfloat16``, or ``float64``.

    Returns:
        Weight update ``dW`` of shape ``[d_out, d_ff]``.
    """
    if K_edit.ndim != 2 or R_target_gap.ndim != 2:
        raise ValueError("K_edit and R_target_gap must be 2D tensors")
    if K_edit.shape[1] != R_target_gap.shape[1]:
        raise ValueError(
            f"Edit sample count mismatch: K_edit={tuple(K_edit.shape)}, "
            f"R_target_gap={tuple(R_target_gap.shape)}"
        )
    if mu <= 0.0:
        raise ValueError(f"mu must be positive, got {mu}")
    if lam < 0.0:
        raise ValueError(f"lam must be non-negative, got {lam}")

    out_dtype = _resolve_dtype(dtype, K_edit)
    k_edit64 = K_edit.to(dtype=torch.float64)
    r_gap64 = R_target_gap.to(device=k_edit64.device, dtype=torch.float64)

    if K_bg is not None and K_bg.shape[1] > 0 and lam > 0.0:
        if K_bg.ndim != 2 or K_bg.shape[0] != K_edit.shape[0]:
            raise ValueError(
                f"K_bg shape mismatch: expected [{K_edit.shape[0]}, N_bg], got {tuple(K_bg.shape)}"
            )
        k_bg64 = K_bg.to(device=k_edit64.device, dtype=torch.float64)
        b_bg = k_bg64 / math.sqrt(float(K_bg.shape[1]))
        a_mat = torch.cat([k_edit64, math.sqrt(lam) * b_bg], dim=1)
    else:
        a_mat = k_edit64

    n_cols = a_mat.shape[1]
    eye = torch.eye(n_cols, device=a_mat.device, dtype=torch.float64)
    sys_mat = mu * eye + a_mat.T @ a_mat
    rhs = a_mat.T @ k_edit64

    try:
        x_sol = torch.linalg.solve(sys_mat, rhs)
    except torch.linalg.LinAlgError:
        jitter = 1e-10 * (sys_mat.diagonal().mean().abs().clamp_min(1.0))
        x_sol = torch.linalg.solve(sys_mat + jitter * eye, rhs)

    dw = (1.0 / mu) * r_gap64 @ (k_edit64 - a_mat @ x_sol).T
    return dw.to(dtype=out_dtype)


def retrieval_metrics(Y_hat: torch.Tensor, Y_true: torch.Tensor) -> dict[str, float]:
    """Evaluate cosine Top-1, Top-5 retrieval accuracy, mean cosine, and relative L2 error.

    Args:
        Y_hat: Predicted vectors of shape ``[N, D]``.
        Y_true: Ground-truth vectors of shape ``[N, D]``.

    Returns:
        Dictionary with keys ``top1``, ``top5``, ``mean_cosine``, and ``rel_l2_error``.
    """
    _validate_paired_2d(Y_hat, Y_true)
    if Y_hat.shape[1] != Y_true.shape[1]:
        raise ValueError(
            f"Feature dim mismatch: Y_hat={tuple(Y_hat.shape)}, Y_true={tuple(Y_true.shape)}"
        )

    yh64 = Y_hat.to(dtype=torch.float64)
    yt64 = Y_true.to(device=yh64.device, dtype=torch.float64)

    yh_norm = F.normalize(yh64, dim=-1, eps=1e-12)
    yt_norm = F.normalize(yt64, dim=-1, eps=1e-12)

    n = yh64.shape[0]
    k_top = min(5, n)
    top1_hits = 0
    top5_hits = 0
    cos_sum = 0.0

    chunk_size = 1024
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim_chunk = yh_norm[start:end] @ yt_norm.T
        targets = torch.arange(start, end, device=yh64.device)
        cos_sum += float(sim_chunk[torch.arange(end - start, device=yh64.device), targets].sum().item())
        top1_hits += int((sim_chunk.argmax(dim=1) == targets).sum().item())
        topk_idx = sim_chunk.topk(k_top, dim=1).indices
        top5_hits += int((topk_idx == targets.unsqueeze(1)).any(dim=1).sum().item())

    rel_l2 = float(
        (torch.linalg.norm(yh64 - yt64) / (torch.linalg.norm(yt64) + 1e-12)).item()
    )
    return {
        "top1": top1_hits / float(n),
        "top5": top5_hits / float(n),
        "mean_cosine": cos_sum / float(n),
        "rel_l2_error": rel_l2,
    }


__all__ = [
    "PlatonicMap",
    "WhitenedPlatonicMap",
    "compose_platonic_chain",
    "fit_centered_procrustes",
    "fit_whitened_procrustes",
    "linear_cka",
    "participation_ratio",
    "retrieval_metrics",
    "woodbury_nullspace_imprint",
]

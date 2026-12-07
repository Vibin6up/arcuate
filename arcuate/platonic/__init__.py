"""Platonic representation alignment and null-space imprinting primitives."""

from __future__ import annotations

from arcuate.platonic.procrustes import (
    PlatonicMap,
    WhitenedPlatonicMap,
    compose_platonic_chain,
    fit_centered_procrustes,
    fit_whitened_procrustes,
    linear_cka,
    participation_ratio,
    retrieval_metrics,
    woodbury_nullspace_imprint,
)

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

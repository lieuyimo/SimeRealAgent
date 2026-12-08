"""Neuro-Symbolic EVOI WebAR Agent package for #Innov26.WebAR."""

from .types import (
    Checkpoint,
    Disposition,
    Hypothesis,
    ObservationFeatures,
    RelookDecision,
    UserOrder,
    ViewSpec,
)
from .scorer import (
    hole_world_pos,
    nearest_hole,
    score_episode_dispositions,
    score_tube_placement,
)
from .gateway import (
    BudgetExhaustedError,
    CausalProtocolError,
    ObservationGateway,
)
from .perception import (
    bayesian_update_belief,
    build_candidate_belief,
    calibrate_view_visibility_from_pilot,
    extract_rgb_visibility,
)
from .evoi import (
    DEFAULT_LOSS,
    EntropyRelookPolicy,
    EVOIAgentPolicy,
    FixedRelookPolicy,
    NoRelookPolicy,
    best_disposition,
    compute_evoi,
    expected_risk,
    shannon_entropy,
)

__all__ = [
    "BudgetExhaustedError",
    "CausalProtocolError",
    "Checkpoint",
    "DEFAULT_LOSS",
    "Disposition",
    "EVOIAgentPolicy",
    "EntropyRelookPolicy",
    "FixedRelookPolicy",
    "Hypothesis",
    "NoRelookPolicy",
    "ObservationFeatures",
    "ObservationGateway",
    "RelookDecision",
    "UserOrder",
    "ViewSpec",
    "bayesian_update_belief",
    "best_disposition",
    "build_candidate_belief",
    "calibrate_view_visibility_from_pilot",
    "compute_evoi",
    "expected_risk",
    "extract_rgb_visibility",
    "hole_world_pos",
    "nearest_hole",
    "score_episode_dispositions",
    "score_tube_placement",
    "shannon_entropy",
]

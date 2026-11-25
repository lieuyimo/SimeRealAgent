"""Experimental shared vision/physics encoder with an explicit rollout state."""

from __future__ import annotations

from typing import Any

from webar_bbo.protocol import PARAM_NAMES, StageName
from webar_bbo.virtual_space import SCENE_FEATURE_DIM


def build_torch_temporal_scene_model(latent_dim: int = 64, click_dim: int = 6) -> Any:
    """Use an aligned scene frame and feature vector with separate prediction and observation steps.

    Reset the recurrent state for each episode. Prediction of candidates leaves
    the state unchanged. Call observe only for the candidate actually executed.
    """
    import torch
    from torch import nn

    stages = len(StageName)

    class TemporalSceneModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rgb = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.SiLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
                nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            )
            self.scene = nn.Sequential(
                nn.Linear(48 * 4 * 4 + SCENE_FEATURE_DIM, latent_dim),
                nn.LayerNorm(latent_dim), nn.SiLU(),
            )
            self.ground = nn.Sequential(
                nn.Linear(latent_dim + click_dim, latent_dim), nn.SiLU(), nn.Linear(latent_dim, 3),
            )
            self.physics = nn.Sequential(
                nn.Linear(2 * latent_dim + len(PARAM_NAMES) + 1, latent_dim), nn.SiLU(),
                nn.Linear(latent_dim, stages * 2),
            )
            self.state = nn.GRUCell(latent_dim + len(PARAM_NAMES) + stages * 2, latent_dim)

        def encode(self, rgb: Any, features: Any) -> Any:
            return self.scene(torch.cat((self.rgb(rgb), features), dim=-1))

        def initial_state(self, scene: Any) -> Any:
            return torch.zeros_like(scene)

        def predict_grounding(self, scene: Any, click: Any) -> Any:
            return self.ground(torch.cat((scene, click), dim=-1))

        def predict_physics(
            self, scene: Any, belief: Any, params: Any, round_progress: Any | None = None,
        ) -> tuple[Any, Any]:
            """Return per-stage margin means and log variances."""
            if round_progress is None:
                round_progress = torch.zeros_like(params[..., :1])
            pred = self.physics(torch.cat((scene, belief, params, round_progress), dim=-1))
            mean, log_variance = pred.chunk(2, dim=-1)
            return mean, log_variance.clamp(-8.0, 4.0)

        def observe(self, scene: Any, belief: Any, params: Any, margins: Any, executed: Any) -> Any:
            """Update from executed margins and their mask, ignoring unobserved stages."""
            observed = executed.bool()
            evidence = torch.where(observed, margins, torch.zeros_like(margins))
            return self.state(torch.cat((scene, params, evidence, observed.to(margins.dtype)), dim=-1), belief)

    return TemporalSceneModel()

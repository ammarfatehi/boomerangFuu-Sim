"""Training SDK and submission wrappers for Boomerang Fu AI Competition."""

from training.agents import (
    ACTION_DIM,
    ACTION_HIGH,
    ACTION_LOW,
    OBS_DIM,
    OBS_DIM_V2,
    BaseAgent,
    agent_obs_version,
    obs_dim_for_version,
    NumpyMLPSubmission,
    OnnxAgent,
    TorchAgent,
    load_agent,
)

__all__ = [
    "ACTION_DIM",
    "ACTION_HIGH",
    "ACTION_LOW",
    "OBS_DIM",
    "OBS_DIM_V2",
    "agent_obs_version",
    "obs_dim_for_version",
    "BaseAgent",
    "NumpyMLPSubmission",
    "OnnxAgent",
    "TorchAgent",
    "load_agent",
]

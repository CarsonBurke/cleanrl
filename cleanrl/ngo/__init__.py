"""Unified K=1 Zero-EMA Bayesian Critic + Online Learned Optimizer (NGO) package."""

from cleanrl.ngo.k1_zeroema_critic_v1 import (
    K1CriticConfig,
    K1PureQCritic,
    K1ZeroEMAKalmanCritic,
    apply_woodbury_drift,
    compress_trunk_precision,
    phi_rank_loss_1d,
)

from cleanrl.ngo.k1_zeroema_muon_critic_v1 import (
    K1CleanPureQNet,
    K1MuonCriticConfig,
    K1ZeroEMAMuonCritic,
)

__all__ = [
    "K1CriticConfig",
    "K1PureQCritic",
    "K1ZeroEMAKalmanCritic",
    "K1CleanPureQNet",
    "K1MuonCriticConfig",
    "K1ZeroEMAMuonCritic",
    "apply_woodbury_drift",
    "compress_trunk_precision",
    "phi_rank_loss_1d",
]

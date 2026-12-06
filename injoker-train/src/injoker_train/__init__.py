"""Decision Transformer PyTorch training pipeline for Dota 2 Invoker (Parquet schema_version=2)."""

from injoker_train.dataset import InvokerTrajectoryDataset, create_dataloaders, split_match_ids
from injoker_train.eval import EvalMetrics, evaluate_model
from injoker_train.features import FeatureDims, SCHEMA_VERSION_EXPECTED
from injoker_train.loss import WeightedActionLoss, build_token_loss_weights
from injoker_train.model import InvokerDecisionTransformer, ModelConfig
from injoker_train.tokens import (
    COMBAT_SPELL_TOKEN_IDS,
    TARGET_TOKEN_IDS,
    VOCAB_SIZE,
    GrammarFSM,
    GrammarState,
)

__all__ = [
    "COMBAT_SPELL_TOKEN_IDS",
    "EvalMetrics",
    "FeatureDims",
    "GrammarFSM",
    "GrammarState",
    "InvokerDecisionTransformer",
    "InvokerTrajectoryDataset",
    "ModelConfig",
    "SCHEMA_VERSION_EXPECTED",
    "TARGET_TOKEN_IDS",
    "VOCAB_SIZE",
    "WeightedActionLoss",
    "build_token_loss_weights",
    "create_dataloaders",
    "evaluate_model",
    "split_match_ids",
]

"""Decision Transformer PyTorch training pipeline for Dota 2 Invoker (Parquet schema_version=2)."""

from injoker_train.dataset import InvokerTrajectoryDataset, create_dataloaders, split_match_ids
from injoker_train.eval import (
    ActionDistribution,
    EvalMetrics,
    QualitativeFrame,
    RtgSensitivity,
    evaluate_model,
    format_eval_report,
)
from injoker_train.features import FeatureDims, SCHEMA_VERSION_EXPECTED
from injoker_train.loss import WeightedActionLoss, build_token_loss_weights
from injoker_train.model import InvokerDecisionTransformer, ModelConfig
from injoker_train.tokens import (
    COMBAT_SPELL_TOKEN_IDS,
    TARGET_TOKEN_IDS,
    VOCAB_SIZE,
    GrammarFSM,
    GrammarState,
    decode_phrase,
    token_id_to_name,
)

__all__ = [
    "ActionDistribution",
    "COMBAT_SPELL_TOKEN_IDS",
    "EvalMetrics",
    "FeatureDims",
    "GrammarFSM",
    "GrammarState",
    "InvokerDecisionTransformer",
    "InvokerTrajectoryDataset",
    "ModelConfig",
    "QualitativeFrame",
    "RtgSensitivity",
    "SCHEMA_VERSION_EXPECTED",
    "TARGET_TOKEN_IDS",
    "VOCAB_SIZE",
    "WeightedActionLoss",
    "build_token_loss_weights",
    "create_dataloaders",
    "decode_phrase",
    "evaluate_model",
    "format_eval_report",
    "split_match_ids",
    "token_id_to_name",
]

"""Two-stage Decision Transformer (Spatial Entity Encoder -> Temporal Causal Transformer -> Action Decoder)."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn

from injoker_train.features import (
    CREEP_KIND_VOCAB_SIZE,
    FEATURE_DIMS,
    FeatureDims,
    HERO_VOCAB_SIZE,
    ITEM_EMBED_VOCAB_SIZE,
    MAX_ACTION_PHRASE_LEN,
    ORB_EMBED_VOCAB_SIZE,
    RUNE_TYPE_VOCAB_SIZE,
    SPELL_EMBED_VOCAB_SIZE,
    STRUCT_KIND_VOCAB_SIZE,
)
from injoker_train.tokens import PAD_ID, TARGET_REF_NUM_EMBEDDINGS, VOCAB_SIZE

# Total spatial entity tokens per tick:
# 1 Self + 4 Allies + 5 Enemies + 2 Forge + 16 AllyCreeps + 16 EnemyCreeps
# + 4 AllyStruct + 4 EnemyStruct + 12 Projectiles + 2 Runes + 6 AllyWards = 72
NUM_SPATIAL_TOKENS: int = 72
NUM_ENTITY_TYPES: int = 11
# sin/cos of Invoker facing inside `self_cont` (see features.encode_table_features).
SELF_FACING_SLICE = slice(9, 11)


@dataclass(frozen=True)
class ModelConfig:
    """Architecture presets tuned for 100-match verification (~16M base) up to 3000-match scaling."""

    d_model: int = 384
    n_heads: int = 8
    n_spatial_layers: int = 2
    n_temporal_layers: int = 6
    n_decoder_layers: int = 2
    d_ff: int = 1536
    dropout: float = 0.1
    context_len: int = 32
    max_phrase_len: int = MAX_ACTION_PHRASE_LEN
    vocab_size: int = VOCAB_SIZE
    # Zero Invoker's own facing (self_cont[9:11]) inside the model. checkpoint5000 learned
    # "keep walking where you face" from it and wandered in live play (feedback loop).
    # Stored in the checkpoint cfg, so serving applies it automatically.
    drop_self_facing: bool = False
    # Trained on (state[i-1], action[i]) pairs (see pre_order.py). Serving uses it to decide whether
    # Invoker's own is_attacking can be fed as-is (True) or must be zeroed (older checkpoints).
    pre_order_state: bool = False
    # Feed per-entity HP-trend features (hp_rate.py) to self/hero/creep/structure tokens.
    hp_rate_features: bool = False

    @classmethod
    def from_preset(
        cls,
        preset: str,
        context_len: int = 32,
        d_model_override: int | None = None,
        drop_self_facing: bool = False,
    ) -> ModelConfig:
        presets = {
            "small": cls(
                d_model=256,
                n_heads=8,
                n_spatial_layers=2,
                n_temporal_layers=4,
                n_decoder_layers=2,
                d_ff=768,
                dropout=0.1,
                context_len=context_len,
                drop_self_facing=drop_self_facing,
            ),
            "base": cls(
                d_model=384,
                n_heads=8,
                n_spatial_layers=2,
                n_temporal_layers=6,
                n_decoder_layers=2,
                d_ff=1280,
                dropout=0.1,
                context_len=context_len,
                drop_self_facing=drop_self_facing,
            ),
            "large": cls(
                d_model=512,
                n_heads=8,
                n_spatial_layers=3,
                n_temporal_layers=8,
                n_decoder_layers=3,
                d_ff=2048,
                dropout=0.1,
                context_len=context_len,
                drop_self_facing=drop_self_facing,
            ),
        }
        if preset not in presets:
            raise ValueError(f"Unknown model preset '{preset}', expected one of {list(presets)}")
        cfg = presets[preset]
        if d_model_override is not None:
            cfg = cls(
                d_model=d_model_override,
                n_heads=cfg.n_heads,
                n_spatial_layers=cfg.n_spatial_layers,
                n_temporal_layers=cfg.n_temporal_layers,
                n_decoder_layers=cfg.n_decoder_layers,
                d_ff=d_model_override * 4,
                dropout=cfg.dropout,
                context_len=context_len,
                drop_self_facing=drop_self_facing,
            )
        return cfg


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Computes mean over the second-to-last dimension `[..., S, D]` using boolean `mask [..., S]`."""
    m = mask.unsqueeze(-1).to(dtype=x.dtype)
    denom = m.sum(dim=-2).clamp(min=1.0)
    return (x * m).sum(dim=-2) / denom


def _make_mlp(in_dim: int, d_model: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, d_model),
        nn.LayerNorm(d_model),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_model, d_model),
    )


class SpatialEntityEncoder(nn.Module):
    """Encodes all public game entities at tick `t` into one `d_model` state embedding `s_t`."""

    def __init__(self, cfg: ModelConfig, dims: FeatureDims = FEATURE_DIMS) -> None:
        super().__init__()
        d = cfg.d_model
        self.d_model = d
        self.drop_self_facing = bool(cfg.drop_self_facing)
        self.hp_rate_features = bool(getattr(cfg, "hp_rate_features", False))
        hr = 1 if self.hp_rate_features else 0

        # Discrete ID embeddings (index 0 always reserved for empty/padding)
        self.hero_emb = nn.Embedding(HERO_VOCAB_SIZE, 32, padding_idx=0)
        self.item_emb = nn.Embedding(ITEM_EMBED_VOCAB_SIZE, 24, padding_idx=0)
        self.target_emb = nn.Embedding(TARGET_REF_NUM_EMBEDDINGS, 24, padding_idx=0)
        self.orb_emb = nn.Embedding(ORB_EMBED_VOCAB_SIZE, 16, padding_idx=0)
        self.spell_emb = nn.Embedding(SPELL_EMBED_VOCAB_SIZE, 24, padding_idx=0)
        self.creep_kind_emb = nn.Embedding(CREEP_KIND_VOCAB_SIZE, 16, padding_idx=0)
        self.struct_kind_emb = nn.Embedding(STRUCT_KIND_VOCAB_SIZE, 16, padding_idx=0)
        self.rune_type_emb = nn.Embedding(RUNE_TYPE_VOCAB_SIZE, 16, padding_idx=0)

        # Invoker item slot encoder [11 slots]: item_emb(24) + item_cont(4) + slot_pos(16)
        self.inv_item_slot_emb = nn.Embedding(11, 16)
        self.inv_item_proj = nn.Linear(24 + dims.inv_item_cont + 16, 48)

        # Entity family projections -> d_model
        self.self_proj = _make_mlp(
            dims.self_cont + 48 + (3 * 16) + (2 * 24) + 24 + hr, d, cfg.dropout
        )
        self.ally_proj = _make_mlp(dims.ally_cont + 32 + 24 + hr, d, cfg.dropout)
        self.enemy_proj = _make_mlp(dims.enemy_cont + 32 + 24 + hr, d, cfg.dropout)
        self.forge_proj = _make_mlp(dims.forge_cont, d, cfg.dropout)
        self.creep_proj = _make_mlp(dims.creep_cont + 16 + hr, d, cfg.dropout)
        self.struct_proj = _make_mlp(dims.struct_cont + 16 + 24 + hr, d, cfg.dropout)
        self.proj_proj = _make_mlp(dims.proj_cont + 24, d, cfg.dropout)
        self.rune_proj = _make_mlp(dims.rune_cont + 16, d, cfg.dropout)
        self.ward_proj = _make_mlp(dims.ward_cont, d, cfg.dropout)

        # Slot-identity + entity-type embeddings align spatial slots with Pointer targets
        self.slot_id_emb = nn.Embedding(NUM_SPATIAL_TOKENS, d)
        type_ids = torch.tensor(
            [0]
            + [1] * 4
            + [2] * 5
            + [3] * 2
            + [4] * 16
            + [5] * 16
            + [6] * 4
            + [7] * 4
            + [8] * 12
            + [9] * 2
            + [10] * 6,
            dtype=torch.long,
        )
        assert type_ids.numel() == NUM_SPATIAL_TOKENS
        self.register_buffer("entity_type_ids", type_ids, persistent=False)
        self.entity_type_emb = nn.Embedding(NUM_ENTITY_TYPES, d)

        spatial_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            spatial_layer, num_layers=cfg.n_spatial_layers, enable_nested_tensor=False
        )
        self.pool_query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool_attn = nn.MultiheadAttention(
            embed_dim=d, num_heads=cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.out_norm = nn.LayerNorm(d)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        bsz, k_len = batch["rtg"].shape
        bk = bsz * k_len

        def flat(name: str) -> torch.Tensor:
            t = batch[name]
            return t.reshape(bk, *t.shape[2:])

        def hpr(name: str) -> list[torch.Tensor]:
            """[BK, S, 1] HP-trend channel, or nothing for models trained without it."""
            if not self.hp_rate_features:
                return []
            return [flat(name).to(self_cont_dtype).unsqueeze(-1)]

        self_cont_dtype = batch["self_cont"].dtype

        # Self-state (Invoker + 11 items + orbs + D/F spells + aegis target)
        inv_item_ids = flat("inv_item_ids")  # [BK, 11]
        inv_item_cont = flat("inv_item_cont")  # [BK, 11, 4]
        inv_item_mask = flat("inv_item_mask")  # [BK, 11]
        slot_idx = torch.arange(11, device=inv_item_ids.device)
        inv_item_feat = torch.cat(
            [
                self.item_emb(inv_item_ids),
                inv_item_cont,
                self.inv_item_slot_emb(slot_idx).unsqueeze(0).expand(bk, -1, -1),
            ],
            dim=-1,
        )
        inv_item_pool = _masked_mean(torch.relu(self.inv_item_proj(inv_item_feat)), inv_item_mask)

        orbs_flat = self.orb_emb(flat("inv_active_orbs")).reshape(bk, 3 * 16)
        slots_flat = self.spell_emb(flat("inv_invoked_slots")).reshape(bk, 2 * 24)
        aegis_emb = self.target_emb(flat("aegis_target_idx"))
        self_cont = flat("self_cont")
        if self.drop_self_facing:
            self_cont = self_cont.clone()
            self_cont[..., SELF_FACING_SLICE] = 0.0
        self_tok = self.self_proj(
            torch.cat([self_cont, inv_item_pool, orbs_flat, slots_flat, aegis_emb] + [h.squeeze(1) for h in hpr("self_hp_rate")], dim=-1)
        ).unsqueeze(1)  # [BK, 1, D]
        self_mask = torch.ones((bk, 1), dtype=torch.bool, device=self_tok.device)

        # Allies [BK, 4, D]
        ally_items = flat("allies_item_ids")
        ally_item_pool = _masked_mean(self.item_emb(ally_items), ally_items > 0)
        ally_tok = self.ally_proj(
            torch.cat(
                [flat("allies_cont"), self.hero_emb(flat("allies_hero_ids")), ally_item_pool, *hpr("allies_hp_rate")],
                dim=-1,
            )
        )
        ally_mask = flat("allies_mask")

        # Enemies [BK, 5, D]
        enemy_items = flat("enemies_item_ids")
        enemy_item_pool = _masked_mean(self.item_emb(enemy_items), enemy_items > 0)
        enemy_tok = self.enemy_proj(
            torch.cat(
                [flat("enemies_cont"), self.hero_emb(flat("enemies_hero_ids")), enemy_item_pool, *hpr("enemies_hp_rate")],
                dim=-1,
            )
        )
        enemy_mask = flat("enemies_mask")

        # Forge Spirits [BK, 2, D]
        forge_tok = self.forge_proj(flat("forge_cont"))
        forge_mask = flat("forge_mask")

        # Ally & Enemy Creeps [BK, 16, D] each
        ac_tok = self.creep_proj(
            torch.cat(
                [flat("ally_creeps_cont"), self.creep_kind_emb(flat("ally_creeps_kinds")), *hpr("ally_creeps_hp_rate")],
                dim=-1,
            )
        )
        ac_mask = flat("ally_creeps_mask")
        ec_tok = self.creep_proj(
            torch.cat(
                [flat("enemy_creeps_cont"), self.creep_kind_emb(flat("enemy_creeps_kinds")), *hpr("enemy_creeps_hp_rate")],
                dim=-1,
            )
        )
        ec_mask = flat("enemy_creeps_mask")

        # Structures [BK, 4, D] each
        ast_tok = self.struct_proj(
            torch.cat(
                [
                    flat("ally_structures_cont" if "ally_structures_cont" in batch else "ally_structs_cont"),
                    self.struct_kind_emb(flat("ally_structs_kinds")),
                    self.target_emb(flat("ally_structs_targets")),
                    *hpr("ally_structs_hp_rate"),
                ],
                dim=-1,
            )
        )
        ast_mask = flat("ally_structs_mask")
        est_tok = self.struct_proj(
            torch.cat(
                [
                    flat("enemy_structs_cont"),
                    self.struct_kind_emb(flat("enemy_structs_kinds")),
                    self.target_emb(flat("enemy_structs_targets")),
                    *hpr("enemy_structs_hp_rate"),
                ],
                dim=-1,
            )
        )
        est_mask = flat("enemy_structs_mask")

        # Projectiles [BK, 12, D]
        proj_tok = self.proj_proj(
            torch.cat([flat("proj_cont"), self.target_emb(flat("proj_targets"))], dim=-1)
        )
        proj_mask = flat("proj_mask")

        # Runes [BK, 2, D]
        rune_tok = self.rune_proj(
            torch.cat([flat("rune_cont"), self.rune_type_emb(flat("rune_types"))], dim=-1)
        )
        rune_mask = flat("rune_mask")

        # Ally Wards [BK, 6, D]
        ward_tok = self.ward_proj(flat("ward_cont"))
        ward_mask = flat("ward_mask")

        tokens = torch.cat(
            [
                self_tok,
                ally_tok,
                enemy_tok,
                forge_tok,
                ac_tok,
                ec_tok,
                ast_tok,
                est_tok,
                proj_tok,
                rune_tok,
                ward_tok,
            ],
            dim=1,
        )  # [BK, 72, D]
        present_mask = torch.cat(
            [
                self_mask,
                ally_mask,
                enemy_mask,
                forge_mask,
                ac_mask,
                ec_mask,
                ast_mask,
                est_mask,
                proj_mask,
                rune_mask,
                ward_mask,
            ],
            dim=1,
        )  # [BK, 72]

        pos_ids = torch.arange(NUM_SPATIAL_TOKENS, device=tokens.device)
        tokens = tokens + (
            self.slot_id_emb(pos_ids) + self.entity_type_emb(self.entity_type_ids)
        ).unsqueeze(0)

        pad_mask = ~present_mask  # True => masked out; index 0 (Self) is always False
        encoded = self.encoder(tokens, src_key_padding_mask=pad_mask)
        query = self.pool_query.expand(bk, 1, self.d_model)
        pooled, _ = self.pool_attn(
            query, encoded, encoded, key_padding_mask=pad_mask, need_weights=False
        )
        state_vec = self.out_norm(pooled.squeeze(1) + encoded[:, 0, :])
        return state_vec.reshape(bsz, k_len, self.d_model)


class InvokerDecisionTransformer(nn.Module):
    """Two-stage Decision Transformer predicting autoregressive 247-vocab action phrases."""

    def __init__(self, cfg: ModelConfig, dims: FeatureDims = FEATURE_DIMS) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.spatial_encoder = SpatialEntityEncoder(cfg, dims=dims)
        self.token_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=PAD_ID)

        self.rtg_proj = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.action_summary_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

        self.timestep_pos_emb = nn.Embedding(cfg.context_len, d)
        self.modality_emb = nn.Embedding(3, d)  # 0=RTG, 1=State, 2=Action

        self.temporal_in_norm = nn.LayerNorm(d)
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(
            temporal_layer, num_layers=cfg.n_temporal_layers, enable_nested_tensor=False
        )
        self.temporal_out_norm = nn.LayerNorm(d)

        self.phrase_pos_emb = nn.Embedding(cfg.max_phrase_len, d)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.action_decoder = nn.TransformerEncoder(
            decoder_layer, num_layers=cfg.n_decoder_layers, enable_nested_tensor=False
        )
        self.decoder_out_norm = nn.LayerNorm(d)
        self.action_head = nn.Linear(d, cfg.vocab_size, bias=False)

        temp_len = 3 * cfg.context_len
        self.register_buffer(
            "temporal_causal_mask",
            torch.triu(torch.ones((temp_len, temp_len), dtype=torch.bool), diagonal=1),
            persistent=False,
        )
        self.register_buffer(
            "decoder_causal_mask",
            torch.triu(
                torch.ones((cfg.max_phrase_len, cfg.max_phrase_len), dtype=torch.bool),
                diagonal=1,
            ),
            persistent=False,
        )
        self.apply(self._init_weights)
        nn.init.normal_(self.action_head.weight, mean=0.0, std=d**-0.5)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_temporal_states(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Runs Spatial + Temporal Causal Transformer -> hidden conditioning `h_t [B, K, D]`."""
        state_emb = self.spatial_encoder(batch)  # [B, K, D]
        bsz, k_len, d = state_emb.shape
        device = state_emb.device

        rtg_emb = self.rtg_proj(batch["rtg"].unsqueeze(-1))  # [B, K, D]

        act_targets = batch["action_target"]  # [B, K, L]
        act_mask = act_targets != PAD_ID
        act_pooled = _masked_mean(self.token_emb(act_targets), act_mask)
        act_emb = self.action_summary_proj(act_pooled)  # [B, K, D]

        t_pos = self.timestep_pos_emb(torch.arange(k_len, device=device)).unsqueeze(0)
        rtg_tok = rtg_emb + t_pos + self.modality_emb.weight[0]
        state_tok = state_emb + t_pos + self.modality_emb.weight[1]
        act_tok = act_emb + t_pos + self.modality_emb.weight[2]

        # Interleave strictly as (rtg_0, s_0, a_0, ..., rtg_t, s_t, a_t) so position 3*t+1
        # only attends to (rtg_<=t, s_<=t, a_<t) and never leaks a_t.
        stacked = torch.stack([rtg_tok, state_tok, act_tok], dim=2).reshape(bsz, 3 * k_len, d)
        stacked = self.temporal_in_norm(stacked)

        seq_len = 3 * k_len
        causal_bool = self.temporal_causal_mask[:seq_len, :seq_len]
        step_mask = batch["step_mask"]  # [B, K], last step always True

        if bool(step_mask.all()):
            hidden = self.temporal_transformer(stacked, mask=causal_bool)
        else:
            # Build per-head bool mask allowing padded query rows to self-attend (prevents NaN
            # softmax over all-masked rows) while blocking padded keys for valid queries.
            valid_key = step_mask.repeat_interleave(3, dim=1)  # [B, seq_len]
            attn_bool = causal_bool.unsqueeze(0) | (~valid_key).unsqueeze(1)  # [B, S, S]
            diag = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
            attn_bool = attn_bool & ~(diag & (~valid_key).unsqueeze(-1))
            attn_bool = attn_bool.repeat_interleave(self.cfg.n_heads, dim=0)  # [B*H, S, S]
            hidden = self.temporal_transformer(stacked, mask=attn_bool)

        return self.temporal_out_norm(hidden[:, 1::3, :])  # [B, K, D]

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Returns autoregressive token logits of shape `[B, K, L, VOCAB_SIZE]`."""
        h_t = self.encode_temporal_states(batch)  # [B, K, D]
        action_in = batch["action_in"]  # [B, K, L]
        bsz, k_len, phrase_len = action_in.shape
        device = action_in.device

        p_pos = self.phrase_pos_emb(torch.arange(phrase_len, device=device))
        dec_in = self.token_emb(action_in) + p_pos.view(1, 1, phrase_len, self.cfg.d_model)
        dec_in = dec_in + h_t.unsqueeze(2)
        dec_in = dec_in.reshape(bsz * k_len, phrase_len, self.cfg.d_model)

        dec_causal = self.decoder_causal_mask[:phrase_len, :phrase_len]
        dec_out = self.action_decoder(dec_in, mask=dec_causal)
        logits = self.action_head(self.decoder_out_norm(dec_out))
        return logits.reshape(bsz, k_len, phrase_len, self.cfg.vocab_size)

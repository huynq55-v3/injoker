use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema};
use injoker_core::{
    ActionToken, InvokerSpell, MAX_ALLY_CREEP_SLOTS, MAX_ALLY_HERO_SLOTS,
    MAX_ALLY_STRUCTURE_SLOTS, MAX_ENEMY_CREEP_SLOTS, MAX_ENEMY_HERO_SLOTS,
    MAX_ENEMY_STRUCTURE_SLOTS, MAX_FORGE_SPIRIT_SLOTS, MAX_RUNE_SLOTS,
};
use injoker_normalizer::target::{MAX_PROJECTILE_SLOTS, MAX_WARD_SLOTS};

pub const ALLY_HERO_FEATURE_DIM: usize = 13;
pub const ENEMY_HERO_FEATURE_DIM: usize = 18;
pub const HERO_PUBLIC_ITEM_SLOTS: usize = 6;
pub const INVOKER_ITEM_SLOTS: usize = 11;
pub const INVOKER_ITEM_FEATURE_DIM: usize = 5;
pub const FORGE_SPIRIT_FEATURE_DIM: usize = 7;
pub const CREEP_FEATURE_DIM: usize = 8;
pub const STRUCTURE_FEATURE_DIM: usize = 9;
pub const PROJECTILE_FEATURE_DIM: usize = 7;
pub const RUNE_FEATURE_DIM: usize = 5;
pub const WARD_FEATURE_DIM: usize = 5;
pub const COURIER_FEATURE_DIM: usize = 6;

pub(crate) fn item_field(dt: DataType) -> Arc<Field> {
    Arc::new(Field::new("item", dt, false))
}

fn fixed_list_field(name: &str, elem_dt: DataType, len: usize) -> Field {
    Field::new_fixed_size_list(name, item_field(elem_dt), len as i32, false)
}

/// Canonical Apache Arrow schema for PyTorch Decision Transformer training shards.
///
/// Uses raw asymmetric 5v5 coordinates (NO mirroring) with explicit `team_id` (`0=Radiant, 1=Dire`),
/// strict Anti-Maphack enemy features, pointer-aligned entity slot matrices, autoregressive FSM
/// token IDs (`0..247`), and offline-computed `step_reward` / `return_to_go`.
pub fn episode_arrow_schema() -> Arc<Schema> {
    let mut metadata = HashMap::new();
    metadata.insert("injoker.schema_version".to_owned(), "2".to_owned());
    metadata.insert("injoker.coordinates".to_owned(), "raw_asymmetric_world".to_owned());
    metadata.insert(
        "injoker.vocab_size".to_owned(),
        ActionToken::VOCAB_SIZE.to_string(),
    );
    metadata.insert(
        "injoker.target_ref_encoding".to_owned(),
        "action_token_id_or_neg1".to_owned(),
    );
    metadata.insert(
        "injoker.allies_shape".to_owned(),
        format!("[{MAX_ALLY_HERO_SLOTS}, {ALLY_HERO_FEATURE_DIM}]"),
    );
    metadata.insert(
        "injoker.enemies_shape".to_owned(),
        format!("[{MAX_ENEMY_HERO_SLOTS}, {ENEMY_HERO_FEATURE_DIM}]"),
    );
    metadata.insert(
        "injoker.ally_creeps_shape".to_owned(),
        format!("[{MAX_ALLY_CREEP_SLOTS}, {CREEP_FEATURE_DIM}]"),
    );
    metadata.insert(
        "injoker.enemy_creeps_shape".to_owned(),
        format!("[{MAX_ENEMY_CREEP_SLOTS}, {CREEP_FEATURE_DIM}]"),
    );
    metadata.insert(
        "injoker.ally_structures_shape".to_owned(),
        format!("[{MAX_ALLY_STRUCTURE_SLOTS}, {STRUCTURE_FEATURE_DIM}]"),
    );
    metadata.insert(
        "injoker.enemy_structures_shape".to_owned(),
        format!("[{MAX_ENEMY_STRUCTURE_SLOTS}, {STRUCTURE_FEATURE_DIM}]"),
    );
    metadata.insert(
        "injoker.projectiles_shape".to_owned(),
        format!("[{MAX_PROJECTILE_SLOTS}, {PROJECTILE_FEATURE_DIM}]"),
    );
    metadata.insert(
        "injoker.ally_wards_shape".to_owned(),
        format!("[{MAX_WARD_SLOTS}, {WARD_FEATURE_DIM}]"),
    );

    let fields = vec![
        // Metadata & world timers
        Field::new("match_id", DataType::UInt64, false),
        Field::new("step_idx", DataType::UInt32, false),
        Field::new("tick", DataType::UInt32, false),
        Field::new("game_time_sec", DataType::Float32, false),
        Field::new("is_daytime", DataType::Boolean, false),
        Field::new("team_id", DataType::UInt8, false),
        Field::new("ally_glyph_cooldown", DataType::Float32, false),
        Field::new("roshan_time_since_died", DataType::Float32, false),
        Field::new("aegis_holder_target_id", DataType::Int16, false),
        // Invoker state (asymmetric world coords + stats + orbs + D/F + CDs + items + courier)
        fixed_list_field("inv_pos", DataType::Float32, 3),
        Field::new("inv_facing_rad", DataType::Float32, false),
        Field::new("inv_hp", DataType::UInt32, false),
        Field::new("inv_max_hp", DataType::UInt32, false),
        Field::new("inv_mana", DataType::Float32, false),
        Field::new("inv_max_mana", DataType::Float32, false),
        Field::new("inv_attack_speed", DataType::Float32, false),
        Field::new("inv_attack_damage", DataType::UInt16, false),
        Field::new("inv_armor", DataType::Float32, false),
        Field::new("inv_move_speed", DataType::UInt16, false),
        Field::new("inv_level", DataType::UInt8, false),
        Field::new("inv_xp", DataType::UInt32, false),
        Field::new("inv_gold", DataType::UInt32, false),
        Field::new("inv_net_worth", DataType::UInt32, false),
        Field::new("inv_last_hits", DataType::UInt16, false),
        Field::new("inv_denies", DataType::UInt16, false),
        Field::new("inv_kills", DataType::UInt8, false),
        Field::new("inv_deaths", DataType::UInt8, false),
        Field::new("inv_assists", DataType::UInt8, false),
        Field::new("inv_is_alive", DataType::Boolean, false),
        Field::new("inv_respawn_time_sec", DataType::Float32, false),
        Field::new("inv_is_attacking", DataType::Boolean, false),
        Field::new("inv_status_flags", DataType::UInt16, false),
        fixed_list_field("inv_orb_levels", DataType::UInt8, 3),
        fixed_list_field("inv_active_orbs", DataType::Int8, 3),
        fixed_list_field("inv_invoked_slots", DataType::Int8, 2),
        Field::new("inv_invoke_cooldown", DataType::Float32, false),
        fixed_list_field("inv_spell_cooldowns", DataType::Float32, InvokerSpell::COUNT),
        fixed_list_field(
            "inv_items_features",
            DataType::Float32,
            INVOKER_ITEM_SLOTS * INVOKER_ITEM_FEATURE_DIM,
        ),
        fixed_list_field("courier_features", DataType::Float32, COURIER_FEATURE_DIM),
        // Pointer-aligned allied & Anti-Maphack enemy entity slot tensors
        fixed_list_field(
            "allies_features",
            DataType::Float32,
            usize::from(MAX_ALLY_HERO_SLOTS) * ALLY_HERO_FEATURE_DIM,
        ),
        fixed_list_field(
            "allies_item_ids",
            DataType::Int16,
            usize::from(MAX_ALLY_HERO_SLOTS) * HERO_PUBLIC_ITEM_SLOTS,
        ),
        fixed_list_field(
            "enemies_features",
            DataType::Float32,
            usize::from(MAX_ENEMY_HERO_SLOTS) * ENEMY_HERO_FEATURE_DIM,
        ),
        fixed_list_field(
            "enemies_item_ids",
            DataType::Int16,
            usize::from(MAX_ENEMY_HERO_SLOTS) * HERO_PUBLIC_ITEM_SLOTS,
        ),
        fixed_list_field(
            "forge_spirits_features",
            DataType::Float32,
            usize::from(MAX_FORGE_SPIRIT_SLOTS) * FORGE_SPIRIT_FEATURE_DIM,
        ),
        fixed_list_field(
            "ally_creeps_features",
            DataType::Float32,
            usize::from(MAX_ALLY_CREEP_SLOTS) * CREEP_FEATURE_DIM,
        ),
        fixed_list_field(
            "enemy_creeps_features",
            DataType::Float32,
            usize::from(MAX_ENEMY_CREEP_SLOTS) * CREEP_FEATURE_DIM,
        ),
        fixed_list_field(
            "ally_structures_features",
            DataType::Float32,
            usize::from(MAX_ALLY_STRUCTURE_SLOTS) * STRUCTURE_FEATURE_DIM,
        ),
        fixed_list_field(
            "enemy_structures_features",
            DataType::Float32,
            usize::from(MAX_ENEMY_STRUCTURE_SLOTS) * STRUCTURE_FEATURE_DIM,
        ),
        fixed_list_field(
            "projectiles_features",
            DataType::Float32,
            MAX_PROJECTILE_SLOTS * PROJECTILE_FEATURE_DIM,
        ),
        fixed_list_field(
            "runes_features",
            DataType::Float32,
            usize::from(MAX_RUNE_SLOTS) * RUNE_FEATURE_DIM,
        ),
        fixed_list_field(
            "ally_wards_features",
            DataType::Float32,
            MAX_WARD_SLOTS * WARD_FEATURE_DIM,
        ),
        // Action, delay & autoregressive FSM tokens
        Field::new("action_kind", DataType::UInt8, false),
        Field::new("action_queue", DataType::Boolean, false),
        Field::new("delay_ticks", DataType::UInt32, false),
        Field::new_list("action_token_ids", item_field(DataType::UInt16), false),
        // Reward & Return-to-Go (computed strictly offline)
        Field::new("step_reward", DataType::Float32, false),
        Field::new("return_to_go", DataType::Float32, false),
        Field::new("reward_gold_diff_delta", DataType::Float32, false),
        Field::new("reward_xp_diff_delta", DataType::Float32, false),
        Field::new("reward_last_hit_delta", DataType::Int8, false),
        Field::new("reward_deny_delta", DataType::Int8, false),
        Field::new("reward_harass_hp_delta", DataType::Float32, false),
        Field::new("reward_kill_death_delta", DataType::Int8, false),
    ];

    Arc::new(Schema::new_with_metadata(fields, metadata))
}

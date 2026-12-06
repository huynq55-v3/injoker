use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::builder::{
    BooleanBuilder, FixedSizeListBuilder, Float32Builder, Int8Builder, Int16Builder, ListBuilder,
    UInt8Builder, UInt16Builder, UInt32Builder, UInt64Builder,
};
use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::DataType;
use injoker_core::{
    ActionToken, Affiliation, CanonicalActionKind, CreepKind, InvokerSpell, MAX_ALLY_CREEP_SLOTS,
    MAX_ALLY_HERO_SLOTS, MAX_ALLY_STRUCTURE_SLOTS, MAX_ENEMY_CREEP_SLOTS, MAX_ENEMY_HERO_SLOTS,
    MAX_ENEMY_STRUCTURE_SLOTS, MAX_FORGE_SPIRIT_SLOTS, MAX_RUNE_SLOTS, RuneType, StructureKind,
    StructureState, Team,
};
use injoker_normalizer::target::{MAX_PROJECTILE_SLOTS, MAX_WARD_SLOTS};
use injoker_normalizer::{EntitySlotMap, NormalizedEpisode};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use serde::{Deserialize, Serialize};

use crate::schema::{
    ALLY_HERO_FEATURE_DIM, COURIER_FEATURE_DIM, CREEP_FEATURE_DIM, ENEMY_HERO_FEATURE_DIM,
    FORGE_SPIRIT_FEATURE_DIM, HERO_PUBLIC_ITEM_SLOTS, INVOKER_ITEM_FEATURE_DIM, INVOKER_ITEM_SLOTS,
    PROJECTILE_FEATURE_DIM, RUNE_FEATURE_DIM, STRUCTURE_FEATURE_DIM, WARD_FEATURE_DIM,
    episode_arrow_schema, item_field,
};
use crate::{ExportConfig, ExportError, ParquetExporter};

/// Pure-Rust Parquet compression codecs available in this workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ParquetCompression {
    #[default]
    Snappy,
    Gzip,
    Uncompressed,
}

impl ParquetCompression {
    pub(crate) fn to_parquet(self) -> Compression {
        match self {
            Self::Snappy => Compression::SNAPPY,
            Self::Gzip => Compression::GZIP(Default::default()),
            Self::Uncompressed => Compression::UNCOMPRESSED,
        }
    }
}

/// Writes a single [`NormalizedEpisode`] directly into one Apache Parquet file.
pub fn export_episode_to_file(
    episode: &NormalizedEpisode,
    path: &Path,
    compression: ParquetCompression,
) -> Result<PathBuf, ExportError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let batch = build_record_batch(&[episode])?;
    write_batch_to_parquet(&batch, path, compression)?;
    Ok(path.to_path_buf())
}

fn write_batch_to_parquet(
    batch: &RecordBatch,
    path: &Path,
    compression: ParquetCompression,
) -> Result<(), ExportError> {
    let props = WriterProperties::builder()
        .set_compression(compression.to_parquet())
        .set_max_row_group_size(65_536)
        .build();

    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))
        .map_err(|e| ExportError::Format(e.to_string()))?;
    writer
        .write(batch)
        .map_err(|e| ExportError::Format(e.to_string()))?;
    writer
        .close()
        .map_err(|e| ExportError::Format(e.to_string()))?;
    Ok(())
}

/// Multi-episode buffered Apache Parquet exporter flushing sharded files to `output_dir`.
pub struct ArrowParquetExporter {
    config: ExportConfig,
    buffered_episodes: Vec<NormalizedEpisode>,
    buffered_rows: usize,
    shard_index: usize,
    written_shards: Vec<PathBuf>,
}

impl ArrowParquetExporter {
    pub fn new(config: ExportConfig) -> Self {
        Self {
            config,
            buffered_episodes: Vec::new(),
            buffered_rows: 0,
            shard_index: 0,
            written_shards: Vec::new(),
        }
    }

    pub fn written_shards(&self) -> &[PathBuf] {
        &self.written_shards
    }
}

impl ParquetExporter for ArrowParquetExporter {
    fn export_episode(&mut self, episode: &NormalizedEpisode) -> Result<(), ExportError> {
        self.buffered_rows += episode.states.len();
        self.buffered_episodes.push(episode.clone());
        if self.buffered_rows >= self.config.rows_per_shard {
            let _ = self.flush_shard()?;
        }
        Ok(())
    }

    fn flush_shard(&mut self) -> Result<Option<PathBuf>, ExportError> {
        if self.buffered_episodes.is_empty() {
            return Ok(None);
        }

        fs::create_dir_all(&self.config.output_dir)?;
        let shard_path = self
            .config
            .output_dir
            .join(format!("shard_{:05}.parquet", self.shard_index));
        self.shard_index += 1;

        let refs: Vec<&NormalizedEpisode> = self.buffered_episodes.iter().collect();
        let batch = build_record_batch(&refs)?;
        write_batch_to_parquet(&batch, &shard_path, self.config.compression)?;

        self.buffered_episodes.clear();
        self.buffered_rows = 0;
        self.written_shards.push(shard_path.clone());
        Ok(Some(shard_path))
    }

    fn output_dir(&self) -> &Path {
        &self.config.output_dir
    }
}

pub(crate) fn canonical_kind_to_u8(kind: CanonicalActionKind) -> u8 {
    match kind {
        CanonicalActionKind::NoOp => 0,
        CanonicalActionKind::MovePosition => 1,
        CanonicalActionKind::MoveDirection => 2,
        CanonicalActionKind::MoveGlobal => 3,
        CanonicalActionKind::AttackMove => 4,
        CanonicalActionKind::AttackTarget => 5,
        CanonicalActionKind::CastNoTarget => 6,
        CanonicalActionKind::CastPosition => 7,
        CanonicalActionKind::CastGlobalPosition => 8,
        CanonicalActionKind::CastTarget => 9,
        CanonicalActionKind::CastToggle => 10,
        CanonicalActionKind::BuyItem => 11,
        CanonicalActionKind::Stop => 12,
        CanonicalActionKind::HoldPosition => 13,
        CanonicalActionKind::UpgradeAbility => 14,
        CanonicalActionKind::PickupRune => 15,
    }
}

pub(crate) fn action_kind_name(id: u8) -> &'static str {
    match id {
        0 => "NoOp",
        1 => "MovePosition",
        2 => "MoveDirection",
        3 => "MoveGlobal",
        4 => "AttackMove",
        5 => "AttackTarget",
        6 => "CastNoTarget",
        7 => "CastPosition",
        8 => "CastGlobalPosition",
        9 => "CastTarget",
        10 => "CastToggle",
        11 => "BuyItem",
        12 => "Stop",
        13 => "HoldPosition",
        14 => "UpgradeAbility",
        15 => "PickupRune",
        _ => "Unknown",
    }
}

fn creep_kind_to_f32(kind: CreepKind) -> f32 {
    match kind {
        CreepKind::Melee => 0.0,
        CreepKind::Ranged => 1.0,
        CreepKind::Flagbearer => 2.0,
        CreepKind::Siege => 3.0,
        CreepKind::ForgeSpirit => 4.0,
        CreepKind::Other => 5.0,
    }
}

fn structure_kind_and_tier(kind: StructureKind) -> (f32, f32) {
    match kind {
        StructureKind::Tower { tier } => (0.0, f32::from(tier)),
        StructureKind::MeleeBarracks => (1.0, 0.0),
        StructureKind::RangedBarracks => (2.0, 0.0),
        StructureKind::Ancient => (3.0, 0.0),
    }
}

fn rune_type_to_f32(rt: RuneType) -> f32 {
    match rt {
        RuneType::AmplifyDamage => 0.0,
        RuneType::Haste => 1.0,
        RuneType::Illusion => 2.0,
        RuneType::Invisibility => 3.0,
        RuneType::Regeneration => 4.0,
        RuneType::Bounty => 5.0,
        RuneType::Arcane => 6.0,
        RuneType::Water => 7.0,
        RuneType::Shield => 8.0,
        RuneType::Wisdom => 9.0,
        RuneType::Unknown => 10.0,
    }
}

fn fixed_f32_builder(len: usize, cap: usize) -> FixedSizeListBuilder<Float32Builder> {
    FixedSizeListBuilder::with_capacity(
        Float32Builder::with_capacity(cap * len),
        len as i32,
        cap,
    )
    .with_field(item_field(DataType::Float32))
}

fn push_fixed_f32<const N: usize>(
    builder: &mut FixedSizeListBuilder<Float32Builder>,
    vals: &[f32],
) {
    debug_assert_eq!(vals.len(), N);
    builder.values().append_slice(vals);
    builder.append(true);
}

fn resolve_target_token_id(slot_map: &EntitySlotMap, handle: Option<u32>) -> i16 {
    match handle.and_then(|h| slot_map.resolve_handle(h)) {
        Some(target_ref) => ActionToken::Target(target_ref).to_id() as i16,
        None => -1,
    }
}

fn pack_structure_slot(dst: &mut [f32], st: &StructureState, slot_map: &EntitySlotMap) {
    let (skind, tier) = structure_kind_and_tier(st.kind);
    let hp_ratio = (st.hp as f32) / (st.max_hp.max(1) as f32);
    let alive_f = if st.is_alive { 1.0 } else { 0.0 };
    let target_tok = f32::from(resolve_target_token_id(slot_map, st.target_handle));
    dst.copy_from_slice(&[
        1.0, skind, tier, st.pos.x, st.pos.y, st.pos.z, hp_ratio, alive_f, target_tok,
    ]);
}

fn build_record_batch(episodes: &[&NormalizedEpisode]) -> Result<RecordBatch, ExportError> {
    let total_rows: usize = episodes.iter().map(|e| e.states.len()).sum();
    let schema = episode_arrow_schema();

    let mut match_id_b = UInt64Builder::with_capacity(total_rows);
    let mut step_idx_b = UInt32Builder::with_capacity(total_rows);
    let mut tick_b = UInt32Builder::with_capacity(total_rows);
    let mut game_time_b = Float32Builder::with_capacity(total_rows);
    let mut is_daytime_b = BooleanBuilder::with_capacity(total_rows);
    let mut team_id_b = UInt8Builder::with_capacity(total_rows);
    let mut glyph_cd_b = Float32Builder::with_capacity(total_rows);
    let mut roshan_died_b = Float32Builder::with_capacity(total_rows);
    let mut aegis_target_b = Int16Builder::with_capacity(total_rows);

    let mut inv_pos_b = fixed_f32_builder(3, total_rows);
    let mut inv_facing_b = Float32Builder::with_capacity(total_rows);
    let mut inv_hp_b = UInt32Builder::with_capacity(total_rows);
    let mut inv_max_hp_b = UInt32Builder::with_capacity(total_rows);
    let mut inv_mana_b = Float32Builder::with_capacity(total_rows);
    let mut inv_max_mana_b = Float32Builder::with_capacity(total_rows);
    let mut inv_as_b = Float32Builder::with_capacity(total_rows);
    let mut inv_dmg_b = UInt16Builder::with_capacity(total_rows);
    let mut inv_armor_b = Float32Builder::with_capacity(total_rows);
    let mut inv_ms_b = UInt16Builder::with_capacity(total_rows);
    let mut inv_lvl_b = UInt8Builder::with_capacity(total_rows);
    let mut inv_xp_b = UInt32Builder::with_capacity(total_rows);
    let mut inv_gold_b = UInt32Builder::with_capacity(total_rows);
    let mut inv_nw_b = UInt32Builder::with_capacity(total_rows);
    let mut inv_lh_b = UInt16Builder::with_capacity(total_rows);
    let mut inv_dn_b = UInt16Builder::with_capacity(total_rows);
    let mut inv_kills_b = UInt8Builder::with_capacity(total_rows);
    let mut inv_deaths_b = UInt8Builder::with_capacity(total_rows);
    let mut inv_assists_b = UInt8Builder::with_capacity(total_rows);
    let mut inv_alive_b = BooleanBuilder::with_capacity(total_rows);
    let mut inv_respawn_b = Float32Builder::with_capacity(total_rows);
    let mut inv_atk_b = BooleanBuilder::with_capacity(total_rows);
    let mut inv_flags_b = UInt16Builder::with_capacity(total_rows);

    let mut inv_orb_lvls_b =
        FixedSizeListBuilder::with_capacity(UInt8Builder::with_capacity(total_rows * 3), 3, total_rows)
            .with_field(item_field(DataType::UInt8));
    let mut inv_active_orbs_b =
        FixedSizeListBuilder::with_capacity(Int8Builder::with_capacity(total_rows * 3), 3, total_rows)
            .with_field(item_field(DataType::Int8));
    let mut inv_slots_b =
        FixedSizeListBuilder::with_capacity(Int8Builder::with_capacity(total_rows * 2), 2, total_rows)
            .with_field(item_field(DataType::Int8));
    let mut inv_invoke_cd_b = Float32Builder::with_capacity(total_rows);
    let mut inv_spell_cds_b = fixed_f32_builder(InvokerSpell::COUNT, total_rows);
    let mut inv_items_b =
        fixed_f32_builder(INVOKER_ITEM_SLOTS * INVOKER_ITEM_FEATURE_DIM, total_rows);
    let mut courier_b = fixed_f32_builder(COURIER_FEATURE_DIM, total_rows);

    let mut allies_b = fixed_f32_builder(
        usize::from(MAX_ALLY_HERO_SLOTS) * ALLY_HERO_FEATURE_DIM,
        total_rows,
    );
    let mut allies_items_b = FixedSizeListBuilder::with_capacity(
        Int16Builder::with_capacity(
            total_rows * usize::from(MAX_ALLY_HERO_SLOTS) * HERO_PUBLIC_ITEM_SLOTS,
        ),
        (usize::from(MAX_ALLY_HERO_SLOTS) * HERO_PUBLIC_ITEM_SLOTS) as i32,
        total_rows,
    )
    .with_field(item_field(DataType::Int16));

    let mut enemies_b = fixed_f32_builder(
        usize::from(MAX_ENEMY_HERO_SLOTS) * ENEMY_HERO_FEATURE_DIM,
        total_rows,
    );
    let mut enemies_items_b = FixedSizeListBuilder::with_capacity(
        Int16Builder::with_capacity(
            total_rows * usize::from(MAX_ENEMY_HERO_SLOTS) * HERO_PUBLIC_ITEM_SLOTS,
        ),
        (usize::from(MAX_ENEMY_HERO_SLOTS) * HERO_PUBLIC_ITEM_SLOTS) as i32,
        total_rows,
    )
    .with_field(item_field(DataType::Int16));

    let mut forge_b = fixed_f32_builder(
        usize::from(MAX_FORGE_SPIRIT_SLOTS) * FORGE_SPIRIT_FEATURE_DIM,
        total_rows,
    );
    let mut ally_creeps_b = fixed_f32_builder(
        usize::from(MAX_ALLY_CREEP_SLOTS) * CREEP_FEATURE_DIM,
        total_rows,
    );
    let mut enemy_creeps_b = fixed_f32_builder(
        usize::from(MAX_ENEMY_CREEP_SLOTS) * CREEP_FEATURE_DIM,
        total_rows,
    );
    let mut ally_struct_b = fixed_f32_builder(
        usize::from(MAX_ALLY_STRUCTURE_SLOTS) * STRUCTURE_FEATURE_DIM,
        total_rows,
    );
    let mut enemy_struct_b = fixed_f32_builder(
        usize::from(MAX_ENEMY_STRUCTURE_SLOTS) * STRUCTURE_FEATURE_DIM,
        total_rows,
    );
    let mut proj_b = fixed_f32_builder(MAX_PROJECTILE_SLOTS * PROJECTILE_FEATURE_DIM, total_rows);
    let mut runes_b =
        fixed_f32_builder(usize::from(MAX_RUNE_SLOTS) * RUNE_FEATURE_DIM, total_rows);
    let mut wards_b = fixed_f32_builder(MAX_WARD_SLOTS * WARD_FEATURE_DIM, total_rows);

    let mut action_kind_b = UInt8Builder::with_capacity(total_rows);
    let mut action_queue_b = BooleanBuilder::with_capacity(total_rows);
    let mut delay_ticks_b = UInt32Builder::with_capacity(total_rows);
    let mut token_ids_b = ListBuilder::with_capacity(UInt16Builder::new(), total_rows)
        .with_field(item_field(DataType::UInt16));

    let mut step_reward_b = Float32Builder::with_capacity(total_rows);
    let mut rtg_b = Float32Builder::with_capacity(total_rows);
    let mut r_gold_b = Float32Builder::with_capacity(total_rows);
    let mut r_xp_b = Float32Builder::with_capacity(total_rows);
    let mut r_lh_b = Int8Builder::with_capacity(total_rows);
    let mut r_dn_b = Int8Builder::with_capacity(total_rows);
    let mut r_harass_b = Float32Builder::with_capacity(total_rows);
    let mut r_kda_b = Int8Builder::with_capacity(total_rows);

    for ep in episodes {
        if ep.states.len() != ep.actions.len()
            || ep.states.len() != ep.delay_ticks.len()
            || ep.states.len() != ep.step_tokens.len()
        {
            return Err(ExportError::Format(
                "NormalizedEpisode slices are misaligned".to_owned(),
            ));
        }

        let team_id: u8 = match ep.invoker_team {
            Team::Radiant => 0,
            Team::Dire => 1,
        };

        for idx in 0..ep.states.len() {
            let ts = &ep.states[idx];
            let act = &ep.actions[idx];
            let dt = ep.delay_ticks[idx];
            let tokens = &ep.step_tokens[idx];
            let slot_map = EntitySlotMap::from_canonical_state(ts);

            match_id_b.append_value(ep.meta.match_id);
            step_idx_b.append_value(idx as u32);
            tick_b.append_value(ts.tick);
            game_time_b.append_value(ts.game_time_sec);
            is_daytime_b.append_value(ts.is_daytime);
            team_id_b.append_value(team_id);
            glyph_cd_b.append_value(ts.ally_glyph_cooldown);
            roshan_died_b.append_value(ts.roshan.time_since_died.unwrap_or(-1.0));
            aegis_target_b
                .append_value(resolve_target_token_id(&slot_map, ts.roshan.aegis_holder_handle));

            let inv = &ts.invoker;
            push_fixed_f32::<3>(&mut inv_pos_b, &[inv.pos.x, inv.pos.y, inv.pos.z]);
            inv_facing_b.append_value(inv.facing_rad);
            inv_hp_b.append_value(inv.hp);
            inv_max_hp_b.append_value(inv.max_hp);
            inv_mana_b.append_value(inv.mana);
            inv_max_mana_b.append_value(inv.max_mana);
            inv_as_b.append_value(inv.attack_speed);
            inv_dmg_b.append_value(inv.attack_damage);
            inv_armor_b.append_value(inv.armor);
            inv_ms_b.append_value(inv.move_speed);
            inv_lvl_b.append_value(inv.level);
            inv_xp_b.append_value(inv.xp);
            inv_gold_b.append_value(inv.gold);
            inv_nw_b.append_value(inv.net_worth);
            inv_lh_b.append_value(inv.last_hits);
            inv_dn_b.append_value(inv.denies);
            inv_kills_b.append_value(inv.kills);
            inv_deaths_b.append_value(inv.deaths);
            inv_assists_b.append_value(inv.assists);
            inv_alive_b.append_value(inv.is_alive);
            inv_respawn_b.append_value(inv.respawn_time_sec);
            inv_atk_b.append_value(inv.is_attacking);
            inv_flags_b.append_value(inv.status_flags.bits());

            inv_orb_lvls_b.values().append_slice(&inv.orb_levels);
            inv_orb_lvls_b.append(true);

            let active_orbs_i8 = [
                inv.active_orbs[0].map(|o| o as i8).unwrap_or(-1),
                inv.active_orbs[1].map(|o| o as i8).unwrap_or(-1),
                inv.active_orbs[2].map(|o| o as i8).unwrap_or(-1),
            ];
            inv_active_orbs_b.values().append_slice(&active_orbs_i8);
            inv_active_orbs_b.append(true);

            let df_i8 = [
                inv.invoked_slots[0].map(|s| s as i8).unwrap_or(-1),
                inv.invoked_slots[1].map(|s| s as i8).unwrap_or(-1),
            ];
            inv_slots_b.values().append_slice(&df_i8);
            inv_slots_b.append(true);

            inv_invoke_cd_b.append_value(inv.invoke_cooldown);
            inv_spell_cds_b.values().append_slice(&inv.spell_cooldowns);
            inv_spell_cds_b.append(true);

            let mut item_mat = [0.0f32; INVOKER_ITEM_SLOTS * INVOKER_ITEM_FEATURE_DIM];
            for item in &inv.items {
                let slot_pos = match item.raw_slot {
                    0..=8 => usize::from(item.raw_slot),
                    15 => 9,
                    16 => 10,
                    _ => continue,
                };
                let off = slot_pos * INVOKER_ITEM_FEATURE_DIM;
                item_mat[off] = 1.0;
                item_mat[off + 1] = f32::from(item.item as u8);
                item_mat[off + 2] = item.cooldown_remaining;
                item_mat[off + 3] = f32::from(item.charges);
                item_mat[off + 4] = if item.is_ready { 1.0 } else { 0.0 };
            }
            inv_items_b.values().append_slice(&item_mat);
            inv_items_b.append(true);

            let courier_arr = match inv.courier {
                Some(c) => [
                    1.0,
                    c.pos.x,
                    c.pos.y,
                    c.pos.z,
                    if c.is_alive { 1.0 } else { 0.0 },
                    if c.is_delivering {
                        2.0
                    } else if c.has_items {
                        1.0
                    } else {
                        0.0
                    },
                ],
                None => [0.0; COURIER_FEATURE_DIM],
            };
            push_fixed_f32::<COURIER_FEATURE_DIM>(&mut courier_b, &courier_arr);

            // Allies matrix + item IDs (schema_version = 2: includes status_flags)
            let mut allies_mat = [0.0f32; 4 * ALLY_HERO_FEATURE_DIM];
            let mut allies_items_mat = [-1i16; 4 * HERO_PUBLIC_ITEM_SLOTS];
            for (s_idx, ally) in ts.allies.iter().take(4).enumerate() {
                let off = s_idx * ALLY_HERO_FEATURE_DIM;
                allies_mat[off] = 1.0;
                allies_mat[off + 1] = f32::from(ally.hero_id);
                allies_mat[off + 2] = ally.pos.x;
                allies_mat[off + 3] = ally.pos.y;
                allies_mat[off + 4] = ally.pos.z;
                allies_mat[off + 5] = ally.facing_rad;
                allies_mat[off + 6] = (ally.hp as f32) / (ally.max_hp.max(1) as f32);
                allies_mat[off + 7] = ally.mana / ally.max_mana.max(1.0);
                allies_mat[off + 8] = f32::from(ally.level);
                allies_mat[off + 9] = if ally.is_alive { 1.0 } else { 0.0 };
                allies_mat[off + 10] = ally.ult_cooldown;
                allies_mat[off + 11] = ally.tp_cooldown;
                allies_mat[off + 12] = f32::from(ally.status_flags.bits());

                let ioff = s_idx * HERO_PUBLIC_ITEM_SLOTS;
                for it in &ally.items {
                    if usize::from(it.raw_slot) < HERO_PUBLIC_ITEM_SLOTS {
                        allies_items_mat[ioff + usize::from(it.raw_slot)] =
                            i16::from(it.item as u8);
                    }
                }
            }
            allies_b.values().append_slice(&allies_mat);
            allies_b.append(true);
            allies_items_b.values().append_slice(&allies_items_mat);
            allies_items_b.append(true);

            // Enemies matrix (Anti-Maphack public-only; schema_version = 2 adds max_hp, armor, is_attacking, status_flags)
            let mut enemies_mat = [0.0f32; 5 * ENEMY_HERO_FEATURE_DIM];
            let mut enemies_items_mat = [-1i16; 5 * HERO_PUBLIC_ITEM_SLOTS];
            for (s_idx, en) in ts.enemies.iter().take(5).enumerate() {
                let off = s_idx * ENEMY_HERO_FEATURE_DIM;
                enemies_mat[off] = 1.0;
                enemies_mat[off + 1] = f32::from(en.hero_id);
                enemies_mat[off + 2] = if en.visible { 1.0 } else { 0.0 };
                enemies_mat[off + 3] = en.time_since_last_seen;
                enemies_mat[off + 4] = en.pos.x;
                enemies_mat[off + 5] = en.pos.y;
                enemies_mat[off + 6] = en.pos.z;
                enemies_mat[off + 7] = en.facing_rad;
                enemies_mat[off + 8] = (en.hp as f32) / (en.max_hp.max(1) as f32);
                enemies_mat[off + 9] = en.mana / en.max_mana.max(1.0);
                enemies_mat[off + 10] = f32::from(en.attack_damage);
                enemies_mat[off + 11] = f32::from(en.move_speed);
                enemies_mat[off + 12] = f32::from(en.level);
                enemies_mat[off + 13] = if en.is_alive { 1.0 } else { 0.0 };
                enemies_mat[off + 14] = en.max_hp as f32;
                enemies_mat[off + 15] = en.armor;
                enemies_mat[off + 16] = if en.is_attacking { 1.0 } else { 0.0 };
                enemies_mat[off + 17] = f32::from(en.status_flags.bits());

                let ioff = s_idx * HERO_PUBLIC_ITEM_SLOTS;
                for it in &en.items {
                    if usize::from(it.raw_slot) < HERO_PUBLIC_ITEM_SLOTS {
                        enemies_items_mat[ioff + usize::from(it.raw_slot)] =
                            i16::from(it.item as u8);
                    }
                }
            }
            enemies_b.values().append_slice(&enemies_mat);
            enemies_b.append(true);
            enemies_items_b.values().append_slice(&enemies_items_mat);
            enemies_items_b.append(true);

            // Creeps split cleanly into ForgeSpirits[2], AllyCreeps[16], EnemyCreeps[16]
            let mut forge_mat = [0.0f32; 2 * FORGE_SPIRIT_FEATURE_DIM];
            let mut ally_creeps_mat = [0.0f32; 16 * CREEP_FEATURE_DIM];
            let mut enemy_creeps_mat = [0.0f32; 16 * CREEP_FEATURE_DIM];
            let mut f_idx = 0usize;
            let mut ac_idx = 0usize;
            let mut ec_idx = 0usize;
            for c in &ts.creeps {
                if c.affiliation == Affiliation::Ally && c.kind == CreepKind::ForgeSpirit {
                    if f_idx < usize::from(MAX_FORGE_SPIRIT_SLOTS) {
                        let off = f_idx * FORGE_SPIRIT_FEATURE_DIM;
                        forge_mat[off] = 1.0;
                        forge_mat[off + 1] = c.pos.x;
                        forge_mat[off + 2] = c.pos.y;
                        forge_mat[off + 3] = c.pos.z;
                        forge_mat[off + 4] = c.hp as f32;
                        forge_mat[off + 5] = c.max_hp as f32;
                        forge_mat[off + 6] = if c.is_attacking { 1.0 } else { 0.0 };
                        f_idx += 1;
                    }
                } else if c.affiliation == Affiliation::Ally {
                    if ac_idx < usize::from(MAX_ALLY_CREEP_SLOTS) {
                        let off = ac_idx * CREEP_FEATURE_DIM;
                        ally_creeps_mat[off] = 1.0;
                        ally_creeps_mat[off + 1] = creep_kind_to_f32(c.kind);
                        ally_creeps_mat[off + 2] = c.pos.x;
                        ally_creeps_mat[off + 3] = c.pos.y;
                        ally_creeps_mat[off + 4] = c.pos.z;
                        ally_creeps_mat[off + 5] = c.hp as f32;
                        ally_creeps_mat[off + 6] = c.max_hp as f32;
                        ally_creeps_mat[off + 7] = if c.is_attacking { 1.0 } else { 0.0 };
                        ac_idx += 1;
                    }
                } else if ec_idx < usize::from(MAX_ENEMY_CREEP_SLOTS) {
                    let off = ec_idx * CREEP_FEATURE_DIM;
                    enemy_creeps_mat[off] = 1.0;
                    enemy_creeps_mat[off + 1] = creep_kind_to_f32(c.kind);
                    enemy_creeps_mat[off + 2] = c.pos.x;
                    enemy_creeps_mat[off + 3] = c.pos.y;
                    enemy_creeps_mat[off + 4] = c.pos.z;
                    enemy_creeps_mat[off + 5] = c.hp as f32;
                    enemy_creeps_mat[off + 6] = c.max_hp as f32;
                    enemy_creeps_mat[off + 7] = if c.is_attacking { 1.0 } else { 0.0 };
                    ec_idx += 1;
                }
            }
            forge_b.values().append_slice(&forge_mat);
            forge_b.append(true);
            ally_creeps_b.values().append_slice(&ally_creeps_mat);
            ally_creeps_b.append(true);
            enemy_creeps_b.values().append_slice(&enemy_creeps_mat);
            enemy_creeps_b.append(true);

            // Structures[4 ally, 4 enemy] (schema_version = 2 appends mapped target_ref token ID)
            let mut ally_st_mat = [0.0f32; 4 * STRUCTURE_FEATURE_DIM];
            let mut enemy_st_mat = [0.0f32; 4 * STRUCTURE_FEATURE_DIM];
            let mut as_idx = 0usize;
            let mut es_idx = 0usize;
            for st in &ts.structures {
                if st.affiliation == Affiliation::Ally && as_idx < usize::from(MAX_ALLY_STRUCTURE_SLOTS)
                {
                    let off = as_idx * STRUCTURE_FEATURE_DIM;
                    pack_structure_slot(
                        &mut ally_st_mat[off..off + STRUCTURE_FEATURE_DIM],
                        st,
                        &slot_map,
                    );
                    as_idx += 1;
                } else if st.affiliation == Affiliation::Enemy
                    && es_idx < usize::from(MAX_ENEMY_STRUCTURE_SLOTS)
                {
                    let off = es_idx * STRUCTURE_FEATURE_DIM;
                    pack_structure_slot(
                        &mut enemy_st_mat[off..off + STRUCTURE_FEATURE_DIM],
                        st,
                        &slot_map,
                    );
                    es_idx += 1;
                }
            }
            ally_struct_b.values().append_slice(&ally_st_mat);
            ally_struct_b.append(true);
            enemy_struct_b.values().append_slice(&enemy_st_mat);
            enemy_struct_b.append(true);

            // Projectiles[12] (schema_version = 2 appends mapped target_ref token ID)
            let mut proj_mat = [0.0f32; MAX_PROJECTILE_SLOTS * PROJECTILE_FEATURE_DIM];
            for (p_idx, p) in ts.projectiles.iter().take(MAX_PROJECTILE_SLOTS).enumerate() {
                let off = p_idx * PROJECTILE_FEATURE_DIM;
                let target_tok = f32::from(resolve_target_token_id(&slot_map, Some(p.target_handle)));
                proj_mat[off..off + PROJECTILE_FEATURE_DIM].copy_from_slice(&[
                    1.0,
                    if p.affiliation == Affiliation::Ally {
                        1.0
                    } else {
                        0.0
                    },
                    p.pos.x,
                    p.pos.y,
                    p.pos.z,
                    p.move_speed,
                    target_tok,
                ]);
            }
            proj_b.values().append_slice(&proj_mat);
            proj_b.append(true);

            // Runes[2]
            let mut rune_mat = [0.0f32; 2 * RUNE_FEATURE_DIM];
            for (r_idx, r) in ts
                .runes
                .iter()
                .take(usize::from(MAX_RUNE_SLOTS))
                .enumerate()
            {
                let off = r_idx * RUNE_FEATURE_DIM;
                rune_mat[off..off + RUNE_FEATURE_DIM].copy_from_slice(&[
                    1.0,
                    rune_type_to_f32(r.rune_type),
                    r.pos.x,
                    r.pos.y,
                    r.pos.z,
                ]);
            }
            runes_b.values().append_slice(&rune_mat);
            runes_b.append(true);

            // Ally wards[6] (schema_version = 2 drops unused remaining_secs)
            let mut ward_mat = [0.0f32; MAX_WARD_SLOTS * WARD_FEATURE_DIM];
            for (w_idx, w) in ts.ally_wards.iter().take(MAX_WARD_SLOTS).enumerate() {
                let off = w_idx * WARD_FEATURE_DIM;
                ward_mat[off..off + WARD_FEATURE_DIM].copy_from_slice(&[
                    1.0,
                    if w.is_sentry { 1.0 } else { 0.0 },
                    w.pos.x,
                    w.pos.y,
                    w.pos.z,
                ]);
            }
            wards_b.values().append_slice(&ward_mat);
            wards_b.append(true);

            // Action & tokens
            action_kind_b.append_value(canonical_kind_to_u8(act.kind));
            action_queue_b.append_value(act.queue);
            delay_ticks_b.append_value(dt);
            for &tok in tokens {
                token_ids_b.values().append_value(tok.to_id());
            }
            token_ids_b.append(true);

            // Rewards & RTG
            step_reward_b.append_value(ts.reward.step_reward);
            rtg_b.append_value(ts.reward.return_to_go);
            r_gold_b.append_value(ts.reward.gold_diff_delta);
            r_xp_b.append_value(ts.reward.xp_diff_delta);
            r_lh_b.append_value(ts.reward.last_hit_delta);
            r_dn_b.append_value(ts.reward.deny_delta);
            r_harass_b.append_value(ts.reward.harass_hp_delta);
            r_kda_b.append_value(ts.reward.kill_death_delta);
        }
    }

    let columns: Vec<ArrayRef> = vec![
        Arc::new(match_id_b.finish()),
        Arc::new(step_idx_b.finish()),
        Arc::new(tick_b.finish()),
        Arc::new(game_time_b.finish()),
        Arc::new(is_daytime_b.finish()),
        Arc::new(team_id_b.finish()),
        Arc::new(glyph_cd_b.finish()),
        Arc::new(roshan_died_b.finish()),
        Arc::new(aegis_target_b.finish()),
        Arc::new(inv_pos_b.finish()),
        Arc::new(inv_facing_b.finish()),
        Arc::new(inv_hp_b.finish()),
        Arc::new(inv_max_hp_b.finish()),
        Arc::new(inv_mana_b.finish()),
        Arc::new(inv_max_mana_b.finish()),
        Arc::new(inv_as_b.finish()),
        Arc::new(inv_dmg_b.finish()),
        Arc::new(inv_armor_b.finish()),
        Arc::new(inv_ms_b.finish()),
        Arc::new(inv_lvl_b.finish()),
        Arc::new(inv_xp_b.finish()),
        Arc::new(inv_gold_b.finish()),
        Arc::new(inv_nw_b.finish()),
        Arc::new(inv_lh_b.finish()),
        Arc::new(inv_dn_b.finish()),
        Arc::new(inv_kills_b.finish()),
        Arc::new(inv_deaths_b.finish()),
        Arc::new(inv_assists_b.finish()),
        Arc::new(inv_alive_b.finish()),
        Arc::new(inv_respawn_b.finish()),
        Arc::new(inv_atk_b.finish()),
        Arc::new(inv_flags_b.finish()),
        Arc::new(inv_orb_lvls_b.finish()),
        Arc::new(inv_active_orbs_b.finish()),
        Arc::new(inv_slots_b.finish()),
        Arc::new(inv_invoke_cd_b.finish()),
        Arc::new(inv_spell_cds_b.finish()),
        Arc::new(inv_items_b.finish()),
        Arc::new(courier_b.finish()),
        Arc::new(allies_b.finish()),
        Arc::new(allies_items_b.finish()),
        Arc::new(enemies_b.finish()),
        Arc::new(enemies_items_b.finish()),
        Arc::new(forge_b.finish()),
        Arc::new(ally_creeps_b.finish()),
        Arc::new(enemy_creeps_b.finish()),
        Arc::new(ally_struct_b.finish()),
        Arc::new(enemy_struct_b.finish()),
        Arc::new(proj_b.finish()),
        Arc::new(runes_b.finish()),
        Arc::new(wards_b.finish()),
        Arc::new(action_kind_b.finish()),
        Arc::new(action_queue_b.finish()),
        Arc::new(delay_ticks_b.finish()),
        Arc::new(token_ids_b.finish()),
        Arc::new(step_reward_b.finish()),
        Arc::new(rtg_b.finish()),
        Arc::new(r_gold_b.finish()),
        Arc::new(r_xp_b.finish()),
        Arc::new(r_lh_b.finish()),
        Arc::new(r_dn_b.finish()),
        Arc::new(r_harass_b.finish()),
        Arc::new(r_kda_b.finish()),
    ];

    RecordBatch::try_new(schema, columns).map_err(|e| ExportError::Format(e.to_string()))
}

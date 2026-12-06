//! Milestone 3b: Apache Arrow / Parquet dataset writer & reader-validator
//! for PyTorch Decision Transformer training.

pub mod inspect;
pub mod schema;
pub mod writer;

use std::path::{Path, PathBuf};

use injoker_normalizer::NormalizedEpisode;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use inspect::{
    ParquetDetailedInspection, ParquetDetailedRow, ParquetInspectionReport, ParquetRowSample,
    ParquetSchemaField, TokenCategoryCounts, inspect_parquet_detailed, inspect_parquet_file,
};
pub use schema::episode_arrow_schema;
pub use writer::{ArrowParquetExporter, ParquetCompression, export_episode_to_file};

/// Compression and row-group sizing options for Parquet dataset shards.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportConfig {
    pub output_dir: PathBuf,
    pub rows_per_shard: usize,
    pub compression: ParquetCompression,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("data/parquet"),
            rows_per_shard: 250_000,
            compression: ParquetCompression::Snappy,
        }
    }
}

/// Errors raised while encoding Arrow record batches or flushing Parquet shards.
#[derive(Debug, Error)]
pub enum ExportError {
    #[error("I/O error writing Parquet shard: {0}")]
    Io(#[from] std::io::Error),

    #[error("Arrow/Parquet serialization error: {0}")]
    Format(String),
}

/// Exports normalized training episodes to disk in Apache Parquet format.
pub trait ParquetExporter: Send + Sync {
    fn export_episode(&mut self, episode: &NormalizedEpisode) -> Result<(), ExportError>;
    fn flush_shard(&mut self) -> Result<Option<PathBuf>, ExportError>;
    fn output_dir(&self) -> &Path;
}

#[cfg(test)]
mod tests {
    use injoker_core::{
        ActionToken, ActionTypeToken, Affiliation, AllyHeroState, CreepKind, CreepState,
        EnemyHeroState, InvokerSpell, InvokerState, Orb, PrivilegedTickTruth, ProjectileState,
        RawUnitOrder, ReplayMeta, StatusFlags, StructureKind, StructureState, TargetRef, Team,
        TickState, Vec3, WardState,
    };
    use injoker_normalizer::{EpisodeNormalizer, StandardEpisodeNormalizer};
    use injoker_parser::ParsedReplay;

    use super::*;

    #[test]
    fn roundtrip_normalize_export_parquet_and_inspect_with_100_pct_fsm() {
        let mut s0 = TickState {
            tick: 500,
            game_time_sec: 15.0,
            is_daytime: true,
            invoker: InvokerState {
                entity_handle: 399,
                pos: Vec3::new(1234.0, -567.0, 128.0),
                facing_rad: 2.1,
                hp: 800,
                max_hp: 900,
                mana: 450.0,
                max_mana: 500.0,
                attack_speed: 125.0,
                attack_damage: 78,
                armor: 3.5,
                move_speed: 280,
                level: 4,
                xp: 900,
                gold: 600,
                net_worth: 1800,
                last_hits: 10,
                denies: 2,
                kills: 0,
                deaths: 0,
                assists: 0,
                is_alive: true,
                respawn_time_sec: 0.0,
                is_attacking: false,
                status_flags: Default::default(),
                orb_levels: [1, 1, 2],
                active_orbs: [Some(Orb::Exort), Some(Orb::Quas), Some(Orb::Exort)],
                invoked_slots: [Some(InvokerSpell::ForgeSpirit), Some(InvokerSpell::ColdSnap)],
                invoke_cooldown: 0.0,
                spell_cooldowns: [0.0; InvokerSpell::COUNT],
                items: Vec::new(),
                courier: None,
            },
            allies: vec![AllyHeroState {
                hero_id: 12,
                entity_handle: 201,
                pos: Vec3::new(-4000.0, 2000.0, 128.0),
                facing_rad: 1.0,
                hp: 700,
                max_hp: 800,
                mana: 250.0,
                max_mana: 400.0,
                level: 4,
                is_alive: true,
                status_flags: StatusFlags::SILENCED,
                ult_cooldown: 0.0,
                tp_cooldown: 10.0,
                items: Vec::new(),
            }],
            enemies: vec![EnemyHeroState {
                hero_id: 35,
                entity_handle: 105,
                visible: true,
                time_since_last_seen: 0.0,
                pos: Vec3::new(900.0, -500.0, 128.0),
                facing_rad: 0.3,
                hp: 600,
                max_hp: 650,
                mana: 200.0,
                max_mana: 300.0,
                attack_damage: 55,
                armor: 2.5,
                attack_speed: 115.0,
                move_speed: 285,
                level: 4,
                is_alive: true,
                is_attacking: true,
                status_flags: StatusFlags::STUNNED,
                items: Vec::new(),
            }],
            creeps: vec![CreepState {
                entity_handle: 502,
                affiliation: Affiliation::Enemy,
                kind: CreepKind::Melee,
                pos: Vec3::new(1350.0, -560.0, 128.0),
                hp: 200,
                max_hp: 550,
                is_attacking: true,
            }],
            structures: vec![StructureState {
                entity_handle: 601,
                affiliation: Affiliation::Ally,
                kind: StructureKind::Tower { tier: 1 },
                pos: Vec3::new(1500.0, -600.0, 128.0),
                hp: 1700,
                max_hp: 1800,
                is_alive: true,
                target_handle: Some(502),
            }],
            projectiles: vec![ProjectileState {
                source_handle: 601,
                target_handle: 502,
                affiliation: Affiliation::Ally,
                pos: Vec3::new(1400.0, -580.0, 180.0),
                move_speed: 750.0,
            }],
            runes: Vec::new(),
            ally_wards: vec![WardState {
                entity_handle: 701,
                is_sentry: true,
                pos: Vec3::new(1100.0, -500.0, 128.0),
                remaining_secs: 0.0,
            }],
            ally_glyph_cooldown: 0.0,
            roshan: Default::default(),
            reward: Default::default(),
        };

        let mut s1 = s0.clone();
        s1.tick = 510;
        s1.game_time_sec = 15.33;
        s0.invoker.last_hits = 9;

        let replay = ParsedReplay {
            meta: ReplayMeta {
                match_id: 9123586091,
                cluster: 436,
                replay_salt: 1844750123,
            },
            invoker_team: Team::Dire,
            match_winner: Some(Team::Radiant),
            ticks: vec![s0, s1],
            privileged_truth: vec![
                PrivilegedTickTruth {
                    tick: 500,
                    invoker_gold: 1800,
                    enemy_mid_gold: Some(1700),
                    invoker_xp: 900,
                    enemy_mid_xp: Some(850),
                    team_net_worth_diff: 100,
                    enemy_mid_hp_ratio: Some(0.92),
                },
                PrivilegedTickTruth {
                    tick: 510,
                    invoker_gold: 1845,
                    enemy_mid_gold: Some(1700),
                    invoker_xp: 940,
                    enemy_mid_xp: Some(850),
                    team_net_worth_diff: 145,
                    enemy_mid_hp_ratio: Some(0.92),
                },
            ],
            raw_orders: vec![RawUnitOrder {
                tick: 510,
                order_type: 4,
                ability_index: -1,
                target_index: 502,
                position: Some(Vec3::new(1350.0, -560.0, 128.0)),
                queue: false,
                units: vec![399],
                resolved_ability_name: None,
            }],
        };

        let ep = StandardEpisodeNormalizer::default()
            .normalize(replay)
            .unwrap();
        let out_path = std::env::temp_dir().join("injoker_test_roundtrip.parquet");
        let _ = std::fs::remove_file(&out_path);

        export_episode_to_file(&ep, &out_path, ParquetCompression::Snappy).unwrap();
        let report = inspect_parquet_file(&out_path).unwrap();
        let detailed = inspect_parquet_detailed(&out_path, Some(1)).unwrap();
        let _ = std::fs::remove_file(&out_path);

        assert_eq!(report.num_rows, 2);
        assert_eq!(report.fsm_valid_rows, 2);
        assert_eq!(report.fsm_invalid_rows, 0);
        assert_eq!(report.categories.action_type_tokens, 1);
        assert!(report.categories.delay_tokens >= 1);

        let sample = report.sample_row.unwrap();
        assert_eq!(sample.team_id, 1);
        assert_eq!(sample.inv_pos, [1234.0, -567.0, 128.0]);
        assert!(
            sample
                .decoded_tokens
                .iter()
                .any(|t| t.contains(&format!("{:?}", ActionTypeToken::AttackTarget)))
        );

        assert_eq!(
            detailed.metadata.get("injoker.schema_version").map(String::as_str),
            Some("2")
        );
        let row = detailed.row.unwrap();
        let expected_creep_tok = f32::from(ActionToken::Target(TargetRef::EnemyCreep(0)).to_id());
        assert_eq!(row.allies_features[0].len(), 13);
        assert_eq!(row.allies_features[0][12], f32::from(StatusFlags::SILENCED.bits()));
        assert_eq!(row.enemies_features[0].len(), 18);
        assert_eq!(row.enemies_features[0][14], 650.0);
        assert_eq!(row.enemies_features[0][15], 2.5);
        assert_eq!(row.enemies_features[0][16], 1.0);
        assert_eq!(row.enemies_features[0][17], f32::from(StatusFlags::STUNNED.bits()));
        assert_eq!(row.ally_structures_features[0].len(), 9);
        assert_eq!(row.ally_structures_features[0][8], expected_creep_tok);
        assert_eq!(row.projectiles_features[0].len(), 7);
        assert_eq!(row.projectiles_features[0][6], expected_creep_tok);
        assert_eq!(row.ally_wards_features[0].len(), 5);
    }
}

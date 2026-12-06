//! Milestone 2: High-speed Dota 2 `.dem` parser built on `source2-demo` and `rayon`.
//!
//! Defaults to [`MatchScope::FullGame5v5`] with [`SamplingMode::EventDriven`] sampling,
//! enforces strict Fog-of-War perspective filtering (`m_iTaggedAsVisibleByTeam`) so policy
//! observations (`TickState`) never contain hidden enemy Gold/XP/Cooldown/Stash state, while
//! capturing offline `PrivilegedTickTruth` separately for Reward/Return-to-Go computation.

pub mod config;
pub mod events;
pub mod extractor;
pub mod observer;
pub mod parser;

pub use config::{MatchScope, ParserConfig, SamplingMode};
pub use events::{FnParseObserver, NoopParseObserver, ParseEvent, ParseObserver};
pub use parser::{MidLaneFilterResult, ParseError, ParsedReplay, ReplayParser, Source2ReplayParser};

#[cfg(test)]
mod tests {
    use injoker_core::{
        Affiliation, CanonicalItem, CreepKind, EnemyHeroState, Orb, PublicItemState, ReplayMeta,
        RuneType, StatusFlags, StructureKind, Vec3,
    };

    use super::*;
    use crate::extractor::{
        EventDrivenSampler, FogEnemyTracker, MidLaneDecision, MidLaneTracker, OrbRingBuffer,
        ProjectileTracker, classify_creep_kind, classify_structure_kind, decode_rune_type,
        decode_source2_coord, decode_unit_state_flags,
    };

    #[test]
    fn source2_coord_and_entity_decoders_work_accurately() {
        assert_eq!(decode_source2_coord(128, 0.0), 0.0);
        assert!((decode_source2_coord(130, 25.5) - 281.5).abs() < 1e-4);

        let flags = decode_unit_state_flags((1 << 0) | (1 << 5) | (1 << 7) | (1 << 9));
        assert!(flags.contains(StatusFlags::ROOTED));
        assert!(flags.contains(StatusFlags::STUNNED));
        assert!(flags.contains(StatusFlags::INVISIBLE));
        assert!(flags.contains(StatusFlags::MAGIC_IMMUNE));
        assert!(!flags.contains(StatusFlags::SILENCED));

        assert_eq!(decode_rune_type(0), RuneType::AmplifyDamage);
        assert_eq!(decode_rune_type(7), RuneType::Water);
        assert_eq!(decode_rune_type(9), RuneType::Shield);
        assert_eq!(decode_rune_type(99), RuneType::Unknown);

        assert_eq!(
            classify_creep_kind("CDOTA_BaseNPC_Invoker_Forged_Spirit", "npc_dota_invoker_forged_spirit"),
            CreepKind::ForgeSpirit
        );
        assert_eq!(
            classify_creep_kind("CDOTA_BaseNPC_Creep_Lane", "npc_dota_creep_goodguys_melee_upgraded"),
            CreepKind::Melee
        );
        assert_eq!(
            classify_creep_kind("CDOTA_BaseNPC_Creep_Lane", "npc_dota_creep_badguys_flagbearer"),
            CreepKind::Flagbearer
        );
        assert_eq!(
            classify_structure_kind("CDOTA_BaseNPC_Tower", "dota_goodguys_tower2_mid"),
            Some(StructureKind::Tower { tier: 2 })
        );
        assert_eq!(
            classify_structure_kind("CDOTA_BaseNPC_Barracks", "good_rax_range_mid"),
            Some(StructureKind::RangedBarracks)
        );
        assert_eq!(
            classify_structure_kind("CDOTA_BaseNPC_Fort", "dota_badguys_fort"),
            Some(StructureKind::Ancient)
        );
    }

    #[test]
    fn fog_enemy_tracker_freezes_in_fog_and_orders_mid_first() {
        let mut tracker = FogEnemyTracker::default();
        let offlane = EnemyHeroState {
            hero_id: 2,
            entity_handle: 100,
            visible: true,
            time_since_last_seen: 0.0,
            pos: Vec3::new(3000.0, -3500.0, 128.0),
            facing_rad: 0.0,
            hp: 700,
            max_hp: 700,
            mana: 250.0,
            max_mana: 250.0,
            attack_damage: 60,
            armor: 4.0,
            attack_speed: 120.0,
            move_speed: 310,
            level: 3,
            is_alive: true,
            is_attacking: false,
            status_flags: StatusFlags::EMPTY,
            items: vec![PublicItemState {
                item: CanonicalItem::PhaseBoots,
                charges: 0,
                raw_slot: 0,
            }],
        };
        let enemy_mid = EnemyHeroState {
            hero_id: 11,
            entity_handle: 200,
            visible: true,
            time_since_last_seen: 0.0,
            pos: Vec3::new(200.0, 220.0, 128.0),
            facing_rad: 1.5,
            hp: 550,
            max_hp: 620,
            mana: 300.0,
            max_mana: 400.0,
            attack_damage: 54,
            armor: 2.0,
            attack_speed: 115.0,
            move_speed: 305,
            level: 4,
            is_alive: true,
            is_attacking: true,
            status_flags: StatusFlags::EMPTY,
            items: vec![PublicItemState {
                item: CanonicalItem::Bottle,
                charges: 2,
                raw_slot: 0,
            }],
        };

        tracker.update_visible(offlane);
        tracker.update_visible(enemy_mid);
        tracker.mark_mid_opponent(200);

        // Enemy mid walks into Fog of War for 1.5 seconds (45 ticks)
        for _ in 0..45 {
            tracker.advance_fog(200, 1.0 / 30.0);
        }

        let ordered = tracker.ordered_snapshot();
        assert_eq!(ordered.len(), 2);
        assert_eq!(ordered[0].entity_handle, 200);
        assert!(!ordered[0].visible);
        assert!((ordered[0].time_since_last_seen - 1.5).abs() < 1e-3);
        assert_eq!(ordered[0].hp, 550);
        assert_eq!(ordered[0].pos, Vec3::new(200.0, 220.0, 128.0));
        assert!(ordered[1].visible);

        // Reappears in vision -> resets timer & updates snapshot
        let mut reappeared = ordered[0].clone();
        reappeared.hp = 400;
        reappeared.pos = Vec3::new(100.0, 100.0, 128.0);
        tracker.update_visible(reappeared);
        let refreshed = tracker.get(200).unwrap();
        assert!(refreshed.visible);
        assert_eq!(refreshed.time_since_last_seen, 0.0);
        assert_eq!(refreshed.hp, 400);
    }

    #[test]
    fn mid_lane_tracker_confirms_mid_and_rejects_sidelane_invoker() {
        let mut mid = MidLaneTracker::new(180.0, 0.45);
        for sec in 0..=180 {
            let decision = mid.sample(sec as f32, true, Vec3::new(-300.0, -250.0, 128.0));
            if sec < 180 {
                assert_eq!(decision, MidLaneDecision::Pending);
            } else {
                assert!(matches!(decision, MidLaneDecision::Confirmed(r) if r > 0.99));
            }
        }

        let mut sidelane = MidLaneTracker::new(180.0, 0.45);
        for sec in 0..=180 {
            let decision = sidelane.sample(sec as f32, true, Vec3::new(-6200.0, 4800.0, 128.0));
            if sec == 180 {
                assert!(matches!(decision, MidLaneDecision::Rejected(r) if r < 0.01));
            }
        }
    }

    #[test]
    fn event_driven_sampler_always_emits_on_orders_and_throttles_idle() {
        let mut sampler = EventDrivenSampler::default();
        let mode = SamplingMode::EventDriven { idle_hz: 5 }; // stride = 6 ticks

        assert!(sampler.should_emit(0, false, mode));
        assert!(!sampler.should_emit(1, false, mode));
        // Invoker presses Q/W/E on consecutive ticks -> emits every single one!
        assert!(sampler.should_emit(2, true, mode));
        assert!(sampler.should_emit(3, true, mode));
        assert!(sampler.should_emit(4, true, mode));
        // Idle ticks suppressed until stride (6) elapses from tick 4
        assert!(!sampler.should_emit(9, false, mode));
        assert!(sampler.should_emit(10, false, mode));
    }

    #[test]
    fn orb_ring_buffer_and_projectile_tracker() {
        let mut ring = OrbRingBuffer::default();
        ring.push(Orb::Wex);
        ring.push(Orb::Wex);
        ring.push(Orb::Quas);
        assert_eq!(
            ring.as_array(),
            [Some(Orb::Wex), Some(Orb::Wex), Some(Orb::Quas)]
        );
        ring.push(Orb::Exort);
        assert_eq!(
            ring.as_array(),
            [Some(Orb::Wex), Some(Orb::Quas), Some(Orb::Exort)]
        );

        let mut proj = ProjectileTracker::default();
        proj.spawn(
            1,
            10,
            20,
            Affiliation::Enemy,
            Vec3::new(0.0, 0.0, 128.0),
            900.0,
            3.0,
        );
        proj.spawn(
            2,
            11,
            21,
            Affiliation::Ally,
            Vec3::new(6000.0, 6000.0, 128.0),
            900.0,
            3.0,
        );
        proj.advance_tick(1.0 / 30.0, |h| match h {
            20 => Some(Vec3::new(300.0, 0.0, 128.0)),
            _ => None,
        });
        let near = proj.snapshot_near(Vec3::ZERO, 2500.0);
        assert_eq!(near.len(), 1);
        assert!((near[0].pos.x - 30.0).abs() < 1e-3);
        proj.destroy(1);
        assert!(proj.snapshot_near(Vec3::ZERO, 2500.0).is_empty());
    }

    #[test]
    fn source2_parser_rejects_corrupt_stream_and_runs_rayon_batch() {
        let parser = Source2ReplayParser::default();
        let meta1 = ReplayMeta {
            match_id: 1,
            cluster: 187,
            replay_salt: 111,
        };
        let meta2 = ReplayMeta {
            match_id: 2,
            cluster: 187,
            replay_salt: 222,
        };

        let single = parser.parse_stream(meta1, &b"NOT_A_DEM"[..]);
        assert!(matches!(single, Err(ParseError::DemoFormat(_))));

        let batch = parser.parse_batch_parallel(vec![
            (meta1, b"INVALID_1".to_vec()),
            (meta2, b"PBDEMS2\0truncated".to_vec()),
        ]);
        assert_eq!(batch.len(), 2);
        assert!(matches!(batch[0], (1, Err(ParseError::DemoFormat(_)))));
        assert!(matches!(batch[1], (2, Err(ParseError::DemoFormat(_)))));
    }

    #[test]
    fn source2_parser_executes_minimal_valid_demo_without_stack_overflow() {
        use source2_demo::proto::{CDemoFileInfo, EDemoCommands, Message};
        use source2_demo::writer::write_demo_message;

        let mut demo = Vec::new();
        demo.extend_from_slice(injoker_core::DEM_MAGIC);
        demo.extend_from_slice(&16_u32.to_le_bytes());
        demo.extend_from_slice(&[0u8; 4]);
        let file_info = CDemoFileInfo::default().encode_to_vec();
        write_demo_message(&mut demo, EDemoCommands::DemFileInfo, 0, &file_info).unwrap();

        let parser = Source2ReplayParser::default();
        let meta = ReplayMeta {
            match_id: 777,
            cluster: 187,
            replay_salt: 1234,
        };
        let res = parser.parse_bytes(meta, &demo);
        assert!(matches!(res, Err(ParseError::InvokerNotFound { match_id: 777 })));

        // Also test through seekable Cursor and parallel batch
        let res_seek = parser.parse_seekable(meta, std::io::Cursor::new(demo.clone()));
        assert!(matches!(
            res_seek,
            Err(ParseError::InvokerNotFound { match_id: 777 })
        ));

        let batch = parser.parse_batch_parallel(vec![(meta, demo)]);
        assert_eq!(batch.len(), 1);
        assert!(matches!(
            batch[0],
            (777, Err(ParseError::InvokerNotFound { match_id: 777 }))
        ));
    }
}

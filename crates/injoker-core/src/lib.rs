//! Core domain structures, constants, and autoregressive action vocabulary
//! for the Dota 2 Invoker 1v1 mid & 5v5 Decision Transformer pipeline.

pub mod action;
pub mod constants;
pub mod match_meta;
pub mod state;
pub mod token;

pub use action::{
    ActionSubject, CanonicalAction, CanonicalActionKind, CanonicalTarget, MinimapCoord, PolarCoord,
    RawUnitOrder, TargetRef,
};
pub use constants::{
    DEFAULT_INTERACTION_RADIUS, DEM_MAGIC, DOTA_TICKS_PER_SEC, HERO_ID_INVOKER,
    MID_CORRIDOR_HALF_WIDTH, MID_LANE_FILTER_DURATION_SECS, MID_MAX_COORD, MID_MIN_COORD,
    MINIMAP_GRID_SIZE, POLAR_ANGLE_BINS, POLAR_DIST_BINS, POLAR_DIST_EDGES, WORLD_MAX_COORD,
    WORLD_MIN_COORD, is_in_mid_lane,
};
pub use match_meta::{MatchSummary, ReplayMeta, Team};
pub use state::{
    Affiliation, AllyHeroState, CanonicalItem, CourierState, CreepKind, CreepState, EnemyHeroState,
    InvokerSpell, InvokerState, ItemSlotKind, ItemSlotState, Orb, PrivilegedTickTruth,
    ProjectileState, PublicItemState, RewardSignal, RoshanPublicState, RuneState, RuneType,
    StatusFlags, StructureKind, StructureState, TickState, Vec3, WardState,
};
pub use token::{
    ActionToken, ActionTypeToken, DelayToken, FollowUp, GrammarState, MAX_ALLY_CREEP_SLOTS,
    MAX_ALLY_HERO_SLOTS, MAX_ALLY_STRUCTURE_SLOTS, MAX_ENEMY_CREEP_SLOTS, MAX_ENEMY_HERO_SLOTS,
    MAX_ENEMY_STRUCTURE_SLOTS, MAX_FORGE_SPIRIT_SLOTS, MAX_RUNE_SLOTS, MAX_TALENT_SLOTS,
    TokenGrammarError, tokenize_action,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dire_mirroring_is_involution() {
        let radiant_mid = Vec3::new(-520.0, -410.0, 128.0);
        let mirrored = radiant_mid.mirror_dire_to_radiant();
        assert_eq!(mirrored, Vec3::new(520.0, 410.0, 128.0));
        assert_eq!(mirrored.mirror_dire_to_radiant(), radiant_mid);
        assert_eq!(Vec3::ZERO.mirror_dire_to_radiant(), Vec3::ZERO);
    }

    #[test]
    fn mid_lane_corridor_check() {
        assert!(is_in_mid_lane(Vec3::new(0.0, 0.0, 0.0)));
        assert!(is_in_mid_lane(Vec3::new(-1600.0, -1400.0, 128.0)));
        assert!(is_in_mid_lane(Vec3::new(1500.0, 1800.0, 128.0)));
        assert!(!is_in_mid_lane(Vec3::new(-6000.0, 4000.0, 128.0)));
        assert!(!is_in_mid_lane(Vec3::new(4500.0, -4500.0, 128.0)));
    }

    #[test]
    fn invoker_spells_and_canonical_items_map_cleanly() {
        for spell in InvokerSpell::ALL {
            let name = spell.as_ability_name();
            assert_eq!(InvokerSpell::from_ability_name(name), Some(spell));
        }

        assert_eq!(
            CanonicalItem::from_item_name("item_devastator"),
            CanonicalItem::Parasma
        );
        assert_eq!(
            CanonicalItem::from_item_name("item_gungir"),
            CanonicalItem::Gleipnir
        );
        assert_eq!(
            CanonicalItem::from_item_name("item_cyclone"),
            CanonicalItem::EulsScepter
        );
        assert_eq!(
            CanonicalItem::from_item_name("item_sheepstick"),
            CanonicalItem::ScytheOfVyse
        );
        assert_eq!(
            CanonicalItem::from_item_name("item_arcane_blink"),
            CanonicalItem::BlinkDagger
        );
        assert_eq!(
            CanonicalItem::from_item_name("item_unknown_custom"),
            CanonicalItem::OtherActive
        );
    }

    #[test]
    fn polar_and_minimap_coords_quantize_cleanly() {
        let zero = PolarCoord::from_delta(0.0, 0.0);
        assert_eq!(
            zero,
            PolarCoord {
                angle_bin: 0,
                distance_bin: 0
            }
        );

        let close_east = PolarCoord::from_delta(50.0, 1.0);
        assert_eq!(close_east.angle_bin, 0);
        assert_eq!(close_east.distance_bin, 0);

        let far_west = PolarCoord::from_delta(-2800.0, 0.0);
        assert_eq!(far_west.angle_bin, 16);
        assert_eq!(far_west.distance_bin, 13);

        let extreme = PolarCoord::from_delta(0.0, -6000.0);
        assert_eq!(extreme.angle_bin, 24);
        assert_eq!(extreme.distance_bin, 15);

        let (dx, dy) = far_west.to_approx_delta();
        assert!(dx < -2500.0);
        assert!(dy.abs() < 400.0);

        let center = MinimapCoord::from_world_pos(Vec3::ZERO);
        assert_eq!(center, MinimapCoord { x_bin: 16, y_bin: 16 });

        let top_right = MinimapCoord::from_world_pos(Vec3::new(9000.0, 9000.0, 0.0));
        assert_eq!(
            top_right,
            MinimapCoord {
                x_bin: 31,
                y_bin: 31
            }
        );
        let (wx, wy) = top_right.to_approx_world_pos();
        assert!(wx > 8400.0 && wy > 8400.0);
    }

    #[test]
    fn action_token_vocab_is_bijective() {
        for id in 0..ActionToken::VOCAB_SIZE {
            let tok = ActionToken::from_id(id)
                .unwrap_or_else(|| panic!("missing token mapping for id {id}"));
            assert_eq!(tok.to_id(), id, "non-bijective token id {id} -> {tok:?}");
            assert!(tok.validate().is_ok());
        }
        assert!(ActionToken::from_id(ActionToken::VOCAB_SIZE).is_none());
    }

    #[test]
    fn delay_token_run_length_encoding() {
        assert_eq!(DelayToken::encode_noop_run(0), vec![]);
        assert_eq!(DelayToken::encode_noop_run(1), vec![DelayToken::Wait1]);
        assert_eq!(
            DelayToken::encode_noop_run(27),
            vec![
                DelayToken::Wait16,
                DelayToken::Wait8,
                DelayToken::Wait2,
                DelayToken::Wait1,
            ]
        );
        let sum: u32 = DelayToken::encode_noop_run(45)
            .into_iter()
            .map(DelayToken::ticks)
            .sum();
        assert_eq!(sum, 45);
    }

    #[test]
    fn grammar_fsm_accepts_local_global_buy_and_rejects_invalid_transitions() {
        let tornado_cast = CanonicalAction {
            tick: 120,
            kind: CanonicalActionKind::CastPosition,
            subject: ActionSubject::Spell(InvokerSpell::Tornado),
            target: CanonicalTarget::Polar(PolarCoord {
                angle_bin: 4,
                distance_bin: 8,
            }),
            queue: false,
        };
        assert_eq!(
            tokenize_action(&tornado_cast).unwrap().unwrap(),
            vec![
                ActionToken::ActionType(ActionTypeToken::CastPosition),
                ActionToken::Spell(InvokerSpell::Tornado),
                ActionToken::PolarAngle(4),
                ActionToken::PolarDist(8),
            ]
        );

        let global_sunstrike = CanonicalAction {
            tick: 600,
            kind: CanonicalActionKind::CastGlobalPosition,
            subject: ActionSubject::Spell(InvokerSpell::SunStrike),
            target: CanonicalTarget::Minimap(MinimapCoord {
                x_bin: 28,
                y_bin: 27,
            }),
            queue: false,
        };
        assert_eq!(
            tokenize_action(&global_sunstrike).unwrap().unwrap(),
            vec![
                ActionToken::ActionType(ActionTypeToken::CastGlobalPosition),
                ActionToken::Spell(InvokerSpell::SunStrike),
                ActionToken::MinimapX(28),
                ActionToken::MinimapY(27),
            ]
        );

        let buy_midas = CanonicalAction {
            tick: 900,
            kind: CanonicalActionKind::BuyItem,
            subject: ActionSubject::Item(CanonicalItem::HandOfMidas),
            target: CanonicalTarget::None,
            queue: false,
        };
        assert_eq!(
            tokenize_action(&buy_midas).unwrap().unwrap(),
            vec![
                ActionToken::ActionType(ActionTypeToken::BuyItem),
                ActionToken::Item(CanonicalItem::HandOfMidas),
            ]
        );

        let mut fsm = GrammarState::ExpectActionOrWait;
        assert!(!fsm.is_allowed(ActionToken::PolarAngle(0)));
        fsm = fsm
            .advance(ActionToken::ActionType(ActionTypeToken::CastTarget))
            .unwrap();
        assert!(!fsm.is_allowed(ActionToken::Eos));
        fsm = fsm
            .advance(ActionToken::Item(CanonicalItem::ScytheOfVyse))
            .unwrap();
        assert!(!fsm.is_allowed(ActionToken::MinimapX(1)));
        fsm = fsm
            .advance(ActionToken::Target(TargetRef::EnemyHero(0)))
            .unwrap();
        assert_eq!(fsm, GrammarState::ExpectActionOrWait);

        // NoOp yields None
        assert_eq!(tokenize_action(&CanonicalAction::noop(1)).unwrap(), None);

        // Invalid subject for BuyItem (Orb instead of Item) should fail
        let bad_buy = CanonicalAction {
            tick: 10,
            kind: CanonicalActionKind::BuyItem,
            subject: ActionSubject::Orb(Orb::Quas),
            target: CanonicalTarget::None,
            queue: false,
        };
        assert!(tokenize_action(&bad_buy).is_err());

        // Invalid subject for Stop should fail
        let bad_stop = CanonicalAction {
            tick: 10,
            kind: CanonicalActionKind::Stop,
            subject: ActionSubject::Invoke,
            target: CanonicalTarget::None,
            queue: false,
        };
        assert!(tokenize_action(&bad_stop).is_err());
    }
}

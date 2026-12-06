//! Milestone 3a: Trajectory normalization (no map mirroring — raw asymmetric 5v5 coordinates +
//! `team_id`), canonical target slot indexing, autoregressive FSM tokenization with `WAIT_k`
//! delay compression, and offline-privileged Reward / Return-to-Go (RTG) computation.

pub mod action;
pub mod config;
pub mod reward;
pub mod target;

use injoker_core::{
    ActionToken, CanonicalAction, CanonicalActionKind, DelayToken, GrammarState, ReplayMeta, Team,
    TickState, TokenGrammarError, tokenize_action,
};
use injoker_parser::ParsedReplay;
use thiserror::Error;

use crate::action::canonicalize_order;
pub use crate::config::NormalizerConfig;
use crate::reward::compute_rewards_and_rtg;
pub use crate::target::EntitySlotMap;
use crate::target::canonicalize_tick_entities;

/// Complete normalized and tokenized trajectory ready for Decision Transformer export.
#[derive(Debug, Clone)]
pub struct NormalizedEpisode {
    pub meta: ReplayMeta,
    pub invoker_team: Team,
    pub match_winner: Option<Team>,
    pub states: Vec<TickState>,
    pub actions: Vec<CanonicalAction>,
    pub delay_ticks: Vec<u32>,
    /// Per-step FSM-valid `ActionToken` phrase(s) aligned 1:1 with `states`.
    pub step_tokens: Vec<Vec<ActionToken>>,
    /// Whole-episode autoregressive token sequence `[Bos, ..., Eos]` with `WAIT_k`
    /// run-length compression across consecutive `NoOp` intervals.
    pub action_tokens: Vec<ActionToken>,
}

/// Errors produced during trajectory normalization or token grammar validation.
#[derive(Debug, Error)]
pub enum NormalizeError {
    #[error("token grammar error: {0}")]
    Grammar(#[from] TokenGrammarError),

    #[error("episode contains no usable ticks")]
    EmptyEpisode,
}

/// Converts a raw `ParsedReplay` into an asymmetric-map-preserving `NormalizedEpisode`.
pub trait EpisodeNormalizer: Send + Sync {
    fn normalize(&self, replay: ParsedReplay) -> Result<NormalizedEpisode, NormalizeError>;
}

/// Standard Milestone 3 normalizer implementing exact target slot mapping,
/// `WAIT_k` run-length delay compression, FSM verification, and RTG shaping.
#[derive(Debug, Clone, Default)]
pub struct StandardEpisodeNormalizer {
    config: NormalizerConfig,
}

impl StandardEpisodeNormalizer {
    pub fn new(config: NormalizerConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> NormalizerConfig {
        self.config
    }
}

impl EpisodeNormalizer for StandardEpisodeNormalizer {
    fn normalize(&self, replay: ParsedReplay) -> Result<NormalizedEpisode, NormalizeError> {
        let ParsedReplay {
            meta,
            invoker_team,
            match_winner,
            mut ticks,
            privileged_truth,
            mut raw_orders,
        } = replay;

        if ticks.is_empty() {
            return Err(NormalizeError::EmptyEpisode);
        }

        // Stably sort raw orders by simulation tick so a single forward cursor captures both exact
        // EventDriven ticks and any orders falling between FixedTickRate strides without loss.
        raw_orders.sort_by_key(|ord| ord.tick);
        let first_tick = ticks[0].tick;
        let mut order_cursor = 0usize;
        while order_cursor < raw_orders.len() && raw_orders[order_cursor].tick < first_tick {
            order_cursor += 1;
        }

        // 1) Compute rewards and Return-to-Go cleanly BEFORE canonicalization / truncation so
        // `states` retains true entity stats while privileged_truth never enters State features.
        compute_rewards_and_rtg(
            &mut ticks,
            &privileged_truth,
            invoker_team,
            match_winner,
            &self.config,
        );

        let n = ticks.len();
        let mut actions = Vec::with_capacity(n);
        let mut delay_ticks = Vec::with_capacity(n);
        let mut step_tokens = Vec::with_capacity(n);
        let mut episode_tokens = Vec::with_capacity(n * 2);
        episode_tokens.push(ActionToken::Bos);

        let mut prev_tick = ticks[0].tick;
        let mut pending_noop_ticks = 0u32;

        for (step_idx, state) in ticks.iter_mut().enumerate() {
            let dt = if step_idx == 0 {
                0
            } else {
                state.tick.saturating_sub(prev_tick).max(1)
            };
            prev_tick = state.tick;
            delay_ticks.push(dt);

            // Deterministic slot ordering & pointer alignment (NO coordinate mirroring).
            let slot_map = canonicalize_tick_entities(state);

            // Consume all orders up to `state.tick`, deduplicating identical adjacent commands.
            let mut tick_actions: Vec<CanonicalAction> = Vec::new();
            while order_cursor < raw_orders.len() && raw_orders[order_cursor].tick <= state.tick {
                let raw = &raw_orders[order_cursor];
                order_cursor += 1;
                if let Some(canon) = canonicalize_order(raw, state, &slot_map, &self.config)
                    && canon.kind != CanonicalActionKind::NoOp
                    && tick_actions.last() != Some(&canon)
                {
                    tick_actions.push(canon);
                }
            }

            if tick_actions.is_empty() {
                let noop = CanonicalAction::noop(state.tick);
                actions.push(noop);
                pending_noop_ticks = pending_noop_ticks.saturating_add(dt.max(1));

                let wait_tokens: Vec<ActionToken> = DelayToken::encode_noop_run(dt.max(1))
                    .into_iter()
                    .map(ActionToken::Delay)
                    .collect();
                validate_token_slice(&wait_tokens)?;
                step_tokens.push(wait_tokens);
            } else {
                flush_delay_run(&mut episode_tokens, pending_noop_ticks);
                pending_noop_ticks = 0;

                let mut phrase_for_row = Vec::with_capacity(tick_actions.len() * 4);
                for act in &tick_actions {
                    if let Some(phrase) = tokenize_action(act)? {
                        phrase_for_row.extend_from_slice(&phrase);
                        episode_tokens.extend(phrase);
                    }
                }
                validate_token_slice(&phrase_for_row)?;

                let primary = *tick_actions.last().expect("non-empty tick_actions");
                actions.push(primary);
                step_tokens.push(phrase_for_row);
            }
        }

        flush_delay_run(&mut episode_tokens, pending_noop_ticks);
        episode_tokens.push(ActionToken::Eos);

        // Strictly validate entire episode token stream under the autoregressive FSM.
        validate_token_slice(&episode_tokens)?;

        Ok(NormalizedEpisode {
            meta,
            invoker_team,
            match_winner,
            states: ticks,
            actions,
            delay_ticks,
            step_tokens,
            action_tokens: episode_tokens,
        })
    }
}

fn flush_delay_run(out: &mut Vec<ActionToken>, noop_ticks: u32) {
    if noop_ticks == 0 {
        return;
    }
    for d in DelayToken::encode_noop_run(noop_ticks) {
        out.push(ActionToken::Delay(d));
    }
}

fn validate_token_slice(tokens: &[ActionToken]) -> Result<(), TokenGrammarError> {
    let mut fsm = GrammarState::ExpectActionOrWait;
    for &tok in tokens {
        fsm = fsm.advance(tok)?;
    }
    if fsm != GrammarState::ExpectActionOrWait {
        return Err(TokenGrammarError::UnexpectedToken {
            state: fsm,
            token: ActionToken::Eos,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use injoker_core::{
        ActionSubject, ActionTypeToken, Affiliation, CanonicalItem, CanonicalTarget, CreepKind,
        CreepState, EnemyHeroState, InvokerSpell, InvokerState, MinimapCoord, Orb, PolarCoord,
        PrivilegedTickTruth, RawUnitOrder, ReplayMeta, RuneState, RuneType, StructureKind,
        StructureState, TargetRef, Team, TickState, Vec3,
    };
    use injoker_parser::ParsedReplay;

    use super::*;

    fn sample_tick(tick: u32, time: f32, inv_pos: Vec3) -> TickState {
        TickState {
            tick,
            game_time_sec: time,
            is_daytime: true,
            invoker: InvokerState {
                entity_handle: (1 << 14) | 399,
                pos: inv_pos,
                facing_rad: 1.25,
                hp: 900,
                max_hp: 1000,
                mana: 500.0,
                max_mana: 600.0,
                attack_speed: 130.0,
                attack_damage: 90,
                armor: 4.5,
                move_speed: 280,
                level: 5,
                xp: 1200,
                gold: 800,
                net_worth: 2200,
                last_hits: 20,
                denies: 5,
                kills: 1,
                deaths: 0,
                assists: 1,
                is_alive: true,
                respawn_time_sec: 0.0,
                is_attacking: false,
                status_flags: Default::default(),
                orb_levels: [2, 1, 2],
                active_orbs: [Some(Orb::Exort), Some(Orb::Exort), Some(Orb::Exort)],
                invoked_slots: [Some(InvokerSpell::SunStrike), Some(InvokerSpell::ForgeSpirit)],
                invoke_cooldown: 0.0,
                spell_cooldowns: [0.0; InvokerSpell::COUNT],
                items: Vec::new(),
                courier: None,
            },
            allies: Vec::new(),
            enemies: vec![EnemyHeroState {
                hero_id: 35,
                entity_handle: (2 << 14) | 105,
                visible: true,
                time_since_last_seen: 0.0,
                pos: Vec3::new(inv_pos.x - 400.0, inv_pos.y - 300.0, 128.0),
                facing_rad: 0.5,
                hp: 600,
                max_hp: 700,
                mana: 300.0,
                max_mana: 400.0,
                attack_damage: 60,
                armor: 3.0,
                attack_speed: 120.0,
                move_speed: 285,
                level: 5,
                is_alive: true,
                is_attacking: false,
                status_flags: Default::default(),
                items: Vec::new(),
            }],
            creeps: vec![
                CreepState {
                    entity_handle: (3 << 14) | 501,
                    affiliation: Affiliation::Enemy,
                    kind: CreepKind::Ranged,
                    pos: Vec3::new(inv_pos.x + 500.0, inv_pos.y + 500.0, 128.0),
                    hp: 300,
                    max_hp: 300,
                    is_attacking: false,
                },
                CreepState {
                    entity_handle: (3 << 14) | 502,
                    affiliation: Affiliation::Enemy,
                    kind: CreepKind::Melee,
                    pos: Vec3::new(inv_pos.x + 150.0, inv_pos.y + 150.0, 128.0),
                    hp: 250,
                    max_hp: 550,
                    is_attacking: false,
                },
            ],
            structures: vec![StructureState {
                entity_handle: (4 << 14) | 601,
                affiliation: Affiliation::Enemy,
                kind: StructureKind::Tower { tier: 1 },
                pos: Vec3::new(-1500.0, -1400.0, 256.0),
                hp: 1800,
                max_hp: 1800,
                is_alive: true,
                target_handle: None,
            }],
            projectiles: Vec::new(),
            runes: vec![RuneState {
                entity_handle: (5 << 14) | 701,
                rune_type: RuneType::Water,
                pos: Vec3::new(inv_pos.x - 100.0, inv_pos.y + 100.0, 0.0),
            }],
            ally_wards: Vec::new(),
            ally_glyph_cooldown: 0.0,
            roshan: Default::default(),
            reward: Default::default(),
        }
    }

    #[test]
    fn normalizer_preserves_dire_coords_maps_targets_compresses_delays_and_computes_rtg() {
        let mut s0 = sample_tick(100, 10.0, Vec3::new(500.0, 500.0, 128.0));
        // Add a dead T1 mid right in front of Invoker and a nearer alive T1 tower vs the -1500/-1400 one.
        s0.structures.push(StructureState {
            entity_handle: (4 << 14) | 602,
            affiliation: Affiliation::Enemy,
            kind: StructureKind::Tower { tier: 1 },
            pos: Vec3::new(100.0, 100.0, 256.0),
            hp: 0,
            max_hp: 1800,
            is_alive: false,
            target_handle: None,
        });
        s0.structures.push(StructureState {
            entity_handle: (4 << 14) | 603,
            affiliation: Affiliation::Enemy,
            kind: StructureKind::Tower { tier: 2 },
            pos: Vec3::new(-400.0, -400.0, 256.0),
            hp: 2500,
            max_hp: 2500,
            is_alive: true,
            target_handle: Some((3 << 14) | 502),
        });
        let s1 = sample_tick(108, 10.27, Vec3::new(520.0, 520.0, 128.0));
        let s2 = sample_tick(124, 10.80, Vec3::new(540.0, 540.0, 128.0));
        let mut s3 = sample_tick(130, 11.00, Vec3::new(560.0, 560.0, 128.0));
        s0.invoker.last_hits = 19;
        s3.invoker.kills = 2;
        s3.invoker.last_hits = 22;

        let replay = ParsedReplay {
            meta: ReplayMeta {
                match_id: 9123586091,
                cluster: 436,
                replay_salt: 1844750123,
            },
            invoker_team: Team::Dire,
            match_winner: Some(Team::Dire),
            ticks: vec![s0, s1, s2, s3],
            privileged_truth: vec![
                PrivilegedTickTruth {
                    tick: 100,
                    invoker_gold: 2000,
                    enemy_mid_gold: Some(2000),
                    invoker_xp: 1000,
                    enemy_mid_xp: Some(1000),
                    team_net_worth_diff: 0,
                    enemy_mid_hp_ratio: Some(1.0),
                },
                PrivilegedTickTruth {
                    tick: 108,
                    invoker_gold: 2100,
                    enemy_mid_gold: Some(2000),
                    invoker_xp: 1100,
                    enemy_mid_xp: Some(1000),
                    team_net_worth_diff: 100,
                    enemy_mid_hp_ratio: Some(0.8),
                },
                PrivilegedTickTruth {
                    tick: 124,
                    invoker_gold: 2100,
                    enemy_mid_gold: Some(2000),
                    invoker_xp: 1100,
                    enemy_mid_xp: Some(1000),
                    team_net_worth_diff: 100,
                    enemy_mid_hp_ratio: Some(0.8),
                },
                PrivilegedTickTruth {
                    tick: 130,
                    invoker_gold: 2400,
                    enemy_mid_gold: Some(2000),
                    invoker_xp: 1400,
                    enemy_mid_xp: Some(1000),
                    team_net_worth_diff: 400,
                    enemy_mid_hp_ratio: Some(0.2),
                },
            ],
            raw_orders: vec![
                // Tick 100: Cast Cold Snap on enemy Sniper (entindex 105 -> EnemyHero(0))
                RawUnitOrder {
                    tick: 100,
                    order_type: 6,
                    ability_index: 410,
                    target_index: 105,
                    position: Some(Vec3::new(100.0, 200.0, 128.0)),
                    queue: false,
                    units: vec![399],
                    resolved_ability_name: Some("invoker_cold_snap".to_owned()),
                },
                // Tick 108 & 124 are NoOp (gap = 8 + 16 = 24 -> Wait16 + Wait8)
                // Tick 130: Attack nearest enemy creep (entindex 502 gets sorted to EnemyCreep(0))
                RawUnitOrder {
                    tick: 130,
                    order_type: 4,
                    ability_index: -1,
                    target_index: 502,
                    position: Some(Vec3::new(710.0, 710.0, 128.0)),
                    queue: false,
                    units: vec![399],
                    resolved_ability_name: None,
                },
                // Tick 130: Global Sun Strike across map to (-6500, -6100)
                RawUnitOrder {
                    tick: 130,
                    order_type: 5,
                    ability_index: 412,
                    target_index: 0,
                    position: Some(Vec3::new(-6500.0, -6100.0, 384.0)),
                    queue: true,
                    units: vec![399],
                    resolved_ability_name: Some("invoker_sun_strike".to_owned()),
                },
            ],
        };

        let normalizer = StandardEpisodeNormalizer::default();
        let ep = normalizer.normalize(replay).unwrap();

        // 1) Dire coordinates must NOT be mirrored.
        assert_eq!(ep.invoker_team, Team::Dire);
        assert_eq!(ep.states[0].invoker.pos, Vec3::new(500.0, 500.0, 128.0));
        assert!((ep.states[0].invoker.facing_rad - 1.25).abs() < 1e-6);

        // 2) Nearest enemy creep (502 at +150,+150) is sorted before farther creep (501 at +500,+500).
        assert_eq!(ep.states[3].creeps[0].entity_handle & 0x3FFF, 502);
        assert_eq!(ep.states[3].creeps[1].entity_handle & 0x3FFF, 501);

        // 3) Token checks: CastTarget -> EnemyHero(0), Wait16+Wait8, AttackTarget EnemyCreep(0), Global SunStrike
        assert_eq!(
            ep.step_tokens[0],
            vec![
                ActionToken::ActionType(ActionTypeToken::CastTarget),
                ActionToken::Spell(InvokerSpell::ColdSnap),
                ActionToken::Target(TargetRef::EnemyHero(0)),
            ]
        );
        assert!(
            ep.action_tokens.windows(2).any(|w| w
                == [
                    ActionToken::Delay(DelayToken::Wait16),
                    ActionToken::Delay(DelayToken::Wait8)
                ])
        );
        assert_eq!(
            ep.step_tokens[3],
            vec![
                ActionToken::ActionType(ActionTypeToken::AttackTarget),
                ActionToken::Target(TargetRef::EnemyCreep(0)),
                ActionToken::ActionType(ActionTypeToken::CastGlobalPosition),
                ActionToken::Spell(InvokerSpell::SunStrike),
                ActionToken::MinimapX(MinimapCoord::from_world_pos(Vec3::new(-6500.0, -6100.0, 384.0)).x_bin),
                ActionToken::MinimapY(MinimapCoord::from_world_pos(Vec3::new(-6500.0, -6100.0, 384.0)).y_bin),
            ]
        );

        // 4) Polar check for local MovePosition (no mirroring)
        let local_move = canonicalize_order(
            &RawUnitOrder {
                tick: 100,
                order_type: 1,
                ability_index: -1,
                target_index: 0,
                position: Some(Vec3::new(700.0, 500.0, 128.0)),
                queue: false,
                units: vec![399],
                resolved_ability_name: None,
            },
            &ep.states[0],
            &crate::target::canonicalize_tick_entities(&mut ep.states[0].clone()),
            &normalizer.config(),
        )
        .unwrap();
        assert_eq!(
            local_move.target,
            CanonicalTarget::Polar(PolarCoord::from_delta(200.0, 0.0))
        );

        // 5) Rewards & backward discounted RTG
        let cfg = normalizer.config();
        let expected_s3 = 300.0 * cfg.gold_diff_weight
            + 300.0 * cfg.team_nw_diff_weight
            + 300.0 * cfg.xp_diff_weight
            + 0.6 * cfg.harass_hp_weight
            + 2.0 * cfg.last_hit_bonus
            + 1.0 * cfg.kill_bonus
            + cfg.terminal_win_bonus;
        assert!((expected_s3 - 38.95).abs() < 1e-4);
        assert!((ep.states[3].reward.step_reward - expected_s3).abs() < 1e-4);
        assert!((ep.states[3].reward.return_to_go - ep.states[3].reward.step_reward).abs() < 1e-4);
        let gamma = cfg.discount_gamma;
        let expected_r0 = ep.states[0].reward.step_reward
            + gamma * ep.states[1].reward.step_reward
            + gamma * gamma * ep.states[2].reward.step_reward
            + gamma * gamma * gamma * ep.states[3].reward.step_reward;
        assert!((ep.states[0].reward.return_to_go - expected_r0).abs() < 1e-3);

        // 6) PurchaseItem mapping works cleanly
        let buy = canonicalize_order(
            &RawUnitOrder {
                tick: 100,
                order_type: 16,
                ability_index: 65, // Midas
                target_index: 0,
                position: None,
                queue: false,
                units: vec![399],
                resolved_ability_name: None,
            },
            &ep.states[0],
            &crate::target::canonicalize_tick_entities(&mut ep.states[0].clone()),
            &normalizer.config(),
        )
        .unwrap();
        assert_eq!(buy.kind, CanonicalActionKind::BuyItem);
        assert_eq!(buy.subject, ActionSubject::Item(CanonicalItem::HandOfMidas));

        // 7) EntitySlotMap::from_canonical_state & nearest-first alive structure ordering
        assert_eq!(ep.states[0].structures.len(), 3);
        assert_eq!(ep.states[0].structures[0].entity_handle, (4 << 14) | 603);
        assert_eq!(ep.states[0].structures[1].entity_handle, (4 << 14) | 601);
        assert_eq!(ep.states[0].structures[2].entity_handle, (4 << 14) | 602);
        let slot_map = EntitySlotMap::from_canonical_state(&ep.states[0]);
        assert_eq!(slot_map.resolve_handle(399), Some(TargetRef::SelfHero));
        assert_eq!(slot_map.resolve_handle(502), Some(TargetRef::EnemyCreep(0)));
        assert_eq!(slot_map.resolve_handle(603), Some(TargetRef::EnemyStructure(0)));
        assert_eq!(slot_map.resolve_handle(0), None);
        assert_eq!(slot_map.resolve_handle(u32::MAX), None);
    }
}

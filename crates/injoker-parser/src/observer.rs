use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use injoker_core::{
    Affiliation, AllyHeroState, CanonicalItem, CourierState, CreepState, DOTA_TICKS_PER_SEC,
    EnemyHeroState, HERO_ID_INVOKER, InvokerSpell, InvokerState, ItemSlotKind, ItemSlotState, Orb,
    PrivilegedTickTruth, PublicItemState, RawUnitOrder, ReplayMeta, RoshanPublicState, RuneState,
    StructureState, Team, TickState, Vec3, WardState, is_in_mid_lane,
};
use source2_demo::prelude::*;
use source2_demo::proto::{
    CDotaModifierBuffTableEntry, CDotaUserMsgSpectatorPlayerUnitOrders, CDotaUserMsgTeDestroyProjectile,
    CDotaUserMsgTeProjectile, CDotaUserMsgTeProjectileLoc, DotaCombatlogTypes, DotaModifierEntryType,
};
use thiserror::Error;

use crate::config::{MatchScope, ParserConfig};
use crate::events::{ParseEvent, ParseObserver};
use crate::extractor::{
    EventDrivenSampler, FogEnemyTracker, MidLaneDecision, MidLaneTracker, OrbRingBuffer,
    ProjectileTracker, classify_creep_kind, classify_structure_kind, decode_rune_type,
    decode_source2_coord, decode_unit_state_flags,
};

#[derive(Debug, Error)]
pub(crate) enum EarlyStop {
    #[error("invoker did not play mid lane in the first 3 minutes (ratio={ratio:.2})")]
    NotMidLane { ratio: f32 },
    #[error("reached configured MatchScope::Mid1v1 time limit")]
    ScopeTimeLimit,
}

#[derive(Debug)]
pub(crate) struct ObserverOutput {
    pub invoker_team: Option<Team>,
    pub match_winner: Option<Team>,
    pub ticks: Vec<TickState>,
    pub privileged_truth: Vec<PrivilegedTickTruth>,
    pub raw_orders: Vec<RawUnitOrder>,
}

pub(crate) struct InvokerDemoObserver {
    meta: ReplayMeta,
    config: ParserConfig,
    parse_observer: Arc<dyn ParseObserver>,

    invoker_index: Option<u32>,
    invoker_handle: Option<u32>,
    invoker_owner_handle: Option<u32>,
    invoker_controller_index: Option<u32>,
    invoker_raw_player_id: Option<i32>,
    invoker_team: Option<Team>,
    match_winner: Option<Team>,
    forged_spirit_indices: HashSet<u32>,

    mid_tracker: MidLaneTracker,
    mid_event_emitted: bool,
    sampler: EventDrivenSampler,
    fog_enemies: FogEnemyTracker,
    enemy_mid_scores: HashMap<u32, u32>,
    orb_ring: OrbRingBuffer,
    projectiles: ProjectileTracker,

    roshan_death_game_time: Option<f32>,
    last_game_time_sec: f32,
    had_invoker_order_this_tick: bool,

    ticks: Vec<TickState>,
    privileged_truth: Vec<PrivilegedTickTruth>,
    raw_orders: Vec<RawUnitOrder>,
}

impl InvokerDemoObserver {
    pub(crate) fn new(
        meta: ReplayMeta,
        config: ParserConfig,
        parse_observer: Arc<dyn ParseObserver>,
    ) -> Self {
        Self {
            meta,
            config,
            parse_observer,
            invoker_index: None,
            invoker_handle: None,
            invoker_owner_handle: None,
            invoker_controller_index: None,
            invoker_raw_player_id: None,
            invoker_team: None,
            match_winner: None,
            forged_spirit_indices: HashSet::new(),
            mid_tracker: MidLaneTracker::new(
                config.mid_filter_duration_secs,
                config.min_mid_lane_ratio,
            ),
            mid_event_emitted: false,
            sampler: EventDrivenSampler::default(),
            fog_enemies: FogEnemyTracker::default(),
            enemy_mid_scores: HashMap::new(),
            orb_ring: OrbRingBuffer::default(),
            projectiles: ProjectileTracker::default(),
            roshan_death_game_time: None,
            last_game_time_sec: -90.0,
            had_invoker_order_this_tick: false,
            ticks: Vec::new(),
            privileged_truth: Vec::new(),
            raw_orders: Vec::new(),
        }
    }

    pub(crate) fn into_output(self) -> ObserverOutput {
        ObserverOutput {
            invoker_team: self.invoker_team,
            match_winner: self.match_winner,
            ticks: self.ticks,
            privileged_truth: self.privileged_truth,
            raw_orders: self.raw_orders,
        }
    }

    fn refresh_invoker_identity(&mut self, ctx: &Context) -> Option<u32> {
        self.forged_spirit_indices.clear();
        let invoker_handle = self.invoker_handle;

        let mut invoker_ent: Option<&Entity> = None;
        for entity in ctx.entities().iter() {
            let class_name = entity.class().name();
            if class_name == "CDOTA_Unit_Hero_Invoker" && !is_illusion(entity) {
                invoker_ent = Some(entity);
            } else if class_name == "CDOTA_BaseNPC_Invoker_Forged_Spirit"
                && let Some(owner) = prop_u32(entity, "m_hOwnerEntity")
                && Some(owner) == invoker_handle
            {
                self.forged_spirit_indices.insert(entity.index());
            }
        }

        let invoker = invoker_ent?;
        self.invoker_index = Some(invoker.index());
        self.invoker_handle = Some(invoker.handle());

        let team_num = prop_u32(invoker, "m_iTeamNum").unwrap_or(2);
        self.invoker_team = Some(if team_num == 3 {
            Team::Dire
        } else {
            Team::Radiant
        });

        if let Some(owner) = prop_u32(invoker, "m_hOwnerEntity")
            && owner != u32::MAX
            && owner != 0x00FF_FFFF
        {
            self.invoker_owner_handle = Some(owner);
            self.invoker_controller_index = Some(owner & 0x3FFF);
        }

        if let Some(pid) =
            prop_i32(invoker, "m_iPlayerID").or_else(|| prop_i32(invoker, "m_nPlayerOwnerID"))
            && pid >= 0
        {
            self.invoker_raw_player_id = Some(pid);
        }

        Some(invoker.index())
    }

    fn is_invoker_order(&self, msg: &CDotaUserMsgSpectatorPlayerUnitOrders) -> bool {
        if let Some(inv_idx) = self.invoker_index
            && msg.units.iter().any(|&u| u >= 0 && u as u32 == inv_idx)
        {
            return true;
        }
        if msg
            .units
            .iter()
            .any(|&u| u >= 0 && self.forged_spirit_indices.contains(&(u as u32)))
        {
            return true;
        }
        if let Some(ctrl_idx) = self.invoker_controller_index
            && let Some(entindex) = msg.entindex
            && entindex >= 0
            && entindex as u32 == ctrl_idx
        {
            return true;
        }
        false
    }

    fn handle_unit_orders(&mut self, ctx: &Context, raw_bytes: &[u8]) -> ObserverResult {
        let Ok(msg) = CDotaUserMsgSpectatorPlayerUnitOrders::decode(raw_bytes) else {
            return Ok(());
        };
        if self.invoker_index.is_none() {
            self.refresh_invoker_identity(ctx);
        }
        if !self.is_invoker_order(&msg) {
            return Ok(());
        }

        let ability_index = msg.ability_id.unwrap_or(-1);
        let resolved_ability_name = if ability_index > 0 {
            ctx.entities()
                .get_by_index(ability_index as usize)
                .ok()
                .and_then(|ent| resolve_entity_name(ctx, ent))
        } else {
            None
        };

        if let Some(ref name) = resolved_ability_name
            && let Some(orb) = Orb::from_ability_name(name)
        {
            self.orb_ring.push(orb);
        }

        let position = msg
            .position
            .as_ref()
            .map(|p| Vec3::new(p.x.unwrap_or(0.0), p.y.unwrap_or(0.0), p.z.unwrap_or(0.0)));

        self.raw_orders.push(RawUnitOrder {
            tick: ctx.tick(),
            order_type: msg.order_type.unwrap_or(0),
            ability_index,
            target_index: msg.target_index.unwrap_or(0),
            position,
            queue: msg.queue.unwrap_or(false),
            units: msg.units,
            resolved_ability_name,
        });
        self.had_invoker_order_this_tick = true;

        Ok(())
    }

    fn handle_te_projectile(&mut self, ctx: &Context, raw_bytes: &[u8]) {
        let Ok(msg) = CDotaUserMsgTeProjectile::decode(raw_bytes) else {
            return;
        };
        let Some(handle) = msg.handle else {
            return;
        };
        let source_handle = msg.source.unwrap_or(u32::MAX);
        let target_handle = msg.target.unwrap_or(u32::MAX);
        let speed = msg.move_speed.unwrap_or(900) as f32;

        let initial_pos = ctx
            .entities()
            .get_by_handle(source_handle as usize)
            .ok()
            .and_then(read_entity_pos)
            .unwrap_or(Vec3::ZERO);

        let affiliation = self.resolve_affiliation(ctx, source_handle);
        self.projectiles.spawn(
            handle,
            source_handle,
            target_handle,
            affiliation,
            initial_pos,
            speed,
            4.0,
        );
    }

    fn handle_te_projectile_loc(&mut self, ctx: &Context, raw_bytes: &[u8]) {
        let Ok(msg) = CDotaUserMsgTeProjectileLoc::decode(raw_bytes) else {
            return;
        };
        let Some(handle) = msg.handle else {
            return;
        };
        let source_handle = msg.source.unwrap_or(u32::MAX);
        let target_handle = msg.target.unwrap_or(u32::MAX);
        let speed = msg.move_speed.unwrap_or(900) as f32;

        let initial_pos = msg
            .source_loc
            .as_ref()
            .map(|p| Vec3::new(p.x.unwrap_or(0.0), p.y.unwrap_or(0.0), p.z.unwrap_or(0.0)))
            .unwrap_or(Vec3::ZERO);

        let affiliation = self.resolve_affiliation(ctx, source_handle);
        self.projectiles.spawn(
            handle,
            source_handle,
            target_handle,
            affiliation,
            initial_pos,
            speed,
            4.0,
        );
    }

    fn handle_te_destroy_projectile(&mut self, raw_bytes: &[u8]) {
        if let Ok(msg) = CDotaUserMsgTeDestroyProjectile::decode(raw_bytes)
            && let Some(handle) = msg.handle
        {
            self.projectiles.destroy(handle);
        }
    }

    fn resolve_affiliation(&self, ctx: &Context, handle: u32) -> Affiliation {
        let my_team_num = match self.invoker_team {
            Some(Team::Dire) => 3u32,
            _ => 2u32,
        };
        if let Ok(ent) = ctx.entities().get_by_handle(handle as usize)
            && prop_u32(ent, "m_iTeamNum") == Some(my_team_num)
        {
            return Affiliation::Ally;
        }
        Affiliation::Enemy
    }
}

impl Observer for InvokerDemoObserver {
    fn interests(&self) -> Interests {
        Interests::DOTA_USER_MESSAGE
            | Interests::COMBAT_LOG_ENTRIES
            | Interests::ENTITY_STATE
            | Interests::STRING_TABLE_STATE
            | Interests::TICK_END
    }

    fn on_dota_user_message(
        &mut self,
        ctx: &Context,
        msg_type: EDotaUserMessages,
        msg: &[u8],
    ) -> ObserverResult {
        match msg_type {
            EDotaUserMessages::DotaUmSpectatorPlayerUnitOrders => {
                self.handle_unit_orders(ctx, msg)?;
            }
            EDotaUserMessages::DotaUmTeProjectile => {
                self.handle_te_projectile(ctx, msg);
            }
            EDotaUserMessages::DotaUmTeProjectileLoc => {
                self.handle_te_projectile_loc(ctx, msg);
            }
            EDotaUserMessages::DotaUmTeDestroyProjectile => {
                self.handle_te_destroy_projectile(msg);
            }
            _ => {}
        }
        Ok(())
    }

    fn on_combat_log(&mut self, _ctx: &Context, cle: &CombatLogEntry) -> ObserverResult {
        if cle.r#type() == DotaCombatlogTypes::DotaCombatlogDeath
            && let Ok(target) = cle.target_name()
            && target == "npc_dota_roshan"
        {
            self.roshan_death_game_time = Some(self.last_game_time_sec);
        }
        Ok(())
    }

    fn on_tick_end(&mut self, ctx: &Context) -> ObserverResult {
        let tick = ctx.tick();
        if tick == u32::MAX {
            return Ok(());
        }

        let Some(game_rules) = read_game_rules(ctx, self.invoker_team.unwrap_or(Team::Radiant))
        else {
            return Ok(());
        };
        let abs_time_sec = game_rules.abs_time_sec;
        let game_time_sec = game_rules.game_time_sec;
        let game_state = game_rules.game_state;
        let is_daytime = game_rules.is_daytime;
        let ally_glyph_cd_raw = game_rules.ally_glyph_cd;
        if let Some(winner) = game_rules.winner {
            self.match_winner = Some(winner);
        } else if self.match_winner.is_none() {
            self.match_winner = ctx
                .replay_info()
                .game_info
                .as_ref()
                .and_then(|g| g.dota.as_ref())
                .and_then(|d| d.game_winner)
                .and_then(decode_team_num);
        }
        self.last_game_time_sec = game_time_sec;

        // Skip draft/strategy (before pre-game=4) and post-game (>=6)
        if game_state < 4 {
            return Ok(());
        }
        if game_state >= 6 {
            return Ok(());
        }

        let Some(invoker_idx) = self.refresh_invoker_identity(ctx) else {
            return Ok(());
        };
        let Ok(invoker_ent) = ctx.entities().get_by_index(invoker_idx as usize) else {
            return Ok(());
        };

        let invoker_pos = read_entity_pos(invoker_ent).unwrap_or(Vec3::ZERO);
        let invoker_alive = is_unit_alive(invoker_ent);
        let invoker_team = self.invoker_team.unwrap_or(Team::Radiant);
        let my_team_num: u32 = match invoker_team {
            Team::Radiant => 2,
            Team::Dire => 3,
        };
        let my_team_bit: u32 = 1u32 << my_team_num;
        let vis_checker = TeamVisibility::new(ctx, invoker_team, my_team_bit);
        let pr_index = HeroPrIndex::build(ctx);

        // 1) First-3-minute mid-lane filter check
        if self.config.filter_mid_first_3_min && game_time_sec >= 0.0 {
            match self.mid_tracker.sample(game_time_sec, invoker_alive, invoker_pos) {
                MidLaneDecision::Pending => {}
                MidLaneDecision::Confirmed(ratio) => {
                    if !self.mid_event_emitted {
                        self.mid_event_emitted = true;
                        self.parse_observer.on_event(ParseEvent::MidLaneConfirmed {
                            match_id: self.meta.match_id,
                            team: invoker_team,
                            in_mid_ratio: ratio,
                        });
                    }
                }
                MidLaneDecision::Rejected(ratio) => {
                    return Err(EarlyStop::NotMidLane { ratio }.into());
                }
            }
        }

        // 2) Scope time-limit check for Mid1v1
        if let MatchScope::Mid1v1 { max_game_time_secs } = self.config.scope
            && game_time_sec > max_game_time_secs
        {
            return Err(EarlyStop::ScopeTimeLimit.into());
        }

        let dt_sec = 1.0 / (DOTA_TICKS_PER_SEC as f32);

        // 3) Sync active orbs from ActiveModifiers string table if present
        if let Some(table_orbs) = read_invoker_orbs_from_modifiers(ctx, invoker_ent.handle()) {
            self.orb_ring.set_exact(table_orbs);
        }

        // 4) Update enemy Fog-of-War state on EVERY tick so last-known state stays current
        let mut seen_enemy_handles_this_tick = Vec::new();
        for ent in ctx.entities().iter() {
            let class_name = ent.class().name();
            if !class_name.starts_with("CDOTA_Unit_Hero_") || is_illusion(ent) {
                continue;
            }
            let team_num = prop_u32(ent, "m_iTeamNum").unwrap_or(0);
            if team_num == my_team_num || (team_num != 2 && team_num != 3) {
                continue;
            }

            let handle = ent.handle();
            seen_enemy_handles_this_tick.push((handle, ent));

            if vis_checker.is_visible(ent) {
                let snapshot = build_public_enemy_state(ctx, ent, pr_index.get(handle));
                if game_time_sec >= 0.0
                    && game_time_sec <= self.config.mid_filter_duration_secs
                    && snapshot.is_alive
                    && is_in_mid_lane(snapshot.pos)
                {
                    let score = self.enemy_mid_scores.entry(handle).or_insert(0);
                    *score += 1;
                    let best = self
                        .enemy_mid_scores
                        .iter()
                        .max_by_key(|(_, s)| *s)
                        .map(|(&h, _)| h);
                    if let Some(best_h) = best {
                        self.fog_enemies.mark_mid_opponent(best_h);
                    }
                }
                self.fog_enemies.update_visible(snapshot);
            } else {
                self.fog_enemies.advance_fog(handle, dt_sec);
            }
        }

        // 5) Advance tracking projectiles on every tick
        self.projectiles.advance_tick(dt_sec, |target_handle| {
            ctx.entities()
                .get_by_handle(target_handle as usize)
                .ok()
                .and_then(read_entity_pos)
        });

        // Skip recording pre-draft / pre-horn ticks earlier than pre_horn_start_secs
        if game_time_sec < self.config.pre_horn_start_secs {
            self.had_invoker_order_this_tick = false;
            return Ok(());
        }

        // 6) Event-driven / fixed-rate sampling decision
        let had_order = self.had_invoker_order_this_tick;
        self.had_invoker_order_this_tick = false;
        if !self.sampler.should_emit(tick, had_order, self.config.sampling) {
            return Ok(());
        }

        let interaction_radius = match self.config.scope {
            MatchScope::FullGame5v5 { interaction_radius } => interaction_radius,
            MatchScope::Mid1v1 { .. } => injoker_core::DEFAULT_INTERACTION_RADIUS,
        };

        let invoker_pr = pr_index.get(invoker_ent.handle());
        let invoker_state = build_invoker_state(
            ctx,
            invoker_ent,
            invoker_pr,
            self.invoker_owner_handle,
            self.invoker_raw_player_id,
            invoker_team,
            self.orb_ring.as_array(),
        );

        let include_allies = matches!(self.config.scope, MatchScope::FullGame5v5 { .. });
        let mut allies = Vec::new();
        let mut creeps = Vec::new();
        let mut structures = Vec::new();
        let mut runes = Vec::new();
        let mut candidate_runes: Vec<(&Entity, RuneState)> = Vec::new();
        let mut ally_wards = Vec::new();
        let mut ally_vision_sources: Vec<(Vec3, f32)> = Vec::new();
        let mut aegis_holder_handle: Option<u32> = None;

        if let Some(c) = invoker_state.courier
            && c.is_alive
        {
            ally_vision_sources.push((c.pos, 200.0));
        }

        for ent in ctx.entities().iter() {
            let class_name = ent.class().name();

            if class_name.starts_with("CDOTA_Unit_Hero_") && !is_illusion(ent) {
                let team_num = prop_u32(ent, "m_iTeamNum").unwrap_or(0);
                if team_num == my_team_num {
                    if is_unit_alive(ent)
                        && let Some(pos) = read_entity_pos(ent)
                    {
                        ally_vision_sources
                            .push((pos, read_unit_vision_range(ent, is_daytime, 1800.0, 800.0)));
                    }
                    if ent.handle() != invoker_ent.handle() && include_allies {
                        allies.push(build_ally_hero_state(ctx, ent, pr_index.get(ent.handle())));
                    }
                }
                if aegis_holder_handle.is_none() && has_aegis_item(ctx, ent) {
                    aegis_holder_handle = Some(ent.handle());
                }
                continue;
            }

            if class_name.starts_with("CDOTA_BaseNPC_Creep")
                || class_name == "CDOTA_BaseNPC_Invoker_Forged_Spirit"
            {
                if !is_unit_alive(ent) {
                    continue;
                }
                let team_num = prop_u32(ent, "m_iTeamNum").unwrap_or(0);
                let affiliation = if team_num == my_team_num {
                    Affiliation::Ally
                } else {
                    if !vis_checker.is_visible(ent) {
                        continue;
                    }
                    Affiliation::Enemy
                };
                let Some(pos) = read_entity_pos(ent) else {
                    continue;
                };
                if affiliation == Affiliation::Ally {
                    ally_vision_sources
                        .push((pos, read_unit_vision_range(ent, is_daytime, 750.0, 750.0)));
                }
                if pos.distance_2d(invoker_pos) > interaction_radius {
                    continue;
                }
                let unit_name = resolve_unit_name(ctx, ent).unwrap_or_default();
                creeps.push(CreepState {
                    entity_handle: ent.handle(),
                    affiliation,
                    kind: classify_creep_kind(class_name, &unit_name),
                    pos,
                    hp: prop_u32(ent, "m_iHealth").unwrap_or(0),
                    max_hp: prop_u32(ent, "m_iMaxHealth").unwrap_or(1).max(1),
                    is_attacking: is_unit_attacking(ent),
                });
                continue;
            }

            if class_name == "CDOTA_BaseNPC_Tower"
                || class_name == "CDOTA_BaseNPC_Barracks"
                || class_name == "CDOTA_BaseNPC_Fort"
            {
                let entity_name = resolve_entity_name(ctx, ent).unwrap_or_default();
                let Some(kind) = classify_structure_kind(class_name, &entity_name) else {
                    continue;
                };
                let Some(pos) = read_entity_pos(ent) else {
                    continue;
                };
                let team_num = prop_u32(ent, "m_iTeamNum").unwrap_or(0);
                let alive = is_unit_alive(ent);
                if team_num == my_team_num && alive {
                    ally_vision_sources
                        .push((pos, read_unit_vision_range(ent, is_daytime, 1900.0, 1100.0)));
                }
                if matches!(self.config.scope, MatchScope::Mid1v1 { .. })
                    && !is_in_mid_lane(pos)
                    && pos.distance_2d(invoker_pos) > interaction_radius
                {
                    continue;
                }
                let affiliation = if team_num == my_team_num {
                    Affiliation::Ally
                } else {
                    Affiliation::Enemy
                };
                let target_handle = prop_u32(ent, "m_hTowerAttackTarget")
                    .filter(|&h| h != u32::MAX && h != 0x00FF_FFFF);
                structures.push(StructureState {
                    entity_handle: ent.handle(),
                    affiliation,
                    kind,
                    pos,
                    hp: prop_u32(ent, "m_iHealth").unwrap_or(0),
                    max_hp: prop_u32(ent, "m_iMaxHealth").unwrap_or(1).max(1),
                    is_alive: alive,
                    target_handle,
                });
                continue;
            }

            if class_name == "CDOTA_Item_Rune" {
                if let Some(pos) = read_entity_pos(ent) {
                    let raw_rune = prop_i32(ent, "m_iRuneType").unwrap_or(-1);
                    candidate_runes.push((
                        ent,
                        RuneState {
                            entity_handle: ent.handle(),
                            rune_type: decode_rune_type(raw_rune),
                            pos,
                        },
                    ));
                }
                continue;
            }

            if (class_name == "CDOTA_NPC_Observer_Ward"
                || class_name == "CDOTA_NPC_Observer_Ward_TrueSight")
                && prop_u32(ent, "m_iTeamNum") == Some(my_team_num)
                && is_unit_alive(ent)
                && let Some(pos) = read_entity_pos(ent)
            {
                let is_sentry = class_name == "CDOTA_NPC_Observer_Ward_TrueSight";
                ally_vision_sources.push((pos, if is_sentry { 150.0 } else { 1600.0 }));
                if include_allies {
                    let remaining_secs = prop_f32(ent, "m_flExpireTime")
                        .map(|exp| (exp - abs_time_sec).max(0.0))
                        .unwrap_or(0.0);
                    ally_wards.push(WardState {
                        entity_handle: ent.handle(),
                        is_sentry,
                        pos,
                        remaining_secs,
                    });
                }
            }
        }

        for (ent, rune) in candidate_runes {
            let visible = if let Some(vis_mask) = prop_u32(ent, "m_iTaggedAsVisibleByTeam") {
                (vis_mask & my_team_bit) != 0
            } else {
                vis_checker.is_visible(ent)
                    || ally_vision_sources
                        .iter()
                        .any(|(src_pos, radius)| src_pos.distance_2d(rune.pos) <= *radius)
            };
            if visible {
                runes.push(rune);
            }
        }

        let enemies = self.fog_enemies.ordered_snapshot();
        let projectiles = self
            .projectiles
            .snapshot_near(invoker_pos, interaction_radius);
        let roshan = RoshanPublicState {
            time_since_died: self
                .roshan_death_game_time
                .map(|death_t| (game_time_sec - death_t).max(0.0)),
            aegis_holder_handle,
        };

        // Privileged offline ground truth strictly kept outside TickState
        let enemy_mid_ent = self.fog_enemies.mid_opponent_handle().and_then(|mh| {
            seen_enemy_handles_this_tick
                .iter()
                .find(|(h, _)| *h == mh)
                .map(|(_, e)| *e)
        });
        let privileged = build_privileged_truth(
            ctx,
            tick,
            invoker_team,
            &invoker_state,
            enemy_mid_ent,
            &pr_index,
        );

        self.ticks.push(TickState {
            tick,
            game_time_sec,
            is_daytime,
            invoker: invoker_state,
            allies,
            enemies,
            creeps,
            structures,
            projectiles,
            runes,
            ally_wards,
            ally_glyph_cooldown: ally_glyph_cd_raw,
            roshan,
            reward: Default::default(),
        });
        self.privileged_truth.push(privileged);

        Ok(())
    }
}

fn is_illusion(entity: &Entity) -> bool {
    match prop_u32(entity, "m_hReplicatingOtherHeroModel") {
        None | Some(u32::MAX) | Some(0x00FF_FFFF) => false,
        Some(_) => true,
    }
}

fn is_unit_alive(entity: &Entity) -> bool {
    let life_state = prop_u32(entity, "m_lifeState")
        .or_else(|| prop_u32(entity, "m_iLifeState"))
        .unwrap_or(0);
    life_state == 0 && prop_u32(entity, "m_iHealth").unwrap_or(1) > 0
}

fn is_unit_attacking(entity: &Entity) -> bool {
    prop_bool(entity, "m_bIsAttacking").unwrap_or_else(|| {
        // ACT_DOTA_ATTACK = 1503, ACT_DOTA_ATTACK2 = 1504
        matches!(prop_i32(entity, "m_NetworkActivity"), Some(1503 | 1504))
    })
}

fn read_unit_vision_range(
    entity: &Entity,
    is_daytime: bool,
    default_day: f32,
    default_night: f32,
) -> f32 {
    if is_daytime {
        prop_i32(entity, "m_iDayTimeVisionRange")
            .filter(|&v| v > 0)
            .map(|v| v as f32)
            .unwrap_or(default_day)
    } else {
        prop_i32(entity, "m_iNightTimeVisionRange")
            .filter(|&v| v > 0)
            .map(|v| v as f32)
            .unwrap_or(default_night)
    }
}

fn read_attack_speed(entity: &Entity) -> f32 {
    prop_f32(entity, "m_flAttackSpeed")
        .or_else(|| prop_f32(entity, "m_flIncreasedAttackSpeed").map(|v| 100.0 + v))
        .or_else(|| prop_f32(entity, "m_flAgilityTotal").map(|agi| 100.0 + agi.max(0.0)))
        .unwrap_or(100.0)
}

fn read_hero_armor(entity: &Entity) -> f32 {
    prop_f32(entity, "m_flPhysicalArmorValue").unwrap_or(0.0)
        + prop_f32(entity, "m_flAgilityTotal")
            .map(|agi| agi.max(0.0) / 6.0)
            .unwrap_or(0.0)
}

fn decode_team_num(raw: i32) -> Option<Team> {
    match raw {
        2 => Some(Team::Radiant),
        3 => Some(Team::Dire),
        _ => None,
    }
}

struct GameRulesSnapshot {
    abs_time_sec: f32,
    game_time_sec: f32,
    game_state: u32,
    is_daytime: bool,
    ally_glyph_cd: f32,
    winner: Option<Team>,
}

fn read_game_rules(ctx: &Context, team: Team) -> Option<GameRulesSnapshot> {
    let gr = ctx.entities().get_by_class_name("CDOTAGamerulesProxy").ok()?;
    let game_state = prop_u32(gr, "m_pGameRules.m_nGameState").unwrap_or(0);
    let paused_ticks = prop_i32(gr, "m_pGameRules.m_nTotalPausedTicks").unwrap_or(0);
    let abs_time = prop_f32(gr, "m_pGameRules.m_fGameTime")
        .filter(|&t| t > 0.0)
        .unwrap_or_else(|| {
            let tick_src = if ctx.net_tick() != u32::MAX && ctx.net_tick() > 0 {
                ctx.net_tick()
            } else {
                ctx.tick()
            };
            let active_ticks = i64::from(tick_src).saturating_sub(i64::from(paused_ticks)).max(0);
            (active_ticks as f32) / (DOTA_TICKS_PER_SEC as f32)
        });
    let start_time = prop_f32(gr, "m_pGameRules.m_flGameStartTime").unwrap_or(0.0);
    let pre_start = prop_f32(gr, "m_pGameRules.m_flPreGameStartTime").unwrap_or(0.0);
    let state_transition = prop_f32(gr, "m_pGameRules.m_flStateTransitionTime").unwrap_or(0.0);

    let game_time_sec = if start_time > 0.0 {
        abs_time - start_time
    } else if state_transition > pre_start && pre_start > 0.0 {
        abs_time - state_transition
    } else if pre_start > 0.0 {
        (abs_time - pre_start) - 90.0
    } else {
        -90.0
    };

    let is_night_override = prop_bool(gr, "m_pGameRules.m_bIsNightstalkerNight").unwrap_or(false)
        || prop_bool(gr, "m_pGameRules.m_bIsTemporaryNight").unwrap_or(false);
    let is_day_override = prop_bool(gr, "m_pGameRules.m_bIsTemporaryDay").unwrap_or(false);
    let cycle_is_day = if let Some(net_tod) = prop_i32(gr, "m_pGameRules.m_iNetTimeOfDay") {
        let tod = (net_tod as f32 / 65536.0).rem_euclid(1.0);
        let day_start = prop_f32(gr, "m_pGameRules.m_flDaytimeStart").unwrap_or(0.25);
        let night_start = prop_f32(gr, "m_pGameRules.m_flNighttimeStart").unwrap_or(0.75);
        tod >= day_start && tod < night_start
    } else if game_time_sec < 0.0 {
        true
    } else {
        ((game_time_sec / 300.0).floor() as u32).is_multiple_of(2)
    };
    let is_daytime = (cycle_is_day || is_day_override) && !is_night_override;

    let (glyph_cd_time, glyph_charges) = match team {
        Team::Radiant => (
            prop_f32(gr, "m_pGameRules.m_fGoodGlyphCooldown")
                .or_else(|| prop_f32(gr, "m_pGameRules.m_fRadiantGlyphCooldown"))
                .unwrap_or(0.0),
            prop_i32(gr, "m_pGameRules.m_iGoodGlyphCharges"),
        ),
        Team::Dire => (
            prop_f32(gr, "m_pGameRules.m_fBadGlyphCooldown")
                .or_else(|| prop_f32(gr, "m_pGameRules.m_fDireGlyphCooldown"))
                .unwrap_or(0.0),
            prop_i32(gr, "m_pGameRules.m_iBadGlyphCharges"),
        ),
    };
    let ally_glyph_cd = if glyph_charges.is_some_and(|c| c > 0) {
        0.0
    } else {
        (glyph_cd_time - abs_time).max(0.0)
    };

    let winner = prop_i32(gr, "m_pGameRules.m_nGameWinner").and_then(decode_team_num);

    Some(GameRulesSnapshot {
        abs_time_sec: abs_time,
        game_time_sec,
        game_state,
        is_daytime,
        ally_glyph_cd,
        winner,
    })
}

fn read_entity_pos(entity: &Entity) -> Option<Vec3> {
    if let (Some(cx), Some(cy), Some(vx), Some(vy)) = (
        prop_u32(entity, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellX")
            .or_else(|| prop_u32(entity, "CBodyComponent.m_cellX")),
        prop_u32(entity, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellY")
            .or_else(|| prop_u32(entity, "CBodyComponent.m_cellY")),
        prop_f32(entity, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecX")
            .or_else(|| prop_f32(entity, "CBodyComponent.m_vecX")),
        prop_f32(entity, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecY")
            .or_else(|| prop_f32(entity, "CBodyComponent.m_vecY")),
    ) {
        let z = match (
            prop_u32(entity, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellZ")
                .or_else(|| prop_u32(entity, "CBodyComponent.m_cellZ")),
            prop_f32(entity, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecZ")
                .or_else(|| prop_f32(entity, "CBodyComponent.m_vecZ")),
        ) {
            (Some(cz), Some(vz)) => decode_source2_coord(cz, vz),
            _ => 0.0,
        };
        return Some(Vec3::new(
            decode_source2_coord(cx, vx),
            decode_source2_coord(cy, vy),
            z,
        ));
    }
    if let Some(origin) = try_property!(
        entity,
        [f32; 3],
        "CBodyComponent.m_skeletonInstance.m_vecOrigin"
    )
    .or_else(|| try_property!(entity, [f32; 3], "CBodyComponent.m_vecOrigin"))
    {
        return Some(Vec3::new(origin[0], origin[1], origin[2]));
    }
    None
}

fn read_facing_rad(entity: &Entity) -> f32 {
    try_property!(
        entity,
        [f32; 3],
        "CBodyComponent.m_skeletonInstance.m_angRotation"
    )
    .or_else(|| try_property!(entity, [f32; 3], "CBodyComponent.m_angRotation"))
    .map(|rot| rot[1].to_radians())
    .unwrap_or(0.0)
}

fn resolve_string_table_name(
    ctx: &Context,
    table_name: &str,
    idx: Option<i32>,
) -> Option<String> {
    let idx = idx.filter(|&i| i >= 0)?;
    let table = ctx.string_tables().get_by_name(table_name).ok()?;
    let row = table.get_row(idx as usize).ok()?;
    if row.key().is_empty() {
        None
    } else {
        Some(row.key().to_owned())
    }
}

fn resolve_entity_name(ctx: &Context, entity: &Entity) -> Option<String> {
    let idx = prop_i32(entity, "m_pEntity.m_nameStringTableIndex")
        .or_else(|| prop_i32(entity, "m_pEntity.m_nameStringableIndex"));
    if let Some(name) = resolve_string_table_name(ctx, "EntityNames", idx) {
        return Some(name);
    }
    try_property!(entity, String, "m_pEntity.m_iszName").filter(|s| !s.is_empty())
}

fn resolve_unit_name(ctx: &Context, entity: &Entity) -> Option<String> {
    let unit_idx = prop_i32(entity, "m_iUnitNameStringTableIndex");
    if let Some(name) = resolve_string_table_name(ctx, "UnitNames", unit_idx) {
        return Some(name);
    }
    resolve_entity_name(ctx, entity)
}

struct TeamVisibility<'a> {
    team_data: Option<&'a Entity>,
    has_vis_bitset: bool,
    my_team_bit: u32,
}

impl<'a> TeamVisibility<'a> {
    fn new(ctx: &'a Context, team: Team, my_team_bit: u32) -> Self {
        let data_class = match team {
            Team::Radiant => "CDOTA_DataRadiant",
            Team::Dire => "CDOTA_DataDire",
        };
        let team_data = ctx.entities().get_by_class_name(data_class).ok();
        let has_vis_bitset = team_data
            .and_then(|ent| try_property!(ent, u64, "m_bNPCVisibleState.0000"))
            .is_some();
        Self {
            team_data,
            has_vis_bitset,
            my_team_bit,
        }
    }

    fn is_visible(&self, ent: &Entity) -> bool {
        if self.has_vis_bitset
            && let Some(data_ent) = self.team_data
        {
            let idx = ent.index() as usize;
            let word = idx >> 6;
            let bit = idx & 63;
            if let Some(mask) = try_property!(data_ent, u64, "m_bNPCVisibleState.{:04}", word) {
                return (mask & (1u64 << bit)) != 0;
            }
        }
        (prop_u32(ent, "m_iTaggedAsVisibleByTeam").unwrap_or(0) & self.my_team_bit) != 0
    }
}

#[derive(Debug, Clone, Copy)]
struct HeroPrInfo {
    player_slot: usize,
    team_slot: usize,
    hero_id: u16,
    kills: u8,
    deaths: u8,
    assists: u8,
    respawn_time_sec: f32,
}

struct HeroPrIndex {
    by_hero_handle: HashMap<u32, HeroPrInfo>,
}

impl HeroPrIndex {
    fn build(ctx: &Context) -> Self {
        let mut by_hero_handle = HashMap::new();
        let Ok(pr) = ctx.entities().get_by_class_name("CDOTA_PlayerResource") else {
            return Self { by_hero_handle };
        };
        for slot in 0..10 {
            let Some(hero_handle) = try_property!(pr, u32, "m_vecPlayerTeamData.{:04}.m_hSelectedHero", slot)
            else {
                continue;
            };
            if hero_handle == u32::MAX || hero_handle == 0x00FF_FFFF || hero_handle == 0 {
                continue;
            }
            let hero_id =
                try_property!(pr, i32, "m_vecPlayerTeamData.{:04}.m_nSelectedHeroID", slot)
                    .unwrap_or(0)
                    .max(0) as u16;
            let team_slot =
                try_property!(pr, i32, "m_vecPlayerTeamData.{:04}.m_iTeamSlot", slot)
                    .filter(|&s| (0..5).contains(&s))
                    .map(|s| s as usize)
                    .unwrap_or_else(|| if slot >= 5 { slot - 5 } else { slot });
            let kills = try_property!(pr, i32, "m_vecPlayerTeamData.{:04}.m_iKills", slot)
                .unwrap_or(0)
                .max(0) as u8;
            let deaths = try_property!(pr, i32, "m_vecPlayerTeamData.{:04}.m_iDeaths", slot)
                .unwrap_or(0)
                .max(0) as u8;
            let assists = try_property!(pr, i32, "m_vecPlayerTeamData.{:04}.m_iAssists", slot)
                .unwrap_or(0)
                .max(0) as u8;
            let respawn_time_sec =
                try_property!(pr, i32, "m_vecPlayerTeamData.{:04}.m_iRespawnSeconds", slot)
                    .map(|s| s.max(0) as f32)
                    .or_else(|| {
                        try_property!(pr, f32, "m_vecPlayerTeamData.{:04}.m_fRespawnSeconds", slot)
                            .map(|s| s.max(0.0))
                    })
                    .unwrap_or(0.0);

            by_hero_handle.insert(
                hero_handle,
                HeroPrInfo {
                    player_slot: slot,
                    team_slot,
                    hero_id,
                    kills,
                    deaths,
                    assists,
                    respawn_time_sec,
                },
            );
        }
        Self { by_hero_handle }
    }

    fn get(&self, hero_handle: u32) -> Option<HeroPrInfo> {
        self.by_hero_handle.get(&hero_handle).copied()
    }
}

fn read_invoker_orbs_from_modifiers(ctx: &Context, invoker_handle: u32) -> Option<[Option<Orb>; 3]> {
    let active_mods = ctx.string_tables().get_by_name("ActiveModifiers").ok()?;
    let mod_names = ctx.string_tables().get_by_name("ModifierNames").ok()?;

    let mut found: Vec<(f32, i32, Orb)> = Vec::new();
    for row in active_mods.iter() {
        let Some(data) = row.value() else {
            continue;
        };
        let Ok(entry) = CDotaModifierBuffTableEntry::decode(data) else {
            continue;
        };
        if entry.entry_type.unwrap_or(0) != DotaModifierEntryType::Active as i32 {
            continue;
        }
        if entry.parent != Some(invoker_handle) {
            continue;
        }
        let Some(cls_idx) = entry.modifier_class else {
            continue;
        };
        if cls_idx < 0 {
            continue;
        }
        let Ok(name_row) = mod_names.get_row(cls_idx as usize) else {
            continue;
        };
        let orb = match name_row.key() {
            "modifier_invoker_quas_instance" => Some(Orb::Quas),
            "modifier_invoker_wex_instance" => Some(Orb::Wex),
            "modifier_invoker_exort_instance" => Some(Orb::Exort),
            _ => None,
        };
        if let Some(orb) = orb {
            found.push((
                entry.creation_time.unwrap_or(0.0),
                entry.index.unwrap_or(0),
                orb,
            ));
        }
    }

    if found.is_empty() {
        return None;
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut out = [None; 3];
    for (slot, (_, _, orb)) in found.into_iter().rev().take(3).enumerate() {
        out[2 - slot] = Some(orb);
    }
    Some(out)
}

fn read_item_handles(entity: &Entity) -> Vec<(u8, u32)> {
    let mut out = Vec::new();
    let iter = entity
        .get_iter("m_Inventory.m_hItems")
        .or_else(|_| entity.get_iter("m_hItems"));
    let Ok(values) = iter else {
        return out;
    };
    for (slot, maybe_val) in values.enumerate() {
        if let Some(val) = maybe_val
            && let Ok(handle) = TryInto::<u32>::try_into(val)
            && handle != u32::MAX
            && handle != 0x00FF_FFFF
            && handle != 0
        {
            out.push((slot as u8, handle));
        }
    }
    out
}

fn has_aegis_item(ctx: &Context, hero: &Entity) -> bool {
    for (_, handle) in read_item_handles(hero) {
        if let Ok(item_ent) = ctx.entities().get_by_handle(handle as usize)
            && let Some(name) = resolve_entity_name(ctx, item_ent)
            && name == "item_aegis"
        {
            return true;
        }
    }
    false
}

fn classify_slot_kind(raw_slot: u8) -> Option<ItemSlotKind> {
    match raw_slot {
        0..=5 => Some(ItemSlotKind::Main),
        6..=8 => Some(ItemSlotKind::Backpack),
        15 => Some(ItemSlotKind::TpScroll),
        16 => Some(ItemSlotKind::Neutral),
        _ => None,
    }
}

fn read_public_main_items(ctx: &Context, hero: &Entity) -> Vec<PublicItemState> {
    let mut items = Vec::new();
    for (raw_slot, handle) in read_item_handles(hero) {
        if raw_slot > 5 {
            continue;
        }
        let Ok(item_ent) = ctx.entities().get_by_handle(handle as usize) else {
            continue;
        };
        let Some(name) = resolve_entity_name(ctx, item_ent) else {
            continue;
        };
        items.push(PublicItemState {
            item: CanonicalItem::from_item_name(&name),
            charges: prop_u32(item_ent, "m_iCurrentCharges").unwrap_or(0) as u16,
            raw_slot,
        });
    }
    items
}

fn read_invoker_items(ctx: &Context, invoker: &Entity) -> Vec<ItemSlotState> {
    let mut items = Vec::new();
    for (raw_slot, handle) in read_item_handles(invoker) {
        let Some(slot_kind) = classify_slot_kind(raw_slot) else {
            continue;
        };
        let Ok(item_ent) = ctx.entities().get_by_handle(handle as usize) else {
            continue;
        };
        let Some(name) = resolve_entity_name(ctx, item_ent) else {
            continue;
        };
        let cooldown_remaining = prop_f32(item_ent, "m_fCooldown").unwrap_or(0.0).max(0.0);
        items.push(ItemSlotState {
            item: CanonicalItem::from_item_name(&name),
            slot_kind,
            cooldown_remaining,
            charges: prop_u32(item_ent, "m_iCurrentCharges").unwrap_or(0) as u16,
            is_ready: cooldown_remaining <= 0.01,
            raw_slot,
        });
    }
    items
}

fn read_courier_state(
    ctx: &Context,
    my_team_num: u32,
    invoker_pr: Option<HeroPrInfo>,
    invoker_owner_handle: Option<u32>,
    invoker_raw_pid: Option<i32>,
) -> Option<CourierState> {
    let mut best_match: Option<(u8, &Entity)> = None;
    let slot_bit = invoker_pr.map(|pr| 1u64 << pr.player_slot);

    for ent in ctx.entities().iter() {
        if ent.class().name() != "CDOTA_Unit_Courier" {
            continue;
        }
        if prop_u32(ent, "m_iTeamNum") != Some(my_team_num) {
            continue;
        }

        let priority = if let Some(owner_h) = invoker_owner_handle
            && prop_u32(ent, "m_hOwnerEntity") == Some(owner_h)
        {
            3
        } else if let Some(raw_pid) = invoker_raw_pid
            && (prop_i32(ent, "m_nSoleControllingPlayer") == Some(raw_pid)
                || prop_i32(ent, "m_nPlayerOwnerID") == Some(raw_pid)
                || prop_i32(ent, "m_iPlayerID") == Some(raw_pid))
        {
            2
        } else if let Some(bit) = slot_bit
            && prop_u64(ent, "m_iIsControllableByPlayer64").is_some_and(|m| (m & bit) != 0)
        {
            1
        } else {
            0
        };

        if best_match.is_none_or(|(best_p, _)| priority > best_p) {
            best_match = Some((priority, ent));
            if priority == 3 {
                break;
            }
        }
    }

    let (_, courier) = best_match?;
    let pos = read_entity_pos(courier).unwrap_or(Vec3::ZERO);
    let is_alive = is_unit_alive(courier);
    let courier_state = prop_i32(courier, "m_nCourierState")
        .or_else(|| prop_i32(courier, "m_iCourierState"))
        .unwrap_or(0);
    // DOTA_COURIER_STATE_DELIVERING_ITEMS == 2
    let is_delivering = courier_state == 2;
    let has_items = !read_item_handles(courier).is_empty();

    Some(CourierState {
        pos,
        is_alive,
        is_delivering,
        has_items,
    })
}

fn build_invoker_state(
    ctx: &Context,
    invoker: &Entity,
    pr_info: Option<HeroPrInfo>,
    invoker_owner_handle: Option<u32>,
    invoker_raw_pid: Option<i32>,
    team: Team,
    active_orbs: [Option<Orb>; 3],
) -> InvokerState {
    let pos = read_entity_pos(invoker).unwrap_or(Vec3::ZERO);
    let facing_rad = read_facing_rad(invoker);
    let hp = prop_u32(invoker, "m_iHealth").unwrap_or(0);
    let max_hp = prop_u32(invoker, "m_iMaxHealth").unwrap_or(1).max(1);
    let mana = prop_f32(invoker, "m_flMana").unwrap_or(0.0);
    let max_mana = prop_f32(invoker, "m_flMaxMana").unwrap_or(1.0).max(1.0);
    let attack_speed = read_attack_speed(invoker);
    let dmg_min = prop_i32(invoker, "m_iDamageMin").unwrap_or(0);
    let dmg_max = prop_i32(invoker, "m_iDamageMax").unwrap_or(0);
    let dmg_bonus = prop_i32(invoker, "m_iDamageBonus").unwrap_or(0);
    let attack_damage = ((dmg_min + dmg_max) / 2 + dmg_bonus).max(0) as u16;
    let armor = read_hero_armor(invoker);
    let move_speed = prop_u32(invoker, "m_iMoveSpeed")
        .or_else(|| prop_f32(invoker, "m_flMoveSpeed").map(|f| f.max(0.0) as u32))
        .unwrap_or(0) as u16;
    let level = prop_u32(invoker, "m_iCurrentLevel").unwrap_or(1) as u8;
    let xp = prop_u32(invoker, "m_iCurrentXP").unwrap_or(0);
    let status_flags =
        decode_unit_state_flags(prop_u64(invoker, "m_nUnitState64").unwrap_or(0));

    let mut orb_levels = [0u8; 3];
    let mut invoke_cooldown = 0.0f32;
    let mut spell_cooldowns = [0.0f32; InvokerSpell::COUNT];
    let mut invoked_slots = [None; 2];

    if let Ok(abilities) = invoker
        .get_iter("m_vecAbilities")
        .or_else(|_| invoker.get_iter("m_hAbilities"))
    {
        for (slot_idx, maybe_val) in abilities.enumerate() {
            let Some(val) = maybe_val else { continue };
            let Ok(handle) = TryInto::<u32>::try_into(val) else {
                continue;
            };
            if handle == u32::MAX || handle == 0x00FF_FFFF || handle == 0 {
                continue;
            }
            let Ok(ab) = ctx.entities().get_by_handle(handle as usize) else {
                continue;
            };
            let Some(name) = resolve_entity_name(ctx, ab) else {
                continue;
            };
            let ab_level = prop_u32(ab, "m_iLevel").unwrap_or(0) as u8;
            let cd = prop_f32(ab, "m_fCooldown").unwrap_or(0.0).max(0.0);

            match name.as_str() {
                "invoker_quas" => orb_levels[0] = ab_level,
                "invoker_wex" => orb_levels[1] = ab_level,
                "invoker_exort" => orb_levels[2] = ab_level,
                "invoker_invoke" => invoke_cooldown = cd,
                other => {
                    if let Some(spell) = InvokerSpell::from_ability_name(other) {
                        spell_cooldowns[spell as usize] = cd;
                        let hidden = prop_bool(ab, "m_bHidden").unwrap_or(false);
                        if !hidden {
                            if slot_idx == 3 {
                                invoked_slots[0] = Some(spell);
                            } else if slot_idx == 4 {
                                invoked_slots[1] = Some(spell);
                            } else if invoked_slots[0].is_none() {
                                invoked_slots[0] = Some(spell);
                            } else if invoked_slots[1].is_none() {
                                invoked_slots[1] = Some(spell);
                            }
                        }
                    }
                }
            }
        }
    }

    let (kills, deaths, assists, respawn_time_sec) = pr_info
        .map(|pr| (pr.kills, pr.deaths, pr.assists, pr.respawn_time_sec))
        .unwrap_or((0, 0, 0, 0.0));
    let team_slot = pr_info
        .map(|pr| pr.team_slot)
        .or_else(|| {
            invoker_raw_pid.filter(|&p| p >= 0).map(|p| {
                let usize_p = p as usize;
                if matches!(team, Team::Dire) && usize_p >= 5 {
                    usize_p - 5
                } else {
                    usize_p
                }
            })
        });
    let econ = read_team_data_economy(ctx, team, team_slot);
    let my_team_num = match team {
        Team::Radiant => 2,
        Team::Dire => 3,
    };

    InvokerState {
        entity_handle: invoker.handle(),
        pos,
        facing_rad,
        hp,
        max_hp,
        mana,
        max_mana,
        attack_speed,
        attack_damage,
        armor,
        move_speed,
        level,
        xp: xp.max(econ.xp),
        gold: econ.gold,
        net_worth: econ.net_worth,
        last_hits: econ.last_hits,
        denies: econ.denies,
        kills,
        deaths,
        assists,
        is_alive: is_unit_alive(invoker),
        respawn_time_sec,
        is_attacking: is_unit_attacking(invoker),
        status_flags,
        orb_levels,
        active_orbs,
        invoked_slots,
        invoke_cooldown,
        spell_cooldowns,
        items: read_invoker_items(ctx, invoker),
        courier: read_courier_state(
            ctx,
            my_team_num,
            pr_info,
            invoker_owner_handle,
            invoker_raw_pid,
        ),
    }
}

fn build_ally_hero_state(
    ctx: &Context,
    ent: &Entity,
    pr_info: Option<HeroPrInfo>,
) -> AllyHeroState {
    let mut ult_cooldown = 0.0f32;
    if let Ok(abilities) = ent
        .get_iter("m_vecAbilities")
        .or_else(|_| ent.get_iter("m_hAbilities"))
    {
        for (idx, maybe_val) in abilities.enumerate() {
            let Some(val) = maybe_val else { continue };
            let Ok(handle) = TryInto::<u32>::try_into(val) else {
                continue;
            };
            if handle == u32::MAX || handle == 0x00FF_FFFF || handle == 0 {
                continue;
            }
            if let Ok(ab) = ctx.entities().get_by_handle(handle as usize)
                && (idx == 5 || prop_u32(ab, "m_iAbilityType") == Some(1))
            {
                ult_cooldown = prop_f32(ab, "m_fCooldown").unwrap_or(0.0).max(0.0);
                break;
            }
        }
    }

    let mut tp_cooldown = 0.0f32;
    for (slot, handle) in read_item_handles(ent) {
        if slot == 15
            && let Ok(tp_ent) = ctx.entities().get_by_handle(handle as usize)
        {
            tp_cooldown = prop_f32(tp_ent, "m_fCooldown").unwrap_or(0.0).max(0.0);
        }
    }

    let hero_id = pr_info
        .map(|pr| pr.hero_id)
        .filter(|&id| id > 0)
        .unwrap_or_else(|| prop_u32(ent, "m_iHeroID").unwrap_or(0) as u16);

    AllyHeroState {
        hero_id,
        entity_handle: ent.handle(),
        pos: read_entity_pos(ent).unwrap_or(Vec3::ZERO),
        facing_rad: read_facing_rad(ent),
        hp: prop_u32(ent, "m_iHealth").unwrap_or(0),
        max_hp: prop_u32(ent, "m_iMaxHealth").unwrap_or(1).max(1),
        mana: prop_f32(ent, "m_flMana").unwrap_or(0.0),
        max_mana: prop_f32(ent, "m_flMaxMana").unwrap_or(1.0).max(1.0),
        level: prop_u32(ent, "m_iCurrentLevel").unwrap_or(1) as u8,
        is_alive: is_unit_alive(ent),
        status_flags: decode_unit_state_flags(prop_u64(ent, "m_nUnitState64").unwrap_or(0)),
        ult_cooldown,
        tp_cooldown,
        items: read_public_main_items(ctx, ent),
    }
}

/// Strictly reads ONLY public enemy fields (never Gold, XP, Stash, or Cooldowns).
fn build_public_enemy_state(
    ctx: &Context,
    ent: &Entity,
    pr_info: Option<HeroPrInfo>,
) -> EnemyHeroState {
    let dmg_min = prop_i32(ent, "m_iDamageMin").unwrap_or(0);
    let dmg_max = prop_i32(ent, "m_iDamageMax").unwrap_or(0);
    let dmg_bonus = prop_i32(ent, "m_iDamageBonus").unwrap_or(0);
    let attack_damage = ((dmg_min + dmg_max) / 2 + dmg_bonus).max(0) as u16;
    let hero_id = pr_info
        .map(|pr| pr.hero_id)
        .filter(|&id| id > 0)
        .unwrap_or_else(|| prop_u32(ent, "m_iHeroID").unwrap_or(0) as u16);

    EnemyHeroState {
        hero_id,
        entity_handle: ent.handle(),
        visible: true,
        time_since_last_seen: 0.0,
        pos: read_entity_pos(ent).unwrap_or(Vec3::ZERO),
        facing_rad: read_facing_rad(ent),
        hp: prop_u32(ent, "m_iHealth").unwrap_or(0),
        max_hp: prop_u32(ent, "m_iMaxHealth").unwrap_or(1).max(1),
        mana: prop_f32(ent, "m_flMana").unwrap_or(0.0),
        max_mana: prop_f32(ent, "m_flMaxMana").unwrap_or(1.0).max(1.0),
        attack_damage,
        armor: read_hero_armor(ent),
        attack_speed: read_attack_speed(ent),
        move_speed: prop_u32(ent, "m_iMoveSpeed")
            .or_else(|| prop_f32(ent, "m_flMoveSpeed").map(|f| f.max(0.0) as u32))
            .unwrap_or(0) as u16,
        level: prop_u32(ent, "m_iCurrentLevel").unwrap_or(1) as u8,
        is_alive: is_unit_alive(ent),
        is_attacking: is_unit_attacking(ent),
        status_flags: decode_unit_state_flags(prop_u64(ent, "m_nUnitState64").unwrap_or(0)),
        items: read_public_main_items(ctx, ent),
    }
}

#[derive(Default)]
struct TeamEconomyStats {
    gold: u32,
    net_worth: u32,
    xp: u32,
    last_hits: u16,
    denies: u16,
}

fn read_team_data_economy(
    ctx: &Context,
    team: Team,
    team_slot: Option<usize>,
) -> TeamEconomyStats {
    let Some(slot) = team_slot.filter(|&s| s < 5) else {
        return TeamEconomyStats::default();
    };
    let data_class = match team {
        Team::Radiant => "CDOTA_DataRadiant",
        Team::Dire => "CDOTA_DataDire",
    };
    let Ok(data_ent) = ctx.entities().get_by_class_name(data_class) else {
        return TeamEconomyStats::default();
    };

    let reliable =
        try_property!(data_ent, u32, "m_vecDataTeam.{:04}.m_iReliableGold", slot).unwrap_or(0);
    let unreliable =
        try_property!(data_ent, u32, "m_vecDataTeam.{:04}.m_iUnreliableGold", slot).unwrap_or(0);
    let gold = try_property!(data_ent, u32, "m_vecDataTeam.{:04}.m_iGold", slot)
        .unwrap_or(reliable + unreliable);
    let net_worth = try_property!(data_ent, u32, "m_vecDataTeam.{:04}.m_iNetWorth", slot)
        .or_else(|| try_property!(data_ent, u32, "m_vecDataTeam.{:04}.m_iTotalEarnedGold", slot))
        .unwrap_or(gold);
    let xp = try_property!(data_ent, u32, "m_vecDataTeam.{:04}.m_iTotalEarnedXP", slot)
        .unwrap_or(0);
    let last_hits =
        try_property!(data_ent, u32, "m_vecDataTeam.{:04}.m_iLastHitCount", slot).unwrap_or(0)
            as u16;
    let denies =
        try_property!(data_ent, u32, "m_vecDataTeam.{:04}.m_iDenyCount", slot).unwrap_or(0) as u16;

    TeamEconomyStats {
        gold,
        net_worth,
        xp,
        last_hits,
        denies,
    }
}

fn sum_team_net_worth(ctx: &Context, team: Team) -> i32 {
    let data_class = match team {
        Team::Radiant => "CDOTA_DataRadiant",
        Team::Dire => "CDOTA_DataDire",
    };
    let Ok(data_ent) = ctx.entities().get_by_class_name(data_class) else {
        return 0;
    };
    let mut sum = 0i32;
    for slot in 0..5 {
        let nw = try_property!(data_ent, u32, "m_vecDataTeam.{:04}.m_iNetWorth", slot)
            .or_else(|| {
                try_property!(data_ent, u32, "m_vecDataTeam.{:04}.m_iTotalEarnedGold", slot)
            })
            .unwrap_or(0);
        sum = sum.saturating_add(nw as i32);
    }
    sum
}

fn build_privileged_truth(
    ctx: &Context,
    tick: u32,
    invoker_team: Team,
    invoker_state: &InvokerState,
    enemy_mid_ent: Option<&Entity>,
    pr_index: &HeroPrIndex,
) -> PrivilegedTickTruth {
    let (enemy_mid_gold, enemy_mid_xp, enemy_mid_hp_ratio) = if let Some(enemy) = enemy_mid_ent {
        let team_slot = pr_index.get(enemy.handle()).map(|pr| pr.team_slot);
        let econ = read_team_data_economy(ctx, invoker_team.opposite(), team_slot);
        let hero_xp = prop_u32(enemy, "m_iCurrentXP").unwrap_or(0).max(econ.xp);
        let hp = prop_u32(enemy, "m_iHealth").unwrap_or(0) as f32;
        let max_hp = prop_u32(enemy, "m_iMaxHealth").unwrap_or(1).max(1) as f32;
        (
            Some(econ.net_worth.max(econ.gold)),
            Some(hero_xp),
            Some((hp / max_hp).clamp(0.0, 1.0)),
        )
    } else {
        (None, None, None)
    };

    let my_nw = sum_team_net_worth(ctx, invoker_team);
    let opp_nw = sum_team_net_worth(ctx, invoker_team.opposite());

    PrivilegedTickTruth {
        tick,
        invoker_gold: invoker_state.net_worth.max(invoker_state.gold),
        enemy_mid_gold,
        invoker_xp: invoker_state.xp,
        enemy_mid_xp,
        team_net_worth_diff: my_nw - opp_nw,
        enemy_mid_hp_ratio,
    }
}

#[inline]
fn prop_u32(entity: &Entity, name: &str) -> Option<u32> {
    try_property!(entity, u32, "{}", name)
}

#[inline]
fn prop_u64(entity: &Entity, name: &str) -> Option<u64> {
    try_property!(entity, u64, "{}", name)
}

#[inline]
fn prop_i32(entity: &Entity, name: &str) -> Option<i32> {
    try_property!(entity, i32, "{}", name)
}

#[inline]
fn prop_f32(entity: &Entity, name: &str) -> Option<f32> {
    try_property!(entity, f32, "{}", name)
}

#[inline]
fn prop_bool(entity: &Entity, name: &str) -> Option<bool> {
    try_property!(entity, bool, "{}", name)
}

#[allow(dead_code)]
const _INVOKER_HERO_ID_SANITY: u16 = HERO_ID_INVOKER;

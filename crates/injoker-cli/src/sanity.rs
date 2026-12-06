use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use injoker_core::{ActionToken, CanonicalItem, InvokerSpell, Orb, RuneType};
use injoker_exporter::{ParquetDetailedInspection, ParquetInspectionReport};
use injoker_parser::ParsedReplay;
use tracing::{info, warn};

/// Logs a comprehensive Source 2 sanity-check report for a parsed replay (binary layer only).
pub fn log_sanity_report(parsed: &ParsedReplay) {
    log_overview(parsed);
    log_orders_report(parsed);
    log_invoker_report(parsed);
    log_fog_enemy_report(parsed);
    log_privileged_truth_report(parsed);
    log_environment_report(parsed);
}

fn log_overview(parsed: &ParsedReplay) {
    let first_tick = parsed.ticks.first().map(|t| t.tick).unwrap_or(0);
    let last_tick = parsed.ticks.last().map(|t| t.tick).unwrap_or(0);
    let first_t = parsed.ticks.first().map(|t| t.game_time_sec).unwrap_or(0.0);
    let last_t = parsed.ticks.last().map(|t| t.game_time_sec).unwrap_or(0.0);

    info!(
        match_id = parsed.meta.match_id,
        invoker_team = ?parsed.invoker_team,
        sampled_ticks = parsed.ticks.len(),
        privileged_rows = parsed.privileged_truth.len(),
        raw_orders = parsed.raw_orders.len(),
        tick_range = format_args!("{first_tick}..={last_tick}"),
        game_window_secs = format_args!("{first_t:.1}..={last_t:.1}"),
        "=== SANITY CHECK: OVERVIEW ==="
    );
}

fn log_orders_report(parsed: &ParsedReplay) {
    let total = parsed.raw_orders.len();
    let with_ability_name = parsed
        .raw_orders
        .iter()
        .filter(|o| o.resolved_ability_name.is_some())
        .count();

    let mut order_type_counts: BTreeMap<i32, usize> = BTreeMap::new();
    for ord in &parsed.raw_orders {
        *order_type_counts.entry(ord.order_type).or_insert(0) += 1;
    }

    info!(
        total_orders = total,
        resolved_ability_names = with_ability_name,
        order_type_histogram = ?order_type_counts,
        "=== SANITY CHECK: SPECTATOR PLAYER UNIT ORDERS ==="
    );

    if total == 0 {
        warn!("no SpectatorPlayerUnitOrders captured for Invoker!");
        return;
    }

    for (idx, ord) in parsed.raw_orders.iter().take(10).enumerate() {
        let pos_str = ord
            .position
            .map(|p| format!("({:.1}, {:.1}, {:.1})", p.x, p.y, p.z))
            .unwrap_or_else(|| "None".to_owned());
        info!(
            idx,
            tick = ord.tick,
            order_type = ord.order_type,
            ability_index = ord.ability_index,
            ability_name = ?ord.resolved_ability_name,
            target_index = ord.target_index,
            pos = %pos_str,
            queue = ord.queue,
            units = ?ord.units,
            "order sample"
        );
    }
}

fn log_invoker_report(parsed: &ParsedReplay) {
    if parsed.ticks.is_empty() {
        warn!("no sampled ticks present for Invoker report");
        return;
    }

    let mut level_min = u8::MAX;
    let mut level_max = 0u8;
    let mut hp_min = u32::MAX;
    let mut hp_max = 0u32;
    let mut max_hp_max = 0u32;
    let mut mana_min = f32::MAX;
    let mut mana_max = 0.0f32;
    let mut max_mana_max = 0.0f32;
    let mut dmg_min = u16::MAX;
    let mut dmg_max = 0u16;
    let mut as_min = f32::MAX;
    let mut as_max = 0.0f32;
    let mut armor_min = f32::MAX;
    let mut armor_max = f32::MIN;
    let mut ms_min = u16::MAX;
    let mut ms_max = 0u16;
    let mut facing_nonzero = 0usize;
    let mut pos_x_min = f32::MAX;
    let mut pos_x_max = f32::MIN;
    let mut pos_y_min = f32::MAX;
    let mut pos_y_max = f32::MIN;

    let mut dead_ticks = 0usize;
    let mut attacking_ticks = 0usize;

    let mut active_orbs_any_some = 0usize;
    let mut active_orbs_all_three = 0usize;
    let mut active_orbs_transitions = 0usize;
    let mut prev_active_orbs: Option<[Option<Orb>; 3]> = None;
    let mut active_orbs_samples: Vec<[Option<Orb>; 3]> = Vec::new();
    let mut seen_active_orb_sets: HashSet<[Option<Orb>; 3]> = HashSet::new();

    let mut d_slot_ticks = 0usize;
    let mut f_slot_ticks = 0usize;
    let mut df_transitions = 0usize;
    let mut prev_df_slots: Option<[Option<InvokerSpell>; 2]> = None;
    let mut seen_spells: HashSet<InvokerSpell> = HashSet::new();
    let mut df_pair_samples: Vec<[Option<InvokerSpell>; 2]> = Vec::new();
    let mut seen_df_pairs: HashSet<[Option<InvokerSpell>; 2]> = HashSet::new();

    let mut invoke_cd_nonzero = 0usize;
    let mut invoke_cd_max = 0.0f32;
    let mut spell_cd_nonzero = 0usize;
    let mut spell_cd_max = 0.0f32;

    let mut distinct_items: HashSet<CanonicalItem> = HashSet::new();
    let mut item_cd_nonzero = 0usize;
    let mut item_cd_max = 0.0f32;

    let mut courier_present_ticks = 0usize;
    let mut courier_delivering_ticks = 0usize;

    let mut max_gold = 0u32;
    let mut max_nw = 0u32;
    let mut max_xp = 0u32;

    for ts in &parsed.ticks {
        let inv = &ts.invoker;
        level_min = level_min.min(inv.level);
        level_max = level_max.max(inv.level);
        hp_min = hp_min.min(inv.hp);
        hp_max = hp_max.max(inv.hp);
        max_hp_max = max_hp_max.max(inv.max_hp);
        mana_min = mana_min.min(inv.mana);
        mana_max = mana_max.max(inv.mana);
        max_mana_max = max_mana_max.max(inv.max_mana);
        dmg_min = dmg_min.min(inv.attack_damage);
        dmg_max = dmg_max.max(inv.attack_damage);
        as_min = as_min.min(inv.attack_speed);
        as_max = as_max.max(inv.attack_speed);
        armor_min = armor_min.min(inv.armor);
        armor_max = armor_max.max(inv.armor);
        ms_min = ms_min.min(inv.move_speed);
        ms_max = ms_max.max(inv.move_speed);
        if inv.facing_rad.abs() > 1e-4 {
            facing_nonzero += 1;
        }
        pos_x_min = pos_x_min.min(inv.pos.x);
        pos_x_max = pos_x_max.max(inv.pos.x);
        pos_y_min = pos_y_min.min(inv.pos.y);
        pos_y_max = pos_y_max.max(inv.pos.y);

        if !inv.is_alive {
            dead_ticks += 1;
        }
        if inv.is_attacking {
            attacking_ticks += 1;
        }

        if inv.active_orbs.iter().any(Option::is_some) {
            active_orbs_any_some += 1;
        }
        if inv.active_orbs.iter().all(Option::is_some) {
            active_orbs_all_three += 1;
        }
        if let Some(prev) = prev_active_orbs
            && prev != inv.active_orbs
        {
            active_orbs_transitions += 1;
        }
        prev_active_orbs = Some(inv.active_orbs);
        if seen_active_orb_sets.insert(inv.active_orbs) && active_orbs_samples.len() < 8 {
            active_orbs_samples.push(inv.active_orbs);
        }

        if inv.invoked_slots[0].is_some() {
            d_slot_ticks += 1;
        }
        if inv.invoked_slots[1].is_some() {
            f_slot_ticks += 1;
        }
        for sp in inv.invoked_slots.into_iter().flatten() {
            seen_spells.insert(sp);
        }
        if let Some(prev) = prev_df_slots
            && prev != inv.invoked_slots
        {
            df_transitions += 1;
        }
        prev_df_slots = Some(inv.invoked_slots);
        if seen_df_pairs.insert(inv.invoked_slots) && df_pair_samples.len() < 8 {
            df_pair_samples.push(inv.invoked_slots);
        }

        if inv.invoke_cooldown > 0.01 {
            invoke_cd_nonzero += 1;
            invoke_cd_max = invoke_cd_max.max(inv.invoke_cooldown);
        }
        let max_sp_cd = inv.spell_cooldowns.iter().copied().fold(0.0f32, f32::max);
        if max_sp_cd > 0.01 {
            spell_cd_nonzero += 1;
            spell_cd_max = spell_cd_max.max(max_sp_cd);
        }

        for item in &inv.items {
            distinct_items.insert(item.item);
            if item.cooldown_remaining > 0.01 {
                item_cd_nonzero += 1;
                item_cd_max = item_cd_max.max(item.cooldown_remaining);
            }
        }

        if let Some(c) = inv.courier {
            courier_present_ticks += 1;
            if c.is_delivering {
                courier_delivering_ticks += 1;
            }
        }

        max_gold = max_gold.max(inv.gold);
        max_nw = max_nw.max(inv.net_worth);
        max_xp = max_xp.max(inv.xp);
    }

    let first_inv = &parsed.ticks.first().expect("checked non-empty").invoker;
    let final_inv = &parsed.ticks.last().expect("checked non-empty").invoker;

    info!(
        level = format_args!("{level_min}..={level_max} (final={})", final_inv.level),
        hp = format_args!("{hp_min}..={hp_max} (max_hp_peak={max_hp_max})"),
        mana = format_args!("{mana_min:.0}..={mana_max:.0} (max_mana_peak={max_mana_max:.0})"),
        attack_damage = format_args!("{dmg_min}..={dmg_max}"),
        attack_speed = format_args!("{as_min:.1}..={as_max:.1}"),
        armor = format_args!("{armor_min:.1}..={armor_max:.1}"),
        move_speed = format_args!("{ms_min}..={ms_max}"),
        facing_nonzero_ticks = facing_nonzero,
        pos_bbox = format_args!("x=[{pos_x_min:.0}..={pos_x_max:.0}] y=[{pos_y_min:.0}..={pos_y_max:.0}]"),
        dead_ticks,
        attacking_ticks,
        "=== SANITY CHECK: INVOKER CORE STATS ==="
    );

    info!(
        final_gold = final_inv.gold,
        max_gold,
        final_net_worth = final_inv.net_worth,
        max_nw,
        final_xp = final_inv.xp,
        max_xp,
        last_hits = final_inv.last_hits,
        denies = final_inv.denies,
        kda = format_args!("{}/{}/{}", final_inv.kills, final_inv.deaths, final_inv.assists),
        "=== SANITY CHECK: INVOKER ECONOMY & KDA ==="
    );

    info!(
        first_orb_levels = ?first_inv.orb_levels,
        final_orb_levels = ?final_inv.orb_levels,
        active_orbs_any_ticks = active_orbs_any_some,
        active_orbs_all3_ticks = active_orbs_all_three,
        active_orbs_transitions,
        active_orbs_samples = ?active_orbs_samples,
        d_slot_ticks,
        f_slot_ticks,
        df_transitions,
        distinct_spells_count = seen_spells.len(),
        distinct_spells = ?seen_spells,
        df_pair_samples = ?df_pair_samples,
        "=== SANITY CHECK: INVOKER ORBS (Q/W/E) & D/F SLOTS ==="
    );

    let items_list: Vec<CanonicalItem> = distinct_items.into_iter().collect();
    info!(
        invoke_cd_nonzero_ticks = invoke_cd_nonzero,
        invoke_cd_max = format_args!("{invoke_cd_max:.2}"),
        spell_cd_nonzero_ticks = spell_cd_nonzero,
        spell_cd_max = format_args!("{spell_cd_max:.2}"),
        distinct_items_count = items_list.len(),
        distinct_items = ?items_list,
        item_cd_nonzero_ticks = item_cd_nonzero,
        item_cd_max = format_args!("{item_cd_max:.2}"),
        courier_present_ticks,
        courier_delivering_ticks,
        "=== SANITY CHECK: COOLDOWNS, ITEMS & COURIER ==="
    );

    if invoke_cd_max > 120.0 {
        warn!(
            invoke_cd_max,
            "invoke_cooldown looks like an absolute timestamp (> 120s)!"
        );
    }
    if spell_cd_max > 300.0 {
        warn!(
            spell_cd_max,
            "spell_cooldown looks like an absolute timestamp (> 300s)!"
        );
    }
    if item_cd_max > 300.0 {
        warn!(
            item_cd_max,
            "item cooldown_remaining looks like an absolute timestamp (> 300s)!"
        );
    }
}

fn log_fog_enemy_report(parsed: &ParsedReplay) {
    let mut handle_hero_ids: BTreeMap<u32, u16> = BTreeMap::new();
    let mut prev_visible: HashMap<u32, bool> = HashMap::new();

    let mut total_vis_to_fog = 0usize;
    let mut total_fog_to_vis = 0usize;
    let mut mid_vis_to_fog = 0usize;
    let mut mid_fog_to_vis = 0usize;

    let mut visible_enemy_samples = 0usize;
    let mut fogged_enemy_samples = 0usize;
    let mut max_fog_time = 0.0f32;

    let mut nonzero_hp = 0usize;
    let mut nonzero_mana = 0usize;
    let mut nonzero_pos = 0usize;
    let mut nonzero_dmg = 0usize;
    let mut nonzero_ms = 0usize;
    let mut nonzero_items = 0usize;

    let mut sample_mid: Option<String> = None;

    for ts in &parsed.ticks {
        for (idx, enemy) in ts.enemies.iter().enumerate() {
            handle_hero_ids
                .entry(enemy.entity_handle)
                .or_insert(enemy.hero_id);

            if let Some(&was_vis) = prev_visible.get(&enemy.entity_handle) {
                if was_vis && !enemy.visible {
                    total_vis_to_fog += 1;
                    if idx == 0 {
                        mid_vis_to_fog += 1;
                    }
                } else if !was_vis && enemy.visible {
                    total_fog_to_vis += 1;
                    if idx == 0 {
                        mid_fog_to_vis += 1;
                    }
                }
            }
            prev_visible.insert(enemy.entity_handle, enemy.visible);

            if enemy.visible {
                visible_enemy_samples += 1;
                if enemy.hp > 0 {
                    nonzero_hp += 1;
                }
                if enemy.mana > 0.0 {
                    nonzero_mana += 1;
                }
                if enemy.pos.x.abs() > 1.0 || enemy.pos.y.abs() > 1.0 {
                    nonzero_pos += 1;
                }
                if enemy.attack_damage > 0 {
                    nonzero_dmg += 1;
                }
                if enemy.move_speed > 0 {
                    nonzero_ms += 1;
                }
                if !enemy.items.is_empty() {
                    nonzero_items += 1;
                }
                if idx == 0 && enemy.level >= 2 && sample_mid.is_none() {
                    sample_mid = Some(format!(
                        "t={:.1}s hero_id={} lvl={} hp={}/{} mana={:.0}/{:.0} pos=({:.0},{:.0}) dmg={} ms={} items={}",
                        ts.game_time_sec,
                        enemy.hero_id,
                        enemy.level,
                        enemy.hp,
                        enemy.max_hp,
                        enemy.mana,
                        enemy.max_mana,
                        enemy.pos.x,
                        enemy.pos.y,
                        enemy.attack_damage,
                        enemy.move_speed,
                        enemy.items.len()
                    ));
                }
            } else {
                fogged_enemy_samples += 1;
                max_fog_time = max_fog_time.max(enemy.time_since_last_seen);
            }
        }
    }

    let enemy_mid_info = parsed
        .ticks
        .last()
        .and_then(|t| t.enemies.first())
        .map(|e| (e.entity_handle, e.hero_id, e.level));
    let zero_hero_ids = handle_hero_ids.values().filter(|&&id| id == 0).count();

    info!(
        tracked_enemies = handle_hero_ids.len(),
        enemy_hero_ids = ?handle_hero_ids,
        enemy_mid = ?enemy_mid_info,
        total_vis_to_fog,
        total_fog_to_vis,
        mid_vis_to_fog,
        mid_fog_to_vis,
        visible_enemy_samples,
        fogged_enemy_samples,
        max_fog_time_sec = format_args!("{max_fog_time:.1}"),
        nonzero_hp,
        nonzero_mana,
        nonzero_pos,
        nonzero_dmg,
        nonzero_ms,
        nonzero_items,
        sample_visible_mid = ?sample_mid,
        "=== SANITY CHECK: FOG ENEMY TRACKER ==="
    );

    if zero_hero_ids > 0 {
        warn!(zero_hero_ids, "some enemy heroes reported hero_id == 0");
    }
}

fn log_privileged_truth_report(parsed: &ParsedReplay) {
    let rows = &parsed.privileged_truth;
    if rows.is_empty() {
        warn!("no PrivilegedTickTruth rows captured");
        return;
    }

    let inv_gold_nz = rows.iter().filter(|r| r.invoker_gold > 0).count();
    let inv_xp_nz = rows.iter().filter(|r| r.invoker_xp > 0).count();
    let enemy_gold_nz = rows
        .iter()
        .filter(|r| r.enemy_mid_gold.is_some_and(|g| g > 0))
        .count();
    let enemy_xp_nz = rows
        .iter()
        .filter(|r| r.enemy_mid_xp.is_some_and(|x| x > 0))
        .count();
    let nw_diff_nz = rows.iter().filter(|r| r.team_net_worth_diff != 0).count();
    let enemy_hp_ratio_some = rows
        .iter()
        .filter(|r| r.enemy_mid_hp_ratio.is_some())
        .count();

    info!(
        total_rows = rows.len(),
        inv_gold_nz,
        inv_xp_nz,
        enemy_gold_nz,
        enemy_xp_nz,
        nw_diff_nz,
        enemy_hp_ratio_some,
        "=== SANITY CHECK: PRIVILEGED TICK TRUTH ==="
    );

    let len = rows.len();
    let idxs = [len / 10, len / 2, len.saturating_sub(1)];
    for &idx in &idxs {
        if let Some(r) = rows.get(idx) {
            let t_sec = parsed
                .ticks
                .get(idx)
                .map(|t| t.game_time_sec)
                .unwrap_or(0.0);
            info!(
                checkpoint_idx = idx,
                game_time_sec = format_args!("{t_sec:.1}"),
                tick = r.tick,
                invoker_gold = r.invoker_gold,
                enemy_mid_gold = ?r.enemy_mid_gold,
                invoker_xp = r.invoker_xp,
                enemy_mid_xp = ?r.enemy_mid_xp,
                team_nw_diff = r.team_net_worth_diff,
                enemy_hp_ratio = ?r.enemy_mid_hp_ratio,
                "privileged truth checkpoint"
            );
        }
    }
}

fn log_environment_report(parsed: &ParsedReplay) {
    let n = parsed.ticks.len();
    if n == 0 {
        return;
    }

    let nf = n as f64;
    let mut sum_allies = 0usize;
    let mut max_allies = 0usize;
    let mut sum_enemies = 0usize;
    let mut max_enemies = 0usize;
    let mut sum_creeps = 0usize;
    let mut max_creeps = 0usize;
    let mut creeps_attacking = 0usize;
    let mut sum_proj = 0usize;
    let mut max_proj = 0usize;
    let mut sum_struct = 0usize;
    let mut max_struct = 0usize;
    let mut tower_target_samples = 0usize;
    let mut sum_runes = 0usize;
    let mut max_runes = 0usize;
    let mut rune_types: BTreeSet<String> = BTreeSet::new();
    let mut sum_wards = 0usize;
    let mut max_wards = 0usize;
    let mut day_ticks = 0usize;
    let mut night_ticks = 0usize;
    let mut glyph_cd_ticks = 0usize;
    let mut glyph_cd_max = 0.0f32;
    let mut roshan_dead_ticks = 0usize;

    let mut zero_ally_hero_ids = 0usize;

    for ts in &parsed.ticks {
        sum_allies += ts.allies.len();
        max_allies = max_allies.max(ts.allies.len());
        zero_ally_hero_ids += ts.allies.iter().filter(|a| a.hero_id == 0).count();

        sum_enemies += ts.enemies.len();
        max_enemies = max_enemies.max(ts.enemies.len());

        sum_creeps += ts.creeps.len();
        max_creeps = max_creeps.max(ts.creeps.len());
        creeps_attacking += ts.creeps.iter().filter(|c| c.is_attacking).count();

        sum_proj += ts.projectiles.len();
        max_proj = max_proj.max(ts.projectiles.len());

        sum_struct += ts.structures.len();
        max_struct = max_struct.max(ts.structures.len());
        tower_target_samples += ts
            .structures
            .iter()
            .filter(|s| s.target_handle.is_some())
            .count();

        sum_runes += ts.runes.len();
        max_runes = max_runes.max(ts.runes.len());
        for r in &ts.runes {
            rune_types.insert(format!("{:?}", r.rune_type));
        }

        sum_wards += ts.ally_wards.len();
        max_wards = max_wards.max(ts.ally_wards.len());

        if ts.is_daytime {
            day_ticks += 1;
        } else {
            night_ticks += 1;
        }
        if ts.ally_glyph_cooldown > 0.01 {
            glyph_cd_ticks += 1;
            glyph_cd_max = glyph_cd_max.max(ts.ally_glyph_cooldown);
        }
        if ts.roshan.time_since_died.is_some() {
            roshan_dead_ticks += 1;
        }
    }

    let _unused: Option<RuneType> = None;

    info!(
        avg_allies = format_args!("{:.2}", sum_allies as f64 / nf),
        max_allies,
        zero_ally_hero_ids,
        avg_enemies = format_args!("{:.2}", sum_enemies as f64 / nf),
        max_enemies,
        avg_creeps = format_args!("{:.2}", sum_creeps as f64 / nf),
        max_creeps,
        creeps_attacking_samples = creeps_attacking,
        avg_projectiles = format_args!("{:.2}", sum_proj as f64 / nf),
        max_projectiles = max_proj,
        avg_structures = format_args!("{:.2}", sum_struct as f64 / nf),
        max_structures = max_struct,
        tower_target_samples,
        avg_runes = format_args!("{:.3}", sum_runes as f64 / nf),
        max_runes,
        rune_types = ?rune_types,
        avg_wards = format_args!("{:.2}", sum_wards as f64 / nf),
        max_wards,
        day_ticks,
        night_ticks,
        glyph_cd_ticks,
        glyph_cd_max = format_args!("{glyph_cd_max:.1}"),
        roshan_dead_ticks,
        "=== SANITY CHECK: WORLD ENTITIES & TIMERS ==="
    );
}

/// Logs detailed Parquet inspection metrics and one concrete sample row (binary layer only).
pub fn log_parquet_report(path: &Path, report: &ParquetInspectionReport) {
    let size_mb = report.file_bytes as f64 / (1024.0 * 1024.0);
    let fsm_pct = report.fsm_valid_pct();

    info!(
        path = %path.display(),
        file_bytes = report.file_bytes,
        size_mb = format_args!("{size_mb:.3}"),
        num_rows = report.num_rows,
        num_columns = report.num_columns,
        fsm_valid_rows = report.fsm_valid_rows,
        fsm_invalid_rows = report.fsm_invalid_rows,
        fsm_valid_pct = format_args!("{fsm_pct:.2}%"),
        total_tokens = report.total_tokens,
        "=== PARQUET VERIFICATION: FILE & FSM ==="
    );

    info!(
        delay = report.categories.delay_tokens,
        action_type = report.categories.action_type_tokens,
        orb = report.categories.orb_tokens,
        invoke = report.categories.invoke_tokens,
        spell = report.categories.spell_tokens,
        item = report.categories.item_tokens,
        talent = report.categories.talent_tokens,
        polar_coord = report.categories.polar_coord_tokens,
        minimap_coord = report.categories.minimap_coord_tokens,
        target = report.categories.target_tokens,
        top_tokens = ?report.top_tokens,
        action_kinds = ?report.action_kind_counts,
        "=== PARQUET VERIFICATION: ACTION TOKEN DISTRIBUTION ==="
    );

    info!(
        rtg_min = format_args!("{:.4}", report.rtg_min),
        rtg_max = format_args!("{:.4}", report.rtg_max),
        rtg_mean = format_args!("{:.4}", report.rtg_mean),
        rtg_first = format_args!("{:.4}", report.rtg_first),
        rtg_last = format_args!("{:.4}", report.rtg_last),
        step_reward_sum = format_args!("{:.4}", report.step_reward_sum),
        "=== PARQUET VERIFICATION: REWARD & RETURN-TO-GO ==="
    );

    if report.fsm_invalid_rows > 0 {
        warn!(
            fsm_invalid_rows = report.fsm_invalid_rows,
            "detected rows violating ActionToken FSM grammar!"
        );
    }

    if let Some(sample) = &report.sample_row {
        info!(
            match_id = sample.match_id,
            step_idx = sample.step_idx,
            tick = sample.tick,
            game_time_sec = format_args!("{:.2}", sample.game_time_sec),
            team_id = sample.team_id,
            inv_pos = ?sample.inv_pos,
            inv_facing_rad = format_args!("{:.3}", sample.inv_facing_rad),
            inv_hp = sample.inv_hp,
            inv_max_hp = sample.inv_max_hp,
            inv_mana = format_args!("{:.1}", sample.inv_mana),
            inv_max_mana = format_args!("{:.1}", sample.inv_max_mana),
            inv_level = sample.inv_level,
            inv_orb_levels = ?sample.inv_orb_levels,
            inv_active_orbs = ?sample.inv_active_orbs,
            inv_invoked_slots = ?sample.inv_invoked_slots,
            enemy_mid_summary = ?sample.enemy_mid_summary,
            present_ally_creeps = sample.present_ally_creeps,
            present_enemy_creeps = sample.present_enemy_creeps,
            action_kind = %sample.action_kind,
            delay_ticks = sample.delay_ticks,
            decoded_tokens = ?sample.decoded_tokens,
            step_reward = format_args!("{:.5}", sample.step_reward),
            return_to_go = format_args!("{:.5}", sample.return_to_go),
            "=== PARQUET VERIFICATION: SAMPLE ROW ==="
        );
    }
}

fn decode_item_label(id_f32: f32) -> String {
    if id_f32 < 0.0 || id_f32 > f32::from(u8::MAX) {
        "Empty".to_owned()
    } else {
        CanonicalItem::from_index(id_f32.round() as u8)
            .map(|item| format!("{item:?}"))
            .unwrap_or_else(|| "Unknown".to_owned())
    }
}

fn format_item_id_slice(ids: &[i16]) -> Vec<String> {
    ids.iter()
        .map(|&id| {
            if id < 0 {
                "-1".to_owned()
            } else {
                match u8::try_from(id).ok().and_then(CanonicalItem::from_index) {
                    Some(item) => format!("{id}({item:?})"),
                    None => format!("{id}(Unknown)"),
                }
            }
        })
        .collect()
}

/// Prints the full Arrow schema and unsummarized row feature tensors to stdout (binary layer only).
pub fn print_parquet_detailed(path: &Path, detail: &ParquetDetailedInspection) {
    let size_mb = detail.file_bytes as f64 / (1024.0 * 1024.0);
    println!("=== PARQUET FILE SUMMARY ===");
    println!("path        : {}", path.display());
    println!("file_bytes  : {} bytes ({size_mb:.6} MiB)", detail.file_bytes);
    println!("num_rows    : {}", detail.num_rows);
    println!("num_columns : {}", detail.num_columns);
    println!("metadata    :");
    for (k, v) in &detail.metadata {
        println!("  {k} = {v}");
    }

    println!("\n=== FULL ARROW SCHEMA ({} COLUMNS) ===", detail.num_columns);
    for col in &detail.schema_fields {
        println!(
            "[{:02}] {:<26} | {:<32} | nullable={}",
            col.index, col.name, col.data_type, col.nullable
        );
    }

    let Some(row) = &detail.row else {
        return;
    };

    println!(
        "\n=== DETAILED ROW DUMP (match_id={}, step_idx={}, tick={}, game_time_sec={:.3}, team_id={}) ===",
        row.match_id, row.step_idx, row.tick, row.game_time_sec, row.team_id
    );

    println!("\n--- inv_spell_cooldowns (10 floats) ---");
    for (i, &cd) in row.inv_spell_cooldowns.iter().enumerate() {
        let name = InvokerSpell::from_index(i as u8)
            .map(InvokerSpell::as_ability_name)
            .unwrap_or("unknown");
        println!("  [{i}] {name:<24} : {cd}");
    }

    println!("\n--- inv_items_features (11 slots x 5 floats: [present, item_id, cd, charges, ready]) ---");
    for (slot_pos, feat) in row.inv_items_features.iter().enumerate() {
        let raw_slot = match slot_pos {
            0..=8 => slot_pos,
            9 => 15,
            10 => 16,
            _ => slot_pos,
        };
        let label = if feat[0] > 0.5 {
            decode_item_label(feat[1])
        } else {
            "Empty".to_owned()
        };
        println!(
            "  slot_idx={slot_pos:02} (raw_slot={raw_slot:02}) [{label:<22}] : {:?}",
            feat
        );
    }

fn decode_target_ref_label(val: f32) -> String {
    if val < 0.0 || val > f32::from(u16::MAX) {
        return "-1".to_owned();
    }
    match ActionToken::from_id(val.round() as u16) {
        Some(ActionToken::Target(t)) => format!("{}({:?})", val.round() as u16, t),
        _ => format!("{}", val.round() as i32),
    }
}

    println!("\n--- allies_features (4 slots x 13 floats: [present, hero_id, x, y, z, facing, hp_ratio, mana_ratio, lvl, alive, ult_cd, tp_cd, status_flags]) & allies_item_ids ---");
    for (i, (feat, items)) in row
        .allies_features
        .iter()
        .zip(row.allies_item_ids.iter())
        .enumerate()
    {
        println!(
            "  ally[{i}] features={:?} items={:?}",
            feat,
            format_item_id_slice(items)
        );
    }

    println!("\n--- enemies_features (5 slots x 18 floats: [present, hero_id, visible, fog_s, x, y, z, facing, hp_ratio, mana_ratio, atk_dmg, ms, lvl, alive, max_hp, armor, is_attacking, status_flags]) & enemies_item_ids ---");
    for (i, (feat, items)) in row
        .enemies_features
        .iter()
        .zip(row.enemies_item_ids.iter())
        .enumerate()
    {
        println!(
            "  enemy[{i}] features={:?} items={:?}",
            feat,
            format_item_id_slice(items)
        );
    }

    println!("\n--- forge_spirits_features (2 slots x 7 floats: [present, x, y, z, hp, max_hp, is_attacking]) ---");
    for (i, feat) in row.forge_spirits_features.iter().enumerate() {
        println!("  forge_spirit[{i}] = {:?}", feat);
    }

    println!("\n--- ally_creeps_features (16 slots x 8 floats: [present, kind(0=M,1=R,2=S,3=F,4=N), x, y, z, hp, max_hp, is_attacking]) ---");
    for (i, feat) in row.ally_creeps_features.iter().enumerate() {
        println!("  ally_creep[{i:02}] = {:?}", feat);
    }

    println!("\n--- enemy_creeps_features (16 slots x 8 floats: [present, kind(0=M,1=R,2=S,3=F,4=N), x, y, z, hp, max_hp, is_attacking]) ---");
    for (i, feat) in row.enemy_creeps_features.iter().enumerate() {
        println!("  enemy_creep[{i:02}] = {:?}", feat);
    }

    println!("\n--- projectiles_features (12 slots x 7 floats: [present, is_ally, x, y, z, move_speed, target_ref]) ---");
    for (i, feat) in row.projectiles_features.iter().enumerate() {
        println!(
            "  projectile[{i:02}] = {:?} (target={})",
            feat,
            decode_target_ref_label(feat[6])
        );
    }

    println!("\n--- ally_structures_features (4 slots x 9 floats: [present, kind(0=T,1=B,2=A), tier, x, y, z, hp_ratio, is_alive, target_ref]) ---");
    for (i, feat) in row.ally_structures_features.iter().enumerate() {
        println!(
            "  ally_structure[{i}] = {:?} (target={})",
            feat,
            decode_target_ref_label(feat[8])
        );
    }

    println!("\n--- enemy_structures_features (4 slots x 9 floats: [present, kind(0=T,1=B,2=A), tier, x, y, z, hp_ratio, is_alive, target_ref]) ---");
    for (i, feat) in row.enemy_structures_features.iter().enumerate() {
        println!(
            "  enemy_structure[{i}] = {:?} (target={})",
            feat,
            decode_target_ref_label(feat[8])
        );
    }

    println!("\n--- courier_features / runes_features / ally_wards_features (5 floats: [present, is_sentry, x, y, z]) ---");
    println!("  courier_features = {:?}", row.courier_features);
    for (i, feat) in row.runes_features.iter().enumerate() {
        println!("  rune[{i}]          = {:?}", feat);
    }
    for (i, feat) in row.ally_wards_features.iter().enumerate() {
        println!("  ally_ward[{i}]     = {:?}", feat);
    }
}

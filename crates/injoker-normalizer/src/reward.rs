use injoker_core::{PrivilegedTickTruth, RewardSignal, Team, TickState};

use crate::config::NormalizerConfig;

/// Computes dense + sparse per-step rewards strictly from offline `PrivilegedTickTruth`
/// and Invoker stats deltas, then propagates discounted Return-to-Go (`RTG`) backward.
pub(crate) fn compute_rewards_and_rtg(
    states: &mut [TickState],
    truth: &[PrivilegedTickTruth],
    invoker_team: Team,
    match_winner: Option<Team>,
    cfg: &NormalizerConfig,
) {
    if states.is_empty() {
        return;
    }

    let n = states.len();
    let mut prev_mid_gold_diff: Option<f32> = None;
    let mut prev_team_nw_diff: Option<i32> = None;
    let mut prev_xp_diff: Option<f32> = None;
    let mut prev_enemy_hp_ratio: Option<f32> = None;

    for i in 0..n {
        let mut signal = RewardSignal::default();
        let t_cur = truth.get(i);

        let cur_mid_gold_diff = t_cur.and_then(|t| {
            t.enemy_mid_gold
                .map(|eg| t.invoker_gold as f32 - eg as f32)
        });
        let mid_gold_delta = match (cur_mid_gold_diff, prev_mid_gold_diff) {
            (Some(cur), Some(prev)) => cur - prev,
            _ => 0.0,
        };
        if let Some(cur) = cur_mid_gold_diff {
            prev_mid_gold_diff = Some(cur);
        }

        let cur_team_nw = t_cur.map(|t| t.team_net_worth_diff);
        let team_nw_delta = match (cur_team_nw, prev_team_nw_diff) {
            (Some(cur), Some(prev)) => (cur - prev) as f32,
            _ => 0.0,
        };
        if let Some(cur) = cur_team_nw {
            prev_team_nw_diff = Some(cur);
        }

        signal.gold_diff_delta =
            mid_gold_delta * cfg.gold_diff_weight + team_nw_delta * cfg.team_nw_diff_weight;

        let cur_xp_diff = t_cur.and_then(|t| {
            t.enemy_mid_xp
                .map(|ex| t.invoker_xp as f32 - ex as f32)
        });
        signal.xp_diff_delta = match (cur_xp_diff, prev_xp_diff) {
            (Some(cur), Some(prev)) => (cur - prev) * cfg.xp_diff_weight,
            _ => 0.0,
        };
        if let Some(cur) = cur_xp_diff {
            prev_xp_diff = Some(cur);
        }

        let cur_enemy_hp = t_cur.and_then(|t| t.enemy_mid_hp_ratio);
        signal.harass_hp_delta = match (cur_enemy_hp, prev_enemy_hp_ratio) {
            (Some(cur), Some(prev)) if prev > 0.05 && cur > 0.0 && (cur - prev) < 0.35 => {
                (prev - cur) * cfg.harass_hp_weight
            }
            _ => 0.0,
        };
        if let Some(cur) = cur_enemy_hp {
            prev_enemy_hp_ratio = Some(cur);
        }

        let mut kda_reward = 0.0f32;
        if i > 0 {
            let prev_inv = &states[i - 1].invoker;
            let cur_inv = &states[i].invoker;

            let lh_diff = i32::from(cur_inv.last_hits) - i32::from(prev_inv.last_hits);
            signal.last_hit_delta = lh_diff.clamp(0, i32::from(i8::MAX)) as i8;

            let dn_diff = i32::from(cur_inv.denies) - i32::from(prev_inv.denies);
            signal.deny_delta = dn_diff.clamp(0, i32::from(i8::MAX)) as i8;

            let d_kills = i32::from(cur_inv.kills) - i32::from(prev_inv.kills);
            let d_deaths = i32::from(cur_inv.deaths) - i32::from(prev_inv.deaths);
            let d_assists = i32::from(cur_inv.assists) - i32::from(prev_inv.assists);
            signal.kill_death_delta = (d_kills - d_deaths).clamp(-127, 127) as i8;

            kda_reward = (d_kills.max(0) as f32) * cfg.kill_bonus
                + (d_deaths.max(0) as f32) * cfg.death_penalty
                + (d_assists.max(0) as f32) * cfg.assist_bonus;
        }

        let mut step_reward = signal.gold_diff_delta
            + signal.xp_diff_delta
            + signal.harass_hp_delta
            + f32::from(signal.last_hit_delta) * cfg.last_hit_bonus
            + f32::from(signal.deny_delta) * cfg.deny_bonus
            + kda_reward;

        if i + 1 == n
            && let Some(winner) = match_winner
        {
            if winner == invoker_team {
                step_reward += cfg.terminal_win_bonus;
            } else {
                step_reward -= cfg.terminal_win_bonus;
            }
        }

        signal.step_reward = step_reward;
        states[i].reward = signal;
    }

    let mut running_rtg = 0.0f32;
    for state in states.iter_mut().rev() {
        running_rtg = state.reward.step_reward + cfg.discount_gamma * running_rtg;
        state.reward.return_to_go = running_rtg;
    }
}

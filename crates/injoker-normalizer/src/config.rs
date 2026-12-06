use serde::{Deserialize, Serialize};

/// Hyperparameters governing reward shaping, local-vs-global thresholds,
/// and discount factor (`gamma`) for Return-to-Go (RTG) computation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizerConfig {
    pub discount_gamma: f32,
    pub gold_diff_weight: f32,
    pub team_nw_diff_weight: f32,
    pub xp_diff_weight: f32,
    pub last_hit_bonus: f32,
    pub deny_bonus: f32,
    pub harass_hp_weight: f32,
    pub kill_bonus: f32,
    pub death_penalty: f32,
    pub assist_bonus: f32,
    pub terminal_win_bonus: f32,
    /// Maximum distance from Invoker (world units) encoded as local Polar `(angle, dist)`;
    /// orders beyond this radius (e.g. fountain/sidelane moves) map to `MoveGlobal` / `CastGlobalPosition`.
    pub local_move_radius: f32,
    /// Maximum distance from Invoker (world units) for `SunStrike` to use local Polar coords
    /// instead of global `32 x 32` minimap coordinates.
    pub local_sunstrike_radius: f32,
}

impl Default for NormalizerConfig {
    fn default() -> Self {
        Self {
            discount_gamma: 0.997,
            gold_diff_weight: 0.01,
            team_nw_diff_weight: 0.0025,
            xp_diff_weight: 0.01,
            last_hit_bonus: 0.5,
            deny_bonus: 0.4,
            harass_hp_weight: 2.0,
            kill_bonus: 5.0,
            death_penalty: -5.0,
            assist_bonus: 2.0,
            terminal_win_bonus: 25.0,
            local_move_radius: 3500.0,
            local_sunstrike_radius: 2500.0,
        }
    }
}

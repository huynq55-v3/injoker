use injoker_core::{DEFAULT_INTERACTION_RADIUS, MID_LANE_FILTER_DURATION_SECS};
use serde::{Deserialize, Serialize};

/// Match scope controlling how far into the replay to parse and which entities to keep.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum MatchScope {
    /// Full 5v5 game from horn to Ancient fall: keeps allies, structures, Roshan public timer,
    /// and filters creeps/projectiles within `interaction_radius` around Invoker.
    FullGame5v5 { interaction_radius: f32 },
    /// Early-game 1v1 mid focus: stops parsing once `game_time_sec` passes `max_game_time_secs`
    /// (typically `600.0..=720.0`s), discarding ~75% of the late-game demo stream.
    Mid1v1 { max_game_time_secs: f32 },
}

impl Default for MatchScope {
    fn default() -> Self {
        Self::FullGame5v5 {
            interaction_radius: DEFAULT_INTERACTION_RADIUS,
        }
    }
}

/// Frame sampling strategy to balance combo fidelity against sequence length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SamplingMode {
    /// Emit a frame whenever Invoker executes a `SpectatorPlayerUnitOrders` action, plus
    /// periodic background frames at `idle_hz` (e.g. `4` Hz) while moving/waiting.
    EventDriven { idle_hz: u8 },
    /// Emit one `TickState` every `tick_stride` ticks (`1` = full 30 ticks/s).
    FixedTickRate { tick_stride: u32 },
}

impl Default for SamplingMode {
    fn default() -> Self {
        Self::EventDriven { idle_hz: 4 }
    }
}

/// Parser options for [`crate::ReplayParser::parse_stream`] and [`crate::Source2ReplayParser`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ParserConfig {
    pub scope: MatchScope,
    pub sampling: SamplingMode,
    /// If `true`, abort parsing with [`crate::ParseError::NotMidLane`] when Invoker fails
    /// the early mid-lane corridor check.
    pub filter_mid_first_3_min: bool,
    pub mid_filter_duration_secs: f32,
    /// Minimum fraction of alive samples in `[0.0, mid_filter_duration_secs]` that Invoker
    /// must spend in the mid-lane corridor to pass the mid-lane filter.
    pub min_mid_lane_ratio: f32,
    /// Earliest game time (seconds) to begin recording frames (e.g. `-30.0` for pre-horn creep block).
    pub pre_horn_start_secs: f32,
    /// Safety cap on uncompressed `.dem` bytes loaded from an unseekable reader (`512 MiB`).
    pub max_demo_bytes: u64,
}

impl Default for ParserConfig {
    fn default() -> Self {
        Self {
            scope: MatchScope::default(),
            sampling: SamplingMode::default(),
            filter_mid_first_3_min: true,
            mid_filter_duration_secs: MID_LANE_FILTER_DURATION_SECS,
            min_mid_lane_ratio: 0.45,
            pre_horn_start_secs: -30.0,
            max_demo_bytes: 512 * 1024 * 1024,
        }
    }
}

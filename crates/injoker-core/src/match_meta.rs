use serde::{Deserialize, Serialize};

/// Dota 2 faction / team side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Team {
    Radiant,
    Dire,
}

impl Team {
    /// Derives team membership from Dota 2 `player_slot` (`0..=4` Radiant, `128..=132` Dire).
    pub const fn from_player_slot(slot: u8) -> Self {
        if slot < 128 {
            Self::Radiant
        } else {
            Self::Dire
        }
    }

    /// Returns the opposing faction.
    pub const fn opposite(self) -> Self {
        match self {
            Self::Radiant => Self::Dire,
            Self::Dire => Self::Radiant,
        }
    }
}

/// High-level metadata for a candidate match discovered via OpenDota.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchSummary {
    pub match_id: u64,
    pub start_time: i64,
    pub duration: u32,
    pub avg_rank_tier: Option<f32>,
    pub invoker_team: Team,
    pub cluster: Option<u32>,
    pub replay_salt: Option<u64>,
}

/// Minimum Valve CDN identifiers required to stream a `.dem.bz2` replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReplayMeta {
    pub match_id: u64,
    pub cluster: u32,
    pub replay_salt: u64,
}

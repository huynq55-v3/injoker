use std::time::Duration;

use injoker_core::HERO_ID_INVOKER;
use serde::{Deserialize, Serialize};

use crate::error::DownloadError;

/// Configuration for OpenDota API queries and Valve CDN streaming.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloaderConfig {
    /// Base URL for OpenDota API (default: `"https://api.opendota.com/api"`).
    pub opendota_base_url: String,
    /// Template URL for Valve replay CDN with `{cluster}`, `{match_id}`, `{replay_salt}`.
    pub valve_cdn_template: String,
    /// Optional OpenDota API key appended as `?api_key=...`.
    pub api_key: Option<String>,
    /// Maximum OpenDota HTTP requests per minute (default: `60`).
    pub max_requests_per_minute: u32,
    /// Token bucket burst capacity for OpenDota rate limiting (default: `5`).
    pub rate_limit_burst: u32,
    /// Number of `match_id`s per `/api/replays` batch call (recommended `50..=100`).
    pub replay_batch_size: usize,
    /// Maximum retries for HTTP 429 or transient 5xx/transport failures.
    pub max_retries: u32,
    /// Timeout for individual OpenDota API calls.
    pub request_timeout: Duration,
    /// Overall timeout for streaming a single `.dem.bz2` replay.
    pub download_timeout: Duration,
    /// Safety cap on decompressed bytes per replay in RAM (default: `512 MiB`).
    pub max_decompressed_bytes: u64,
    /// Concurrency limit for batch streaming via Valve CDN (default: `2`).
    pub max_concurrent_downloads: usize,
    /// HTTP User-Agent string.
    pub user_agent: String,
}

impl Default for DownloaderConfig {
    fn default() -> Self {
        Self {
            opendota_base_url: "https://api.opendota.com/api".to_owned(),
            valve_cdn_template: "http://replay{cluster}.valve.net/570/{match_id}_{replay_salt}.dem.bz2"
                .to_owned(),
            api_key: None,
            max_requests_per_minute: 50,
            rate_limit_burst: 1,
            replay_batch_size: 50,
            max_retries: 5,
            request_timeout: Duration::from_secs(30),
            download_timeout: Duration::from_secs(300),
            max_decompressed_bytes: 512 * 1024 * 1024,
            max_concurrent_downloads: 2,
            user_agent: "injoker-downloader/0.1".to_owned(),
        }
    }
}

impl DownloaderConfig {
    /// Validates invariants required before constructing HTTP clients and limiters.
    pub fn validate(&self) -> Result<(), DownloadError> {
        if self.opendota_base_url.trim().is_empty() {
            return Err(DownloadError::InvalidConfig(
                "opendota_base_url must not be empty".to_owned(),
            ));
        }
        if !self.valve_cdn_template.contains("{cluster}")
            || !self.valve_cdn_template.contains("{match_id}")
            || !self.valve_cdn_template.contains("{replay_salt}")
        {
            return Err(DownloadError::InvalidConfig(
                "valve_cdn_template must contain {cluster}, {match_id}, and {replay_salt}"
                    .to_owned(),
            ));
        }
        if self.max_requests_per_minute == 0 {
            return Err(DownloadError::InvalidConfig(
                "max_requests_per_minute must be >= 1".to_owned(),
            ));
        }
        if self.rate_limit_burst == 0 {
            return Err(DownloadError::InvalidConfig(
                "rate_limit_burst must be >= 1".to_owned(),
            ));
        }
        if self.replay_batch_size == 0 || self.replay_batch_size > 100 {
            return Err(DownloadError::InvalidConfig(
                "replay_batch_size must be in 1..=100".to_owned(),
            ));
        }
        if self.max_decompressed_bytes == 0 {
            return Err(DownloadError::InvalidConfig(
                "max_decompressed_bytes must be > 0".to_owned(),
            ));
        }
        if self.max_concurrent_downloads == 0 {
            return Err(DownloadError::InvalidConfig(
                "max_concurrent_downloads must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Source selection for discovering candidate Invoker matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MatchSource {
    /// High-MMR ranked public matches via `GET /api/publicMatches?min_rank=...`.
    PublicMatches {
        /// Minimum rank tier (e.g. `80` for Immortal).
        min_rank: u8,
        /// Maximum number of pagination requests.
        max_pages: usize,
    },
    /// Pro / tournament matches via `GET /api/explorer?sql=...`.
    ProExplorer {
        /// SQL `LIMIT` for returned rows.
        limit: usize,
        /// Filter to mid-lane role (`pm.lane_role = 2`) in OpenDota Explorer SQL.
        mid_only: bool,
    },
}

/// Filter criteria for discovering recent Invoker matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatchQuery {
    pub source: MatchSource,
    pub hero_id: u16,
    pub max_age_days: u32,
    pub min_duration_secs: u32,
    pub target_matches: usize,
}

impl Default for MatchQuery {
    fn default() -> Self {
        Self {
            source: MatchSource::PublicMatches {
                min_rank: 80,
                max_pages: 20,
            },
            hero_id: HERO_ID_INVOKER,
            max_age_days: 7,
            min_duration_secs: 600,
            target_matches: 100,
        }
    }
}

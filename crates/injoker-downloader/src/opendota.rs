use std::collections::{HashMap, HashSet};
use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use governor::{Quota, RateLimiter};
use governor::clock::DefaultClock;
use governor::state::{InMemoryState, NotKeyed};
use injoker_core::{MatchSummary, ReplayMeta, Team};
use reqwest::{Client, StatusCode};
use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::Deserialize;
use url::Url;

use crate::config::{DownloaderConfig, MatchQuery, MatchSource};
use crate::error::DownloadError;
use crate::events::{DownloadEvent, DownloadObserver, NoopObserver};

type DirectRateLimiter = RateLimiter<NotKeyed, InMemoryState, DefaultClock>;

/// Rate-limited async client for OpenDota match discovery and replay metadata batching.
pub struct OpenDotaClient {
    http: Client,
    config: DownloaderConfig,
    limiter: DirectRateLimiter,
    observer: Arc<dyn DownloadObserver>,
    replays_endpoint_unavailable: AtomicBool,
}

impl OpenDotaClient {
    pub fn new(config: DownloaderConfig) -> Result<Self, DownloadError> {
        Self::with_observer(config, Arc::new(NoopObserver))
    }

    pub fn with_observer(
        config: DownloaderConfig,
        observer: Arc<dyn DownloadObserver>,
    ) -> Result<Self, DownloadError> {
        crate::ensure_tls_provider();
        config.validate()?;

        let http = Client::builder()
            .user_agent(&config.user_agent)
            .timeout(config.request_timeout)
            .build()?;

        let period_ms = (60_000_u64 / u64::from(config.max_requests_per_minute)).max(1);
        let burst = NonZeroU32::new(config.rate_limit_burst)
            .ok_or_else(|| DownloadError::InvalidConfig("rate_limit_burst must be >= 1".into()))?;
        let quota = Quota::with_period(Duration::from_millis(period_ms))
            .ok_or_else(|| DownloadError::InvalidConfig("invalid rate limit period".into()))?
            .allow_burst(burst);

        Ok(Self {
            http,
            config,
            limiter: RateLimiter::direct(quota),
            observer,
            replays_endpoint_unavailable: AtomicBool::new(false),
        })
    }

    /// Discovers recent Invoker matches relative to the current wall-clock time.
    pub async fn discover_matches(
        &self,
        query: &MatchQuery,
    ) -> Result<Vec<MatchSummary>, DownloadError> {
        let now_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        self.discover_matches_at(query, now_unix).await
    }

    /// Discovers recent Invoker matches relative to an explicit `now_unix` timestamp
    /// (useful for deterministic queries and testing).
    pub async fn discover_matches_at(
        &self,
        query: &MatchQuery,
        now_unix: i64,
    ) -> Result<Vec<MatchSummary>, DownloadError> {
        let cutoff_unix = now_unix.saturating_sub(i64::from(query.max_age_days) * 86_400);
        match query.source {
            MatchSource::PublicMatches {
                min_rank,
                max_pages,
            } => {
                self.discover_public_matches(query, min_rank, max_pages, cutoff_unix)
                    .await
            }
            MatchSource::ProExplorer { limit, mid_only } => {
                self.discover_pro_matches(query, limit, mid_only, cutoff_unix)
                    .await
            }
        }
    }

    async fn discover_public_matches(
        &self,
        query: &MatchQuery,
        min_rank: u8,
        max_pages: usize,
        cutoff_unix: i64,
    ) -> Result<Vec<MatchSummary>, DownloadError> {
        let mut results = Vec::new();
        let mut seen = HashSet::new();
        let mut cursor: Option<u64> = None;

        for page in 1..=max_pages {
            if results.len() >= query.target_matches {
                break;
            }

            let url = self.build_public_matches_url(min_rank, cursor)?;
            let rows: Vec<PublicMatchRow> = self.get_json_with_retry(&url).await?;
            let raw_count = rows.len();

            if rows.is_empty() {
                self.observer.on_event(DownloadEvent::PublicPageFetched {
                    page,
                    raw_matches: 0,
                    matched_in_page: 0,
                    total_matched: results.len(),
                });
                break;
            }

            let mut min_match_id = u64::MAX;
            let mut oldest_start_time = i64::MAX;
            let mut matched_in_page = 0usize;

            for row in rows {
                min_match_id = min_match_id.min(row.match_id);
                oldest_start_time = oldest_start_time.min(row.start_time);

                if row.start_time < cutoff_unix || row.duration < query.min_duration_secs {
                    continue;
                }

                let invoker_team = if row.radiant_team.contains(&query.hero_id) {
                    Some(Team::Radiant)
                } else if row.dire_team.contains(&query.hero_id) {
                    Some(Team::Dire)
                } else {
                    None
                };

                let Some(invoker_team) = invoker_team else {
                    continue;
                };

                if seen.insert(row.match_id) {
                    results.push(MatchSummary {
                        match_id: row.match_id,
                        start_time: row.start_time,
                        duration: row.duration,
                        avg_rank_tier: row.avg_rank_tier,
                        invoker_team,
                        cluster: row.cluster,
                        replay_salt: None,
                    });
                    matched_in_page += 1;

                    if results.len() >= query.target_matches {
                        break;
                    }
                }
            }

            self.observer.on_event(DownloadEvent::PublicPageFetched {
                page,
                raw_matches: raw_count,
                matched_in_page,
                total_matched: results.len(),
            });

            if oldest_start_time < cutoff_unix || cursor == Some(min_match_id) {
                break;
            }
            cursor = Some(min_match_id);
        }

        Ok(results)
    }

    async fn discover_pro_matches(
        &self,
        query: &MatchQuery,
        limit: usize,
        mid_only: bool,
        cutoff_unix: i64,
    ) -> Result<Vec<MatchSummary>, DownloadError> {
        let effective_limit = limit.min(query.target_matches.max(1));
        let lane_clause = if mid_only {
            " AND pm.lane_role = 2"
        } else {
            ""
        };
        let sql = format!(
            "SELECT m.match_id, m.start_time, m.duration, m.cluster, m.replay_salt, pm.player_slot \
             FROM matches m \
             JOIN player_matches pm ON m.match_id = pm.match_id \
             JOIN leagues l ON m.leagueid = l.leagueid \
             WHERE pm.hero_id = {} \
               AND m.start_time >= {} \
               AND m.duration >= {} \
               AND l.tier IN ('premium', 'professional'){} \
             ORDER BY m.match_id DESC \
             LIMIT {}",
            query.hero_id, cutoff_unix, query.min_duration_secs, lane_clause, effective_limit
        );

        let url = self.build_explorer_url(&sql)?;
        let resp: ExplorerResponse = self.get_json_with_retry(&url).await?;
        let raw_rows = resp.rows.len();

        let mut results = Vec::with_capacity(raw_rows);
        let mut seen = HashSet::new();

        for row in resp.rows {
            if row.start_time < cutoff_unix || row.duration < query.min_duration_secs {
                continue;
            }
            if seen.insert(row.match_id) {
                results.push(MatchSummary {
                    match_id: row.match_id,
                    start_time: row.start_time,
                    duration: row.duration,
                    avg_rank_tier: None,
                    invoker_team: Team::from_player_slot(row.player_slot),
                    cluster: row.cluster,
                    replay_salt: row.replay_salt,
                });
                if results.len() >= query.target_matches {
                    break;
                }
            }
        }

        self.observer.on_event(DownloadEvent::ProExplorerFetched {
            rows: raw_rows,
            total_matched: results.len(),
        });

        Ok(results)
    }

    /// Resolves `(cluster, replay_salt)` in batches (`config.replay_batch_size`, 50–100)
    /// using `GET /api/replays`, falling back cleanly to batch `/api/explorer` + `/api/matches/{id}`
    /// when OpenDota returns `404 Not Found` for `/api/replays`, while respecting the rate limit.
    pub async fn fetch_replay_metadata(
        &self,
        match_ids: &[u64],
    ) -> Result<Vec<ReplayMeta>, DownloadError> {
        let mut seen_ids = HashSet::new();
        let deduped: Vec<u64> = match_ids
            .iter()
            .copied()
            .filter(|id| seen_ids.insert(*id))
            .collect();

        let mut resolved = Vec::with_capacity(deduped.len());

        for (idx, chunk) in deduped.chunks(self.config.replay_batch_size).enumerate() {
            let chunk_metas = if !self.replays_endpoint_unavailable.load(Ordering::Relaxed) {
                let url = self.build_replays_url(chunk)?;
                match self.get_json_with_retry::<Vec<ReplayApiRow>>(&url).await {
                    Ok(rows) => rows
                        .into_iter()
                        .filter_map(|row| match (row.match_id, row.cluster, row.replay_salt) {
                            (Some(match_id), Some(cluster), Some(replay_salt)) => {
                                Some(ReplayMeta {
                                    match_id,
                                    cluster,
                                    replay_salt,
                                })
                            }
                            _ => None,
                        })
                        .collect(),
                    Err(DownloadError::HttpStatus { status: 404, .. }) => {
                        self.replays_endpoint_unavailable
                            .store(true, Ordering::Relaxed);
                        self.fetch_replay_metadata_fallback(chunk).await?
                    }
                    Err(err) => return Err(err),
                }
            } else {
                self.fetch_replay_metadata_fallback(chunk).await?
            };

            let batch_resolved = chunk_metas.len();
            resolved.extend(chunk_metas);

            self.observer.on_event(DownloadEvent::ReplayBatchFetched {
                batch_index: idx + 1,
                requested: chunk.len(),
                resolved: batch_resolved,
            });
        }

        Ok(resolved)
    }

    async fn fetch_replay_metadata_fallback(
        &self,
        chunk: &[u64],
    ) -> Result<Vec<ReplayMeta>, DownloadError> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }

        let mut found: HashMap<u64, ReplayMeta> = HashMap::new();
        if chunk.len() >= 2 {
            let id_list = chunk
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let sql = format!(
                "SELECT match_id, cluster, replay_salt FROM matches WHERE match_id IN ({id_list})"
            );
            if let Ok(explorer_url) = self.build_explorer_url(&sql)
                && let Ok(resp) = self
                    .get_json_with_retry::<ExplorerSaltResponse>(&explorer_url)
                    .await
            {
                for row in resp.rows {
                    if let (Some(cluster), Some(replay_salt)) = (row.cluster, row.replay_salt) {
                        found.insert(
                            row.match_id,
                            ReplayMeta {
                                match_id: row.match_id,
                                cluster,
                                replay_salt,
                            },
                        );
                    }
                }
            }
        }

        for &id in chunk {
            if found.contains_key(&id) {
                continue;
            }
            let match_url = self.build_endpoint_url(&format!("matches/{id}"))?;
            match self.get_json_with_retry::<ReplayApiRow>(&match_url).await {
                Ok(row) => {
                    if let (Some(cluster), Some(replay_salt)) = (row.cluster, row.replay_salt) {
                        found.insert(
                            id,
                            ReplayMeta {
                                match_id: row.match_id.unwrap_or(id),
                                cluster,
                                replay_salt,
                            },
                        );
                    }
                }
                Err(err @ DownloadError::RateLimited { .. }) => return Err(err),
                Err(
                    DownloadError::HttpStatus { .. }
                    | DownloadError::JsonParse { .. }
                    | DownloadError::Http(_),
                ) => {}
                Err(err) => return Err(err),
            }
        }

        Ok(chunk
            .iter()
            .filter_map(|id| found.get(id).copied())
            .collect())
    }

    fn build_endpoint_url(&self, path: &str) -> Result<Url, DownloadError> {
        let base = self.config.opendota_base_url.trim_end_matches('/');
        let full = format!("{base}/{path}");
        Url::parse(&full)
            .map_err(|e| DownloadError::InvalidConfig(format!("invalid URL '{full}': {e}")))
    }

    fn append_api_key(&self, url: &mut Url) {
        if let Some(ref key) = self.config.api_key
            && !key.is_empty()
        {
            url.query_pairs_mut().append_pair("api_key", key);
        }
    }

    fn build_public_matches_url(
        &self,
        min_rank: u8,
        less_than_match_id: Option<u64>,
    ) -> Result<Url, DownloadError> {
        let mut url = self.build_endpoint_url("publicMatches")?;
        {
            let mut pairs = url.query_pairs_mut();
            pairs.append_pair("min_rank", &min_rank.to_string());
            if let Some(cursor) = less_than_match_id {
                pairs.append_pair("less_than_match_id", &cursor.to_string());
            }
        }
        self.append_api_key(&mut url);
        Ok(url)
    }

    fn build_explorer_url(&self, sql: &str) -> Result<Url, DownloadError> {
        let mut url = self.build_endpoint_url("explorer")?;
        url.query_pairs_mut().append_pair("sql", sql);
        self.append_api_key(&mut url);
        Ok(url)
    }

    fn build_replays_url(&self, match_ids: &[u64]) -> Result<Url, DownloadError> {
        let mut url = self.build_endpoint_url("replays")?;
        {
            let mut pairs = url.query_pairs_mut();
            for &id in match_ids {
                pairs.append_pair("match_id", &id.to_string());
            }
        }
        self.append_api_key(&mut url);
        Ok(url)
    }

    async fn wait_rate_limit(&self) {
        let started = Instant::now();
        self.limiter.until_ready().await;
        let waited = started.elapsed();
        if waited >= Duration::from_millis(5) {
            self.observer
                .on_event(DownloadEvent::RateLimitWait { waited });
        }
    }

    async fn get_json_with_retry<T>(&self, url: &Url) -> Result<T, DownloadError>
    where
        T: serde::de::DeserializeOwned,
    {
        let mut attempt = 0u32;
        loop {
            self.wait_rate_limit().await;

            let resp_result = self.http.get(url.clone()).send().await;
            match resp_result {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        let proactive_pause = resp
                            .headers()
                            .get("x-rate-limit-remaining-minute")
                            .and_then(|v| v.to_str().ok())
                            .and_then(|s| s.trim().parse::<u32>().ok())
                            .and_then(|rem| {
                                if rem <= 1 {
                                    Some(Duration::from_secs(15))
                                } else if rem == 2 {
                                    Some(Duration::from_secs(5))
                                } else {
                                    None
                                }
                            });
                        let bytes = resp.bytes().await?;
                        if let Some(pause) = proactive_pause {
                            tokio::time::sleep(pause).await;
                        }
                        return serde_json::from_slice::<T>(&bytes).map_err(|source| {
                            DownloadError::JsonParse {
                                url: url.to_string(),
                                source,
                            }
                        });
                    }

                    if status == StatusCode::TOO_MANY_REQUESTS {
                        let retry_after_secs = resp
                            .headers()
                            .get(reqwest::header::RETRY_AFTER)
                            .and_then(|v| v.to_str().ok())
                            .and_then(|s| s.trim().parse::<u64>().ok());

                        if attempt >= self.config.max_retries {
                            return Err(DownloadError::RateLimited {
                                url: url.to_string(),
                                retry_after_secs,
                            });
                        }

                        let backoff = retry_after_secs
                            .map(Duration::from_secs)
                            .unwrap_or_else(|| rate_limit_backoff(attempt));
                        attempt += 1;
                        self.observer.on_event(DownloadEvent::HttpRetry {
                            url: url.to_string(),
                            attempt,
                            status: Some(status.as_u16()),
                            backoff,
                        });
                        tokio::time::sleep(backoff).await;
                        continue;
                    }

                    if status.is_server_error() && attempt < self.config.max_retries {
                        let backoff = backoff_duration(attempt);
                        attempt += 1;
                        self.observer.on_event(DownloadEvent::HttpRetry {
                            url: url.to_string(),
                            attempt,
                            status: Some(status.as_u16()),
                            backoff,
                        });
                        tokio::time::sleep(backoff).await;
                        continue;
                    }

                    let body = resp.text().await.unwrap_or_default();
                    let snippet = body.chars().take(240).collect();
                    return Err(DownloadError::HttpStatus {
                        status: status.as_u16(),
                        url: url.to_string(),
                        body_snippet: snippet,
                    });
                }
                Err(err) => {
                    if (err.is_timeout() || err.is_connect()) && attempt < self.config.max_retries
                    {
                        let backoff = backoff_duration(attempt);
                        attempt += 1;
                        self.observer.on_event(DownloadEvent::HttpRetry {
                            url: url.to_string(),
                            attempt,
                            status: None,
                            backoff,
                        });
                        tokio::time::sleep(backoff).await;
                        continue;
                    }
                    return Err(DownloadError::Http(err));
                }
            }
        }
    }
}

pub(crate) fn backoff_duration(attempt: u32) -> Duration {
    let secs = 1u64 << attempt.min(5);
    Duration::from_secs(secs)
}

pub(crate) fn rate_limit_backoff(attempt: u32) -> Duration {
    let steps = u64::from(attempt.saturating_add(1).min(4));
    Duration::from_secs(steps * 15)
}

#[derive(Debug, Deserialize)]
struct PublicMatchRow {
    #[serde(deserialize_with = "deserialize_u64_lenient")]
    match_id: u64,
    #[serde(deserialize_with = "deserialize_i64_lenient")]
    start_time: i64,
    #[serde(default, deserialize_with = "deserialize_u32_lenient")]
    duration: u32,
    #[serde(default)]
    avg_rank_tier: Option<f32>,
    #[serde(default)]
    cluster: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_hero_list")]
    radiant_team: Vec<u16>,
    #[serde(default, deserialize_with = "deserialize_hero_list")]
    dire_team: Vec<u16>,
}

#[derive(Debug, Deserialize)]
struct ExplorerResponse {
    #[serde(default)]
    rows: Vec<ProExplorerRow>,
}

#[derive(Debug, Deserialize)]
struct ProExplorerRow {
    #[serde(deserialize_with = "deserialize_u64_lenient")]
    match_id: u64,
    #[serde(deserialize_with = "deserialize_i64_lenient")]
    start_time: i64,
    #[serde(default, deserialize_with = "deserialize_u32_lenient")]
    duration: u32,
    #[serde(default, deserialize_with = "deserialize_opt_u32_lenient")]
    cluster: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_opt_u64_lenient")]
    replay_salt: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_u8_lenient")]
    player_slot: u8,
}

#[derive(Debug, Deserialize)]
struct ExplorerSaltResponse {
    #[serde(default)]
    rows: Vec<ExplorerSaltRow>,
}

#[derive(Debug, Deserialize)]
struct ExplorerSaltRow {
    #[serde(deserialize_with = "deserialize_u64_lenient")]
    match_id: u64,
    #[serde(default, deserialize_with = "deserialize_opt_u32_lenient")]
    cluster: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_opt_u64_lenient")]
    replay_salt: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ReplayApiRow {
    #[serde(default, deserialize_with = "deserialize_opt_u64_lenient")]
    match_id: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_opt_u32_lenient")]
    cluster: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_opt_u64_lenient")]
    replay_salt: Option<u64>,
}

/// Accepts both JSON integer arrays (`[74, 14, ...]`) and comma-separated strings (`"74,14,..."`).
pub(crate) fn deserialize_hero_list<'de, D>(deserializer: D) -> Result<Vec<u16>, D::Error>
where
    D: Deserializer<'de>,
{
    struct HeroListVisitor;

    impl<'de> Visitor<'de> for HeroListVisitor {
        type Value = Vec<u16>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a sequence of hero IDs, a comma-separated string, or null")
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(Vec::new())
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(Vec::new())
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            if value.trim().is_empty() {
                return Ok(Vec::new());
            }
            value
                .split(',')
                .map(|part| part.trim().parse::<u16>().map_err(de::Error::custom))
                .collect()
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(5));
            while let Some(id) = seq.next_element::<u16>()? {
                out.push(id);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_any(HeroListVisitor)
}

fn deserialize_u64_lenient<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: Deserializer<'de>,
{
    struct U64Visitor;
    impl<'de> Visitor<'de> for U64Visitor {
        type Value = u64;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("u64 or numeric string")
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> Result<u64, E> {
            Ok(v)
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> Result<u64, E> {
            u64::try_from(v).map_err(de::Error::custom)
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<u64, E> {
            v.trim().parse::<u64>().map_err(de::Error::custom)
        }
    }
    deserializer.deserialize_any(U64Visitor)
}

fn deserialize_i64_lenient<'de, D>(deserializer: D) -> Result<i64, D::Error>
where
    D: Deserializer<'de>,
{
    struct I64Visitor;
    impl<'de> Visitor<'de> for I64Visitor {
        type Value = i64;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("i64 or numeric string")
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> Result<i64, E> {
            Ok(v)
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> Result<i64, E> {
            i64::try_from(v).map_err(de::Error::custom)
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<i64, E> {
            v.trim().parse::<i64>().map_err(de::Error::custom)
        }
    }
    deserializer.deserialize_any(I64Visitor)
}

fn deserialize_u32_lenient<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    let val = deserialize_u64_lenient(deserializer)?;
    u32::try_from(val).map_err(de::Error::custom)
}

fn deserialize_u8_lenient<'de, D>(deserializer: D) -> Result<u8, D::Error>
where
    D: Deserializer<'de>,
{
    let val = deserialize_u64_lenient(deserializer)?;
    u8::try_from(val).map_err(de::Error::custom)
}

fn deserialize_opt_u64_lenient<'de, D>(deserializer: D) -> Result<Option<u64>, D::Error>
where
    D: Deserializer<'de>,
{
    struct OptU64Visitor;
    impl<'de> Visitor<'de> for OptU64Visitor {
        type Value = Option<u64>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("optional u64 or numeric string")
        }
        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
            deserialize_u64_lenient(d).map(Some)
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
            Ok(Some(v))
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
            u64::try_from(v).map(Some).map_err(de::Error::custom)
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                trimmed.parse::<u64>().map(Some).map_err(de::Error::custom)
            }
        }
    }
    deserializer.deserialize_any(OptU64Visitor)
}

fn deserialize_opt_u32_lenient<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: Deserializer<'de>,
{
    match deserialize_opt_u64_lenient(deserializer)? {
        Some(v) => u32::try_from(v).map(Some).map_err(de::Error::custom),
        None => Ok(None),
    }
}

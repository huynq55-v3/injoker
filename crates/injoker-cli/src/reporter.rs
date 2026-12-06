use injoker_downloader::{DownloadEvent, DownloadObserver};
use injoker_parser::{ParseEvent, ParseObserver};
use tracing::{debug, info, warn};

/// Binary-layer progress reporter subscribing to downloader events.
#[derive(Debug, Default)]
pub struct TracingDownloadObserver;

impl DownloadObserver for TracingDownloadObserver {
    fn on_event(&self, event: DownloadEvent) {
        match event {
            DownloadEvent::PublicPageFetched {
                page,
                raw_matches,
                matched_in_page,
                total_matched,
            } => {
                info!(
                    page,
                    raw_matches,
                    matched_in_page,
                    total_matched,
                    "fetched OpenDota publicMatches page"
                );
            }
            DownloadEvent::ProExplorerFetched {
                rows,
                total_matched,
            } => {
                info!(rows, total_matched, "fetched OpenDota Pro Explorer query");
            }
            DownloadEvent::ReplayBatchFetched {
                batch_index,
                requested,
                resolved,
            } => {
                info!(
                    batch_index,
                    requested, resolved, "resolved replay salts batch"
                );
            }
            DownloadEvent::RateLimitWait { waited } => {
                debug!(wait_ms = waited.as_millis() as u64, "rate-limiter wait");
            }
            DownloadEvent::HttpRetry {
                url,
                attempt,
                status,
                backoff,
            } => {
                warn!(
                    %url,
                    attempt,
                    status,
                    backoff_ms = backoff.as_millis() as u64,
                    "retrying transient HTTP response"
                );
            }
            DownloadEvent::StreamStarted {
                match_id,
                url,
                content_length,
            } => {
                info!(
                    match_id,
                    %url,
                    content_length,
                    "starting streaming RAM decompression"
                );
            }
            DownloadEvent::StreamProgress {
                match_id,
                compressed_bytes,
                decompressed_bytes,
            } => {
                info!(
                    match_id,
                    compressed_mib = format_args!("{:.2}", compressed_bytes as f64 / 1_048_576.0),
                    decompressed_mib = format_args!("{:.2}", decompressed_bytes as f64 / 1_048_576.0),
                    "streaming replay progress"
                );
            }
            DownloadEvent::StreamCompleted {
                match_id,
                compressed_bytes,
                decompressed_bytes,
                aborted_early,
            } => {
                info!(
                    match_id,
                    compressed_bytes,
                    decompressed_bytes,
                    aborted_early,
                    "finished streaming replay in RAM"
                );
            }
            DownloadEvent::StreamNotFound { match_id, url } => {
                warn!(match_id, %url, "replay expired or unavailable (404)");
            }
            DownloadEvent::StreamFailed { match_id, error } => {
                warn!(match_id, %error, "replay stream failed");
            }
        }
    }
}

/// Binary-layer progress reporter subscribing to Source 2 parser events.
#[derive(Debug, Default)]
pub struct TracingParseObserver;

impl ParseObserver for TracingParseObserver {
    fn on_event(&self, event: ParseEvent) {
        match event {
            ParseEvent::ReplayParseStarted { match_id } => {
                info!(match_id, "parsing Source 2 demo stream");
            }
            ParseEvent::MidLaneConfirmed {
                match_id,
                team,
                in_mid_ratio,
            } => {
                info!(
                    match_id,
                    ?team,
                    in_mid_pct = format_args!("{:.1}%", in_mid_ratio * 100.0),
                    "confirmed Invoker mid lane"
                );
            }
            ParseEvent::MidLaneRejected {
                match_id,
                in_mid_ratio,
            } => {
                warn!(
                    match_id,
                    in_mid_pct = format_args!("{:.1}%", in_mid_ratio * 100.0),
                    "rejected non-mid Invoker match (early exit)"
                );
            }
            ParseEvent::ReplayParseCompleted {
                match_id,
                ticks_sampled,
                orders_captured,
                duration_secs,
            } => {
                info!(
                    match_id,
                    ticks_sampled,
                    orders_captured,
                    duration_secs = format_args!("{:.1}", duration_secs),
                    "completed replay extraction"
                );
            }
            ParseEvent::ReplayParseFailed { match_id, error } => {
                warn!(match_id, %error, "replay parsing failed");
            }
        }
    }
}

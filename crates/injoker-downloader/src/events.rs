use std::time::Duration;

/// Structured progress events emitted by the downloader library.
///
/// The library never logs directly; binary crates implement `DownloadObserver`
/// to display progress or record metrics.
#[derive(Debug, Clone)]
pub enum DownloadEvent {
    PublicPageFetched {
        page: usize,
        raw_matches: usize,
        matched_in_page: usize,
        total_matched: usize,
    },
    ProExplorerFetched {
        rows: usize,
        total_matched: usize,
    },
    ReplayBatchFetched {
        batch_index: usize,
        requested: usize,
        resolved: usize,
    },
    RateLimitWait {
        waited: Duration,
    },
    HttpRetry {
        url: String,
        attempt: u32,
        status: Option<u16>,
        backoff: Duration,
    },
    StreamStarted {
        match_id: u64,
        url: String,
        content_length: Option<u64>,
    },
    StreamProgress {
        match_id: u64,
        compressed_bytes: u64,
        decompressed_bytes: u64,
    },
    StreamCompleted {
        match_id: u64,
        compressed_bytes: u64,
        decompressed_bytes: u64,
        aborted_early: bool,
    },
    StreamNotFound {
        match_id: u64,
        url: String,
    },
    StreamFailed {
        match_id: u64,
        error: String,
    },
}

/// Callback interface allowing binaries to observe download and streaming progress.
pub trait DownloadObserver: Send + Sync {
    fn on_event(&self, event: DownloadEvent);
}

/// Default observer that silently discards all events.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopObserver;

impl DownloadObserver for NoopObserver {
    fn on_event(&self, _event: DownloadEvent) {}
}

/// Closure-backed observer convenience wrapper.
pub struct FnObserver<F>(pub F);

impl<F> DownloadObserver for FnObserver<F>
where
    F: Fn(DownloadEvent) + Send + Sync,
{
    fn on_event(&self, event: DownloadEvent) {
        (self.0)(event);
    }
}

use thiserror::Error;

/// Errors produced by OpenDota discovery and Valve CDN streaming decompression.
#[derive(Debug, Error)]
pub enum DownloadError {
    #[error("invalid downloader configuration: {0}")]
    InvalidConfig(String),

    #[error("HTTP transport error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("unexpected HTTP status {status} for {url}: {body_snippet}")]
    HttpStatus {
        status: u16,
        url: String,
        body_snippet: String,
    },

    #[error("rate limited by {url} (retry_after_secs={retry_after_secs:?})")]
    RateLimited {
        url: String,
        retry_after_secs: Option<u64>,
    },

    #[error("replay not found on Valve CDN for match {match_id} ({url})")]
    ReplayNotFound { match_id: u64, url: String },

    #[error("failed to parse JSON response from {url}: {source}")]
    JsonParse {
        url: String,
        #[source]
        source: serde_json::Error,
    },

    #[error("bzip2 decompression error for match {match_id}: {source}")]
    Decompression {
        match_id: u64,
        #[source]
        source: std::io::Error,
    },

    #[error("decompressed replay size exceeded {limit_bytes} bytes for match {match_id}")]
    DecompressedSizeExceeded { match_id: u64, limit_bytes: u64 },

    #[error("stream consumer failed for match {match_id}: {message}")]
    ConsumerFailed { match_id: u64, message: String },

    #[error("streaming background task failed: {0}")]
    TaskJoin(String),
}

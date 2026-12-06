use std::io::{self, BufRead, BufReader, ErrorKind, Read};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bzip2::read::MultiBzDecoder;
use bytes::{Buf, Bytes};
use futures_util::StreamExt;
use injoker_core::ReplayMeta;
use reqwest::{Client, StatusCode};
use ruzstd::decoding::errors::{FrameDecoderError, ReadFrameHeaderError};
use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
use tokio::sync::mpsc;

use crate::config::DownloaderConfig;
use crate::error::DownloadError;
use crate::events::{DownloadEvent, DownloadObserver, NoopObserver};
use crate::opendota::backoff_duration;

const PROGRESS_REPORT_STEP_BYTES: u64 = 5 * 1024 * 1024;
const CHANNEL_CAPACITY: usize = 32;

/// Outcome of streaming and processing a replay directly in RAM.
#[derive(Debug)]
pub struct StreamOutcome<T> {
    pub meta: ReplayMeta,
    pub value: T,
    pub compressed_bytes: u64,
    pub decompressed_bytes: u64,
    pub aborted_early: bool,
}

/// Complete uncompressed `.dem` payload held ephemerally in RAM.
#[derive(Debug)]
pub struct InMemoryReplay {
    pub meta: ReplayMeta,
    pub bytes: Vec<u8>,
    pub compressed_bytes: u64,
}

/// Synchronous `std::io::Read` adapter fed by async HTTP byte chunks over a bounded channel.
pub(crate) struct ChannelReader {
    rx: mpsc::Receiver<Result<Bytes, io::Error>>,
    current: Bytes,
    eof: bool,
}

impl ChannelReader {
    pub(crate) fn new(rx: mpsc::Receiver<Result<Bytes, io::Error>>) -> Self {
        Self {
            rx,
            current: Bytes::new(),
            eof: false,
        }
    }
}

impl Read for ChannelReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        loop {
            if self.current.has_remaining() {
                let to_copy = buf.len().min(self.current.remaining());
                self.current.copy_to_slice(&mut buf[..to_copy]);
                return Ok(to_copy);
            }

            if self.eof {
                return Ok(0);
            }

            match self.rx.blocking_recv() {
                Some(Ok(chunk)) => {
                    self.current = chunk;
                }
                Some(Err(err)) => {
                    self.eof = true;
                    return Err(err);
                }
                None => {
                    self.eof = true;
                    return Ok(0);
                }
            }
        }
    }
}

/// Wraps a reader to count exact decompressed bytes and prevent bzip2-bomb OOMs.
pub(crate) struct LimitedReader<R> {
    inner: R,
    limit: u64,
    bytes_read: Arc<AtomicU64>,
    exceeded: Arc<AtomicBool>,
}

impl<R> LimitedReader<R> {
    pub(crate) fn new(
        inner: R,
        limit: u64,
        bytes_read: Arc<AtomicU64>,
        exceeded: Arc<AtomicBool>,
    ) -> Self {
        Self {
            inner,
            limit,
            bytes_read,
            exceeded,
        }
    }
}

impl<R: Read> Read for LimitedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        let current = self.bytes_read.load(Ordering::Relaxed);
        if current >= self.limit {
            let mut probe = [0u8; 1];
            match self.inner.read(&mut probe)? {
                0 => return Ok(0),
                _ => {
                    self.exceeded.store(true, Ordering::Relaxed);
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "decompressed stream exceeded configured size limit",
                    ));
                }
            }
        }

        let allowed = usize::try_from(self.limit - current).unwrap_or(usize::MAX);
        let max_len = buf.len().min(allowed);
        let read_n = self.inner.read(&mut buf[..max_len])?;
        self.bytes_read.fetch_add(read_n as u64, Ordering::Relaxed);
        Ok(read_n)
    }
}

/// Replays an already-sniffed 0..=4-byte header prefix before reading from `inner`.
struct PrefixedReader<R> {
    prefix: [u8; 4],
    pos: usize,
    len: usize,
    inner: R,
}

impl<R> PrefixedReader<R> {
    fn new(prefix: [u8; 4], len: usize, inner: R) -> Self {
        Self {
            prefix,
            pos: 0,
            len: len.min(4),
            inner,
        }
    }
}

impl<R: Read> Read for PrefixedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.pos < self.len {
            let n = buf.len().min(self.len - self.pos);
            buf[..n].copy_from_slice(&self.prefix[self.pos..self.pos + n]);
            self.pos += n;
            return Ok(n);
        }
        self.inner.read(buf)
    }
}

/// Streaming Zstandard reader supporting single-frame, multi-frame concatenated, and skippable archives.
struct MultiFrameZstdReader<R> {
    source: R,
    decoder: FrameDecoder,
    frame_active: bool,
    eof: bool,
}

impl<R: Read> MultiFrameZstdReader<R> {
    fn new(source: R) -> Self {
        Self {
            source,
            decoder: FrameDecoder::new(),
            frame_active: false,
            eof: false,
        }
    }
}

impl<R: Read> Read for MultiFrameZstdReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.eof {
            return Ok(0);
        }

        loop {
            if !self.frame_active {
                let mut first = [0u8; 1];
                let n = loop {
                    match self.source.read(&mut first) {
                        Ok(n) => break n,
                        Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                };
                if n == 0 {
                    self.eof = true;
                    return Ok(0);
                }

                let mut chained = Read::chain(first.as_slice(), &mut self.source);
                match self.decoder.reset(&mut chained) {
                    Ok(()) => {
                        self.frame_active = true;
                    }
                    Err(FrameDecoderError::ReadFrameHeaderError(
                        ReadFrameHeaderError::SkipFrame { length, .. },
                    )) => {
                        io::copy(&mut self.source.by_ref().take(u64::from(length)), &mut io::sink())?;
                        continue;
                    }
                    Err(e) => {
                        return Err(io::Error::new(ErrorKind::InvalidData, e));
                    }
                }
            }

            while self.decoder.can_collect() < buf.len() && !self.decoder.is_finished() {
                let needed = buf.len() - self.decoder.can_collect();
                self.decoder
                    .decode_blocks(&mut self.source, BlockDecodingStrategy::UptoBytes(needed))
                    .map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
            }

            if self.decoder.can_collect() > 0 {
                return self.decoder.read(buf);
            }

            if self.decoder.is_finished() {
                self.frame_active = false;
            }
        }
    }
}

enum DecompressState<R: Read> {
    Uninitialized(Option<R>),
    Zstd(MultiFrameZstdReader<PrefixedReader<R>>),
    Bzip2(MultiBzDecoder<PrefixedReader<R>>),
    Raw(PrefixedReader<R>),
    Eof,
}

/// Auto-detects Zstd, BZip2, or raw `PBDEMS2` streams lazily on the first read.
struct AutoDecompressReader<R: Read> {
    state: DecompressState<R>,
}

impl<R: Read> AutoDecompressReader<R> {
    fn new(inner: R) -> Self {
        Self {
            state: DecompressState::Uninitialized(Some(inner)),
        }
    }

    fn init_from_magic(&mut self) -> io::Result<()> {
        let DecompressState::Uninitialized(slot) = &mut self.state else {
            return Ok(());
        };
        let mut source = slot.take().expect("uninitialized state must contain reader");
        let mut hdr = [0u8; 4];
        let mut len = 0usize;
        while len < 4 {
            match source.read(&mut hdr[len..]) {
                Ok(0) => break,
                Ok(n) => len += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }

        if len == 0 {
            self.state = DecompressState::Eof;
            return Ok(());
        }

        let prefixed = PrefixedReader::new(hdr, len, source);
        let magic_le = if len == 4 {
            Some(u32::from_le_bytes(hdr))
        } else {
            None
        };

        if hdr[..len] == [0x28, 0xB5, 0x2F, 0xFD]
            || magic_le.is_some_and(|m| (0x184D_2A50..=0x184D_2A5F).contains(&m))
        {
            self.state = DecompressState::Zstd(MultiFrameZstdReader::new(prefixed));
            Ok(())
        } else if len >= 3 && &hdr[..3] == b"BZh" {
            self.state = DecompressState::Bzip2(MultiBzDecoder::new(prefixed));
            Ok(())
        } else if len == 4 && &hdr == b"PBDE" {
            self.state = DecompressState::Raw(prefixed);
            Ok(())
        } else {
            Err(io::Error::new(
                ErrorKind::InvalidData,
                "unrecognized replay compression header (expected zstd, bzip2, or PBDEMS2)",
            ))
        }
    }
}

impl<R: Read> Read for AutoDecompressReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if matches!(self.state, DecompressState::Uninitialized(_)) {
            self.init_from_magic()?;
        }
        match &mut self.state {
            DecompressState::Uninitialized(_) => unreachable!(),
            DecompressState::Zstd(r) => r.read(buf),
            DecompressState::Bzip2(r) => r.read(buf),
            DecompressState::Raw(r) => r.read(buf),
            DecompressState::Eof => Ok(0),
        }
    }
}

/// Streaming decompressed `.dem` reader implementing `std::io::Read` and `std::io::BufRead`.
///
/// Can be passed directly into `source2_demo::Parser::from_reader(...)` without touching disk.
pub struct ReplayStreamReader {
    match_id: u64,
    inner: BufReader<LimitedReader<AutoDecompressReader<ChannelReader>>>,
    decompressed_counter: Arc<AtomicU64>,
}

impl ReplayStreamReader {
    pub(crate) fn new(
        match_id: u64,
        rx: mpsc::Receiver<Result<Bytes, io::Error>>,
        max_decompressed_bytes: u64,
        decompressed_counter: Arc<AtomicU64>,
        exceeded_flag: Arc<AtomicBool>,
    ) -> Self {
        let channel_reader = ChannelReader::new(rx);
        let decoder = AutoDecompressReader::new(channel_reader);
        let limited = LimitedReader::new(
            decoder,
            max_decompressed_bytes,
            Arc::clone(&decompressed_counter),
            exceeded_flag,
        );
        Self {
            match_id,
            inner: BufReader::with_capacity(64 * 1024, limited),
            decompressed_counter,
        }
    }

    pub fn match_id(&self) -> u64 {
        self.match_id
    }

    pub fn decompressed_bytes(&self) -> u64 {
        self.decompressed_counter.load(Ordering::Relaxed)
    }
}

impl Read for ReplayStreamReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

impl BufRead for ReplayStreamReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        self.inner.fill_buf()
    }

    fn consume(&mut self, amt: usize) {
        self.inner.consume(amt);
    }
}

enum ConsumerOutcome<T, E> {
    Ok(T),
    SizeExceeded,
    User(E),
}

/// Streams `.dem.bz2` files from Valve CDN, decompresses via `MultiBzDecoder` directly in RAM,
/// and pipes uncompressed bytes straight to a parser callback with zero disk writes.
pub struct ReplayDownloader {
    http: Client,
    config: DownloaderConfig,
    observer: Arc<dyn DownloadObserver>,
}

impl ReplayDownloader {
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
            .connect_timeout(config.request_timeout)
            .build()?;

        Ok(Self {
            http,
            config,
            observer,
        })
    }

    /// Formats the Valve CDN download URL from `ReplayMeta`.
    pub fn replay_url(&self, meta: &ReplayMeta) -> String {
        self.config
            .valve_cdn_template
            .replace("{cluster}", &meta.cluster.to_string())
            .replace("{match_id}", &meta.match_id.to_string())
            .replace("{replay_salt}", &meta.replay_salt.to_string())
    }

    /// Streams `.dem.bz2` -> RAM bzip2 decoder -> synchronous `consumer(&mut ReplayStreamReader)`.
    ///
    /// If `consumer` returns early (e.g., non-mid Invoker match detected within first 3 minutes),
    /// dropping `ReplayStreamReader` immediately closes the channel and aborts the HTTP stream.
    pub async fn stream_and_process<T, E, F>(
        &self,
        meta: &ReplayMeta,
        consumer: F,
    ) -> Result<StreamOutcome<T>, DownloadError>
    where
        F: FnOnce(&mut ReplayStreamReader) -> Result<T, E> + Send + 'static,
        T: Send + 'static,
        E: std::fmt::Display + Send + 'static,
    {
        let url = self.replay_url(meta);
        let response = self.open_replay_stream(meta.match_id, &url).await?;
        let content_length = response.content_length();

        self.observer.on_event(DownloadEvent::StreamStarted {
            match_id: meta.match_id,
            url: url.clone(),
            content_length,
        });

        let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(CHANNEL_CAPACITY);
        let decompressed_counter = Arc::new(AtomicU64::new(0));
        let exceeded_flag = Arc::new(AtomicBool::new(false));
        let max_bytes = self.config.max_decompressed_bytes;
        let match_id = meta.match_id;
        let counter_for_blocking = Arc::clone(&decompressed_counter);
        let exceeded_for_blocking = Arc::clone(&exceeded_flag);

        let blocking_handle = tokio::task::spawn_blocking(move || {
            let mut reader = ReplayStreamReader::new(
                match_id,
                rx,
                max_bytes,
                counter_for_blocking,
                Arc::clone(&exceeded_for_blocking),
            );
            match consumer(&mut reader) {
                Ok(val) => ConsumerOutcome::Ok(val),
                Err(err) => {
                    if exceeded_for_blocking.load(Ordering::Relaxed) {
                        ConsumerOutcome::SizeExceeded
                    } else {
                        ConsumerOutcome::User(err)
                    }
                }
            }
        });

        let compressed_counter = Arc::new(AtomicU64::new(0));
        let producer_result = self
            .pump_response_chunks(
                meta.match_id,
                response,
                tx,
                Arc::clone(&compressed_counter),
                Arc::clone(&decompressed_counter),
            )
            .await;

        let consumer_outcome = blocking_handle
            .await
            .map_err(|e| DownloadError::TaskJoin(e.to_string()))?;

        let compressed_bytes = compressed_counter.load(Ordering::Relaxed);
        let decompressed_bytes = decompressed_counter.load(Ordering::Relaxed);

        match producer_result {
            Ok(aborted_early) => match consumer_outcome {
                ConsumerOutcome::Ok(value) => {
                    self.observer.on_event(DownloadEvent::StreamCompleted {
                        match_id: meta.match_id,
                        compressed_bytes,
                        decompressed_bytes,
                        aborted_early,
                    });
                    Ok(StreamOutcome {
                        meta: *meta,
                        value,
                        compressed_bytes,
                        decompressed_bytes,
                        aborted_early,
                    })
                }
                ConsumerOutcome::SizeExceeded => {
                    let err = DownloadError::DecompressedSizeExceeded {
                        match_id: meta.match_id,
                        limit_bytes: max_bytes,
                    };
                    self.observer.on_event(DownloadEvent::StreamFailed {
                        match_id: meta.match_id,
                        error: err.to_string(),
                    });
                    Err(err)
                }
                ConsumerOutcome::User(user_err) => {
                    let msg = user_err.to_string();
                    self.observer.on_event(DownloadEvent::StreamFailed {
                        match_id: meta.match_id,
                        error: msg.clone(),
                    });
                    Err(DownloadError::ConsumerFailed {
                        match_id: meta.match_id,
                        message: msg,
                    })
                }
            },
            Err(stream_err) => {
                self.observer.on_event(DownloadEvent::StreamFailed {
                    match_id: meta.match_id,
                    error: stream_err.to_string(),
                });
                Err(stream_err)
            }
        }
    }

    /// Streams and decompresses an entire replay into RAM as an `InMemoryReplay`.
    ///
    /// Prefer `stream_and_process` with a streaming parser whenever possible to keep peak
    /// RAM proportional to parser state rather than the full uncompressed `.dem` buffer.
    pub async fn download_to_memory(
        &self,
        meta: &ReplayMeta,
    ) -> Result<InMemoryReplay, DownloadError> {
        let outcome = self
            .stream_and_process(meta, move |reader| -> Result<Vec<u8>, io::Error> {
                let mut buf = Vec::new();
                reader.read_to_end(&mut buf)?;
                Ok(buf)
            })
            .await?;

        Ok(InMemoryReplay {
            meta: outcome.meta,
            bytes: outcome.value,
            compressed_bytes: outcome.compressed_bytes,
        })
    }

    /// Streams a batch of replays concurrently bounded by `config.max_concurrent_downloads`.
    pub async fn process_batch_concurrent<T, E, F>(
        &self,
        metas: &[ReplayMeta],
        make_consumer: F,
    ) -> Vec<Result<StreamOutcome<T>, DownloadError>>
    where
        F: Fn(&ReplayMeta) -> Box<dyn FnOnce(&mut ReplayStreamReader) -> Result<T, E> + Send>,
        T: Send + 'static,
        E: std::fmt::Display + Send + 'static,
    {
        let concurrency = self.config.max_concurrent_downloads;
        futures_util::stream::iter(metas.iter().copied())
            .map(|meta| {
                let consumer = make_consumer(&meta);
                async move { self.stream_and_process(&meta, consumer).await }
            })
            .buffer_unordered(concurrency)
            .collect()
            .await
    }

    async fn open_replay_stream(
        &self,
        match_id: u64,
        url: &str,
    ) -> Result<reqwest::Response, DownloadError> {
        let mut attempt = 0u32;
        loop {
            match self.http.get(url).send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        return Ok(resp);
                    }

                    if status == StatusCode::NOT_FOUND || status == StatusCode::GONE {
                        self.observer.on_event(DownloadEvent::StreamNotFound {
                            match_id,
                            url: url.to_owned(),
                        });
                        return Err(DownloadError::ReplayNotFound {
                            match_id,
                            url: url.to_owned(),
                        });
                    }

                    if (status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error())
                        && attempt < self.config.max_retries
                    {
                        let backoff = backoff_duration(attempt);
                        attempt += 1;
                        self.observer.on_event(DownloadEvent::HttpRetry {
                            url: url.to_owned(),
                            attempt,
                            status: Some(status.as_u16()),
                            backoff,
                        });
                        tokio::time::sleep(backoff).await;
                        continue;
                    }

                    let body = resp.text().await.unwrap_or_default();
                    return Err(DownloadError::HttpStatus {
                        status: status.as_u16(),
                        url: url.to_owned(),
                        body_snippet: body.chars().take(240).collect(),
                    });
                }
                Err(err) => {
                    if (err.is_timeout() || err.is_connect()) && attempt < self.config.max_retries
                    {
                        let backoff = backoff_duration(attempt);
                        attempt += 1;
                        self.observer.on_event(DownloadEvent::HttpRetry {
                            url: url.to_owned(),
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

    async fn pump_response_chunks(
        &self,
        match_id: u64,
        response: reqwest::Response,
        tx: mpsc::Sender<Result<Bytes, io::Error>>,
        compressed_counter: Arc<AtomicU64>,
        decompressed_counter: Arc<AtomicU64>,
    ) -> Result<bool, DownloadError> {
        let download_timeout = self.config.download_timeout;
        let observer = Arc::clone(&self.observer);

        let pump = async move {
            let mut stream = response.bytes_stream();
            let mut next_report = PROGRESS_REPORT_STEP_BYTES;

            loop {
                tokio::select! {
                    biased;
                    _ = tx.closed() => {
                        return Ok(true);
                    }
                    maybe_item = stream.next() => {
                        match maybe_item {
                            Some(Ok(chunk)) => {
                                let total_comp = compressed_counter
                                    .fetch_add(chunk.len() as u64, Ordering::Relaxed)
                                    + chunk.len() as u64;

                                if total_comp >= next_report {
                                    let decomp = decompressed_counter.load(Ordering::Relaxed);
                                    observer.on_event(DownloadEvent::StreamProgress {
                                        match_id,
                                        compressed_bytes: total_comp,
                                        decompressed_bytes: decomp,
                                    });
                                    while next_report <= total_comp {
                                        next_report += PROGRESS_REPORT_STEP_BYTES;
                                    }
                                }

                                if tx.send(Ok(chunk)).await.is_err() {
                                    return Ok(true);
                                }
                            }
                            Some(Err(err)) => {
                                let msg = err.to_string();
                                let _ = tx.send(Err(io::Error::other(msg))).await;
                                return Err(DownloadError::Http(err));
                            }
                            None => {
                                return Ok(false);
                            }
                        }
                    }
                }
            }
        };

        tokio::time::timeout(download_timeout, pump)
            .await
            .map_err(|_| {
                DownloadError::TaskJoin(format!(
                    "download stream timed out after {:?} for match {match_id}",
                    download_timeout
                ))
            })?
    }
}

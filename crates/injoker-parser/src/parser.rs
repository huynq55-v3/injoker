use std::fs::File;
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Seek};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use bzip2::read::MultiBzDecoder;
use injoker_core::{DEM_MAGIC, PrivilegedTickTruth, RawUnitOrder, ReplayMeta, Team, TickState};
use rayon::prelude::*;
use ruzstd::decoding::errors::{FrameDecoderError, ReadFrameHeaderError};
use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
use source2_demo::error::ParserError;
use source2_demo::prelude::*;
use thiserror::Error;

use crate::config::ParserConfig;
use crate::events::{NoopParseObserver, ParseEvent, ParseObserver};
use crate::observer::{EarlyStop, InvokerDemoObserver};

const PARSER_STACK_SIZE_BYTES: usize = 8 * 1024 * 1024;

fn parser_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .stack_size(PARSER_STACK_SIZE_BYTES)
            .build()
            .unwrap_or_else(|_| {
                rayon::ThreadPoolBuilder::new()
                    .build()
                    .expect("default rayon thread pool must initialize")
            })
    })
}

fn validate_demo_slice(bytes: &[u8]) -> Result<(), ParseError> {
    if bytes.len() < 16 {
        return Err(ParseError::DemoFormat(
            "demo buffer shorter than 16-byte Source 2 header".to_owned(),
        ));
    }
    if &bytes[..8] != DEM_MAGIC {
        return Err(ParseError::DemoFormat(
            "invalid Source 2 demo magic (expected PBDEMS2\\0)".to_owned(),
        ));
    }
    let info_offset = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if info_offset < 16 || info_offset >= bytes.len() {
        return Err(ParseError::DemoFormat(format!(
            "invalid CDemoFileInfo offset {info_offset} for demo length {}",
            bytes.len()
        )));
    }
    Ok(())
}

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

                let mut chained = first.as_slice().chain(&mut self.source);
                match self.decoder.reset(&mut chained) {
                    Ok(()) => {
                        self.frame_active = true;
                    }
                    Err(FrameDecoderError::ReadFrameHeaderError(
                        ReadFrameHeaderError::SkipFrame { length, .. },
                    )) => {
                        io::copy(
                            &mut self.source.by_ref().take(u64::from(length)),
                            &mut io::sink(),
                        )?;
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

/// Early-exit decision after inspecting the first 3 minutes (`MID_LANE_FILTER_DURATION_SECS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MidLaneFilterResult {
    ConfirmedMid(Team),
    NotMidLane,
}

/// Extracted Fog-of-War-filtered ticks, offline reward ground truth, and Invoker orders.
#[derive(Debug, Clone)]
pub struct ParsedReplay {
    pub meta: ReplayMeta,
    pub invoker_team: Team,
    pub match_winner: Option<Team>,
    pub ticks: Vec<TickState>,
    /// Offline-only ground truth aligned with `ticks` for Reward/RTG shaping.
    pub privileged_truth: Vec<PrivilegedTickTruth>,
    pub raw_orders: Vec<RawUnitOrder>,
}

/// Errors produced while parsing Source 2 demo streams.
#[derive(Debug, Error)]
pub enum ParseError {
    #[error("replay {match_id} skipped: Invoker did not lane mid in the first 3 minutes")]
    NotMidLane { match_id: u64 },

    #[error("invoker hero entity not found in replay {match_id}")]
    InvokerNotFound { match_id: u64 },

    #[error("demo stream exceeded safety cap of {limit_bytes} bytes for match {match_id}")]
    StreamTooLarge { match_id: u64, limit_bytes: u64 },

    #[error("demo stream I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("source2 demo parse error: {0}")]
    DemoFormat(String),
}

/// Streaming parser interface accepting any `std::io::Read` (such as `ReplayStreamReader`).
pub trait ReplayParser: Send + Sync {
    fn parse_stream<R: Read>(
        &self,
        meta: ReplayMeta,
        reader: R,
    ) -> Result<ParsedReplay, ParseError>;
}

/// High-throughput Source 2 replay parser powered by `source2-demo` and `rayon`.
#[derive(Clone)]
pub struct Source2ReplayParser {
    config: ParserConfig,
    observer: Arc<dyn ParseObserver>,
}

impl Default for Source2ReplayParser {
    fn default() -> Self {
        Self::new(ParserConfig::default())
    }
}

impl Source2ReplayParser {
    pub fn new(config: ParserConfig) -> Self {
        Self {
            config,
            observer: Arc::new(NoopParseObserver),
        }
    }

    pub fn with_observer(config: ParserConfig, observer: Arc<dyn ParseObserver>) -> Self {
        Self { config, observer }
    }

    pub fn config(&self) -> ParserConfig {
        self.config
    }

    /// Parses an uncompressed `.dem` byte slice held in RAM.
    pub fn parse_bytes(&self, meta: ReplayMeta, bytes: &[u8]) -> Result<ParsedReplay, ParseError> {
        self.observer.on_event(ParseEvent::ReplayParseStarted {
            match_id: meta.match_id,
        });

        if let Err(err) = validate_demo_slice(bytes) {
            self.observer.on_event(ParseEvent::ReplayParseFailed {
                match_id: meta.match_id,
                error: err.to_string(),
            });
            return Err(err);
        }

        parser_pool().install(|| {
            let mut parser = Parser::from_slice(bytes).map_err(|err| {
                let msg = err.to_string();
                self.observer.on_event(ParseEvent::ReplayParseFailed {
                    match_id: meta.match_id,
                    error: msg.clone(),
                });
                ParseError::DemoFormat(msg)
            })?;

            let obs_handle = parser.add_observer(InvokerDemoObserver::new(
                meta,
                self.config,
                Arc::clone(&self.observer),
            ));

            let run_res = parser.run_to_end();
            let replay_info_winner = parser
                .replay_info()
                .game_info
                .as_ref()
                .and_then(|g| g.dota.as_ref())
                .and_then(|d| d.game_winner);
            drop(parser);

            let demo_obs = std::rc::Rc::try_unwrap(obs_handle)
                .map_err(|_| ParseError::DemoFormat("failed to reclaim parser observer".into()))?
                .into_inner();
            let mut output = demo_obs.into_output();
            if output.match_winner.is_none() {
                output.match_winner = match replay_info_winner {
                    Some(2) => Some(Team::Radiant),
                    Some(3) => Some(Team::Dire),
                    _ => None,
                };
            }

            self.finalize_output(meta, run_res, output)
        })
    }

    /// Parses a seekable uncompressed `.dem` reader (such as `std::fs::File`).
    pub fn parse_seekable<S: Read + Seek + Send>(
        &self,
        meta: ReplayMeta,
        reader: S,
    ) -> Result<ParsedReplay, ParseError> {
        self.observer.on_event(ParseEvent::ReplayParseStarted {
            match_id: meta.match_id,
        });

        parser_pool().install(move || {
            let mut parser = Parser::from_reader(reader).map_err(|err| {
                let msg = err.to_string();
                self.observer.on_event(ParseEvent::ReplayParseFailed {
                    match_id: meta.match_id,
                    error: msg.clone(),
                });
                ParseError::DemoFormat(msg)
            })?;

            let obs_handle = parser.add_observer(InvokerDemoObserver::new(
                meta,
                self.config,
                Arc::clone(&self.observer),
            ));

            let run_res = parser.run_to_end();
            let replay_info_winner = parser
                .replay_info()
                .game_info
                .as_ref()
                .and_then(|g| g.dota.as_ref())
                .and_then(|d| d.game_winner);
            drop(parser);

            let demo_obs = std::rc::Rc::try_unwrap(obs_handle)
                .map_err(|_| ParseError::DemoFormat("failed to reclaim parser observer".into()))?
                .into_inner();
            let mut output = demo_obs.into_output();
            if output.match_winner.is_none() {
                output.match_winner = match replay_info_winner {
                    Some(2) => Some(Team::Radiant),
                    Some(3) => Some(Team::Dire),
                    _ => None,
                };
            }

            self.finalize_output(meta, run_res, output)
        })
    }

    /// Parses multiple in-memory `.dem` buffers concurrently across the `rayon` thread pool.
    pub fn parse_batch_parallel(
        &self,
        inputs: Vec<(ReplayMeta, Vec<u8>)>,
    ) -> Vec<(u64, Result<ParsedReplay, ParseError>)> {
        parser_pool().install(|| {
            inputs
                .into_par_iter()
                .map(|(meta, bytes)| {
                    let res = self.parse_bytes(meta, &bytes);
                    drop(bytes);
                    (meta.match_id, res)
                })
                .collect()
        })
    }

    /// Parses multiple local `.dem` or `.dem.bz2` files concurrently via `rayon`.
    pub fn parse_files_parallel(
        &self,
        files: &[(ReplayMeta, PathBuf)],
    ) -> Vec<(u64, Result<ParsedReplay, ParseError>)> {
        parser_pool().install(|| {
            files
                .par_iter()
                .map(|(meta, path)| {
                    let res = self.parse_file(*meta, path);
                    (meta.match_id, res)
                })
                .collect()
        })
    }

    /// Parses a single local `.dem`, `.dem.bz2` (BZip2 or Zstd), or `.dem.zst` file in RAM without disk temp files.
    pub fn parse_file(
        &self,
        meta: ReplayMeta,
        path: &std::path::Path,
    ) -> Result<ParsedReplay, ParseError> {
        let file = File::open(path)?;
        let mut buf_reader = BufReader::new(file);
        let magic = buf_reader.fill_buf()?;

        if magic.len() >= 4 && magic[..4] == [0x28, 0xB5, 0x2F, 0xFD] {
            self.parse_stream(meta, MultiFrameZstdReader::new(buf_reader))
        } else if magic.len() >= 3 && &magic[..3] == b"BZh" {
            self.parse_stream(meta, MultiBzDecoder::new(buf_reader))
        } else {
            self.parse_seekable(meta, buf_reader)
        }
    }

    fn finalize_output(
        &self,
        meta: ReplayMeta,
        run_res: Result<(), ParserError>,
        output: crate::observer::ObserverOutput,
    ) -> Result<ParsedReplay, ParseError> {
        match run_res {
            Ok(()) => {}
            Err(ParserError::ObserverError(err)) => {
                if let Some(early) = err.downcast_ref::<EarlyStop>() {
                    match early {
                        EarlyStop::NotMidLane { ratio } => {
                            self.observer.on_event(ParseEvent::MidLaneRejected {
                                match_id: meta.match_id,
                                in_mid_ratio: *ratio,
                            });
                            return Err(ParseError::NotMidLane {
                                match_id: meta.match_id,
                            });
                        }
                        EarlyStop::ScopeTimeLimit => {}
                    }
                } else {
                    let msg = err.to_string();
                    self.observer.on_event(ParseEvent::ReplayParseFailed {
                        match_id: meta.match_id,
                        error: msg.clone(),
                    });
                    return Err(ParseError::DemoFormat(msg));
                }
            }
            Err(other) => {
                let msg = other.to_string();
                self.observer.on_event(ParseEvent::ReplayParseFailed {
                    match_id: meta.match_id,
                    error: msg.clone(),
                });
                return Err(ParseError::DemoFormat(msg));
            }
        }

        let Some(invoker_team) = output.invoker_team else {
            let err = ParseError::InvokerNotFound {
                match_id: meta.match_id,
            };
            self.observer.on_event(ParseEvent::ReplayParseFailed {
                match_id: meta.match_id,
                error: err.to_string(),
            });
            return Err(err);
        };

        let duration_secs = output
            .ticks
            .last()
            .map(|t| t.game_time_sec)
            .unwrap_or(0.0);

        self.observer.on_event(ParseEvent::ReplayParseCompleted {
            match_id: meta.match_id,
            ticks_sampled: output.ticks.len(),
            orders_captured: output.raw_orders.len(),
            duration_secs,
        });

        Ok(ParsedReplay {
            meta,
            invoker_team,
            match_winner: output.match_winner,
            ticks: output.ticks,
            privileged_truth: output.privileged_truth,
            raw_orders: output.raw_orders,
        })
    }
}

impl ReplayParser for Source2ReplayParser {
    fn parse_stream<R: Read>(
        &self,
        meta: ReplayMeta,
        reader: R,
    ) -> Result<ParsedReplay, ParseError> {
        let cap = self.config.max_demo_bytes;
        let mut limited = reader.take(cap + 1);
        let mut buf = Vec::new();
        limited.read_to_end(&mut buf)?;
        if (buf.len() as u64) > cap {
            return Err(ParseError::StreamTooLarge {
                match_id: meta.match_id,
                limit_bytes: cap,
            });
        }
        let result = self.parse_bytes(meta, &buf);
        drop(buf);
        result
    }
}

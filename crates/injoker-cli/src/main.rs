mod cli;
mod reporter;
mod sanity;

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::Parser;
use injoker_core::{DEM_MAGIC, HERO_ID_INVOKER, ReplayMeta};
use injoker_downloader::{
    DownloaderConfig, MatchQuery, MatchSource, OpenDotaClient, ReplayDownloader,
};
use injoker_exporter::{
    ArrowParquetExporter, ExportConfig, ParquetCompression, ParquetExporter, export_episode_to_file,
    inspect_parquet_detailed, inspect_parquet_file,
};
use injoker_normalizer::{EpisodeNormalizer, NormalizedEpisode, StandardEpisodeNormalizer};
use injoker_parser::{
    MatchScope, ParseError, ParsedReplay, ParserConfig, SamplingMode, Source2ReplayParser,
};
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use crate::cli::{
    Cli, Commands, CompressionArg, DiscoverArgs, ExportStreamArgs, FetchSaltsArgs,
    InspectParquetArgs, ParseFileArgs, ParseStreamArgs, ParserOptionsArgs, SamplingArg, ScopeArg,
    SourceKind, StreamCheckArgs, StreamSourceArgs,
};
use crate::reporter::{TracingDownloadObserver, TracingParseObserver};

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    init_tracing(cli.verbose);

    let dl_observer = Arc::new(TracingDownloadObserver);
    let parse_observer = Arc::new(TracingParseObserver);

    match cli.command {
        Commands::Discover(args) => run_discover(cli.api_key, args, dl_observer).await,
        Commands::FetchSalts(args) => run_fetch_salts(cli.api_key, args, dl_observer).await,
        Commands::StreamCheck(args) => run_stream_check(cli.api_key, args, dl_observer).await,
        Commands::ParseFile(args) => run_parse_file(args, parse_observer),
        Commands::ParseStream(args) => {
            run_parse_stream(cli.api_key, args, dl_observer, parse_observer).await
        }
        Commands::ExportStream(args) => {
            run_export_stream(cli.api_key, args, dl_observer, parse_observer).await
        }
        Commands::InspectParquet(args) => run_inspect_parquet(args),
    }
}

fn init_tracing(verbose: bool) {
    let default_level = if verbose { "debug" } else { "info" };
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level));

    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();
}

fn build_downloader_config(api_key: Option<String>, batch_size: usize) -> DownloaderConfig {
    DownloaderConfig {
        api_key,
        replay_batch_size: batch_size,
        ..DownloaderConfig::default()
    }
}

fn build_parser_config(opts: &ParserOptionsArgs) -> ParserConfig {
    let scope = match opts.scope {
        ScopeArg::Full5v5 => MatchScope::FullGame5v5 {
            interaction_radius: opts.interaction_radius,
        },
        ScopeArg::Mid1v1 => MatchScope::Mid1v1 {
            max_game_time_secs: opts.mid_max_secs,
        },
    };
    let sampling = match opts.sampling {
        SamplingArg::Event => SamplingMode::EventDriven {
            idle_hz: opts.idle_hz,
        },
        SamplingArg::Fixed => SamplingMode::FixedTickRate {
            tick_stride: opts.tick_stride,
        },
    };
    ParserConfig {
        scope,
        sampling,
        filter_mid_first_3_min: !opts.no_mid_filter,
        ..ParserConfig::default()
    }
}

fn to_match_source(
    source: SourceKind,
    min_rank: u8,
    max_pages: usize,
    limit: usize,
    all_lanes: bool,
) -> MatchSource {
    match source {
        SourceKind::Public => MatchSource::PublicMatches {
            min_rank,
            max_pages,
        },
        SourceKind::Pro => MatchSource::ProExplorer {
            limit,
            mid_only: !all_lanes,
        },
    }
}

struct TargetLookup {
    match_id: Option<u64>,
    cluster: Option<u32>,
    salt: Option<u64>,
    source: SourceKind,
    min_rank: u8,
    limit: usize,
    max_age_days: u32,
    max_pages: usize,
    min_duration_secs: u32,
    all_lanes: bool,
}

impl From<StreamSourceArgs> for TargetLookup {
    fn from(stream: StreamSourceArgs) -> Self {
        Self {
            match_id: stream.match_id,
            cluster: stream.cluster,
            salt: stream.salt,
            source: stream.source,
            min_rank: stream.min_rank,
            limit: stream.limit,
            max_age_days: stream.max_age_days,
            max_pages: stream.max_pages,
            min_duration_secs: stream.min_duration_secs,
            all_lanes: stream.all_lanes,
        }
    }
}

fn to_parquet_compression(arg: CompressionArg) -> ParquetCompression {
    match arg {
        CompressionArg::Snappy => ParquetCompression::Snappy,
        CompressionArg::Gzip => ParquetCompression::Gzip,
        CompressionArg::Uncompressed => ParquetCompression::Uncompressed,
    }
}

enum ReplayCandidate {
    Ready(ReplayMeta),
    PendingSalt(u64),
}

async fn discover_target_candidates(
    client: &OpenDotaClient,
    lookup: TargetLookup,
) -> Result<Vec<ReplayCandidate>> {
    match (lookup.match_id, lookup.cluster, lookup.salt) {
        (Some(match_id), Some(cluster), Some(replay_salt)) => {
            Ok(vec![ReplayCandidate::Ready(ReplayMeta {
                match_id,
                cluster,
                replay_salt,
            })])
        }
        (Some(match_id), None, None) => Ok(vec![ReplayCandidate::PendingSalt(match_id)]),
        (Some(_), _, _) => {
            bail!("specify either all of --match-id/--cluster/--salt or --match-id alone");
        }
        (None, Some(_), _) | (None, _, Some(_)) => {
            bail!("--cluster and --salt require --match-id");
        }
        (None, None, None) => {
            let query = MatchQuery {
                source: to_match_source(
                    lookup.source,
                    lookup.min_rank,
                    lookup.max_pages,
                    lookup.limit,
                    lookup.all_lanes,
                ),
                hero_id: HERO_ID_INVOKER,
                max_age_days: lookup.max_age_days,
                min_duration_secs: lookup.min_duration_secs,
                target_matches: lookup.limit,
            };
            let matches = client.discover_matches(&query).await?;
            Ok(matches
                .into_iter()
                .map(|m| match (m.cluster, m.replay_salt) {
                    (Some(cluster), Some(replay_salt)) => ReplayCandidate::Ready(ReplayMeta {
                        match_id: m.match_id,
                        cluster,
                        replay_salt,
                    }),
                    _ => ReplayCandidate::PendingSalt(m.match_id),
                })
                .collect())
        }
    }
}

async fn resolve_candidate_meta(
    client: &OpenDotaClient,
    candidate: ReplayCandidate,
) -> Option<ReplayMeta> {
    match candidate {
        ReplayCandidate::Ready(meta) => Some(meta),
        ReplayCandidate::PendingSalt(match_id) => {
            match client.fetch_replay_metadata(&[match_id]).await {
                Ok(mut metas) => {
                    if metas.is_empty() {
                        warn!(match_id, "no cluster/replay_salt returned; skipping");
                        None
                    } else {
                        Some(metas.remove(0))
                    }
                }
                Err(err) => {
                    warn!(match_id, %err, "failed to resolve replay metadata; skipping");
                    None
                }
            }
        }
    }
}

async fn run_discover(
    api_key: Option<String>,
    args: DiscoverArgs,
    observer: Arc<TracingDownloadObserver>,
) -> Result<()> {
    let cfg = build_downloader_config(api_key, args.batch_size);
    let client = OpenDotaClient::with_observer(cfg, observer)?;

    let query = MatchQuery {
        source: to_match_source(
            args.source,
            args.min_rank,
            args.max_pages,
            args.limit,
            args.all_lanes,
        ),
        hero_id: HERO_ID_INVOKER,
        max_age_days: args.max_age_days,
        min_duration_secs: args.min_duration_secs,
        target_matches: args.limit,
    };

    let matches = client.discover_matches(&query).await?;
    info!(count = matches.len(), "discovered Invoker matches");

    for m in &matches {
        info!(
            match_id = m.match_id,
            team = ?m.invoker_team,
            duration_s = m.duration,
            avg_rank_tier = ?m.avg_rank_tier,
            start_time = m.start_time,
            "match summary"
        );
    }

    if args.with_salts && !matches.is_empty() {
        let mut ready = Vec::new();
        let mut missing_ids = Vec::new();
        for m in &matches {
            if let (Some(cluster), Some(replay_salt)) = (m.cluster, m.replay_salt) {
                ready.push(ReplayMeta {
                    match_id: m.match_id,
                    cluster,
                    replay_salt,
                });
            } else {
                missing_ids.push(m.match_id);
            }
        }
        if !missing_ids.is_empty() {
            ready.extend(client.fetch_replay_metadata(&missing_ids).await?);
        }
        info!(
            resolved = ready.len(),
            requested = matches.len(),
            "resolved replay metadata"
        );
        for meta in ready {
            info!(
                match_id = meta.match_id,
                cluster = meta.cluster,
                replay_salt = meta.replay_salt,
                "replay ready"
            );
        }
    }

    Ok(())
}

async fn run_fetch_salts(
    api_key: Option<String>,
    args: FetchSaltsArgs,
    observer: Arc<TracingDownloadObserver>,
) -> Result<()> {
    let cfg = build_downloader_config(api_key, args.batch_size);
    let client = OpenDotaClient::with_observer(cfg, observer)?;

    let metas = client.fetch_replay_metadata(&args.match_ids).await?;
    info!(
        resolved = metas.len(),
        requested = args.match_ids.len(),
        "fetched replay metadata"
    );
    for meta in metas {
        info!(
            match_id = meta.match_id,
            cluster = meta.cluster,
            replay_salt = meta.replay_salt,
            "replay salt"
        );
    }

    Ok(())
}

async fn run_stream_check(
    api_key: Option<String>,
    args: StreamCheckArgs,
    observer: Arc<TracingDownloadObserver>,
) -> Result<()> {
    let cfg = build_downloader_config(api_key, args.batch_size);
    let client = OpenDotaClient::with_observer(cfg.clone(), observer.clone())?;
    let downloader = ReplayDownloader::with_observer(cfg, observer)?;

    let candidates = discover_target_candidates(
        &client,
        TargetLookup {
            match_id: args.match_id,
            cluster: args.cluster,
            salt: args.salt,
            source: args.source,
            min_rank: args.min_rank,
            limit: args.limit,
            max_age_days: args.max_age_days,
            max_pages: args.max_pages,
            min_duration_secs: args.min_duration_secs,
            all_lanes: args.all_lanes,
        },
    )
    .await?;

    if candidates.is_empty() {
        info!("no matching Invoker games found");
        return Ok(());
    }

    for candidate in candidates {
        let Some(meta) = resolve_candidate_meta(&client, candidate).await else {
            continue;
        };
        let outcome = downloader
            .stream_and_process(&meta, |reader| -> anyhow::Result<[u8; 8]> {
                let mut magic = [0u8; 8];
                reader
                    .read_exact(&mut magic)
                    .context("failed to read 8-byte PBDEMS2 header")?;
                if &magic != DEM_MAGIC {
                    bail!("unexpected demo magic header: {magic:?}");
                }

                let mut scratch = [0u8; 64 * 1024];
                while reader.read(&mut scratch)? > 0 {}
                Ok(magic)
            })
            .await?;

        info!(
            match_id = outcome.meta.match_id,
            magic = %String::from_utf8_lossy(&outcome.value),
            compressed_bytes = outcome.compressed_bytes,
            decompressed_bytes = outcome.decompressed_bytes,
            "verified valid Source 2 demo stream in RAM (0 bytes written to disk)"
        );
    }

    Ok(())
}

fn log_parsed_summary(parsed: &ParsedReplay) {
    let first_t = parsed.ticks.first().map(|t| t.game_time_sec).unwrap_or(0.0);
    let last_t = parsed.ticks.last().map(|t| t.game_time_sec).unwrap_or(0.0);
    let max_allies = parsed
        .ticks
        .iter()
        .map(|t| t.allies.len())
        .max()
        .unwrap_or(0);
    let max_enemies = parsed
        .ticks
        .iter()
        .map(|t| t.enemies.len())
        .max()
        .unwrap_or(0);
    let max_creeps = parsed
        .ticks
        .iter()
        .map(|t| t.creeps.len())
        .max()
        .unwrap_or(0);

    info!(
        match_id = parsed.meta.match_id,
        invoker_team = ?parsed.invoker_team,
        match_winner = ?parsed.match_winner,
        sampled_ticks = parsed.ticks.len(),
        privileged_rows = parsed.privileged_truth.len(),
        invoker_orders = parsed.raw_orders.len(),
        game_window_secs = format_args!("{:.1}..={:.1}", first_t, last_t),
        max_allies,
        max_enemies,
        max_creeps,
        "parsed replay summary"
    );
}

enum ParquetExportSink {
    SingleFile {
        path: PathBuf,
        compression: ParquetCompression,
        inspect: bool,
        written: bool,
    },
    ShardedDir {
        exporter: ArrowParquetExporter,
        inspect: bool,
    },
}

impl ParquetExportSink {
    fn new(
        output: PathBuf,
        compression: ParquetCompression,
        rows_per_shard: usize,
        inspect: bool,
    ) -> Self {
        let is_single_file = output
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("parquet"));
        if is_single_file {
            Self::SingleFile {
                path: output,
                compression,
                inspect,
                written: false,
            }
        } else {
            let exporter = ArrowParquetExporter::new(ExportConfig {
                output_dir: output,
                rows_per_shard,
                compression,
            });
            Self::ShardedDir { exporter, inspect }
        }
    }

    fn export_parsed(&mut self, parsed: ParsedReplay) -> Result<()> {
        let normalizer = StandardEpisodeNormalizer::default();
        let episode: NormalizedEpisode = normalizer
            .normalize(parsed)
            .context("failed to normalize ParsedReplay into NormalizedEpisode")?;
        info!(
            match_id = episode.meta.match_id,
            invoker_team = ?episode.invoker_team,
            match_winner = ?episode.match_winner,
            steps = episode.states.len(),
            tokens = episode.action_tokens.len(),
            "normalized episode ready for Parquet export"
        );

        match self {
            Self::SingleFile {
                path,
                compression,
                inspect,
                written,
            } => {
                if *written {
                    bail!(
                        "single .parquet target {} cannot hold multiple streamed matches; pass a directory instead",
                        path.display()
                    );
                }
                let out_path = export_episode_to_file(&episode, path, *compression)?;
                *written = true;
                if *inspect {
                    inspect_and_log(&out_path)?;
                }
            }
            Self::ShardedDir { exporter, .. } => {
                exporter.export_episode(&episode)?;
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<()> {
        if let Self::ShardedDir {
            mut exporter,
            inspect,
        } = self
        {
            let _ = exporter.flush_shard()?;
            if inspect {
                for path in exporter.written_shards() {
                    inspect_and_log(path)?;
                }
            }
        }
        Ok(())
    }
}

fn inspect_and_log(path: &Path) -> Result<()> {
    let report = inspect_parquet_file(path)?;
    sanity::log_parquet_report(path, &report);
    Ok(())
}

fn run_parse_file(args: ParseFileArgs, observer: Arc<TracingParseObserver>) -> Result<()> {
    let parser_cfg = build_parser_config(&args.parser);
    let parser = Source2ReplayParser::with_observer(parser_cfg, observer);
    let meta = ReplayMeta {
        match_id: args.match_id,
        cluster: 0,
        replay_salt: 0,
    };

    let parsed = parser.parse_file(meta, &args.path)?;
    log_parsed_summary(&parsed);
    if args.parser.sanity_report {
        sanity::log_sanity_report(&parsed);
    }
    if let Some(output_path) = args.parser.output_parquet {
        let mut sink = ParquetExportSink::new(
            output_path,
            to_parquet_compression(args.parser.parquet_compression),
            500_000,
            true,
        );
        sink.export_parsed(parsed)?;
        sink.finish()?;
    }
    Ok(())
}

async fn run_parse_stream(
    api_key: Option<String>,
    args: ParseStreamArgs,
    dl_observer: Arc<TracingDownloadObserver>,
    parse_observer: Arc<TracingParseObserver>,
) -> Result<()> {
    let sink = args.parser.output_parquet.clone().map(|output_path| {
        ParquetExportSink::new(
            output_path,
            to_parquet_compression(args.parser.parquet_compression),
            500_000,
            true,
        )
    });

    stream_and_process_replays(
        api_key,
        args.stream,
        &args.parser,
        sink,
        dl_observer,
        parse_observer,
    )
    .await
}

async fn run_export_stream(
    api_key: Option<String>,
    args: ExportStreamArgs,
    dl_observer: Arc<TracingDownloadObserver>,
    parse_observer: Arc<TracingParseObserver>,
) -> Result<()> {
    let sink = ParquetExportSink::new(
        args.output,
        to_parquet_compression(args.compression),
        args.rows_per_shard,
        !args.no_inspect,
    );

    stream_and_process_replays(
        api_key,
        args.stream,
        &args.parser,
        Some(sink),
        dl_observer,
        parse_observer,
    )
    .await
}

async fn stream_and_process_replays(
    api_key: Option<String>,
    stream: StreamSourceArgs,
    parser_opts: &ParserOptionsArgs,
    mut sink: Option<ParquetExportSink>,
    dl_observer: Arc<TracingDownloadObserver>,
    parse_observer: Arc<TracingParseObserver>,
) -> Result<()> {
    let dl_cfg = build_downloader_config(api_key, stream.batch_size);
    let client = OpenDotaClient::with_observer(dl_cfg.clone(), dl_observer.clone())?;
    let downloader = ReplayDownloader::with_observer(dl_cfg, dl_observer)?;

    let parser_cfg = build_parser_config(parser_opts);
    let parser = Arc::new(Source2ReplayParser::with_observer(parser_cfg, parse_observer));

    let candidates = discover_target_candidates(&client, TargetLookup::from(stream)).await?;

    if candidates.is_empty() {
        info!("no matching Invoker games found");
        return Ok(());
    }

    let ready_count = candidates
        .iter()
        .filter(|c| matches!(c, ReplayCandidate::Ready(_)))
        .count();
    info!(
        total_candidates = candidates.len(),
        ready_salts = ready_count,
        lazy_salts = candidates.len() - ready_count,
        "starting lazy stream pipeline"
    );

    let mut parsed_count = 0usize;
    let mut skipped_non_mid = 0usize;

    for candidate in candidates {
        let Some(meta) = resolve_candidate_meta(&client, candidate).await else {
            continue;
        };
        let in_mem = match downloader.download_to_memory(&meta).await {
            Ok(data) => data,
            Err(err) => {
                warn!(match_id = meta.match_id, %err, "failed to stream replay");
                continue;
            }
        };

        let match_id = meta.match_id;
        let parser_cloned = Arc::clone(&parser);
        let parse_res = tokio::task::spawn_blocking(move || {
            let res = parser_cloned.parse_bytes(meta, &in_mem.bytes);
            drop(in_mem);
            res
        })
        .await?;

        match parse_res {
            Ok(parsed) => {
                parsed_count += 1;
                log_parsed_summary(&parsed);
                if parser_opts.sanity_report {
                    sanity::log_sanity_report(&parsed);
                }
                if let Some(ref mut export_sink) = sink
                    && let Err(err) = export_sink.export_parsed(parsed)
                {
                    if matches!(export_sink, ParquetExportSink::ShardedDir { .. }) {
                        warn!(match_id, %err, "failed to export match to Parquet shard; skipping");
                    } else {
                        return Err(err);
                    }
                }
            }
            Err(ParseError::NotMidLane { match_id }) => {
                skipped_non_mid += 1;
                info!(match_id, "skipped non-mid Invoker replay");
            }
            Err(err) => {
                warn!(match_id, %err, "failed to parse replay");
            }
        }
    }

    if let Some(export_sink) = sink {
        export_sink.finish()?;
    }

    info!(
        parsed_count,
        skipped_non_mid, "stream pipeline completed (0 raw .dem bytes written to disk)"
    );
    Ok(())
}

fn run_inspect_parquet(args: InspectParquetArgs) -> Result<()> {
    let detail = inspect_parquet_detailed(&args.path, args.step)?;
    if let Some(step) = args.step
        && detail.row.is_none()
    {
        bail!(
            "step_idx={step} not found in {} (num_rows={})",
            args.path.display(),
            detail.num_rows
        );
    }
    sanity::print_parquet_detailed(&args.path, &detail);
    Ok(())
}

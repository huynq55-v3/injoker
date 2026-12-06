use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SourceKind {
    Public,
    Pro,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ScopeArg {
    Full5v5,
    Mid1v1,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SamplingArg {
    Event,
    Fixed,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CompressionArg {
    Snappy,
    Gzip,
    Uncompressed,
}

#[derive(Debug, Parser)]
#[command(
    name = "injoker",
    about = "Dota 2 Invoker replay pipeline for Decision Transformer training (1v1 mid & full 5v5)",
    version
)]
pub struct Cli {
    /// Enable debug-level progress logging (overridden by RUST_LOG if set).
    #[arg(short, long, global = true)]
    pub verbose: bool,

    /// Optional OpenDota API key for higher rate limits.
    #[arg(long, env = "OPENDOTA_API_KEY", global = true)]
    pub api_key: Option<String>,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Discover recent Immortal/Pro Invoker matches from OpenDota.
    Discover(DiscoverArgs),

    /// Batch-fetch Valve CDN cluster and replay_salt metadata for match IDs.
    FetchSalts(FetchSaltsArgs),

    /// Stream .dem.bz2 replays into RAM, decompress bzip2, verify PBDEMS2 header, and discard.
    StreamCheck(StreamCheckArgs),

    /// Parse a local .dem or .dem.bz2 file and extract Fog-filtered TickStates & Invoker orders.
    ParseFile(ParseFileArgs),

    /// Stream replays from Valve CDN into RAM and parse directly without saving .dem to disk.
    ParseStream(ParseStreamArgs),

    /// Stream replays from Valve CDN into RAM, normalize actions/RTG, and export Apache Parquet.
    ExportStream(ExportStreamArgs),

    /// Inspect full Arrow schema and dump exact row features from a `.parquet` file.
    InspectParquet(InspectParquetArgs),
}

#[derive(Debug, Args)]
pub struct DiscoverArgs {
    #[arg(long, value_enum, default_value_t = SourceKind::Public)]
    pub source: SourceKind,

    #[arg(long, default_value_t = 80)]
    pub min_rank: u8,

    #[arg(long, default_value_t = 50)]
    pub limit: usize,

    #[arg(long, default_value_t = 7)]
    pub max_age_days: u32,

    #[arg(long, default_value_t = 20)]
    pub max_pages: usize,

    #[arg(long, default_value_t = 600)]
    pub min_duration_secs: u32,

    /// Also resolve (cluster, replay_salt) via /api/replays batches.
    #[arg(long)]
    pub with_salts: bool,

    /// Include all lane roles when using `--source pro` (default filters to mid lane `lane_role = 2`).
    #[arg(long)]
    pub all_lanes: bool,

    #[arg(long, default_value_t = 50)]
    pub batch_size: usize,
}

#[derive(Debug, Args)]
pub struct FetchSaltsArgs {
    /// Comma-separated list of Dota 2 match IDs.
    #[arg(long, value_delimiter = ',', required = true)]
    pub match_ids: Vec<u64>,

    #[arg(long, default_value_t = 50)]
    pub batch_size: usize,
}

#[derive(Debug, Args)]
pub struct StreamCheckArgs {
    /// Explicit match ID to stream directly (skip discovery if cluster & salt are provided).
    #[arg(long)]
    pub match_id: Option<u64>,

    #[arg(long)]
    pub cluster: Option<u32>,

    #[arg(long)]
    pub salt: Option<u64>,

    #[arg(long, value_enum, default_value_t = SourceKind::Public)]
    pub source: SourceKind,

    #[arg(long, default_value_t = 80)]
    pub min_rank: u8,

    #[arg(long, default_value_t = 1)]
    pub limit: usize,

    #[arg(long, default_value_t = 7)]
    pub max_age_days: u32,

    #[arg(long, default_value_t = 20)]
    pub max_pages: usize,

    #[arg(long, default_value_t = 600)]
    pub min_duration_secs: u32,

    /// Include all lane roles when using `--source pro` (default filters to mid lane `lane_role = 2`).
    #[arg(long)]
    pub all_lanes: bool,

    #[arg(long, default_value_t = 50)]
    pub batch_size: usize,
}

#[derive(Debug, Args, Clone)]
pub struct ParserOptionsArgs {
    /// Parsing scope (`full5v5` parses whole match; `mid1v1` stops after `--mid-max-secs`).
    #[arg(long, value_enum, default_value_t = ScopeArg::Full5v5)]
    pub scope: ScopeArg,

    /// Game time cutoff in seconds when `--scope mid1v1` is selected.
    #[arg(long, default_value_t = 600.0)]
    pub mid_max_secs: f32,

    /// Radius around Invoker (world units) for filtering creeps/projectiles in `full5v5` mode.
    #[arg(long, default_value_t = 2500.0)]
    pub interaction_radius: f32,

    /// Tick sampling strategy (`event` captures every Invoker order + idle heartbeat; `fixed` samples every tick).
    #[arg(long, value_enum, default_value_t = SamplingArg::Event)]
    pub sampling: SamplingArg,

    /// Idle heartbeat sampling rate (Hz) when `--sampling event` is selected.
    #[arg(long, default_value_t = 4)]
    pub idle_hz: u8,

    /// Fixed tick stride (`1` = 30 ticks/s) when `--sampling fixed` is selected.
    #[arg(long, default_value_t = 1)]
    pub tick_stride: u32,

    /// Disable the first-3-minute mid-lane filter.
    #[arg(long)]
    pub no_mid_filter: bool,

    /// Print a detailed Source 2 replay sanity-check report after parsing.
    #[arg(long)]
    pub sanity_report: bool,

    /// Optional Parquet output path (`.parquet` file or shard directory).
    #[arg(long)]
    pub output_parquet: Option<PathBuf>,

    /// Parquet compression codec used when `--output-parquet` is supplied.
    #[arg(long, value_enum, default_value_t = CompressionArg::Snappy)]
    pub parquet_compression: CompressionArg,
}

#[derive(Debug, Args)]
pub struct ParseFileArgs {
    /// Path to a local `.dem` or `.dem.bz2` replay file.
    #[arg(long)]
    pub path: PathBuf,

    /// Match ID label attached to the parsed output.
    #[arg(long, default_value_t = 0)]
    pub match_id: u64,

    #[command(flatten)]
    pub parser: ParserOptionsArgs,
}

#[derive(Debug, Args)]
pub struct StreamSourceArgs {
    /// Explicit match ID to stream directly (skip discovery if cluster & salt are provided).
    #[arg(long)]
    pub match_id: Option<u64>,

    #[arg(long)]
    pub cluster: Option<u32>,

    #[arg(long)]
    pub salt: Option<u64>,

    #[arg(long, value_enum, default_value_t = SourceKind::Public)]
    pub source: SourceKind,

    #[arg(long, default_value_t = 80)]
    pub min_rank: u8,

    #[arg(long, default_value_t = 1)]
    pub limit: usize,

    #[arg(long, default_value_t = 7)]
    pub max_age_days: u32,

    #[arg(long, default_value_t = 20)]
    pub max_pages: usize,

    #[arg(long, default_value_t = 600)]
    pub min_duration_secs: u32,

    /// Include all lane roles when using `--source pro` (default filters to mid lane `lane_role = 2`).
    #[arg(long)]
    pub all_lanes: bool,

    #[arg(long, default_value_t = 50)]
    pub batch_size: usize,
}

#[derive(Debug, Args)]
pub struct ParseStreamArgs {
    #[command(flatten)]
    pub stream: StreamSourceArgs,

    #[command(flatten)]
    pub parser: ParserOptionsArgs,
}

#[derive(Debug, Args)]
pub struct ExportStreamArgs {
    #[command(flatten)]
    pub stream: StreamSourceArgs,

    /// Output `.parquet` file path or directory for sharded Parquet datasets.
    #[arg(long, default_value = "data/parquet")]
    pub output: PathBuf,

    /// Parquet compression codec (`snappy`, `gzip`, or `uncompressed`).
    #[arg(long, value_enum, default_value_t = CompressionArg::Snappy)]
    pub compression: CompressionArg,

    /// Maximum rows per Parquet shard when `--output` is a directory.
    #[arg(long, default_value_t = 500_000)]
    pub rows_per_shard: usize,

    /// Skip post-export Parquet verification and sample-row logging.
    #[arg(long)]
    pub no_inspect: bool,

    #[command(flatten)]
    pub parser: ParserOptionsArgs,
}

#[derive(Debug, Args)]
pub struct InspectParquetArgs {
    /// Path to an exported `.parquet` file.
    #[arg(long)]
    pub path: PathBuf,

    /// Optional `step_idx` to dump in full (without summarization).
    #[arg(long)]
    pub step: Option<u32>,
}

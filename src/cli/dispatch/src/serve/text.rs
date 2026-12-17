//! `gufo serve llm`, the default modality (`TextServeConfig`).

use super::{
    Command, GufoCliSigned, GufoCliString, GufoCliUnsigned, Outcome, ServedNames, parse_modality,
    signed, string, texts, unsigned,
};
use crate::abi::GufoCliBytes;
use crate::draft::MTP_MODEL_HELP;
use crate::parser::{self, Kind, Parsed, Parser};
use crate::provider::Declared;
use crate::sampling::{GufoCliSampling, Sampling, SamplingOptions};

/// Options left unset keep the C++ defaults; without
/// `max_pending_requests_per_client`, the host uses `max_pending_requests`.
/// Sampling options that are set are the ones the command line supplied.
#[repr(C)]
pub struct GufoCliServeLlm {
    pub model: GufoCliBytes,
    /// `--mmproj`.
    pub vision_model_path: GufoCliBytes,
    pub served_model_names: *const GufoCliBytes,
    pub served_model_name_count: usize,
    pub max_context: GufoCliUnsigned,
    pub enable_yarn: bool,
    pub max_tokens: GufoCliSigned,
    pub sampling: GufoCliSampling,
    /// `--think`.
    pub reasoning_mode: GufoCliString,
    pub reasoning_effort: GufoCliString,
    pub preserve_thinking: GufoCliString,
    pub reasoning_budget: GufoCliSigned,
    /// `--speculative`; empty when not given.
    pub speculative_backend: GufoCliBytes,
    pub dflash_model_path: GufoCliBytes,
    pub dspark_model_path: GufoCliBytes,
    pub mtp_model_path: GufoCliBytes,
    /// Deprecated options given on the command line; each is logged and
    /// ignored.
    pub draft_policy_given: bool,
    pub draft_tokens_given: bool,
    pub min_draft_tokens_given: bool,
    pub prefill_chunk_given: bool,
    pub max_pending_requests: GufoCliUnsigned,
    pub max_pending_requests_per_client: GufoCliUnsigned,
    pub request_timeout_ms: GufoCliUnsigned,
    pub stall_timeout_ms: GufoCliUnsigned,
    pub max_output_bytes: GufoCliUnsigned,
    pub max_buffered_output_bytes: GufoCliUnsigned,
    pub max_buffered_output_bytes_total: GufoCliUnsigned,
    /// `--cache-ram-bytes`, already checked: `off` or a byte count.
    pub cache_ram: GufoCliString,
    pub cache_disk_directory: GufoCliBytes,
    /// `--cache-ram-reserve-bytes`: RAM left to the OS and other processes.
    pub cache_ram_reserve_bytes: GufoCliUnsigned,
    pub cache_disk_bytes: GufoCliUnsigned,
    pub cache_disk_staging_bytes: GufoCliUnsigned,
    pub log_progress: bool,
    pub trace_path: GufoCliBytes,
    /// `--tp-*`: TP2 paired inference (`TpServeOptions`).
    pub tp_world_size: GufoCliUnsigned,
    pub tp_rank: GufoCliUnsigned,
    pub tp_device: GufoCliUnsigned,
    pub tp_rdma_port: GufoCliUnsigned,
    pub tp_bootstrap_port: GufoCliUnsigned,
    pub tp_control_port: GufoCliUnsigned,
    pub tp_gid_indices: GufoCliBytes,
    pub tp_bootstrap_host: GufoCliBytes,
    pub tp_control_token: GufoCliBytes,
    pub tp_rdma_device: GufoCliBytes,
}

/// The parsed options; `None` keeps the default.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Config {
    pub model: Vec<u8>,
    pub vision_model_path: Vec<u8>,
    pub served_model_names: Vec<Vec<u8>>,
    pub max_context: Option<u64>,
    pub enable_yarn: bool,
    pub max_tokens: Option<i64>,
    pub sampling: Sampling,
    pub reasoning_mode: Option<Vec<u8>>,
    pub reasoning_effort: Option<Vec<u8>>,
    pub preserve_thinking: Option<Vec<u8>>,
    pub reasoning_budget: Option<i64>,
    pub speculative_backend: Vec<u8>,
    pub dflash_model_path: Vec<u8>,
    pub dspark_model_path: Vec<u8>,
    pub mtp_model_path: Vec<u8>,
    pub draft_policy_given: bool,
    pub draft_tokens_given: bool,
    pub min_draft_tokens_given: bool,
    pub prefill_chunk_given: bool,
    pub max_pending_requests: Option<u64>,
    pub max_pending_requests_per_client: Option<u64>,
    pub request_timeout_ms: Option<u64>,
    pub stall_timeout_ms: Option<u64>,
    pub max_output_bytes: Option<u64>,
    pub max_buffered_output_bytes: Option<u64>,
    pub max_buffered_output_bytes_total: Option<u64>,
    pub cache_ram: Option<Vec<u8>>,
    pub cache_disk_directory: Vec<u8>,
    pub cache_ram_reserve_bytes: Option<u64>,
    pub cache_disk_bytes: Option<u64>,
    pub cache_disk_staging_bytes: Option<u64>,
    pub log_progress: bool,
    pub trace_path: Vec<u8>,
    pub tp_world_size: Option<u64>,
    pub tp_rank: Option<u64>,
    pub tp_device: Option<u64>,
    pub tp_rdma_port: Option<u64>,
    pub tp_bootstrap_port: Option<u64>,
    pub tp_control_port: Option<u64>,
    pub tp_gid_indices: Vec<u8>,
    pub tp_bootstrap_host: Vec<u8>,
    pub tp_control_token: Vec<u8>,
    pub tp_rdma_device: Vec<u8>,
}

/// The arrays a `GufoCliServeLlm` points into.
pub(crate) struct Ffi {
    _names: Vec<GufoCliBytes>,
}

impl Config {
    /// The C mirror, valid while `self` and the returned `Ffi` live.
    pub(crate) fn ffi(&self) -> (GufoCliServeLlm, Ffi) {
        let names = texts(&self.served_model_names);
        let bytes = |value: &Vec<u8>| GufoCliBytes::new(value);
        let config = GufoCliServeLlm {
            model: bytes(&self.model),
            vision_model_path: bytes(&self.vision_model_path),
            served_model_names: names.as_ptr(),
            served_model_name_count: names.len(),
            max_context: unsigned(self.max_context),
            enable_yarn: self.enable_yarn,
            max_tokens: signed(self.max_tokens),
            sampling: self.sampling.ffi(),
            reasoning_mode: string(&self.reasoning_mode),
            reasoning_effort: string(&self.reasoning_effort),
            preserve_thinking: string(&self.preserve_thinking),
            reasoning_budget: signed(self.reasoning_budget),
            speculative_backend: bytes(&self.speculative_backend),
            dflash_model_path: bytes(&self.dflash_model_path),
            dspark_model_path: bytes(&self.dspark_model_path),
            mtp_model_path: bytes(&self.mtp_model_path),
            draft_policy_given: self.draft_policy_given,
            draft_tokens_given: self.draft_tokens_given,
            min_draft_tokens_given: self.min_draft_tokens_given,
            prefill_chunk_given: self.prefill_chunk_given,
            max_pending_requests: unsigned(self.max_pending_requests),
            max_pending_requests_per_client: unsigned(self.max_pending_requests_per_client),
            request_timeout_ms: unsigned(self.request_timeout_ms),
            stall_timeout_ms: unsigned(self.stall_timeout_ms),
            max_output_bytes: unsigned(self.max_output_bytes),
            max_buffered_output_bytes: unsigned(self.max_buffered_output_bytes),
            max_buffered_output_bytes_total: unsigned(self.max_buffered_output_bytes_total),
            cache_ram: string(&self.cache_ram),
            cache_disk_directory: bytes(&self.cache_disk_directory),
            cache_ram_reserve_bytes: unsigned(self.cache_ram_reserve_bytes),
            cache_disk_bytes: unsigned(self.cache_disk_bytes),
            cache_disk_staging_bytes: unsigned(self.cache_disk_staging_bytes),
            log_progress: self.log_progress,
            trace_path: bytes(&self.trace_path),
            tp_world_size: unsigned(self.tp_world_size),
            tp_rank: unsigned(self.tp_rank),
            tp_device: unsigned(self.tp_device),
            tp_rdma_port: unsigned(self.tp_rdma_port),
            tp_bootstrap_port: unsigned(self.tp_bootstrap_port),
            tp_control_port: unsigned(self.tp_control_port),
            tp_gid_indices: bytes(&self.tp_gid_indices),
            tp_bootstrap_host: bytes(&self.tp_bootstrap_host),
            tp_control_token: bytes(&self.tp_control_token),
            tp_rdma_device: bytes(&self.tp_rdma_device),
        };
        (config, Ffi { _names: names })
    }
}

const DEPRECATED_DRAFT: &[u8] = b"Deprecated and ignored: each model sets its draft length";
const TRACE_HELP: &[u8] = b"Append text request bodies, rendered prompts, generated text and \
replies to PATH as JSON Lines; the file holds client content";

/// Option indices in registration order.
pub(crate) struct Options {
    parser: Parser,
    model: usize,
    mmproj: usize,
    names: usize,
    context: usize,
    enable_yarn: usize,
    max_tokens: usize,
    sampling: SamplingOptions,
    think: usize,
    reasoning_effort: usize,
    preserve_thinking: usize,
    reasoning_budget: usize,
    speculative: usize,
    dflash_model: usize,
    draft_policy: usize,
    dspark_model: usize,
    mtp_model: usize,
    draft_tokens: usize,
    min_draft_tokens: usize,
    prefill_chunk: usize,
    max_pending: usize,
    max_pending_per_client: usize,
    request_timeout: usize,
    stall_timeout: usize,
    max_output_bytes: usize,
    max_buffered_output_bytes: usize,
    max_buffered_output_total: usize,
    cache_ram: usize,
    cache_disk: usize,
    cache_ram_reserve_bytes: usize,
    cache_disk_bytes: usize,
    cache_disk_staging_bytes: usize,
    log_progress: usize,
    trace: usize,
    tp: TpOptions,
}

/// `--tp-*` option indices.
struct TpOptions {
    world_size: usize,
    rank: usize,
    bootstrap_host: usize,
    bootstrap_port: usize,
    control_port: usize,
    control_token: usize,
    device: usize,
    rdma_device: usize,
    rdma_port: usize,
    gid_index: usize,
}

impl Command for Options {
    fn new(_: &[u8]) -> Self {
        let mut parser = Parser::new(
            b"gufo serve llm",
            b"Start the OpenAI/Anthropic-compatible text LLM HTTP server.",
        );
        let mut add = |short: &[u8], long: &[u8], hint: &[u8], help: &[u8], group: &[u8], kind| {
            parser.add(short, long, hint, help, group, kind)
        };
        const SAMPLING: &[u8] = b"Sampling Defaults";
        const REASONING: &[u8] = b"Reasoning Defaults";
        const SPECULATIVE: &[u8] = b"Speculative";
        const SCHEDULING: &[u8] = b"Scheduling";
        let model = add(
            b"-m",
            b"--model",
            b"PATH",
            b"Path to GGUF model file (required)",
            b"Model",
            Kind::Bytes,
        );
        let mmproj = add(
            b"",
            b"--mmproj",
            b"PATH",
            b"Qwen BF16 vision sidecar (auto-discovered beside model)",
            b"Model",
            Kind::Bytes,
        );
        let names = add(
            b"",
            b"--served-model-name",
            b"ID",
            b"Model identifier exposed by the OpenAI API (repeatable; the first is primary)",
            b"Model",
            Kind::Custom,
        );
        let context = add(
            b"-c",
            b"--context",
            b"N",
            b"Context tokens per session (default: 0 = model native context)",
            b"Model",
            Kind::Unsigned32,
        );
        let enable_yarn = add(
            b"",
            b"--enable-yarn",
            b"",
            b"Flash-Next: YaRN for --context above the native 262144; each session stays \
native until it holds more than 262144 tokens",
            b"Model",
            Kind::Flag,
        );
        let max_tokens = add(
            b"-n",
            b"--max-tokens",
            b"N",
            b"Default new-token limit (default: -1 = until EOS or context full)",
            SAMPLING,
            Kind::Int64,
        );
        let sampling = SamplingOptions::register(&mut add, SAMPLING, true, true);
        let think = add(
            b"",
            b"--think",
            b"MODE",
            b"Default reasoning mode: on, off, or auto (default: model)",
            REASONING,
            Kind::Bytes,
        );
        let reasoning_effort = add(
            b"",
            b"--reasoning-effort",
            b"LEVEL",
            b"Default effort: auto, minimal, low, medium, high, xhigh, or max",
            REASONING,
            Kind::Bytes,
        );
        let preserve_thinking = add(
            b"",
            b"--preserve-thinking",
            b"MODE",
            b"Replay prior reasoning: on, off, or auto",
            REASONING,
            Kind::Bytes,
        );
        let reasoning_budget = add(
            b"",
            b"--reasoning-budget",
            b"N",
            b"Reasoning tokens before </think> is forced: -1 unlimited, 0 none (default: -1)",
            REASONING,
            Kind::Int64,
        );
        let speculative = add(
            b"",
            b"--speculative",
            b"MODE",
            b"HTTP draft backend: dspark, dflash2, mtp, or off",
            SPECULATIVE,
            Kind::Bytes,
        );
        let dflash_model = add(
            b"",
            b"--dflash-model",
            b"PATH",
            b"Path to the DFlash2 drafter",
            SPECULATIVE,
            Kind::Bytes,
        );
        let draft_policy =
            add(b"", b"--draft-policy", b"POLICY", DEPRECATED_DRAFT, SPECULATIVE, Kind::Bytes);
        let dspark_model = add(
            b"",
            b"--dspark-model",
            b"PATH",
            b"Path to DeepSeek V4.1 Flash DSpark draft GGUF file",
            SPECULATIVE,
            Kind::Bytes,
        );
        let mtp_model = add(b"", b"--mtp-model", b"PATH", MTP_MODEL_HELP, SPECULATIVE, Kind::Bytes);
        let draft_tokens =
            add(b"-d", b"--draft-tokens", b"N", DEPRECATED_DRAFT, SPECULATIVE, Kind::Unsigned);
        let min_draft_tokens =
            add(b"", b"--min-draft-tokens", b"N", DEPRECATED_DRAFT, SPECULATIVE, Kind::Unsigned);
        let prefill_chunk = add(
            b"",
            b"--prefill-chunk",
            b"N",
            b"Deprecated and ignored: prompts beside decoders are split by layers",
            SCHEDULING,
            Kind::Unsigned,
        );
        let max_pending = add(
            b"",
            b"--max-pending",
            b"N",
            b"Maximum queued generation requests; 0 rejects when every session is busy \
(default: 16)",
            SCHEDULING,
            Kind::Unsigned,
        );
        let max_pending_per_client = add(
            b"",
            b"--max-pending-per-client",
            b"N",
            b"Maximum queued requests per client IP (default: --max-pending)",
            SCHEDULING,
            Kind::Unsigned,
        );
        let request_timeout = add(
            b"",
            b"--request-timeout-ms",
            b"MS",
            b"Queue plus generation timeout; 0 disables it (default: 0)",
            SCHEDULING,
            Kind::Unsigned,
        );
        let stall_timeout = add(
            b"",
            b"--stall-timeout-ms",
            b"MS",
            b"Exit as device_lost when generation makes no progress for this long; at least \
60000, 0 disables it (default: 0)",
            SCHEDULING,
            Kind::Unsigned,
        );
        let max_output_bytes = add(
            b"",
            b"--max-output-bytes",
            b"N",
            b"Maximum generated bytes per request (default: 1048576)",
            SCHEDULING,
            Kind::Unsigned,
        );
        let max_buffered_output_bytes = add(
            b"",
            b"--max-buffered-output-bytes",
            b"N",
            b"Maximum queued stream bytes per request (default: 65536)",
            SCHEDULING,
            Kind::Unsigned,
        );
        let max_buffered_output_total = add(
            b"",
            b"--max-buffered-output-total",
            b"N",
            b"Maximum queued stream bytes across requests (default: 262144)",
            SCHEDULING,
            Kind::Unsigned,
        );
        let cache_ram = add(
            b"",
            b"--cache-ram-bytes",
            b"N|off",
            b"Retained RAM-cache byte budget (default: 0 = auto: half of free RAM, at most 32 \
GiB; explicit values may use free RAM minus 4 GiB). off keeps no RAM checkpoints and commits no \
cache memory; sessions still reuse their own live state, and --cache-disk still works (Qwen and \
Flash-Next then use up to 512 MiB of backing for disk captures)",
            b"Cache",
            Kind::Custom,
        );
        let cache_ram_reserve_bytes = add(
            b"",
            b"--cache-ram-reserve-bytes",
            b"N",
            b"RAM the cache leaves to the OS and other processes (default: 4294967296). When set, \
the automatic RAM-cache budget uses all free RAM above it instead of half, without the 32 GiB \
cap; the cache gives memory back when other processes push free RAM below it",
            b"Cache",
            Kind::Unsigned,
        );
        let cache_disk = add(
            b"",
            b"--cache-disk",
            b"DIR",
            b"Opt-in restart-safe continuation cache directory (Flash-Next: owned by one \
process)",
            b"Cache",
            Kind::Bytes,
        );
        let cache_disk_bytes = add(
            b"",
            b"--cache-disk-bytes",
            b"N",
            b"Retained disk-cache byte budget (default: 8589934592)",
            b"Cache",
            Kind::Unsigned,
        );
        let cache_disk_staging_bytes = add(
            b"",
            b"--cache-disk-staging-bytes",
            b"N",
            b"Flash-Next: pinned disk transfer buffer allocated at startup within the RAM \
ceiling, not a checkpoint size limit (default: 0 = 8 MiB). Other models: RAM limit for queued \
snapshots and each disk read (default: 0 = auto, at most the disk budget and 1/8 available RAM)",
            b"Cache",
            Kind::Unsigned,
        );
        let log_progress = add(
            b"",
            b"--log-progress",
            b"",
            b"Log live prefill and decode progress (needs --log-level=info or debug)",
            b"Logging",
            Kind::Flag,
        );
        let trace = add(b"", b"--trace", b"PATH", TRACE_HELP, b"Logging", Kind::Bytes);
        const TP2: &[u8] = b"TP2";
        let tp = TpOptions {
            world_size: add(
                b"",
                b"--tp-world-size",
                b"N",
                b"Qwen3.8-Flash-Next TP world size (1 or 2)",
                TP2,
                Kind::Unsigned32,
            ),
            rank: add(b"", b"--tp-rank", b"N", b"TP rank (0 or 1)", TP2, Kind::Unsigned32),
            bootstrap_host: add(
                b"",
                b"--tp-bootstrap-host",
                b"HOST",
                b"Rank-1 address of the rank-0 RDMA bootstrap",
                TP2,
                Kind::Bytes,
            ),
            bootstrap_port: add(
                b"",
                b"--tp-bootstrap-port",
                b"N",
                b"TCP bootstrap port (default: 18515)",
                TP2,
                Kind::Unsigned32,
            ),
            control_port: add(
                b"",
                b"--tp-control-port",
                b"N",
                b"TCP worker control port (default: 18516)",
                TP2,
                Kind::Unsigned32,
            ),
            control_token: add(
                b"",
                b"--tp-control-token",
                b"TOKEN",
                b"Shared token for TP worker authentication",
                TP2,
                Kind::Bytes,
            ),
            device: add(b"", b"--tp-device", b"N", b"HIP device index", TP2, Kind::Unsigned32),
            rdma_device: add(
                b"",
                b"--tp-rdma-device",
                b"NAME",
                b"Up to 8 distinct comma-separated RDMA devices (default: the host's only one)",
                TP2,
                Kind::Custom,
            ),
            rdma_port: add(
                b"",
                b"--tp-rdma-port",
                b"N",
                b"RDMA device port (default: 1)",
                TP2,
                Kind::Unsigned32,
            ),
            gid_index: add(
                b"",
                b"--tp-gid-index",
                b"N",
                b"Comma-separated GID indices, one per device (default: 0 on InfiniBand, automatic on RoCE)",
                TP2,
                Kind::Custom,
            ),
        };
        Self {
            parser,
            model,
            mmproj,
            names,
            context,
            enable_yarn,
            max_tokens,
            sampling,
            think,
            reasoning_effort,
            preserve_thinking,
            reasoning_budget,
            speculative,
            dflash_model,
            draft_policy,
            dspark_model,
            mtp_model,
            draft_tokens,
            min_draft_tokens,
            prefill_chunk,
            max_pending,
            max_pending_per_client,
            request_timeout,
            stall_timeout,
            max_output_bytes,
            max_buffered_output_bytes,
            max_buffered_output_total,
            cache_ram,
            cache_ram_reserve_bytes,
            cache_disk,
            cache_disk_bytes,
            cache_disk_staging_bytes,
            log_progress,
            trace,
            tp,
        }
    }
    fn parser(&mut self) -> &mut Parser {
        &mut self.parser
    }
}

/// `ParseRamCacheOption`: `off` or a byte count.
fn check_cache_ram(value: &[u8]) -> Result<(), Vec<u8>> {
    if value == b"off" || parser::unsigned(value).is_some() {
        return Ok(());
    }
    Err([&b"--cache-ram-bytes must be off or a byte count (0 = auto), not '"[..], value, b"'"]
        .concat())
}

impl Options {
    fn config(&self, parsed: &Parsed, names: Vec<Vec<u8>>, tp_gid_indices: Vec<u8>) -> Config {
        let bytes = |index| parsed.bytes(index).unwrap_or_default();
        Config {
            model: bytes(self.model),
            vision_model_path: bytes(self.mmproj),
            served_model_names: names,
            max_context: parsed.unsigned(self.context),
            enable_yarn: parsed.flag(self.enable_yarn),
            max_tokens: parsed.int64(self.max_tokens),
            sampling: self.sampling.values(parsed),
            reasoning_mode: parsed.bytes(self.think),
            reasoning_effort: parsed.bytes(self.reasoning_effort),
            preserve_thinking: parsed.bytes(self.preserve_thinking),
            reasoning_budget: parsed.int64(self.reasoning_budget),
            speculative_backend: bytes(self.speculative),
            dflash_model_path: bytes(self.dflash_model),
            dspark_model_path: bytes(self.dspark_model),
            mtp_model_path: bytes(self.mtp_model),
            draft_policy_given: parsed.flag(self.draft_policy),
            draft_tokens_given: parsed.flag(self.draft_tokens),
            min_draft_tokens_given: parsed.flag(self.min_draft_tokens),
            prefill_chunk_given: parsed.flag(self.prefill_chunk),
            max_pending_requests: parsed.unsigned(self.max_pending),
            max_pending_requests_per_client: parsed.unsigned(self.max_pending_per_client),
            request_timeout_ms: parsed.unsigned(self.request_timeout),
            stall_timeout_ms: parsed.unsigned(self.stall_timeout),
            max_output_bytes: parsed.unsigned(self.max_output_bytes),
            max_buffered_output_bytes: parsed.unsigned(self.max_buffered_output_bytes),
            max_buffered_output_bytes_total: parsed.unsigned(self.max_buffered_output_total),
            cache_ram: parsed.bytes(self.cache_ram),
            cache_disk_directory: bytes(self.cache_disk),
            cache_ram_reserve_bytes: parsed.unsigned(self.cache_ram_reserve_bytes),
            cache_disk_bytes: parsed.unsigned(self.cache_disk_bytes),
            cache_disk_staging_bytes: parsed.unsigned(self.cache_disk_staging_bytes),
            log_progress: parsed.flag(self.log_progress),
            trace_path: bytes(self.trace),
            tp_world_size: parsed.unsigned(self.tp.world_size),
            tp_rank: parsed.unsigned(self.tp.rank),
            tp_device: parsed.unsigned(self.tp.device),
            tp_rdma_port: parsed.unsigned(self.tp.rdma_port),
            tp_bootstrap_port: parsed.unsigned(self.tp.bootstrap_port),
            tp_control_port: parsed.unsigned(self.tp.control_port),
            tp_gid_indices,
            tp_bootstrap_host: bytes(self.tp.bootstrap_host),
            tp_control_token: bytes(self.tp.control_token),
            tp_rdma_device: bytes(self.tp.rdma_device),
        }
    }
}

const MAX_RAILS: usize = 8;

fn rdma_device_count(value: &[u8]) -> Result<usize, Vec<u8>> {
    if value.is_empty() {
        return Ok(1);
    }
    let mut devices = Vec::with_capacity(MAX_RAILS);
    for name in value.split(|&byte| byte == b',') {
        if name.is_empty() || devices.contains(&name) || devices.len() == MAX_RAILS {
            return Err(b"--tp-rdma-device expects up to 8 distinct nonempty names".to_vec());
        }
        devices.push(name);
    }
    Ok(devices.len())
}

fn gid_indices(value: &[u8]) -> Result<Vec<u8>, Vec<u8>> {
    let mut indices = Vec::with_capacity(MAX_RAILS);
    for field in value.split(|&byte| byte == b',') {
        if indices.len() == MAX_RAILS {
            return Err(b"--tp-gid-index accepts at most 8 indices".to_vec());
        }
        let index = parser::unsigned(field)
            .and_then(|v| u8::try_from(v).ok())
            .ok_or_else(|| b"--tp-gid-index expects indices from 0 to 255".to_vec())?;
        indices.push(index);
    }
    Ok(indices)
}

pub(crate) fn parse(
    args: &[&[u8]],
    declared: &[Declared],
    float: &dyn Fn(&[u8]) -> Option<f32>,
) -> Outcome<Config> {
    let mut options = Options::new(b"llm");
    let mut names = ServedNames::default();
    let (names_index, cache_ram_index) = (options.names, options.cache_ram);
    let mut device_count = 1;
    let mut indices = None;
    let parsed = parse_modality(
        &mut options.parser,
        true,
        declared,
        args,
        float,
        &mut |index, _, value| {
            if index == names_index {
                names.add(value)
            } else if index == cache_ram_index {
                check_cache_ram(value)
            } else if index == options.tp.rdma_device {
                device_count = rdma_device_count(value)?;
                Ok(())
            } else if index == options.tp.gid_index {
                // Keep the single-device automatic sentinel.
                indices = Some(if value == b"-1" { Vec::new() } else { gid_indices(value)? });
                Ok(())
            } else {
                Ok(())
            }
        },
    )?;
    if indices.as_ref().is_some_and(|v| v.len().max(1) != device_count) {
        return Err(b"--tp-gid-index requires one index per RDMA device".to_vec());
    }
    Ok(parsed.map(|(server, tokens, parsed)| {
        let config = options.config(&parsed, names.0, indices.unwrap_or_default());
        (server, tokens, config)
    }))
}

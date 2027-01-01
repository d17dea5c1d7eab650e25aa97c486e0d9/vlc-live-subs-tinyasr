use std::future::Future;
#[cfg(feature = "whisper")]
use std::path::Path;
use std::path::PathBuf;
use std::pin::Pin;
#[cfg(feature = "whisper")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "whisper")]
use std::time::Instant;

use anyhow::{Context, Result};
#[cfg(feature = "whisper")]
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState};

use crate::ebml::SubtitleCue;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Speech recognition is compiled for one processor baseline (`.cargo/config.toml`). Refuse an
/// older processor with a readable message; running anyway would crash on an illegal instruction.
pub fn check_cpu_support() -> Result<()> {
    let mut missing: Vec<&str> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("avx2") {
            missing.push("AVX2");
        }
        if !std::arch::is_x86_feature_detected!("fma") {
            missing.push("FMA");
        }
        if !std::arch::is_x86_feature_detected!("f16c") {
            missing.push("F16C");
        }
        if !std::arch::is_x86_feature_detected!("bmi2") {
            missing.push("BMI2");
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            missing.push("dotprod");
        }
        if !std::arch::is_aarch64_feature_detected!("fp16") {
            missing.push("fp16");
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    // An Apple silicon Mac running the Intel download lands here too: Rosetta reports a processor
    // without these features. That processor is fine; the download is the wrong one.
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    if running_under_rosetta() {
        anyhow::bail!(
            "this is the Intel version, but your Mac has Apple silicon. Please install the Apple \
             silicon version instead: \
             https://github.com/erdemozkan/vlc-live-subs/releases/latest/download/vlc-live-subs-macos-arm64.dmg"
        );
    }
    anyhow::bail!(
        "this computer's processor is too old for live subtitles (it lacks {})",
        missing.join(", ")
    )
}

/// True when macOS is translating this Intel program on an Apple silicon Mac.
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
fn running_under_rosetta() -> bool {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let mut translated: c_int = 0;
    let mut size = std::mem::size_of::<c_int>();
    // SAFETY: the name is NUL-terminated, and `size` is the size of the buffer passed with it.
    // On Macs without this setting (older macOS on Intel) the call fails: not translated.
    let status = unsafe {
        sysctlbyname(
            c"sysctl.proc_translated".as_ptr(),
            (&raw mut translated).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    status == 0 && translated == 1
}

/// Result of transcribing one audio segment, including Whisper's detected ISO-639-1 language code.
#[derive(Debug, Clone)]
pub struct TranscribeOutput {
    pub cues: Vec<SubtitleCue>,
    pub detected_lang: String,
}

/// Pluggable speech-to-text backend.
pub trait Transcriber: Send + Sync {
    /// Transcribe a chunk of 16 kHz mono f32 PCM samples starting at `chunk_start_ms`.
    /// If `src_lang` is `Some("de")` / `Some("it")` etc., pins Whisper to that language;
    /// if `None`, Whisper auto-detects the spoken language.
    /// `initial_prompt` optionally supplies the previous ~16 words for stream-local continuity.
    fn transcribe_chunk<'a>(
        &'a self,
        pcm_16k: &'a [f32],
        chunk_start_ms: u64,
        chunk_duration_ms: u64,
        src_lang: Option<&'a str>,
        initial_prompt: Option<&'a str>,
    ) -> BoxFuture<'a, Result<TranscribeOutput>>;
}

/// Zero-dependency demo transcriber that inspects the real 16 kHz PCM audio tee
/// and emits live timestamped UTF-8 captions proving end-to-end delay-buffer sync.
pub struct DemoTranscriber;

impl Transcriber for DemoTranscriber {
    fn transcribe_chunk<'a>(
        &'a self,
        pcm_16k: &'a [f32],
        chunk_start_ms: u64,
        chunk_duration_ms: u64,
        src_lang: Option<&'a str>,
        _initial_prompt: Option<&'a str>,
    ) -> BoxFuture<'a, Result<TranscribeOutput>> {
        let detected = src_lang.unwrap_or("en").to_string();
        Box::pin(async move {
            let db = rms_db(pcm_16k);
            let ts = format_mm_ss(chunk_start_ms);
            let text = if db > -45.0 {
                format!("[{ts}] Rust Live Proxy synced • audio {db:.0} dBFS")
            } else {
                format!("[{ts}] Rust Live Proxy synced • (quiet / silence)")
            };
            Ok(TranscribeOutput {
                cues: vec![SubtitleCue {
                    start_ms: chunk_start_ms,
                    duration_ms: chunk_duration_ms.saturating_sub(50).max(500),
                    text,
                }],
                detected_lang: detected,
            })
        })
    }
}

/// Whisper working states shared by the streams. Each stream's chunk takes a free state, so two
/// streams are transcribed side by side (the model weights are shared, each state only holds its
/// own buffers) instead of queueing for a single one. A new state is made when all are busy, up to
/// `MAX_STATES`; past that a chunk waits for the next free one.
#[cfg(feature = "whisper")]
pub struct StatePool {
    ctx: Arc<WhisperContext>,
    free: Mutex<Vec<WhisperState>>,
    created: Mutex<usize>,
    returned: std::sync::Condvar,
    /// Set once making a state failed (GPU memory): from then on streams share the existing ones.
    growth_failed: std::sync::atomic::AtomicBool,
}

#[cfg(feature = "whisper")]
const MAX_STATES: usize = 3;

#[cfg(feature = "whisper")]
impl StatePool {
    fn new(ctx: Arc<WhisperContext>, first: WhisperState) -> Self {
        Self {
            ctx,
            free: Mutex::new(vec![first]),
            created: Mutex::new(1),
            returned: std::sync::Condvar::new(),
            growth_failed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// A free state (blocking): reuse one, make one if allowed, or wait for one to come back.
    fn take(&self) -> Result<PooledState<'_>> {
        let poisoned = || anyhow::anyhow!("Whisper state pool poisoned");
        let mut free = self.free.lock().map_err(|_| poisoned())?;
        loop {
            if let Some(state) = free.pop() {
                return Ok(PooledState { pool: self, state: Some(state) });
            }
            let mut created = self.created.lock().map_err(|_| poisoned())?;
            if *created < MAX_STATES && !self.growth_failed.load(std::sync::atomic::Ordering::Relaxed) {
                *created += 1;
                drop(created);
                drop(free);
                return match self.ctx.create_state() {
                    Ok(state) => {
                        tracing::info!("added a Whisper working state for a parallel stream");
                        Ok(PooledState { pool: self, state: Some(state) })
                    }
                    Err(err) => {
                        if let Ok(mut c) = self.created.lock() {
                            *c -= 1;
                        }
                        self.growth_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        // Out of GPU memory for another state: wait for an existing one.
                        tracing::warn!("could not add a Whisper state, sharing one: {err}");
                        let mut free = self.free.lock().map_err(|_| poisoned())?;
                        loop {
                            if let Some(state) = free.pop() {
                                return Ok(PooledState { pool: self, state: Some(state) });
                            }
                            free = self.returned.wait(free).map_err(|_| poisoned())?;
                        }
                    }
                };
            }
            drop(created);
            free = self.returned.wait(free).map_err(|_| poisoned())?;
        }
    }
}

/// A borrowed Whisper state; goes back to the pool when dropped, even after an error.
#[cfg(feature = "whisper")]
pub struct PooledState<'a> {
    pool: &'a StatePool,
    state: Option<WhisperState>,
}

#[cfg(feature = "whisper")]
impl std::ops::Deref for PooledState<'_> {
    type Target = WhisperState;
    fn deref(&self) -> &WhisperState {
        self.state.as_ref().expect("state present until drop")
    }
}

#[cfg(feature = "whisper")]
impl std::ops::DerefMut for PooledState<'_> {
    fn deref_mut(&mut self) -> &mut WhisperState {
        self.state.as_mut().expect("state present until drop")
    }
}

#[cfg(feature = "whisper")]
impl Drop for PooledState<'_> {
    fn drop(&mut self) {
        if let (Some(state), Ok(mut free)) = (self.state.take(), self.pool.free.lock()) {
            free.push(state);
            self.pool.returned.notify_one();
        }
    }
}

/// How much audio Whisper looks at, in its 20 ms steps. It always works through a full 30 seconds
/// (1500 steps), even for a 4-second sentence, which processors cannot do in time. The sentence
/// plus three quarters of its length as room gives nearly the same text about 4 times faster; with
/// less room (256 steps for 4.5 s) it starts repeating itself.
#[cfg(feature = "whisper")]
fn cpu_audio_ctx(samples: usize) -> i32 {
    let steps = samples.div_ceil(320) * 7 / 4;
    steps.next_multiple_of(64).clamp(384, 1500) as i32
}

/// In-process open-source Whisper transcriber powered by `whisper-rs` (`whisper.cpp`).
/// Uses Metal automatically on Apple Silicon, Vulkan/CUDA when compiled with those features,
/// and fast multi-threaded CPU SIMD as a universal fallback.
#[cfg(feature = "whisper")]
pub struct WhisperRsTranscriber {
    // Keep `_ctx` alive alongside the reusable `WhisperState` so Metal/KV buffers stay warm.
    _ctx: Arc<WhisperContext>,
    states: Arc<StatePool>,
    language: Option<String>,
    translate: bool,
    threads: i32,
    /// Whisper runs on a graphics card, not on the processor.
    on_gpu: bool,
}

#[cfg(feature = "whisper")]
impl WhisperRsTranscriber {
    pub fn load(
        model_path: &Path,
        language: Option<String>,
        translate: bool,
        use_gpu: bool,
    ) -> Result<Self> {
        whisper_rs::install_logging_hooks();

        let mut ctx_params = WhisperContextParameters::default();
        ctx_params.use_gpu(use_gpu);
        // Flash attention: faster on the GPU with the same output. Left off on the CPU, where
        // whisper.cpp gains little from it.
        ctx_params.flash_attn(use_gpu);

        let path_str = model_path
            .to_str()
            .context("model path contains invalid UTF-8")?;

        let t0 = Instant::now();
        let ctx = WhisperContext::new_with_params(path_str, ctx_params)
            .with_context(|| format!("failed to load Whisper model from {}", model_path.display()))?;
        let state = ctx
            .create_state()
            .context("failed to allocate initial WhisperState")?;

        // Cap CPU threads at 4 so Apple Silicon stays on Performance cores and avoids
        // E-core synchronization stalls (same win we measured on NLLB-200).
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4) as i32)
            .unwrap_or(4);

        let lang = language.filter(|l| !l.is_empty() && l != "auto");

        tracing::info!(
            model = %model_path.display(),
            load_ms = t0.elapsed().as_millis(),
            language = ?lang.as_deref().unwrap_or("auto"),
            translate,
            use_gpu,
            threads,
            "loaded in-process Whisper model"
        );

        let ctx = Arc::new(ctx);
        Ok(Self {
            _ctx: Arc::clone(&ctx),
            states: Arc::new(StatePool::new(Arc::clone(&ctx), state)),
            language: lang,
            translate,
            threads,
            on_gpu: use_gpu && crate::cpu_turn::BUILT_WITH_GPU,
        })
    }
}

#[cfg(feature = "whisper")]
impl Transcriber for WhisperRsTranscriber {
    fn transcribe_chunk<'a>(
        &'a self,
        pcm_16k: &'a [f32],
        chunk_start_ms: u64,
        chunk_duration_ms: u64,
        src_lang: Option<&'a str>,
        initial_prompt: Option<&'a str>,
    ) -> BoxFuture<'a, Result<TranscribeOutput>> {
        let pcm = pcm_16k.to_vec();
        let states = Arc::clone(&self.states);
        let language = src_lang
            .filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto"))
            .map(str::to_string)
            .or_else(|| self.language.clone());
        let prompt = initial_prompt
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(str::to_string);
        let translate = self.translate;
        let threads = self.threads;
        let audio_ctx = if self.on_gpu { 0 } else { cpu_audio_ctx(pcm.len()) };

        Box::pin(async move {
            // Fast silence gate before invoking Whisper.
            if rms_db(&pcm) < -45.0 {
                return Ok(TranscribeOutput {
                    cues: Vec::new(),
                    detected_lang: language.unwrap_or_else(|| "en".to_string()),
                });
            }

            tokio::task::spawn_blocking(move || {
                let _turn = crate::cpu_turn::take();
                let t0 = Instant::now();
                let mut guard = states.take()?;

                let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
                params.set_n_threads(threads);
                params.set_audio_ctx(audio_ctx);
                params.set_language(language.as_deref());
                params.set_translate(translate);
                // Disable Whisper temperature fallback retries (which can 5x latency and produce
                // high-temperature gibberish on live TV background music).
                params.set_temperature(0.0);
                params.set_temperature_inc(0.0);
                // Keep internal token history isolated across concurrent streams,
                // while providing stream-local continuity via `initial_prompt`.
                params.set_no_context(true);
                if let Some(ref p) = prompt {
                    params.set_initial_prompt(p);
                }
                params.set_suppress_blank(true);
                params.set_suppress_nst(true);
                params.set_no_speech_thold(0.85);
                // Guard against Whisper repeat-loop hallucinations on music/promo bumpers
                // (e.g. emitting the same phrase 50x at 200 ms intervals).
                params.set_entropy_thold(2.4);
                params.set_logprob_thold(-1.0);
                params.set_max_tokens(96);
                params.set_print_special(false);
                params.set_print_progress(false);
                params.set_print_realtime(false);
                params.set_print_timestamps(false);

                guard
                    .full(params, &pcm)
                    .context("whisper.cpp full() inference failed")?;

                let detected_lang = if let Some(ref pinned) = language {
                    pinned.clone()
                } else {
                    let lang_id = guard.full_lang_id_from_state();
                    whisper_rs::get_lang_str(lang_id)
                        .unwrap_or("en")
                        .to_string()
                };

                let mut cues: Vec<SubtitleCue> = Vec::new();
                let mut prev_norm = String::new();
                let mut repeat_run: usize = 0;
                for seg in guard.as_iter() {
                    if seg.no_speech_probability() > 0.88 {
                        continue;
                    }
                    let raw_text = seg.to_str_lossy().unwrap_or_default();
                    let cleaned = clean_whisper_text(&raw_text);
                    if cleaned.is_empty() {
                        continue;
                    }

                    // Collapse Whisper repeat-loop hallucinations within a single chunk
                    // (e.g. 50 identical 200 ms segments during background music).
                    let norm = normalize_for_dedup(&cleaned);
                    if !norm.is_empty() && norm == prev_norm {
                        repeat_run += 1;
                        if repeat_run >= 3 {
                            tracing::debug!(
                                text = %cleaned,
                                repeat_run,
                                "stopped Whisper intra-chunk repeat loop"
                            );
                            break;
                        }
                        continue;
                    }
                    prev_norm = norm;
                    repeat_run = 0;

                    // Whisper timestamps are in centiseconds (10 ms units) relative to this chunk.
                    let rel_start_ms = (seg.start_timestamp().max(0) as u64) * 10;
                    let rel_end_ms = (seg.end_timestamp().max(0) as u64) * 10;
                    let seg_start = chunk_start_ms + rel_start_ms.min(chunk_duration_ms);
                    // Never inflate a cue past the end of its own audio chunk so fast dialogue
                    // never cascades late into the next utterance.
                    let max_dur_in_chunk = chunk_duration_ms
                        .saturating_sub(rel_start_ms)
                        .max(350);
                    let raw_dur = rel_end_ms.saturating_sub(rel_start_ms);
                    let seg_dur = if raw_dur == 0 {
                        max_dur_in_chunk
                    } else {
                        raw_dur.clamp(350, max_dur_in_chunk)
                    };

                    cues.push(SubtitleCue {
                        start_ms: seg_start,
                        duration_ms: seg_dur,
                        text: cleaned,
                    });
                }

                // Trim intra-chunk cues so back-to-back segments never overlap or push each other late.
                for i in 0..cues.len().saturating_sub(1) {
                    let next_start = cues[i + 1].start_ms;
                    let max_dur = next_start.saturating_sub(cues[i].start_ms).saturating_sub(20);
                    if max_dur >= 200 && cues[i].duration_ms > max_dur {
                        cues[i].duration_ms = max_dur;
                    }
                }

                tracing::info!(
                    chunk_start_ms,
                    lang = %detected_lang,
                    infer_ms = t0.elapsed().as_millis(),
                    cues = cues.len(),
                    "transcribed audio chunk"
                );
                Ok(TranscribeOutput {
                    cues,
                    detected_lang,
                })
            })
            .await
            .context("Whisper blocking task panicked")?
        })
    }
}

/// Configuration for the TinyASR backend. TinyASR ships one INT4 model per language
/// group (~30-38 MiB `.tzf` files, 75 languages; see TelegramMessenger/TinyASR on
/// Hugging Face), so the model file and its language are configuration, not constants.
#[derive(Debug, Clone)]
pub struct TinyAsrConfig {
    /// Path to the `tinyasr_cli` helper binary.
    pub cli_path: PathBuf,
    /// Path to a `.tzf` speech model (e.g. `zh.tzf`, `en-es-it-pt.tzf`).
    pub model_path: PathBuf,
    /// Path to `silero_vad.onnx` (TinyASR's own VAD model).
    pub vad_path: PathBuf,
    /// Language code the model should recognize (e.g. `zh`, `en`); also reported
    /// back as `detected_lang`, since TinyASR does not auto-detect per chunk.
    pub lang: String,
    /// Inference threads passed to `tinyasr_cli`.
    pub threads: usize,
}

impl TinyAsrConfig {
    /// Read configuration from `TINYASR_CLI`, `TINYASR_MODEL`, `TINYASR_VAD`,
    /// `TINYASR_LANG`, `TINYASR_THREADS`. Unset paths default to
    /// `~/workspace/tinyasr/...` when that layout exists, else bare file names.
    pub fn from_env() -> Self {
        fn env_path(key: &str, home_rel: &str, bare: &str) -> PathBuf {
            if let Ok(v) = std::env::var(key) {
                if !v.trim().is_empty() {
                    return PathBuf::from(v);
                }
            }
            if let Some(home) = dirs::home_dir() {
                let candidate = home.join(home_rel);
                if candidate.exists() {
                    return candidate;
                }
            }
            PathBuf::from(bare)
        }
        Self {
            cli_path: env_path("TINYASR_CLI", "workspace/tinyasr/tinyasr_cli", "tinyasr_cli"),
            model_path: env_path(
                "TINYASR_MODEL",
                "workspace/tinyasr/models/zh.tzf",
                "zh.tzf",
            ),
            vad_path: env_path(
                "TINYASR_VAD",
                "workspace/tinyasr/models/silero_vad.onnx",
                "silero_vad.onnx",
            ),
            lang: std::env::var("TINYASR_LANG")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| "zh".to_string()),
            threads: std::env::var("TINYASR_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&n| n > 0)
                .unwrap_or(2),
        }
    }
}

/// TinyASR backend: writes each chunk as 16 kHz mono f32le raw audio to a temp
/// file and runs `tinyasr_cli <model.tzf> <silero_vad.onnx> <lang> <raw> <threads>`
/// as a subprocess. The CLI prints one JSON array per line on stdout; each element
/// is a token with `text`, `start` and `end` in seconds relative to the chunk.
/// Spawning a process per chunk costs a model load each time (~1 s measured on a
/// weak VPS for a 6 s chunk, most of it model load + inference), so this backend
/// suits longer chunks / VAD segments rather than sub-second slices.
pub struct TinyAsrTranscriber {
    config: TinyAsrConfig,
}

impl TinyAsrTranscriber {
    pub fn new(config: TinyAsrConfig) -> Result<Self> {
        for (label, path) in [
            ("tinyasr_cli binary", &config.cli_path),
            ("TinyASR model", &config.model_path),
            ("TinyASR VAD model", &config.vad_path),
        ] {
            anyhow::ensure!(
                path.exists(),
                "{label} not found at {} (set TINYASR_CLI / TINYASR_MODEL / TINYASR_VAD)",
                path.display()
            );
        }
        tracing::info!(
            cli = %config.cli_path.display(),
            model = %config.model_path.display(),
            lang = %config.lang,
            threads = config.threads,
            "TinyASR backend configured"
        );
        Ok(Self { config })
    }

    pub fn from_env() -> Result<Self> {
        Self::new(TinyAsrConfig::from_env())
    }
}

impl Transcriber for TinyAsrTranscriber {
    fn transcribe_chunk<'a>(
        &'a self,
        pcm_16k: &'a [f32],
        chunk_start_ms: u64,
        chunk_duration_ms: u64,
        _src_lang: Option<&'a str>,
        _initial_prompt: Option<&'a str>,
    ) -> BoxFuture<'a, Result<TranscribeOutput>> {
        let config = self.config.clone();
        let pcm = pcm_16k.to_vec();
        Box::pin(async move {
            if rms_db(&pcm) < -45.0 {
                return Ok(TranscribeOutput {
                    cues: Vec::new(),
                    detected_lang: config.lang.clone(),
                });
            }
            let t0 = std::time::Instant::now();
            let stdout = tokio::task::spawn_blocking(move || -> Result<String> {
                let raw_path = std::env::temp_dir().join(format!(
                    "vlc-live-subs-tinyasr-{}-{}.raw",
                    std::process::id(),
                    chunk_start_ms
                ));
                let mut bytes = Vec::with_capacity(pcm.len() * 4);
                for s in &pcm {
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
                std::fs::write(&raw_path, &bytes)
                    .with_context(|| format!("writing {}", raw_path.display()))?;
                let output = std::process::Command::new(&config.cli_path)
                    .arg(&config.model_path)
                    .arg(&config.vad_path)
                    .arg(&config.lang)
                    .arg(&raw_path)
                    .arg(config.threads.to_string())
                    .output()
                    .with_context(|| {
                        format!("running tinyasr_cli at {}", config.cli_path.display())
                    });
                let _ = std::fs::remove_file(&raw_path);
                let output = output?;
                anyhow::ensure!(
                    output.status.success(),
                    "tinyasr_cli exited with {}: {}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr).trim()
                );
                Ok(String::from_utf8_lossy(&output.stdout).into_owned())
            })
            .await
            .context("TinyASR blocking task panicked")??;

            let cues = parse_tinyasr_cues(&stdout, chunk_start_ms, chunk_duration_ms);
            tracing::info!(
                chunk_start_ms,
                lang = %self.config.lang,
                infer_ms = t0.elapsed().as_millis(),
                cues = cues.len(),
                "transcribed audio chunk (TinyASR)"
            );
            Ok(TranscribeOutput {
                cues,
                detected_lang: self.config.lang.clone(),
            })
        })
    }
}

/// Turn tinyasr_cli stdout (JSON token arrays, one per line) into subtitle cues.
/// Tokens are grouped into one cue per line; a line without usable timestamps
/// becomes a single cue spanning the chunk. CJK text joins without spaces,
/// space-separated languages keep single spaces between tokens that need them.
fn parse_tinyasr_cues(stdout: &str, chunk_start_ms: u64, chunk_duration_ms: u64) -> Vec<SubtitleCue> {
    let mut cues = Vec::new();
    for line in stdout.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(tokens) = serde_json::from_str::<Vec<serde_json::Value>>(line) else {
            tracing::warn!("unparseable tinyasr_cli output line: {line}");
            continue;
        };
        let mut text = String::new();
        let mut first_start: Option<f64> = None;
        let mut last_end: Option<f64> = None;
        for tok in &tokens {
            let Some(t) = tok.get("text").and_then(|v| v.as_str()) else {
                continue;
            };
            if t.is_empty() {
                continue;
            }
            let join = tok.get("join").and_then(|v| v.as_bool()).unwrap_or(false);
            if !text.is_empty() && !join && !text.ends_with(char::is_whitespace) {
                text.push(' ');
            }
            text.push_str(t);
            if first_start.is_none() {
                first_start = tok.get("start").and_then(|v| v.as_f64());
            }
            if let Some(e) = tok.get("end").and_then(|v| v.as_f64()) {
                last_end = Some(e);
            }
        }
        let text = text.trim().to_string();
        if text.is_empty() {
            continue;
        }
        let rel_start = first_start
            .map(|s| (s.max(0.0) * 1000.0) as u64)
            .unwrap_or(0)
            .min(chunk_duration_ms);
        let rel_end = last_end
            .map(|e| (e.max(0.0) * 1000.0) as u64)
            .unwrap_or(chunk_duration_ms)
            .clamp(rel_start, chunk_duration_ms.max(rel_start));
        cues.push(SubtitleCue {
            start_ms: chunk_start_ms + rel_start,
            duration_ms: rel_end.saturating_sub(rel_start).clamp(350, chunk_duration_ms.max(350)),
            text,
        });
    }
    cues
}

/// Filter out empty strings and common non-speech Whisper artifacts like `[Music]` or `(blank)`.
#[cfg(feature = "whisper")]
fn clean_whisper_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('(') && trimmed.ends_with(')'))
    {
        return String::new();
    }
    trimmed
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -100.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if rms < 1e-6 {
        -100.0
    } else {
        (20.0 * rms.log10()) as f32
    }
}

#[cfg(feature = "whisper")]
fn normalize_for_dedup(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn format_mm_ss(ms: u64) -> String {
    let total_secs = ms / 1000;
    let mins = total_secs / 60;
    let secs = total_secs % 60;
    format!("{mins:02}:{secs:02}")
}

#[cfg(all(test, feature = "whisper"))]
mod audio_ctx_tests {
    use super::cpu_audio_ctx;

    #[test]
    fn audio_window_covers_the_sentence_with_room_to_spare() {
        assert_eq!(cpu_audio_ctx(16_000), 384);
        assert_eq!(cpu_audio_ctx(16_000 * 4), 384);
        assert_eq!(cpu_audio_ctx(16_000 * 9), 832);
        assert_eq!(cpu_audio_ctx(16_000 * 30), 1500);
        assert_eq!(cpu_audio_ctx(16_000 * 60), 1500);
    }
}

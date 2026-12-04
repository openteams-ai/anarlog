//! collab-capture: headless meeting capture for the Collab desktop.
//!
//! Records the microphone and the machine's audio output (the other side of a call)
//! as two aligned tracks, with echo cancellation on the mic so your speakers are not
//! transcribed twice. Built on Anarlog's MIT `audio-actual` and `aec` crates.
//! The canceller also turns your own voice down, so it is only used while the
//! other side is audible on speakers; see `mic_select`.
//!
//!   collab-capture probe              # JSON: can we open the mic / system audio?
//!   collab-capture devices            # JSON: input devices
//!   collab-capture record --out DIR   # writes DIR/mic.wav + DIR/system.wav,
//!                                     # streams JSON lines on stdout (see sink.rs)
//!   collab-capture record --no-files  # stream only; the parent keeps the audio
//!
//! `record` stops on stdin EOF (the parent closing the pipe), SIGINT, SIGTERM,
//! or `--max-seconds`. Logs go to stderr; stdout carries only JSON events.

mod mic_select;
mod sink;

use std::path::PathBuf;

use anlg_audio::{AudioProvider, CaptureChannel, CaptureConfig, CaptureEvent};
use anlg_audio_actual::ActualAudio;
use clap::{Parser, Subcommand};
use mic_select::MicSelector;
use serde_json::json;
use sink::{Event, Sink, Track};
use tokio::io::AsyncReadExt;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Check that the mic and system audio can be opened (triggers OS permission prompts).
    Probe {
        #[arg(long)]
        mic_device: Option<String>,
    },
    /// List microphone devices.
    Devices,
    /// Record until stdin closes or a signal arrives.
    Record {
        /// Directory for mic.wav and system.wav. Must not already contain them.
        /// Omit with --no-files when the reader of stdout keeps the audio.
        #[arg(
            long,
            required_unless_present = "no_files",
            conflicts_with = "no_files"
        )]
        out: Option<PathBuf>,
        /// Stream only; write no WAVs (the parent process owns the recording).
        #[arg(long, conflicts_with_all = ["no_stream", "keep_raw"])]
        no_files: bool,
        #[arg(long)]
        mic_device: Option<String>,
        #[arg(long, default_value_t = 16_000)]
        sample_rate: u32,
        /// Samples per frame (default 20 ms at 16 kHz).
        #[arg(long, default_value_t = 320)]
        chunk_size: usize,
        #[arg(long)]
        no_aec: bool,
        /// Also keep the mic before echo cancellation, as mic_raw.wav.
        #[arg(long)]
        keep_raw: bool,
        /// Write files only; no audio on stdout.
        #[arg(long)]
        no_stream: bool,
        /// Ignore stdin (for running by hand in a terminal; stop with Ctrl-C).
        #[arg(long)]
        ignore_stdin: bool,
        #[arg(long)]
        max_seconds: Option<f64>,
    },
}

fn print(v: serde_json::Value) {
    println!("{v}");
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_env("COLLAB_CAPTURE_LOG")
                .unwrap_or_else(|_| "warn".into()),
        )
        .init();

    let audio = ActualAudio;
    match Cli::parse().cmd {
        Cmd::Probe { mic_device } => {
            let mic = audio.probe_mic(mic_device).map_err(|e| e.to_string());
            let system = audio.probe_speaker().map_err(|e| e.to_string());
            let ok = mic.is_ok() && system.is_ok();
            print(json!({
                "type": "probe",
                "mic": mic.err().map_or(json!({"ok": true}), |e| json!({"ok": false, "error": e})),
                "system": system.err().map_or(json!({"ok": true}), |e| json!({"ok": false, "error": e})),
            }));
            std::process::exit(if ok { 0 } else { 2 });
        }
        Cmd::Devices => {
            print(json!({
                "type": "devices",
                "default": audio.default_device_name(),
                "mic": audio.list_mic_devices(),
            }));
        }
        Cmd::Record {
            out,
            no_files: _,
            mic_device,
            sample_rate,
            chunk_size,
            no_aec,
            keep_raw,
            no_stream,
            ignore_stdin,
            max_seconds,
        } => {
            let stdout = (!no_stream).then(|| std::io::BufWriter::new(std::io::stdout()));
            let mut sink = Sink::create(out.as_deref(), sample_rate, keep_raw, stdout)?;
            let mut stream = audio
                .open_capture(CaptureConfig {
                    sample_rate,
                    chunk_size,
                    mic_device,
                    enable_aec: !no_aec,
                })
                .map_err(|e| anyhow::anyhow!("open capture: {e}"))?;
            sink.started(!no_aec);

            let mut mics = MicSelector::new(sample_rate);
            let reason = record(&mut sink, &mut stream, &mut mics, ignore_stdin, max_seconds).await;
            let seconds = sink.seconds();
            let files = sink.finish(reason)?;
            tracing::info!(reason, seconds, ?files, "stopped");
        }
    }
    Ok(())
}

async fn stdin_closed() {
    let mut stdin = tokio::io::stdin();
    let mut buf = [0u8; 256];
    loop {
        match stdin.read(&mut buf).await {
            Ok(0) | Err(_) => return,
            Ok(_) => {} // any input is ignored; only EOF matters
        }
    }
}

#[cfg(unix)]
async fn terminated() {
    use tokio::signal::unix::{SignalKind, signal};
    match signal(SignalKind::terminate()) {
        Ok(mut s) => {
            s.recv().await;
        }
        Err(_) => std::future::pending().await,
    }
}

#[cfg(not(unix))]
async fn terminated() {
    std::future::pending::<()>().await
}

fn track(c: &CaptureChannel) -> Track {
    match c {
        CaptureChannel::Mic => Track::Mic,
        CaptureChannel::Speaker => Track::System,
    }
}

async fn record<W: std::io::Write>(
    sink: &mut Sink<W>,
    stream: &mut anlg_audio::CaptureStream,
    mics: &mut MicSelector,
    ignore_stdin: bool,
    max_seconds: Option<f64>,
) -> &'static str {
    let stdin = async {
        if ignore_stdin {
            std::future::pending::<()>().await
        } else {
            stdin_closed().await
        }
    };
    tokio::pin!(stdin);
    let term = terminated();
    tokio::pin!(term);
    // Headphones can come and go mid-call; re-check the outputs now and then.
    let mut output_check = tokio::time::interval(std::time::Duration::from_secs(2));

    loop {
        tokio::select! {
            _ = &mut stdin => return "stdin_closed",
            _ = tokio::signal::ctrl_c() => return "signal",
            _ = &mut term => return "signal",
            _ = output_check.tick() => {
                let headphones = tokio::task::spawn_blocking(|| {
                    anlg_audio_device::headphone_only_output().is_some()
                })
                .await
                .unwrap_or(false);
                mics.set_headphones(headphones);
            }
            item = stream.next_event() => {
                let event = match item {
                    None => return "stream_ended",
                    Some(Err(e)) => {
                        tracing::error!(error = %e, "capture_error");
                        sink.emit(&Event::Failed { track: Track::Mic, error: e.to_string() });
                        return "capture_error";
                    }
                    Some(Ok(ev)) => ev,
                };
                let (frame, gap) = match event {
                    CaptureEvent::Frame(f) => (f, false),
                    CaptureEvent::Gap(f) => (f, true),
                    CaptureEvent::ChannelReady { channel, device } => {
                        sink.emit(&Event::Ready { track: track(&channel), device: device.as_deref() });
                        continue;
                    }
                    CaptureEvent::ChannelFailed { channel, error } => {
                        // The other track keeps recording; the stream retries the failed one.
                        sink.emit(&Event::Failed { track: track(&channel), error: error.to_string() });
                        continue;
                    }
                };
                let mic = mics.select(&frame.raw_mic, frame.aec_mic.as_deref(), &frame.raw_speaker);
                if let Err(e) = sink.frame(&mic, &frame.raw_speaker, &frame.raw_mic, gap) {
                    tracing::error!(error = %e, "write_failed");
                    return "write_failed";
                }
                if max_seconds.is_some_and(|m| sink.seconds() >= m) {
                    return "max_seconds";
                }
            }
        }
    }
}

//! Turns capture events into two WAV files plus a JSON-lines event stream.
//!
//! Kept free of any device code so it can be tested with synthetic frames.

use std::io::Write;
use std::path::{Path, PathBuf};

use base64::Engine;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Track {
    /// The local speaker: microphone, echo-cancelled when AEC is available.
    Mic,
    /// Everyone else: what the machine plays out (the other side of the call).
    System,
}

/// One line on stdout. The sidecar reads these.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event<'a> {
    Started {
        sample_rate: u32,
        aec: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        files: Option<&'a Files>,
    },
    Ready {
        track: Track,
        device: Option<&'a str>,
    },
    Failed {
        track: Track,
        error: String,
    },
    /// 16-bit little-endian mono PCM, base64. `t` is the track offset in seconds
    /// of the first sample, so both tracks share one clock.
    Audio {
        track: Track,
        t: f64,
        pcm: String,
    },
    /// Clock padding: a device delivered nothing for this span. Written to the WAVs
    /// as silence so offsets stay aligned, but not streamed as speech.
    Gap {
        t: f64,
        seconds: f64,
    },
    Stopped {
        reason: &'a str,
        seconds: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        files: Option<&'a Files>,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct Files {
    pub mic: PathBuf,
    pub system: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mic_raw: Option<PathBuf>,
}

impl Files {
    pub fn in_dir(dir: &Path, keep_raw: bool) -> Self {
        Self {
            mic: dir.join("mic.wav"),
            system: dir.join("system.wav"),
            mic_raw: keep_raw.then(|| dir.join("mic_raw.wav")),
        }
    }
}

type Wav = hound::WavWriter<std::io::BufWriter<std::fs::File>>;

struct Wavs {
    mic: Wav,
    system: Wav,
    mic_raw: Option<Wav>,
}

pub struct Sink<W: Write> {
    sample_rate: u32,
    files: Option<Files>,
    wavs: Option<Wavs>,
    samples: u64,
    out: Option<W>,
}

fn wav(path: &Path, sample_rate: u32) -> anyhow::Result<Wav> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    // create_new: never overwrite an earlier recording.
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| anyhow::anyhow!("cannot create {}: {e}", path.display()))?;
    Ok(hound::WavWriter::new(std::io::BufWriter::new(file), spec)?)
}

pub fn to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16
}

fn pcm_b64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        bytes.extend_from_slice(&to_i16(s).to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

impl<W: Write> Sink<W> {
    /// `dir` is where the WAVs go (`None`: stream only, the caller keeps the
    /// audio); `out` is where JSON events go (`None`: files only).
    pub fn create(
        dir: Option<&Path>,
        sample_rate: u32,
        keep_raw: bool,
        out: Option<W>,
    ) -> anyhow::Result<Self> {
        let (files, wavs) = match dir {
            None => (None, None),
            Some(dir) => {
                std::fs::create_dir_all(dir)?;
                let files = Files::in_dir(dir, keep_raw);
                let wavs = Wavs {
                    mic: wav(&files.mic, sample_rate)?,
                    system: wav(&files.system, sample_rate)?,
                    mic_raw: match &files.mic_raw {
                        Some(p) => Some(wav(p, sample_rate)?),
                        None => None,
                    },
                };
                (Some(files), Some(wavs))
            }
        };
        Ok(Self {
            sample_rate,
            files,
            wavs,
            samples: 0,
            out,
        })
    }

    pub fn seconds(&self) -> f64 {
        self.samples as f64 / self.sample_rate as f64
    }

    /// Emits an event. Returns false once the reader has gone away, so the caller can stop.
    pub fn emit(&mut self, event: &Event<'_>) -> bool {
        let Some(out) = self.out.as_mut() else {
            return true;
        };
        let ok = serde_json::to_writer(&mut *out, event).is_ok()
            && out.write_all(b"\n").is_ok()
            && out.flush().is_ok();
        if !ok {
            // Keep recording to disk; just stop streaming.
            self.out = None;
        }
        ok
    }

    pub fn started(&mut self, aec: bool) -> bool {
        let files = self.files.clone();
        self.emit(&Event::Started {
            sample_rate: self.sample_rate,
            aec,
            files: files.as_ref(),
        })
    }

    /// Writes one aligned frame to both tracks. `mic` should already be the
    /// echo-cancelled signal when AEC ran. Returns false if the stream reader went away.
    pub fn frame(
        &mut self,
        mic: &[f32],
        system: &[f32],
        mic_raw: &[f32],
        is_gap: bool,
    ) -> anyhow::Result<bool> {
        let t = self.seconds();
        // Tracks are aligned upstream; guard anyway so a short side can't skew the clock.
        let n = mic.len().max(system.len());
        if let Some(w) = self.wavs.as_mut() {
            for i in 0..n {
                w.mic.write_sample(to_i16(*mic.get(i).unwrap_or(&0.0)))?;
                w.system
                    .write_sample(to_i16(*system.get(i).unwrap_or(&0.0)))?;
                if let Some(raw) = w.mic_raw.as_mut() {
                    raw.write_sample(to_i16(*mic_raw.get(i).unwrap_or(&0.0)))?;
                }
            }
        }
        self.samples += n as u64;

        if is_gap {
            let seconds = n as f64 / self.sample_rate as f64;
            return Ok(self.emit(&Event::Gap { t, seconds }));
        }
        let a = self.emit(&Event::Audio {
            track: Track::Mic,
            t,
            pcm: pcm_b64(mic),
        });
        let b = self.emit(&Event::Audio {
            track: Track::System,
            t,
            pcm: pcm_b64(system),
        });
        Ok(a && b)
    }

    /// Finalizes both WAVs (headers carry the length) and emits `stopped`.
    pub fn finish(mut self, reason: &str) -> anyhow::Result<Option<Files>> {
        let seconds = self.seconds();
        let files = self.files.clone();
        let out = self.out.take();
        if let Some(w) = self.wavs.take() {
            w.mic.finalize()?;
            w.system.finalize()?;
            if let Some(raw) = w.mic_raw {
                raw.finalize()?;
            }
        }
        if let Some(mut out) = out {
            let _ = serde_json::to_writer(
                &mut out,
                &Event::Stopped {
                    reason,
                    seconds,
                    files: files.as_ref(),
                },
            );
            let _ = out.write_all(b"\n");
            let _ = out.flush();
        }
        Ok(files)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(buf: &[u8]) -> Vec<serde_json::Value> {
        std::str::from_utf8(buf)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn writes_two_aligned_tracks_and_streams_tagged_audio() {
        let dir = tempfile::tempdir().unwrap();
        let mut out = Vec::new();
        {
            let mut sink = Sink::create(Some(dir.path()), 16_000, false, Some(&mut out)).unwrap();
            assert!(sink.started(true));
            let mic = vec![0.5f32; 160];
            let sys = vec![-0.25f32; 160];
            assert!(sink.frame(&mic, &sys, &mic, false).unwrap());
            assert!(
                sink.frame(&[0.0; 320], &[0.0; 320], &[0.0; 320], true)
                    .unwrap()
            );
            assert!(sink.frame(&mic, &sys, &mic, false).unwrap());
            sink.finish("stdin_closed").unwrap();
        }

        let mic = hound::WavReader::open(dir.path().join("mic.wav")).unwrap();
        let sys = hound::WavReader::open(dir.path().join("system.wav")).unwrap();
        assert_eq!(mic.spec().sample_rate, 16_000);
        assert_eq!(mic.duration(), 640);
        assert_eq!(sys.duration(), 640, "tracks must stay the same length");
        let sys_samples: Vec<i16> = sys.into_samples().map(Result::unwrap).collect();
        assert_eq!(sys_samples[0], to_i16(-0.25));
        assert_eq!(sys_samples[200], 0, "gap is written as silence");
        assert!(!dir.path().join("mic_raw.wav").exists());

        let ev = lines(&out);
        let kinds: Vec<&str> = ev.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            [
                "started", "audio", "audio", "gap", "audio", "audio", "stopped"
            ]
        );
        assert_eq!(ev[1]["track"], "mic");
        assert_eq!(ev[2]["track"], "system");
        assert_eq!(ev[3]["t"], 0.01);
        assert_eq!(ev[4]["t"], 0.03, "audio after a gap keeps the shared clock");
        assert_eq!(ev[6]["seconds"], 0.04);
        assert_eq!(ev[6]["reason"], "stdin_closed");

        let pcm = base64::engine::general_purpose::STANDARD
            .decode(ev[1]["pcm"].as_str().unwrap())
            .unwrap();
        assert_eq!(pcm.len(), 320);
        assert_eq!(i16::from_le_bytes([pcm[0], pcm[1]]), to_i16(0.5));
    }

    #[test]
    fn keep_raw_writes_the_unprocessed_mic_too() {
        let dir = tempfile::tempdir().unwrap();
        let mut sink: Sink<Vec<u8>> = Sink::create(Some(dir.path()), 16_000, true, None).unwrap();
        sink.frame(&[0.0; 10], &[0.0; 10], &[0.9; 10], false)
            .unwrap();
        sink.finish("signal").unwrap();
        let raw: Vec<i16> = hound::WavReader::open(dir.path().join("mic_raw.wav"))
            .unwrap()
            .into_samples()
            .map(Result::unwrap)
            .collect();
        assert_eq!(raw, vec![to_i16(0.9); 10]);
    }

    #[test]
    fn refuses_to_overwrite_an_earlier_recording() {
        let dir = tempfile::tempdir().unwrap();
        let sink: Sink<Vec<u8>> = Sink::create(Some(dir.path()), 16_000, false, None).unwrap();
        sink.finish("signal").unwrap();
        assert!(Sink::<Vec<u8>>::create(Some(dir.path()), 16_000, false, None).is_err());
    }

    #[test]
    fn a_closed_reader_stops_streaming_but_not_recording() {
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let mut sink = Sink::create(Some(dir.path()), 16_000, false, Some(Broken)).unwrap();
        assert!(
            !sink
                .frame(&[0.1; 10], &[0.1; 10], &[0.1; 10], false)
                .unwrap()
        );
        sink.frame(&[0.1; 10], &[0.1; 10], &[0.1; 10], false)
            .unwrap();
        sink.finish("signal").unwrap();
        let n = hound::WavReader::open(dir.path().join("mic.wav"))
            .unwrap()
            .duration();
        assert_eq!(n, 20);
    }

    #[test]
    fn stream_only_writes_no_files() {
        let mut out = Vec::new();
        {
            let mut sink = Sink::create(None, 16_000, false, Some(&mut out)).unwrap();
            sink.started(true);
            sink.frame(&[0.1; 10], &[0.2; 10], &[0.1; 10], false)
                .unwrap();
            assert_eq!(sink.finish("stdin_closed").unwrap().map(|f| f.mic), None);
        }
        let ev = lines(&out);
        assert!(ev[0].get("files").is_none());
        assert_eq!(ev.last().unwrap()["seconds"], 10.0 / 16_000.0);
    }

    #[test]
    fn clamps_out_of_range_samples() {
        assert_eq!(to_i16(2.0), i16::MAX);
        assert_eq!(to_i16(-2.0), -i16::MAX);
        assert_eq!(to_i16(0.0), 0);
    }
}

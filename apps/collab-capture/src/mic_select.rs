//! Which microphone signal goes on the "You" track: raw or echo-cancelled.
//!
//! Anarlog's echo canceller is a neural model that also suppresses the near
//! end: in a live call through laptop speakers it left the user's own voice
//! 18 dB below the far side, and on a quiet room it outputs 25-50 dB less than
//! the raw mic. Echo only exists while the far side is audible, so the
//! cancelled mic is used only then; otherwise (and always on headphones, where
//! the speakers cannot reach the mic) the raw mic is used. Switches crossfade
//! over one frame so they never click.

/// Far-side level (RMS) above which its echo could reach the mic: -50 dBFS.
const FAR_ACTIVE_RMS: f32 = 0.003_2;
/// How long after the far side goes quiet its echo (room tail plus the
/// canceller's alignment) may still be in the mic.
const ECHO_HOLD_SECONDS: f32 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicSource {
    Raw,
    Cancelled,
}

pub struct MicSelector {
    hold_samples: u64,
    /// Samples since the far side was last audible (saturates).
    far_quiet_for: u64,
    headphones: bool,
    current: MicSource,
}

impl MicSelector {
    pub fn new(sample_rate: u32) -> Self {
        let hold_samples = (sample_rate as f32 * ECHO_HOLD_SECONDS) as u64;
        Self {
            hold_samples,
            far_quiet_for: hold_samples,
            headphones: false,
            current: MicSource::Raw,
        }
    }

    /// Every output is headphones: the speakers cannot reach the mic.
    pub fn set_headphones(&mut self, headphones: bool) {
        self.headphones = headphones;
    }

    #[cfg(test)]
    pub fn current(&self) -> MicSource {
        self.current
    }

    /// The "You" samples for one aligned frame. `cancelled` is None when echo
    /// cancellation is off or failed for this frame.
    pub fn select(&mut self, raw: &[f32], cancelled: Option<&[f32]>, far: &[f32]) -> Vec<f32> {
        if rms(far) >= FAR_ACTIVE_RMS {
            self.far_quiet_for = 0;
        } else {
            self.far_quiet_for = self.far_quiet_for.saturating_add(far.len() as u64);
        }
        let echo_possible = !self.headphones && self.far_quiet_for < self.hold_samples;
        let next = match cancelled {
            Some(_) if echo_possible => MicSource::Cancelled,
            _ => MicSource::Raw,
        };
        let pick = |source: MicSource| match (source, cancelled) {
            (MicSource::Cancelled, Some(c)) => c,
            _ => raw,
        };
        let previous = self.current;
        self.current = next;
        let to = pick(next);
        if previous == next {
            return to.to_vec();
        }
        crossfade(pick(previous), to)
    }
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
}

/// Linear fade from `from` to `to` across the frame.
fn crossfade(from: &[f32], to: &[f32]) -> Vec<f32> {
    let n = to.len();
    (0..n)
        .map(|i| {
            let w = (i + 1) as f32 / n as f32;
            from.get(i).copied().unwrap_or(0.0) * (1.0 - w) + to[i] * w
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 16_000;
    const FRAME: usize = 320; // 20 ms

    fn frames(selector: &mut MicSelector, far_level: f32, count: usize) -> Vec<f32> {
        let raw = vec![0.4f32; FRAME];
        let cancelled = vec![0.01f32; FRAME];
        let far = vec![far_level; FRAME];
        (0..count)
            .flat_map(|_| selector.select(&raw, Some(&cancelled), &far))
            .collect()
    }

    #[test]
    fn uses_the_raw_mic_while_the_far_side_is_quiet() {
        let mut selector = MicSelector::new(RATE);
        let out = frames(&mut selector, 0.0, 5);
        assert_eq!(selector.current(), MicSource::Raw);
        assert!(out.iter().all(|&s| s == 0.4));
    }

    #[test]
    fn uses_the_cancelled_mic_while_the_far_side_talks_and_for_the_echo_tail() {
        let mut selector = MicSelector::new(RATE);
        frames(&mut selector, 0.2, 3);
        assert_eq!(selector.current(), MicSource::Cancelled);
        // 0.5 s hold = 25 frames of quiet before the raw mic comes back.
        frames(&mut selector, 0.0, 24);
        assert_eq!(
            selector.current(),
            MicSource::Cancelled,
            "echo tail still possible"
        );
        frames(&mut selector, 0.0, 1);
        assert_eq!(selector.current(), MicSource::Raw);
    }

    #[test]
    fn headphones_always_use_the_raw_mic() {
        let mut selector = MicSelector::new(RATE);
        selector.set_headphones(true);
        let out = frames(&mut selector, 0.2, 3);
        assert_eq!(selector.current(), MicSource::Raw);
        assert!(out.iter().all(|&s| s == 0.4));
    }

    #[test]
    fn without_cancellation_the_raw_mic_is_used() {
        let mut selector = MicSelector::new(RATE);
        let raw = vec![0.4f32; FRAME];
        let far = vec![0.2f32; FRAME];
        assert!(selector.select(&raw, None, &far).iter().all(|&s| s == 0.4));
        assert_eq!(selector.current(), MicSource::Raw);
    }

    #[test]
    fn a_switch_crossfades_instead_of_jumping() {
        let mut selector = MicSelector::new(RATE);
        frames(&mut selector, 0.0, 1);
        let switched = frames(&mut selector, 0.2, 1);
        assert!((switched[0] - 0.4).abs() < 0.01, "starts at the raw level");
        assert!(
            (switched[FRAME - 1] - 0.01).abs() < 1e-6,
            "ends at the cancelled level"
        );
        assert!(switched.windows(2).all(|w| w[1] <= w[0]), "monotonic fade");
    }
}

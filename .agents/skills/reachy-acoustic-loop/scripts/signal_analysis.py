"""Synthetic signal and conservative acoustic analysis; no I/O or recordings."""

import numpy as np

RATE = 24000
WINDOW = 480  # 20 ms


def tone(seconds=10, frequency=660, amplitude=0.06, rate=RATE):
    t = np.arange(round(seconds * rate)) / rate
    envelope = np.clip(np.minimum(t / 0.25, (seconds - t) / 0.25), 0, 1)
    return amplitude * np.sin(2 * np.pi * frequency * t) * envelope


def analyze_speech(samples, reference, start_seconds):
    """Compare speech envelopes only after the playback gate; no ASR or I/O."""
    from scipy.signal import butter, sosfilt

    x = np.asarray(samples, dtype=float)
    reference = np.asarray(reference, dtype=float)
    result = {
        "status": "inconclusive",
        "captured_seconds": len(x) / RATE,
        "reference_seconds": len(reference) / RATE,
        "clipping_possible": bool(np.any(np.abs(x) >= 0.999)),
        "clipped_sample_fraction": float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0,
    }
    if start_seconds < 1 or len(x) < RATE or len(reference) < RATE:
        return {**result, "reason": "Insufficient reference or pre-playback baseline"}
    sos = butter(4, [250, 4000], btype="bandpass", fs=RATE, output="sos")

    def envelope(data):
        filtered = sosfilt(sos, data)
        frames = filtered[: len(filtered) // WINDOW * WINDOW].reshape(-1, WINDOW)
        return np.sqrt(np.mean(frames * frames, axis=1))

    source, capture = envelope(reference), envelope(x)
    feature = np.sqrt(source)
    if np.std(feature) < max(np.mean(feature) * 0.05, 1e-8):
        return {
            **result,
            "reason": "Reference has insufficient speech-envelope variation",
        }
    feature -= np.mean(feature)
    # Full reference plus 200 ms post-roll must fit at an onset within two
    # seconds after the observed playback request. No pre-trigger matches.
    first = int(np.ceil(start_seconds / 0.02))
    last = min(int((start_seconds + 2) / 0.02), len(capture) - len(source) - 10)
    if last < first:
        return {**result, "reason": "Incomplete expected reference capture coverage"}
    correlation, offset = -1.0, None
    for position in range(first, last + 1):
        candidate = np.sqrt(capture[position : position + len(source)])
        candidate -= np.mean(candidate)
        score = float(
            np.dot(feature, candidate)
            / (np.linalg.norm(feature) * np.linalg.norm(candidate) + 1e-20)
        )
        if score > correlation:
            correlation, offset = score, position
    result["best_envelope_correlation"] = correlation
    if offset is None or correlation < 0.65:
        return {
            **result,
            "reason": "Insufficient correlated post-trigger reference speech",
        }
    matched = capture[offset : offset + len(source)]
    active = source > np.max(source) * 0.15
    active_count = int(np.sum(active))
    if active_count < 50:
        return {**result, "reason": "Reference has under one second of active speech"}
    baseline = max(
        float(np.percentile(capture[: int((start_seconds - 0.2) / 0.02)], 90)), 1e-8
    )
    signal = float(np.median(matched[active]))
    snr = float(20 * np.log10(max(signal, 1e-9) / baseline))
    gain = float(np.median(matched[active] / source[active]))
    result.update(
        raw_peak=float(np.max(np.abs(x))),
        aligned_reference_start_seconds=offset * 0.02,
        aligned_reference_end_seconds=(offset + len(source)) * 0.02,
        baseline_band_rms=baseline,
        matched_active_band_rms=signal,
        active_to_baseline_db=snr,
        source_active_windows=active_count,
        source_active_seconds=active_count * 0.02,
        fit_gain=gain,
    )
    if snr < 10 or signal < 0.0005:
        return {
            **result,
            "reason": "Correlated speech is too weak relative to baseline",
        }
    weak = active & (matched < source * gain * 10 ** (-12 / 20))
    edges = np.diff(np.r_[False, weak, False].astype(int))
    gaps = list(
        zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    )
    result.update(
        status="weak_intervals_observed" if gaps else "speech_envelope_observed",
        weak_active_windows=int(np.sum(weak)),
        longest_weak_gap_ms=max(
            (int(end - begin) * 20 for begin, end in gaps), default=0
        ),
        weak_intervals_seconds=[
            [
                round((offset + int(begin)) * 0.02, 2),
                round((offset + int(end)) * 0.02, 2),
            ]
            for begin, end in gaps
        ],
        limitation=(
            "Possible microphone clipping: envelope continuity cannot certify clean sound. "
            if result["clipping_possible"]
            else ""
        )
        + "Only reference-active windows are evaluated; microphone processing can imitate gaps. No intelligibility or full audio-fidelity verdict.",
    )
    return result


def analyze(samples, start_seconds, duration, frequency):
    """Start is capture position at playback request, not acoustic arrival."""
    x = np.asarray(samples, dtype=float)
    x = x[: len(x) // WINDOW * WINDOW]
    result = {"status": "inconclusive", "captured_seconds": len(x) / RATE}
    if len(x) < RATE or start_seconds < 1:
        return {**result, "reason": "Insufficient capture or pre-playback baseline"}
    frames = x.reshape(-1, WINDOW)
    window = np.hanning(WINDOW)
    oscillator = np.exp(-2j * np.pi * frequency * np.arange(WINDOW) / RATE)
    band = 2 * np.abs((frames * window) @ oscillator) / window.sum()
    baseline = band[: int((start_seconds - 0.2) / 0.02)]
    noise = max(float(np.percentile(baseline, 95)), 1e-7)
    first = int(start_seconds / 0.02)
    last = min(len(band), int((start_seconds + duration + 2) / 0.02))
    target = band[first:last]
    if not len(target):
        return {**result, "reason": "No post-trigger capture"}
    peak = float(np.max(target))
    threshold = max(0.0005, noise * 8, peak * 0.2)
    active = np.flatnonzero(target > threshold) + first
    result.update(
        raw_peak=float(np.max(np.abs(x))),
        raw_rms=float(np.sqrt(np.mean(x * x))),
        baseline_band_amplitude=noise,
        post_trigger_band_peak=peak,
        identifiable_seconds=len(active) * 0.02,
        detection_threshold=threshold,
    )
    # A brief transient must never yield "zero gaps" or a passing verdict.
    if len(active) < duration * 0.5 / 0.02:
        return {**result, "reason": "Insufficient sustained identifiable tone"}
    lo, hi = int(active[0]), int(active[-1]) + 1
    span = (hi - lo) * 0.02
    result["detected_span_seconds"] = [lo * 0.02, hi * 0.02]
    if lo * 0.02 > start_seconds + 2 or span < duration * 0.85:
        return {**result, "reason": "Late onset or incomplete expected tone coverage"}
    # Ignore the known fade and endpoint uncertainty. Missing tails above remain
    # inconclusive rather than being silently excluded from a dropout verdict.
    lo += 20
    hi -= 20
    interior = band[lo:hi]
    reference = float(np.median(interior))
    if reference < threshold:
        return {**result, "reason": "Tone not reliably above baseline in interior"}
    weak = interior < max(noise * 4, reference * 10 ** (-12 / 20))
    edges = np.diff(np.r_[False, weak, False].astype(int))
    gaps = list(
        zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    )
    result.update(
        status="weak_intervals_observed" if gaps else "tone_observed",
        interior_reference_amplitude=reference,
        longest_weak_gap_ms=max(
            (20 * int(end - begin) for begin, end in gaps), default=0
        ),
        weak_intervals_seconds=[
            [round((lo + begin) * 0.02, 2), round((lo + end) * 0.02, 2)]
            for begin, end in gaps
        ],
        limitation="Tone-only observation. Microphone processing or room changes can mimic speaker gaps; this does not certify spoken replies.",
    )
    return result

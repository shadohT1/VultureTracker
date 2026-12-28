"""dsp.measure_mix against ITU-R BS.1770-4's own calibration (a 0 dBFS 997 Hz sine in one channel reads -3.01 LUFS),
gating, true peak between samples and stereo correlation; api.measure on a song with one channel soloed."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vulturetracker import api, dsp
from vulturetracker.wavload import write_wav


def sine(hz, rate, secs, amp=1.0, phase=0.0):
    t = np.arange(int(rate * secs)) / rate
    return amp * np.sin(2 * np.pi * hz * t + phase)


class MeasureTests(unittest.TestCase):
    def test_bs1770_calibration(self):
        for rate in (44100, 48000):
            s = sine(997, rate, 5)
            self.assertAlmostEqual(dsp.measure_mix(np.vstack([s, 0 * s]), rate)["lufs"], -3.01, delta=0.05)
            self.assertAlmostEqual(dsp.measure_mix(np.vstack([s, s]) * 0.1, rate)["lufs"], -20.0, delta=0.05)

    def test_gating_ignores_silence(self):
        # half the time silent: the absolute gate drops those blocks, so the reading is the tone's (the three blocks
        # that straddle its end pass the gates and pull it 0.17 dB down, as BS.1770's gating does)
        rate = 48000
        s = np.concatenate([sine(997, rate, 4) * 0.1, np.zeros(rate * 4)])
        self.assertAlmostEqual(dsp.measure_mix(np.vstack([s, s]), rate)["lufs"], -20.17, delta=0.03)

    def test_true_peak_and_correlation(self):
        rate = 44100
        s = sine(rate / 4, rate, 1, phase=np.pi / 4)   # every sample at 0.707, the wave's crests between them
        m = dsp.measure_mix(np.vstack([s, s]), rate)
        self.assertAlmostEqual(m["peak_dbfs"], -3.01, delta=0.01)
        self.assertAlmostEqual(m["true_peak_dbtp"], 0.0, delta=0.15)
        self.assertEqual(dsp.measure_mix(np.vstack([s, -s]), rate)["correlation"], -1.0)
        n = np.random.default_rng(1).standard_normal((2, rate)) * 0.1
        self.assertLess(abs(dsp.measure_mix(n, rate)["correlation"]), 0.05)

    def test_octave_bands(self):
        rate = 44100
        tone = sine(88.4, rate, 4, 0.5)                       # the middle of 62-125
        got = dsp.band_levels(dsp.octave_powers(np.vstack([tone, tone]), rate))
        self.assertAlmostEqual(got["62-125"], -9.0, delta=0.1)  # 0.5 of full scale is -6, a sine's RMS 3 under its peak
        self.assertLess(max(v for b, v in got.items() if b != "62-125"), -9 - 30)  # what its sudden start and end spread
        # out of phase (surround) it reads the same; in one channel alone half the power
        self.assertEqual(dsp.band_levels(dsp.octave_powers(np.vstack([tone, -tone]), rate)), got)
        self.assertAlmostEqual(dsp.band_levels(dsp.octave_powers(np.vstack([tone, 0 * tone]), rate))["62-125"], -12.0, delta=0.1)
        # nothing is lost or counted twice: the bands add up to the mean square, whatever the length, and a click counts
        # the same wherever it falls
        noise = np.random.default_rng(1).standard_normal((2, 50001)) * 0.1 + 0.05
        for x in (noise, noise[:, :3000], noise[:, :1]):
            self.assertAlmostEqual(dsp.octave_powers(x, rate).mean(axis=0).sum() / np.mean(x ** 2), 1, delta=1e-3)
        for at in (0, 4096, 7777, rate - 1):
            click = np.zeros((2, rate))
            click[:, at] = 1
            self.assertAlmostEqual(dsp.octave_powers(click, rate).mean(axis=0).sum() * rate, 1, delta=1e-3)
        self.assertEqual(set(dsp.band_levels(dsp.octave_powers(np.zeros((2, 0)), rate)).values()), {-120.0})

    def test_bands_overlap_moment_by_moment(self):
        rate = 44100
        tone, rest = sine(88.4, rate, 2, 0.2), np.zeros(rate * 2)
        song = lambda *parts: np.vstack([np.concatenate(parts)] * 2)  # noqa: E731
        powers = lambda *parts: [dsp.octave_powers(p, rate) for p in parts]  # noqa: E731
        first, second = song(tone, rest, tone, rest), song(rest, tone, rest, tone)
        turns = dsp.band_overlaps(powers(first, second), 8)
        self.assertLess(turns["62-125"][0][2], 0.7)            # only the moments where one hands over to the other
        both = dsp.band_overlaps(powers(first, second, first), 8)["62-125"]
        self.assertEqual(both[0][:2], (0, 2))
        self.assertAlmostEqual(both[0][2], 4, delta=0.4)
        high = song(sine(1414, rate, 8, 0.2))                  # an octave of its own: no pair there
        self.assertNotIn("1k-2k", dsp.band_overlaps(powers(first, high), 8))
        self.assertEqual(dsp.band_overlaps(powers(first, first * 0.2), 8), {})         # 14 dB under it: covered
        self.assertEqual(dsp.band_overlaps(powers(first * 0.001, first * 0.001), 8), {})  # next to nothing there
        hum = first * 0.03 + second * 0.03                     # 30 dB under it all along, so alone in its rests
        self.assertNotIn("62-125", dsp.band_overlaps(powers(first, hum, hum), 8))
        self.assertEqual(len(dsp.band_overlaps(powers(*[first] * 5), 8)["62-125"]), 3)
        self.assertEqual(dsp.band_overlaps(powers(first), 8), {})

    def test_meters_over_time(self):
        # 6 s: a quiet in-phase tone for 3 s, then a 10 dB louder one out of phase: per span the short-term loudness
        # and the correlation of each half; the loudness range spans the step (EBU Tech 3342 on full 3 s windows)
        rate = 44100
        a, b = sine(997, rate, 3) * 0.1, sine(997, rate, 3) * 0.316
        x = np.vstack([np.concatenate([a, b]), np.concatenate([a, -b])])
        series = dsp.meter_series(x, rate)
        self.assertEqual(len(series["short"]), 60)
        first, second = dsp.span_numbers(series, 0, 3), dsp.span_numbers(series, 3, 6)
        self.assertAlmostEqual(first["lufs_s"], -20.0, delta=0.1)
        self.assertAlmostEqual(second["lufs_s"], -10.0, delta=0.1)
        self.assertEqual((first["correlation"], second["correlation"]), (1.0, -1.0))
        self.assertAlmostEqual(dsp.measure_mix(np.vstack([a, a]), rate)["lra"] or 0.0, 0.0, delta=0.1)  # steady: no range
        # the full windows ending from 3 s to 6 s hold a fraction f = 0..1 of the louder tone: their levels rise fast
        # (10 log10 of the mixed power), so the 10th percentile is near -17 and the range about 7 LU, not 10
        f = np.arange(31) / 30
        levels = 10 * np.log10((1 - f) * 0.1 ** 2 + f * 0.316 ** 2)
        want = np.percentile(levels, 95) - np.percentile(levels, 10)
        self.assertAlmostEqual(dsp.measure_mix(x, rate)["lra"], want, delta=0.15)

    def test_api_measure_solo(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_wav(d / "a.wav", 44100, [np.round(16000 * sine(440, 44100, 1)).astype(int).tolist()])
            song = d / "s.yaml"
            song.write_text("module: {title: m, channels: [{name: A, pan: 0}, {name: B}]}\nsamples:\n  1: {file: a.wav}\n"
                            "patterns:\n  p:\n    rows: 16\n    data: |\n      00: C-5 01 ... ... | C-5 01 ... ...\n"
                            "orders: [p]\n", newline="\n")
            both, left = api.measure(song), api.measure(song, channels=[0])
            self.assertIsNotNone(both["lufs"])
            self.assertLess(left["lufs"], both["lufs"])
            self.assertIsNone(left["correlation"])   # channel A alone sits hard left: no right channel to relate to
            self.assertGreater(both["correlation"], 0)
            self.assertIsNotNone(api.measure(d / "a.wav")["lufs"])

    def test_mix_numbers_and_meters_tolerate_extra_wav_chunks(self):
        import os
        from vulturetracker import measure
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "chunks.wav"
            write_wav(p, measure.RATE, [[int(12000 * x) for x in sine(440, measure.RATE, 0.5)]] * 2, loop=(100, 400, False))
            raw = p.read_bytes()
            # Insert a JUNK chunk before `data` so audio bytes do not begin at offset 44
            junk = b"JUNK" + b"\x10\x00\x00\x00" + (b"\xff" * 16)
            idx = raw.index(b"data")
            patched = bytearray(raw[:idx] + junk + raw[idx:])
            patched[4:8] = int.to_bytes(len(patched) - 8, 4, "little")
            p.write_bytes(bytes(patched))
            m = measure.mix_numbers(p)
            self.assertIsNotNone(m)
            self.assertIsNotNone(m["lufs"])
            st = os.stat(p)
            series = measure._meters(str(p), (st.st_mtime_ns, st.st_size))
            self.assertTrue(series["short"])


if __name__ == "__main__":
    unittest.main()

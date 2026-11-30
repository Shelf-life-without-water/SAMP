import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import numpy as np
from scipy.io import wavfile

from maple.analysis import mixture as m


class MixTest(unittest.TestCase):
    def test_balanced_schedule_and_sources(self):
        clips = [
            m.Clip(f"{c}-{i}", 1, c, str(c), f"source-{i}")
            for c in range(6)
            for i in range(4)
        ]
        indices = list(range(len(clips)))

        def schedule():
            return m.pairs_for_fold(clips, indices, 5, np.random.default_rng(17))

        pairs = schedule()
        self.assertEqual(pairs, schedule())
        self.assertEqual(
            Counter(x for pair in pairs for x in pair), Counter({i: 5 for i in indices})
        )
        partners = {i: set() for i in indices}
        for i, j in pairs:
            self.assertNotEqual(clips[i].source, clips[j].source)
            partners[i].add(clips[j].label)
            partners[j].add(clips[i].label)
        self.assertTrue(all(len(other) == 5 for other in partners.values()))

    def test_source_disjoint_prototypes(self):
        clips = [
            m.Clip("x", 1, 0, "A", "same"),
            m.Clip("y", 2, 0, "A", "same"),
            m.Clip("z", 2, 0, "A", "other"),
            m.Clip("k", 2, 1, "B", "another"),
        ]
        p, counts = m.prototypes(
            clips, np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]), 1
        )
        np.testing.assert_allclose(p, np.eye(2))
        self.assertEqual(counts, [1, 1])

    def test_audio_and_snr(self):
        with tempfile.TemporaryDirectory() as folder:
            t = np.arange(220500) / 44100
            for name, hz in (("target", 323), ("other", 557)):
                pcm = (1000 * np.sin(2 * np.pi * hz * t)).astype(np.int16)
                wavfile.write(Path(folder) / (name + ".wav"), 44100, pcm)
            clips = [
                m.read_wave(Path(folder) / (name + ".wav"))
                for name in ("target", "other")
            ]
        a, b = clips
        np.testing.assert_allclose(np.sqrt(np.mean(a**2)), m.RMS_REF, rtol=2e-6)
        self.assertEqual(a.shape, (80000,))

        for db in (0, -6, -12):
            y = m.mix(30 * a, 30 * b, db)
            coefficients = np.linalg.lstsq(np.stack([a, b], axis=1), y, rcond=None)[0]
            self.assertAlmostEqual(
                20 * np.log10(coefficients[0] / coefficients[1]), db, places=4
            )
            self.assertLessEqual(np.max(np.abs(y)), 0.980001)

    def test_tie_credit(self):
        score = np.array([5.0, 4.0, 4.0, 3.0])
        self.assertEqual(m.top2_credit(score, [1]), 0.5)
        self.assertEqual(m.top2_credit(score, [0, 2]), 0.5)
        self.assertEqual(m.top2_credit(score, [1, 2]), 0.0)
        self.assertEqual(m.top2_credit(score, [3]), 0.0)
        self.assertAlmostEqual(m.top2_credit(np.ones(5), [3, 4]), 0.1)

    def test_end_to_end_toy(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("PyTorch absent")
        clips = [
            m.Clip(f"{f}-{c}", f, c, str(c), f"{f}-{c}")
            for f in range(1, 6)
            for c in range(4)
        ]
        basis = 0.05 * np.eye(4, dtype=np.float32)
        name_to_wave = {c.name: basis[c.label] for c in clips}

        class Encoder:
            def clips(self, batch):
                return torch.as_tensor(batch)

        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(m, "locate_dataset", return_value=(Path("."), Path("."))),
            mock.patch.object(m, "read_metadata", return_value=clips),
            mock.patch.object(
                m, "read_wave", side_effect=lambda p: name_to_wave[p.name]
            ),
        ):
            args = SimpleNamespace(
                esc_root=".",
                batch_size=4,
                out=folder,
                model="mock",
                seed=8,
                pairs_per_clip=3,
            )
            summary = m.run(args, Encoder())
            self.assertEqual(
                json.loads((Path(folder) / "summary.json").read_text()), summary
            )
            self.assertEqual(summary["n_pairs"], 30)
            for metric in m.METRICS:
                self.assertEqual(summary[metric], 100)


if __name__ == "__main__":
    unittest.main()

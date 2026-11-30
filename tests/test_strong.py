import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile
import torch

from maple.analysis import strong


class ToyEncoder:
    def temporal(self, waves):
        amplitude = waves.reshape(len(waves), 100, -1).mean(dim=2).clamp(0, 1)
        return torch.stack([amplitude, 1 - amplitude], dim=-1), torch.arange(
            100
        ) * 0.1 + 0.05


class StrongTest(unittest.TestCase):
    def test_cross_video_timing_and_ties(self):
        ids = ["abcTEST1234", "defTEST1234", "ghiTEST1234", "jklTEST1234"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train.csv").write_text(
                "clip_id,path\n"
                + "".join(f"{v}_1000,{i}.wav\n" for i, v in enumerate(ids[:3]))
            )
            (root / "eval.jsonl").write_text(
                "".join(
                    json.dumps(
                        {
                            "id": f"local-row-{i}",
                            "source_video_id": v,
                            "wav": f"{i}.wav",
                        }
                    )
                    + "\n"
                    for i, v in enumerate(ids)
                    if i >= 2
                )
            )
            (root / "segments.csv").write_text(
                "".join(f"{v},1.00,11.00,/m/tone\n" for v in ids[2:])
            )
            (root / "train.tsv").write_text(
                "".join(f"{v}_1000\t0.00\t0.96\t/m/tone\n" for v in ids[:3])
            )
            (root / "eval.tsv").write_text(
                "".join(
                    f"{v}_1000\t0.00\t0.96\t/m/tone\tPRESENT\n"
                    f"{v}_1000\t1.92\t2.88\t/m/tone\tNOT_PRESENT\n"
                    for v in ids[2:]
                )
            )
            for i in range(4):
                wave = np.zeros(160000, dtype=np.int16)
                if i < 3:
                    wave[:16000] = 32000
                wavfile.write(root / f"{i}.wav", 16000, wave)
            args = SimpleNamespace(
                model="fixture",
                audio_train=root / "train.csv",
                audio_eval=root / "eval.jsonl",
                strong_train=root / "train.tsv",
                strong_eval=root / "eval.tsv",
                segments_eval=[root / "segments.csv"],
                out=root / "outputs",
                batch_size=2,
                min_support=2,
                min_eval_pairs=2,
                max_train=None,
                max_eval=None,
                seed=42,
            )
            self.assertEqual(
                strong.preflight(args)["train_clips_removed_for_shared_eval_video"], 1
            )
            summary = strong.run(args, ToyEncoder())
            self.assertEqual(summary["temporal_auroc_pct"], 75.0)
            self.assertEqual(summary["peak_hit_pct"], 75.0)
            self.assertEqual(summary["chance_peak_hit_pct"], 50.0)
            args.batch_size = 1
            self.assertEqual(strong.run(args, ToyEncoder()), summary)


if __name__ == "__main__":
    unittest.main()

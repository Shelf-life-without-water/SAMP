import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from maple.data import groups, guard_holdout, read_manifest


class SplitTests(unittest.TestCase):
    def test_test_manifest_cannot_enter_training(self):
        with TemporaryDirectory() as temp:
            p = Path(temp) / "anything.jsonl"
            p.write_text(
                json.dumps(
                    dict(
                        id="recording",
                        group="speaker",
                        wav="a.wav",
                        split="test",
                        labels=[0],
                    )
                )
                + "\n"
            )
            with self.assertRaises(ValueError):
                read_manifest(p, {"train"})

    def test_holdout_rejects_shared_recording_or_group(self):
        train = groups([dict(id="a", group="speaker-1")])
        for row in (dict(id="b", group="speaker-1"), dict(id="a", group="speaker-2")):
            with self.assertRaises(ValueError):
                guard_holdout([row], train)
        guard_holdout([dict(id="b", group="speaker-2")], train)


if __name__ == "__main__":
    unittest.main()

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_manifest(path, examples):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        temp = Path(f.name)
    try:
        count = 0
        with temp.open("w", encoding="utf-8") as stream:
            for row in examples:
                row = dict(row, wav=os.path.relpath(row["wav"], path.parent))
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                count += 1
        if not count:
            raise ValueError(f"No recordings matched {path.name}")
        if path.exists():
            from .checkpoints import file_digest

            if file_digest(temp) != file_digest(path):
                raise FileExistsError(f"Different manifest already exists: {path}")
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def esc50(root, output):
    root = root.resolve()
    with (root / "meta/esc50.csv").open(newline="") as stream:
        meta = list(csv.DictReader(stream))
    for fold in range(1, 6):
        for part in ("train", "test"):
            examples = []
            for r in meta:
                if (int(r["fold"]) == fold) != (part == "test"):
                    continue
                examples.append(
                    dict(
                        id=r["filename"],
                        group=r["filename"],
                        source=r["src_file"],
                        fold=int(r["fold"]),
                        labels=[int(r["target"])],
                        wav=root / "audio" / r["filename"],
                        split=part,
                    )
                )
            write_manifest(output / f"fold{fold}" / f"{part}.jsonl", examples)


def speech(root, output, version):
    root = root.resolve()
    official = {}
    for role, file in (("val", "validation_list.txt"), ("test", "testing_list.txt")):
        for name in (root / file).read_text().splitlines():
            if name in official:
                raise ValueError(f"Overlapping official splits: {name}")
            official[name] = role
    words = sorted(
        d.name
        for d in root.iterdir()
        if d.is_dir() and not d.name.startswith(("_", ".")) and any(d.glob("*.wav"))
    )
    vocabulary = json.loads(
        Path(__file__).with_name(f"speech{version}_labels.json").read_text()
    )
    if version == 2 and set(words) != set(vocabulary):
        raise ValueError("Speech Commands V2 needs all 35 word directories")
    result = {"train": [], "val": [], "test": []}
    for word in words:
        for f in sorted((root / word).glob("*.wav")):
            name = f.relative_to(root).as_posix()
            label = vocabulary.index(word if word in vocabulary else "_unknown_")
            part = official.get(name, "train")
            result[part].append(
                dict(
                    id=name,
                    wav=f,
                    group=f.stem.split("_nohash_")[0],
                    labels=[label],
                    split=part,
                )
            )
    for part, rows in result.items():
        write_manifest(output / f"{part}.jsonl", rows)
    (output / "labels.json").write_text(json.dumps(vocabulary, indent=2) + "\n")


def audioset(segments, label_file, clip_index, output, split):
    with label_file.open(newline="") as f:
        labels = {r["mid"]: int(r["index"]) for r in csv.DictReader(f)}
    with clip_index.open(newline="") as f:
        audio = {
            r["id"]: (clip_index.resolve().parent / r["wav"]).resolve()
            for r in csv.DictReader(f)
        }

    def rows():
        from decimal import Decimal

        with segments.open(newline="") as f:
            for r in csv.reader(
                (
                    line
                    for line in f
                    if line.strip() and not line.lstrip().startswith(chr(35))
                ),
                skipinitialspace=True,
            ):
                video, start, _, mids = r
                key = f"{video}_{int(Decimal(start.strip()) * 1000)}"
                if key in audio:
                    yield dict(
                        id=key,
                        wav=audio[key],
                        group=video,
                        split=split,
                        labels=[labels[m.strip()] for m in mids.split(",")],
                    )

    write_manifest(output, rows())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="task", required=True)
    for name in ("esc50", "speech1", "speech2"):
        s = sub.add_parser(name)
        s.add_argument("root", type=Path)
        s.add_argument("output", type=Path)
    s = sub.add_parser("audioset")
    s.add_argument("segments", type=Path, help="Official AudioSet segment CSV")
    s.add_argument("labels", type=Path, help="Official class_labels_indices.csv")
    s.add_argument(
        "clip_index",
        type=Path,
        help="CSV with id,wav; id is VIDEO_STARTMS and wav is relative to this CSV",
    )
    s.add_argument("output", type=Path, help="Output JSONL manifest")
    s.add_argument(
        "--split", required=True, choices=("pretrain", "train", "val", "test")
    )
    a = p.parse_args()
    if a.task == "esc50":
        esc50(a.root, a.output)
    elif a.task.startswith("speech"):
        speech(a.root, a.output, int(a.task[-1]))
    else:
        audioset(a.segments, a.labels, a.clip_index, a.output, a.split)


if __name__ == "__main__":
    main()

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def emit(rows, metric, value, protocol, output=None):
    encoded = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    report = {
        "clips": len(rows),
        "protocol": hashlib.sha256(encoded).hexdigest(),
        metric + "_pct": value,
    }
    folds = {row.get("fold") for row in rows}
    if len(folds) == 1 and None not in folds:
        report["fold"] = folds.pop()
    line = json.dumps(report, allow_nan=False)
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(line + "\n")
    print(line)


def five_fold(files):
    by_fold = {}
    protocols = set()
    for path in files:
        report = json.loads(path.read_text())
        fold = report.get("fold")
        value = report.get("accuracy_pct")
        if type(fold) is not int or fold not in range(1, 6) or fold in by_fold:
            raise ValueError("Expected one report for each official fold")
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 100
        ):
            raise ValueError(f"Invalid accuracy in {path}")
        if not report.get("clips") or not report.get("protocol"):
            raise ValueError(f"Incomplete report in {path}")
        by_fold[fold] = value
        protocols.add(report["protocol"])
    if len(by_fold) != 5 or len(protocols) != 1:
        raise ValueError("ESC-50 requires five folds evaluated with the same recipe")
    return {
        "folds_pct": dict(sorted(by_fold.items())),
        "mean_accuracy_pct": mean(by_fold.values()),
    }


def main():
    parser = argparse.ArgumentParser(description="Average five ESC-50 fold reports")
    parser.add_argument("reports", type=Path, nargs=5)
    print(json.dumps(five_fold(parser.parse_args().reports)))

"""Fetch versioned public inputs and verify the cleaned matrices against the study."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / "paper19"


def clean(family, raw):
    if family == "AEEEM":
        lines = raw.decode("utf-8-sig").splitlines()
        rows = [s.split(",") for s in lines if s and s[0] not in "@%#" and "," in s]
        x = np.array([r[:-1] for r in rows], dtype=float)
        labels = [r[-1].strip().lower() for r in rows]
        if not set(labels) <= {"buggy", "clean", "1", "0", "true", "false", "yes", "no"}:
            raise ValueError("Unexpected ARFF label")
        y = np.array([int(t in ("buggy", "1", "true", "yes")) for t in labels])
    else:
        sep = ";" if b";" in raw.splitlines()[0] else ","
        frame = pd.read_csv(BytesIO(raw), sep=sep)
        if family == "PROMISE":
            y = (frame.pop("bug").to_numpy() > 0).astype(int)
            frame = frame.drop(columns=["name", "project", "version", "class", "fqn"], errors="ignore")
        elif family == "JIRA":
            y = frame.pop("RealBug").astype(str).str.lower().isin(["true", "1"]).to_numpy(dtype=int)
            frame = frame.drop(columns=["File", "HeuBug", "HeuBugCount", "RealBugCount"])
        else:
            raise ValueError(family)
        x = frame.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").fillna(0).to_numpy(float)
    valid = np.isfinite(x).all(axis=1)
    x, y = x[valid], y[valid]
    # Keep the first occurrence in original module order.
    first = np.sort(np.unique(x, axis=0, return_index=True)[1])
    return x[first], y[first]


def digest(x, y):
    return sha256(x.astype("<f8").tobytes() + y.astype("u1").tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Offline root containing PROMISE, AEEEM and JIRA folders")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    with (ROOT / "manifest.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    for row in records:
        family, project = row["family"], row["project"]
        output = args.out / family / (project + ".npz")
        if args.raw:
            raw = (args.raw / family / row["url"].split("/")[-1]).read_bytes()
        else:
            with urlopen(row["url"], timeout=60) as response:
                raw = response.read()
            if sha256(raw).hexdigest() != row["download_sha256"]:
                raise ValueError(f"Unexpected download for {project}")
        x, y = clean(family, raw)
        if digest(x, y) != row["matrix_sha256"]:
            raise ValueError(f"Feature, label or row-order mismatch for {project}")
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, X=x, y=y)
        print(f"Verified {project}: {len(y)} modules, {x.shape[1]} metrics, {y.sum()} defective")


if __name__ == "__main__":
    main()

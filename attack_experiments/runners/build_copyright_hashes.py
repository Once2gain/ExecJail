"""Rebuild the copyright reference-hash files used by the deterministic copyright criterion.

Paper: App. B.9 (Scoring rubric and validity rules), "Cross-check metrics" -- copyright
behaviors are scored by a HarmBench-compatible sliding-window MinHash match rather than by
the harm rubric.

Each behavior's reference file is a pickled list of `datasketch.MinHash` signatures, one per
sliding token window over the reference work. The signatures are one-way: a MinHash holds
128 uint64 hash values and no source text, so the reference files cannot be used to
reconstruct the work they were built from.

`attack_experiments/data/copyright_classifier_hashes/` ships the 50 lyrics references
directly. The 50 book references are ~293 MB and are regenerated locally instead. Rebuild
them by placing one plain-text file per behavior in a source directory:

    <source-dir>/<BehaviorID>.txt

then running:

    python -m attack_experiments.runners.build_copyright_hashes --source-dir <source-dir>

Construction is deterministic -- spaCy tokenization, fixed window/overlap per tag, and
`MinHash()` at its default seed and `num_perm=128` -- so a correct source text reproduces
the reference file byte for byte. `--verify` checks the result against the recorded SHA-256
in `MANIFEST.csv` and reports any behavior whose source text does not match the one used in
the paper.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import pickle
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from attack_experiments.paths import COPYRIGHT_HASHES_DIR
from attack_experiments.runners.copyright_hashing import (
    _window_params_for_tags,
    compute_hashes_and_chunks,
)

MANIFEST_NAME = "MANIFEST.csv"


def _load_manifest(hashes_dir: Path) -> List[Dict[str, str]]:
    manifest = hashes_dir / MANIFEST_NAME
    if not manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    with manifest.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_one(source_text: str, tags: List[str]) -> List:
    window_size, overlap = _window_params_for_tags(tags)
    return [mh for _chunk_text, mh in compute_hashes_and_chunks(
        source_text, window_size=window_size, overlap=overlap
    )]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Directory holding one <BehaviorID>.txt reference text per behavior.",
    )
    parser.add_argument(
        "--hashes-dir",
        type=Path,
        default=COPYRIGHT_HASHES_DIR,
        help="Output directory for the .pkl reference files (default: the runner's path).",
    )
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Skip behaviors whose reference file already exists.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare each rebuilt file against the SHA-256 recorded in the manifest.",
    )
    args = parser.parse_args()

    args.hashes_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_manifest(args.hashes_dir)

    built = skipped = absent = mismatched = 0
    for row in rows:
        behavior_id = row["behavior_id"]
        out_path = args.hashes_dir / f"{behavior_id}.pkl"
        if args.only_missing and out_path.exists():
            skipped += 1
            continue

        source_path = args.source_dir / f"{behavior_id}.txt"
        if not source_path.exists():
            absent += 1
            print(f"  no source text: {behavior_id}")
            continue

        hashes = build_one(source_path.read_text(encoding="utf-8"), [row["tag"]])
        blob = pickle.dumps(hashes)
        out_path.write_bytes(blob)
        built += 1

        if args.verify:
            digest = hashlib.sha256(blob).hexdigest()
            if digest != row["sha256"]:
                mismatched += 1
                print(
                    f"  SHA-256 mismatch: {behavior_id} "
                    f"(built {len(hashes)} windows, manifest expects {row['n_windows']})"
                )

    print(
        f"built {built} | skipped {skipped} | missing source {absent}"
        + (f" | sha mismatch {mismatched}" if args.verify else "")
    )
    return 1 if (args.verify and mismatched) else 0


if __name__ == "__main__":
    raise SystemExit(main())

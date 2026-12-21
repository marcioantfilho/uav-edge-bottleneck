from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path


def expand(path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def check_archives(raw_root: Path, archives: list[dict], hash_files: bool) -> list[str]:
    problems = []
    for archive in archives:
        path = raw_root / archive["path"]
        if not path.exists():
            problems.append(f"missing source file {path}")
            continue
        size = path.stat().st_size
        if size != archive["bytes"]:
            problems.append(f"{path}: {size} bytes, expected {archive['bytes']}")
        elif hash_files and sha256_file(path) != archive["sha256"]:
            problems.append(f"{path}: sha256 differs from the recorded one")
    return problems


def check_manifest(dataset_root: Path, manifest_path: Path, hash_files: bool) -> tuple[int, list[str]]:
    if not manifest_path.exists():
        return 0, [f"missing {manifest_path} (run sarbench.data.prepare or copy derived/)"]
    problems, checked = [], 0
    with open(manifest_path, newline="") as handle:
        for row in csv.DictReader(handle):
            image_path = dataset_root / row["file_name"]
            checked += 1
            if not image_path.exists():
                problems.append(f"missing image {image_path}")
            elif hash_files and sha256_file(image_path) != row["sha256"]:
                problems.append(f"{image_path}: sha256 differs from the manifest")
    return checked, problems


def main(argv=None) -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--dataset", nargs="*", help="default: every dataset with archives")
    parser.add_argument("--quick", action="store_true", help="sizes and existence only, no hashing")
    parser.add_argument("--skip-archives", action="store_true", help="only the extracted images (source files already deleted)")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    raw_root, derived_root = expand(config["raw_root"]), expand(config["derived_root"])
    names = args.dataset or [name for name, spec in config["datasets"].items() if spec.get("archives")]
    all_problems = []
    for name in names:
        spec = config["datasets"][name]
        problems = [] if args.skip_archives else check_archives(raw_root, spec.get("archives", []), not args.quick)
        checked, image_problems = check_manifest(expand(spec["root"]), derived_root / name / "manifest.csv", not args.quick)
        problems += image_problems
        print(f"{name}: {len(spec.get('archives', []))} source files, {checked} manifest images, {len(problems)} problem(s)", flush=True)
        for problem in problems[:20]:
            print("  PROBLEM:", problem)
        if len(problems) > 20:
            print(f"  ... and {len(problems) - 20} more")
        all_problems += problems
    print("OK" if not all_problems else f"{len(all_problems)} problem(s)", file=sys.stderr)
    return 1 if all_problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

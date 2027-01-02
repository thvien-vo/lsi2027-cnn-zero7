#!/usr/bin/env python3
"""Download the W1A2-R3 files that are not in Git from Hugging Face and check their SHA-256.

  python scripts/fetch_r3_artifacts.py --repo <user>/lsi2027-w1a2-r3
  python scripts/fetch_r3_artifacts.py --from-dir <folder>      # the same files from a local folder

A file is stored only if its SHA-256 is correct. Files that are already present and correct are kept.
The targets are below data/ and are ignored by Git. Standard library only.
"""
import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {   # name: (target folder, SHA-256, use)
    "canonical_ft_ep104.npz": (
        "data/r3", "9b03edb8a31ca12cecd530d18ed7452ac5e20f0f1234de82d2531878f7a72d01", "integer model of R3"),
    "split_indices.npz": (
        "data/splits", "a91a83490966ad5192faa74594a5dcafced39bf2de0edb8934d378bdb2455665",
        "validation indices, the split of python/data.py"),
    "canonical_m1_q4_ema_polish.npz": (
        "data/r3", "9078228b31c939428d26c7a646c5dc19cf44b5b6e5c570d3145c50b29222a8ed",
        "start model of finetune.py"),
    "top_zero7_w1a2r3_120mhz.bit": (
        "data/r3", "c180d1a9a6c371b7ec88f739aafdca917c65d8bbc16c4210d470536c441fab13",
        "bitstream, 120 MHz, not tested on the board"),
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--repo", metavar="USER/NAME", help="Hugging Face model repository")
    src.add_argument("--from-dir", type=Path, metavar="DIR", help="local folder with the files")
    ap.add_argument("--revision", default="main", help="branch, tag or commit of the repository")
    ap.add_argument("--dest", type=Path, default=ROOT, help="root folder of data/ (default: this repository)")
    ap.add_argument("files", nargs="*", metavar="FILE", help="names to fetch (default: all)")
    args = ap.parse_args()
    unknown = set(args.files) - set(FILES)
    if unknown:
        ap.error(f"unknown file: {', '.join(sorted(unknown))}; choose from {', '.join(FILES)}")

    failed = 0
    for name in args.files or FILES:
        folder, want, use = FILES[name]
        target = args.dest / folder / name
        if target.exists() and sha256(target.read_bytes()) == want:
            print(f"OK (present)  {target}  {use}")
            continue
        try:
            if args.from_dir:
                data = (args.from_dir / name).read_bytes()
            else:
                url = f"https://huggingface.co/{args.repo}/resolve/{args.revision}/{name}"
                with urllib.request.urlopen(url, timeout=60) as reply:
                    data = reply.read()
        except (OSError, urllib.error.URLError) as exc:
            print(f"FAIL {name}: {exc}")
            failed += 1
            continue
        if sha256(data) != want:
            print(f"FAIL {name}: SHA-256 is {sha256(data)}, expected {want}; nothing written")
            failed += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.write_bytes(data)
        os.replace(part, target)
        print(f"OK            {target}  {use}")
    print("FETCH_FAILED" if failed else "FETCH_DONE")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())

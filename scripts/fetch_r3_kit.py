#!/usr/bin/env python3
"""Get the files of the R3 training kit (two teachers, four prepared data files) and check their SHA-256.

  python scripts/fetch_r3_kit.py --only teachers                     # from Hugging Face, fixed commit
  python scripts/fetch_r3_kit.py --only data --from-dir <folder>     # from a local folder
  python scripts/fetch_r3_kit.py --repo <user>/<name>                # both from another repository

Without --repo and --from-dir the source is thvienvo/lsi2027-w1a2-r3 at the commit that added the teachers.
The four data files are not published there.

The expected values are in python/r3/configs/kit.sha256. A file is stored in data/r3_kit/ only if its
SHA-256 is correct; correct files that are already present are kept. A file may lie in the folder named in
kit.sha256 (teachers/, data/) or directly in the repository or folder. For a private repository set the
environment variable HF_TOKEN. Standard library only.

data/four_classes.npz comes from CIFAR-10 itself (python/r3/make_four_classes.py), and the split file from
scripts/fetch_r3_artifacts.py, so neither is fetched here.
"""
import argparse
import hashlib
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "thvienvo/lsi2027-w1a2-r3"
REVISION = "bfdb756a9a6976466f3cfa27a070c573a814b886"       # holds the two teachers
ELSEWHERE = {"data/four_classes.npz", "data/split_indices.npz"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def open_source(args, name):
    """Binary stream of the file, or an OSError."""
    error = None
    for place in (name, name.split("/")[-1]):
        try:
            if args.from_dir:
                return open(args.from_dir / place, "rb")
            req = urllib.request.Request(f"https://huggingface.co/{args.repo}/resolve/{args.revision}/{place}")
            if os.environ.get("HF_TOKEN"):                  # not sent to the host of a redirect
                req.add_unredirected_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
            return urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as exc:
            hint = {401: "the repository does not exist, or it is private and HF_TOKEN is missing or wrong",
                    403: "HF_TOKEN has no read access to this repository",
                    404: "no such file, or no such repository for this HF_TOKEN"}.get(exc.code, "")
            error = OSError(f"HTTP {exc.code} {hint}")
        except OSError as exc:
            error = exc
    raise error


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--repo", metavar="USER/NAME", default=REPO, help="Hugging Face model repository (default: %(default)s)")
    src.add_argument("--from-dir", type=Path, metavar="DIR", help="local folder with the files")
    ap.add_argument("--revision", help=f"branch, tag or commit (default: {REVISION[:8]} for {REPO}, main for others)")
    ap.add_argument("--only", choices=("teachers", "data"), help="fetch one group (default: both)")
    ap.add_argument("--sums", type=Path, default=ROOT / "python/r3/configs/kit.sha256")
    ap.add_argument("--dest", type=Path, default=ROOT / "data/r3_kit")
    args = ap.parse_args()
    args.revision = args.revision or (REVISION if args.repo == REPO else "main")

    failed = 0
    for row in args.sums.read_text().splitlines():
        want, name = row.split()
        if name in ELSEWHERE or (args.only and not name.startswith(args.only + "/")):
            continue
        target = args.dest / name
        if target.exists() and sha256(target) == want:
            print(f"OK (present)  {name}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        try:
            with open_source(args, name) as reply, open(part, "wb") as f:
                shutil.copyfileobj(reply, f, 1 << 20)
            got = sha256(part)
            if got != want:
                raise OSError(f"SHA-256 is {got}, expected {want}; nothing stored")
            os.replace(part, target)
            print(f"OK            {name}")
        except OSError as exc:
            part.unlink(missing_ok=True)
            print(f"FAIL {name}: {exc}")
            failed += 1
    print("FETCH_FAILED" if failed else "FETCH_DONE")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())

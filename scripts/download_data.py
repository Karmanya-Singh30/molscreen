"""Download ESOL and Tox21 CSVs into data/ (gitignored). Stdlib only.

First run records SHA-256 in scripts/checksums.json; later runs verify against it.
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SUMS = Path(__file__).with_name("checksums.json")
BASE = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/"
FILES = ["delaney-processed.csv", "tox21.csv.gz"]
TIMEOUT = 60


def sha256(path):
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main():
    DATA.mkdir(exist_ok=True)
    sums = json.loads(SUMS.read_text()) if SUMS.exists() else {}
    for name in FILES:
        dest = DATA / name
        if dest.exists() and sums.get(name) == sha256(dest):
            print(f"{name}: ok (cached)")
            continue
        try:
            with urllib.request.urlopen(BASE + name, timeout=TIMEOUT) as r:
                dest.write_bytes(r.read())
        except Exception as e:
            print(f"{name}: download failed ({e}). Check your connection and rerun.")
            return 1
        digest = sha256(dest)
        if name in sums and sums[name] != digest:
            dest.unlink()
            print(f"{name}: checksum mismatch, file deleted. Upstream data changed?")
            return 1
        sums[name] = digest
        print(f"{name}: ok")
    SUMS.write_text(json.dumps(sums, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

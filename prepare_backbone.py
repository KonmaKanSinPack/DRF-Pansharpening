"""Fetch the pinned DDIF backbone used by DRF."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

COMMIT = "e7e7ce4c2ec80e69d7be2eaac926aa84e0ae09bd"
URL = f"https://raw.githubusercontent.com/294coder/Dif-PAN/{COMMIT}/models/sr3_dwt.py"
SHA256 = "51a6c84fe9abe41207f5be6a56b8ee88dc71a1512716ffac1d988542b968749e"
DEST = Path(__file__).resolve().parent / "_upstream" / "sr3_dwt.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-file", type=Path, help="Use an offline copy of the pinned file.")
    args = parser.parse_args()
    if args.from_file:
        content = args.from_file.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            content = response.read()
    content = content.replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit("DDIF source checksum mismatch.")
    DEST.parent.mkdir(exist_ok=True)
    DEST.write_bytes(content)
    print(f"Prepared DDIF backbone at {DEST}")


if __name__ == "__main__":
    main()

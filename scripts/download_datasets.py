"""Download explicitly supplied raw datasets; no implicit third-party requests."""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urls", nargs="*", help="HTTPS dataset URLs to place under data/raw")
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()
    if not args.urls:
        raise SystemExit("Supply dataset URLs explicitly; see docs/data.md for source registries")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        for url in args.urls:
            if not url.startswith("https://"):
                raise ValueError("only HTTPS dataset URLs are accepted")
            response = client.get(url)
            response.raise_for_status()
            destination = output / Path(url.split("?", 1)[0]).name
            destination.write_bytes(response.content)
            print(f"saved {destination} ({len(response.content)} bytes)")


if __name__ == "__main__":
    main()

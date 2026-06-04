"""Compatibility entry point for downloading danmaku for one BV id."""

from __future__ import annotations

import sys

from bilibili_scraper.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["danmaku", *sys.argv[1:]]))


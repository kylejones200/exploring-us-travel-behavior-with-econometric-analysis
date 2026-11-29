"""Download a fresh BTS Monthly Transportation Statistics file.

Run with ``python -m travel_behavior.fetch``.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from travel_behavior.config import DATA_FILE
from travel_behavior.data import compute_sha256, fetch_bts_data

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> None:
    """Download the BTS CSV and report whether it equals the bundled snapshot.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.
    """
    parser = argparse.ArgumentParser(prog="travel_behavior.fetch", description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_FILE, help="Destination CSV.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    path, matches = fetch_bts_data(args.output)
    logger.info("Wrote %s (sha256 %s)", path.name, compute_sha256(path))
    logger.info("Same as bundled snapshot: %s", matches)


if __name__ == "__main__":
    main()

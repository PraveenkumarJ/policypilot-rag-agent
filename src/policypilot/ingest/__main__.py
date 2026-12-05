"""`python -m policypilot.ingest`: chunk the corpus and rebuild both indexes."""

import sys

from policypilot.config import get_settings
from policypilot.ingest.pipeline import MissingAPIKeyError, ingest


def main() -> int:
    try:
        report = ingest(get_settings())
    except MissingAPIKeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Indexed {report.documents} documents into {report.chunks} chunks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

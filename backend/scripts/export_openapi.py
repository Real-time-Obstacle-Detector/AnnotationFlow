"""Write the OpenAPI document of the API to a file (default `openapi.json`) or stdout.

Usage: `uv run python scripts/export_openapi.py [path]`. The frontend generates its
TypeScript types from this file with `openapi-typescript` (see docs: 10-backend/README).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from app.main import app


def main() -> None:
    """Dump the schema as pretty JSON."""
    document = json.dumps(app.openapi(), indent=2, sort_keys=True)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(document + "\n", encoding="utf-8")
    else:
        print(document)


if __name__ == "__main__":
    main()

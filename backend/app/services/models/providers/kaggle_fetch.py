"""Short-lived process that downloads one Kaggle notebook output file with `kagglehub`.

It runs on its own so a Kaggle token exists only in this process's environment (D18).
Usage: `python -m app.services.models.providers.kaggle_fetch HANDLE REMOTE_PATH DESTINATION`.
Exit codes: 0 done, 3 authentication needed or refused, 4 not found, 1 anything else.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    """Download `REMOTE_PATH` of the notebook `HANDLE` and move it to `DESTINATION`."""
    handle, remote, destination = argv
    import kagglehub

    try:
        downloaded = Path(kagglehub.notebook_output_download(handle, path=remote, force_download=True))
    except Exception as error:  # kagglehub wraps HTTP errors in its own types
        text = str(error)
        print(text[:500], file=sys.stderr)
        if "401" in text or "403" in text:
            return 3
        return 4 if "404" in text else 1
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(downloaded), str(target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

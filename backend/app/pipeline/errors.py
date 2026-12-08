"""Exceptions raised by the pipeline engine and by stages."""

from __future__ import annotations


class JobCancelled(Exception):  # noqa: N818 - name is part of the documented contract
    """Raised by `JobContext.check_cancelled()` when the user cancelled the job."""


class StageFailure(Exception):
    """A stage cannot continue: the job fails with this machine-readable `code`."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

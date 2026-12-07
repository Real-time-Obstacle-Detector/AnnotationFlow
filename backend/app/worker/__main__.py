"""`python -m app.worker`: start the worker supervisor (see docs: 01-system-design/03-job-runner)."""

from __future__ import annotations

import logging

from app.bootstrap import load_models, load_stages, wire_ports
from app.core.config import get_settings
from app.core.logging import install_redaction, register_secret
from app.worker.supervisor import Supervisor


def main() -> None:
    """Configure logging, load tables and stages and run the supervisor until stopped."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s")
    install_redaction()
    settings = get_settings()
    register_secret(settings.roboflow_api_key)
    load_models()
    load_stages()
    wire_ports()
    Supervisor(settings).run()


if __name__ == "__main__":
    main()

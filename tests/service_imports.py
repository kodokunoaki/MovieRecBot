"""Select one service's ``app`` package during test module collection."""

import sys
from pathlib import Path
from typing import Literal

ServiceName = Literal["bot", "ingestion", "orchestrator"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVICE_PATHS = tuple(
    str(PROJECT_ROOT / service) for service in ("bot", "ingestion", "orchestrator")
)


def activate_service_app(service: ServiceName) -> None:
    """Load the selected service's ``app`` package for this test module.

    Each service deliberately names its own package ``app``. Pytest collects
    every test module in one process, so the first imported package otherwise
    stays cached and hides the other services' modules.
    """
    for module_name in tuple(sys.modules):
        if module_name == "app" or module_name.startswith("app."):
            del sys.modules[module_name]

    for service_path in SERVICE_PATHS:
        while service_path in sys.path:
            sys.path.remove(service_path)
    sys.path.insert(0, str(PROJECT_ROOT / service))

"""Cross-service data schemas."""

from pydantic import BaseModel


class Ping(BaseModel):
    """Minimal connectivity response used during the infrastructure phase."""

    status: str

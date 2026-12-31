"""Which build this process runs (RUN-O4): the release's version and the commit its image was made from.

Nothing said so: service.version was a fixed text, and during a rolling
deploy the errors of the old build and the new one were one line on a
graph. The commit is the image's build argument (Dockerfile, BUILD_COMMIT),
which reaches the process as INFERROUTE_BUILD_COMMIT. It is on:

- inferroute_build_info, 1 with the version and the commit as labels: join
  any series with it by instance to split it by build;
- the traces' service.version;
- GET /v1/health for the operator.

A process started from a checkout has none, and says "unknown".
"""
from app.core.config import settings
from app.observability.metrics import build_info

VERSION = "0.1.0"
UNKNOWN_COMMIT = "unknown"
_SHORT = 12  # digits of a commit that name it in a trace


def build_details() -> dict[str, str]:
    """The build, as the operator's health view and the metric's labels give it."""
    return {"version": VERSION, "commit": settings.build_commit or UNKNOWN_COMMIT}


def service_version() -> str:
    """The build in one string, as semver writes it: "0.1.0+35e04e5b9d1c", or "0.1.0" when the commit is unknown."""
    return f"{VERSION}+{settings.build_commit[:_SHORT]}" if settings.build_commit else VERSION


build_info.labels(**build_details()).set(1)

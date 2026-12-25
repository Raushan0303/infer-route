"""The development server: `python server.py` (make gateway). Not for production.

It reloads the app whenever a file under the folder it runs in changes, and on shutdown it
waits for open requests with no time limit. Production runs `python -m app.serve`
(app/serve.py, the Dockerfile's CMD): no reloader, one worker, and a bounded
shutdown that health reports.
"""
import uvicorn
from app.auth.setup import check_auth_settings
from app.core.config import settings

if __name__ == "__main__":
    # Refuse an unauthenticated gateway on a non-loopback address before binding it.
    check_auth_settings(settings)
    uvicorn.run(
        "app.main:app",
        host=settings.gateway_host,
        port=settings.gateway_port,
        reload=True,
        log_level="info",
    )

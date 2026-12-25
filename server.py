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

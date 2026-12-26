import atexit
import threading
from urllib.parse import urlparse

from common.log import logger
from config import conf


_LOCK = threading.Lock()
_LISTENER = None


def start_ngrok_tunnel(port):
    """Start the shared ngrok endpoint and publish its URL to media storage."""
    global _LISTENER
    if not conf().get("ngrok_enabled", True):
        return None

    with _LOCK:
        if _LISTENER is not None:
            return _LISTENER.url()

        import ngrok

        options = {"authtoken_from_env": True}
        domain = conf().get("ngrok_domain")
        if domain:
            parsed_domain = urlparse(domain if "://" in domain else f"https://{domain}")
            domain = parsed_domain.hostname
        if domain:
            options["domain"] = domain

        _LISTENER = ngrok.forward(f"localhost:{int(port)}", **options)
        public_url = _LISTENER.url().rstrip("/")
        conf()["media_public_base_url"] = public_url
        atexit.register(stop_ngrok_tunnel)
        logger.info("[ngrok] tunnel started: %s -> localhost:%s", public_url, port)
        logger.info(
            "[ngrok] media_public_base_url is using the active ngrok URL from ngrok_domain: %s",
            public_url,
        )
        return public_url


def stop_ngrok_tunnel():
    global _LISTENER
    with _LOCK:
        if _LISTENER is None:
            return
        try:
            import ngrok

            ngrok.disconnect(_LISTENER.url())
            logger.info("[ngrok] tunnel stopped")
        except Exception as e:
            logger.warning("[ngrok] failed to stop tunnel cleanly: %s", e)
        finally:
            _LISTENER = None

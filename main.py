from __future__ import annotations

import asyncio
import hmac
import os
import re
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

load_dotenv(Path(__file__).parent / ".env")

OBSERVE = [
    service.strip()
    for service in os.getenv("OBSERVE", "").split(",")
    if service.strip()
]

SESSION_COOKIE = "dashboard_session"
SESSION_SECONDS = 12 * 60 * 60
PUBLIC_PATHS = {"/login", "/static/styles.css"}


def _password() -> str:
    return os.getenv("DASHBOARD_PASSWORD", "")


# Server-side sessions: logout can revoke. Lost on restart (everyone logs in again).
SESSIONS: dict[str, float] = {}


def make_token() -> str:
    now = time.time()
    for token in [t for t, exp in SESSIONS.items() if exp <= now]:
        del SESSIONS[token]
    token = secrets.token_urlsafe(32)
    SESSIONS[token] = now + SESSION_SECONDS
    return token


def valid_token(token: str | None) -> bool:
    if not token or not _password():
        return False
    expires = SESSIONS.get(token)
    if expires is None:
        return False
    if expires <= time.time():
        del SESSIONS[token]
        return False
    return True


def cookie_secure(request: Request) -> bool:
    """Secure cookie on HTTPS, or always when COOKIE_SECURE=true (TLS-terminating proxy)."""
    return os.getenv("COOKIE_SECURE", "").lower() == "true" or request.url.scheme == "https"


def same_origin(request: Request) -> bool:
    origin = request.headers.get("origin")
    return not origin or urlparse(origin).netloc == request.headers.get("host")


limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="Service Status", docs_url=None, redoc_url=None)
app.state.limiter = limiter
app.mount(
    "/static",
    StaticFiles(directory=str(Path(__file__).parent / "static")),
    name="static",
)
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


@app.middleware("http")
async def require_login(request: Request, call_next):
    """Gate every route, including /static, except the login page and its CSS."""
    if request.url.path in PUBLIC_PATHS or valid_token(request.cookies.get(SESSION_COOKIE)):
        return await call_next(request)
    if request.url.path.startswith("/api/"):
        return JSONResponse({"ok": False, "message": "Login required."}, status_code=401)
    return RedirectResponse("/login", status_code=303)


def _login_page(request: Request, error: str = "", status_code: int = 200):
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"error": error, "configured": bool(_password())},
        status_code=status_code,
    )


@app.get("/login")
async def login_page(request: Request):
    if valid_token(request.cookies.get(SESSION_COOKIE)):
        return RedirectResponse("/", status_code=303)
    return _login_page(request)


@app.exception_handler(RateLimitExceeded)
async def too_many_attempts(request: Request, exc: RateLimitExceeded):
    message = "Too many login attempts. Wait a minute, then try again."
    if request.url.path == "/login":
        return _login_page(request, message, 429)
    return JSONResponse({"ok": False, "message": message}, status_code=429)


@app.post("/login")
@limiter.limit("5/minute")
async def login(request: Request):
    if not same_origin(request):
        raise HTTPException(status_code=403, detail="Cross-origin request refused.")
    body = parse_qs((await request.body())[:4096].decode("utf-8", errors="replace"))
    supplied = body.get("password", [""])[0]
    expected = _password()
    if not expected:
        return _login_page(request, "No password is set. Add DASHBOARD_PASSWORD to the .env file and restart the app.", 503)
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        return _login_page(request, "Wrong password.", 401)
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(
        SESSION_COOKIE,
        make_token(),
        max_age=SESSION_SECONDS,
        httponly=True,
        samesite="lax",
        secure=cookie_secure(request),
    )
    return response


@app.post("/logout")
async def logout(request: Request):
    if not same_origin(request):
        raise HTTPException(status_code=403, detail="Cross-origin request refused.")
    SESSIONS.pop(request.cookies.get(SESSION_COOKIE, ""), None)
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(SESSION_COOKIE, httponly=True, samesite="lax", secure=cookie_secure(request))
    return response


async def check_service(service: str) -> dict[str, Any]:
    """Run systemctl status for one configured unit and summarize its state."""
    try:
        process = await asyncio.create_subprocess_exec(
            "systemctl",
            "status",
            "--no-pager",
            "--full",
            service,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=8)
        output = stdout.decode("utf-8", errors="replace").strip()
        active_match = re.search(r"^\s*Active:\s*(.+)$", output, re.MULTILINE)
        active_line = active_match.group(1).strip() if active_match else "Unknown"
        state_match = re.match(r"([a-zA-Z-]+)", active_line)
        state = state_match.group(1).lower() if state_match else "unknown"

        is_running = state == "active"
        if not active_match and process.returncode != 0:
            state = "unavailable"
            active_line = "Unit not found or systemd unavailable"

        return {
            "name": service,
            "state": state,
            "active": active_line,
            "running": is_running,
            "details": output,
        }
    except asyncio.TimeoutError:
        return {
            "name": service,
            "state": "timeout",
            "active": "Status check timed out",
            "running": False,
            "details": "systemctl status did not finish within 8 seconds.",
        }
    except FileNotFoundError:
        return {
            "name": service,
            "state": "unavailable",
            "active": "systemctl not found",
            "running": False,
            "details": "Install systemd tools or run this app on a systemd host.",
        }
    except Exception as exc:
        return {
            "name": service,
            "state": "error",
            "active": "Could not read status",
            "running": False,
            "details": str(exc),
        }


async def collect_status() -> dict[str, Any]:
    services = await asyncio.gather(*(check_service(name) for name in OBSERVE))
    return {
        "services": services,
        "running": sum(service["running"] for service in services),
        "down": sum(not service["running"] for service in services),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/status")
async def status_api() -> dict[str, Any]:
    """Return live service statuses; every request performs fresh checks."""
    return await collect_status()


ACTIONS = {"restart", "stop"}


@app.post("/api/services/{action}")
async def control_service(action: str, request: Request) -> JSONResponse:
    """Run `systemctl restart|stop <service>` for a configured service only."""
    if not same_origin(request):
        raise HTTPException(status_code=403, detail="Cross-origin request refused.")
    if action not in ACTIONS:
        raise HTTPException(status_code=404, detail="Unknown action.")
    body = await request.json()
    service = body.get("name") if isinstance(body, dict) else None
    if service not in OBSERVE:
        raise HTTPException(status_code=404, detail="Service is not monitored.")

    try:
        process = await asyncio.create_subprocess_exec(
            "systemctl",
            "--no-ask-password",
            action,
            service,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=30)
    except asyncio.TimeoutError:
        process.kill()
        return JSONResponse({"ok": False, "message": f"systemctl {action} timed out after 30 seconds."}, status_code=504)
    except FileNotFoundError:
        return JSONResponse({"ok": False, "message": "systemctl not found on this host."}, status_code=500)

    output = stdout.decode("utf-8", errors="replace").strip()
    if process.returncode != 0:
        return JSONResponse(
            {"ok": False, "message": output or f"systemctl {action} failed (exit {process.returncode})."},
            status_code=500,
        )
    return JSONResponse({"ok": True, "message": f"{service}: {action} done."})


@app.get("/")
async def dashboard(request: Request):
    """Render a fresh dashboard, checking every configured service first."""
    data = await collect_status()
    data["checked_at"] = datetime.fromisoformat(data["checked_at"]).astimezone().strftime(
        "%d.%m.%Y, %H:%M:%S Uhr"
    )
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context=data,
    )

"""Remote web UI and JSON API. Bind 0.0.0.0 so a laptop can hit the DGX."""

from __future__ import annotations

import os
import socket
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from animal_id.identify import DEFAULT_THRESHOLD, DEFAULT_TOP_K, Identification
from animal_id.labels import known_animals
from animal_id.pipeline import identify_file

if TYPE_CHECKING:
    from fastapi import FastAPI

try:
    from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
    from fastapi.responses import FileResponse
except ImportError:  # pragma: no cover - exercised via SystemExit in create_app
    FastAPI = None  # type: ignore[misc, assignment]
    File = Form = Header = HTTPException = UploadFile = FileResponse = None  # type: ignore[misc, assignment]

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8765


def create_app(
    *,
    identify=None,
    token: str | None = None,
    device: str | None = None,
    model_id: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
):
    if FastAPI is None:
        raise SystemExit(
            "The web UI needs FastAPI. Install it with:\n  pip install -e '.[ui]'"
        )

    identify_fn = identify or identify_file
    expected_token = token or os.environ.get("ANIMAL_ID_TOKEN") or None
    app = FastAPI(title="Animal sound identifier", docs_url=None, redoc_url=None)

    def _check_token(header_token: str | None, form_token: str | None) -> None:
        if not expected_token:
            return
        offered = header_token or form_token
        if offered != expected_token:
            raise HTTPException(status_code=401, detail="Invalid or missing access token")

    @app.get("/")
    def index():
        page = STATIC_DIR / "index.html"
        if not page.is_file():
            raise HTTPException(status_code=500, detail="UI page missing from the install")
        return FileResponse(page, media_type="text/html")

    @app.get("/api/health")
    def health():
        return {"ok": True, "auth": bool(expected_token)}

    @app.get("/api/animals")
    def animals():
        return {"animals": known_animals()}

    @app.post("/api/identify")
    async def api_identify(
        file: UploadFile = File(...),
        token_field: str | None = Form(default=None, alias="token"),
        x_animal_id_token: str | None = Header(default=None),
    ):
        _check_token(x_animal_id_token, token_field)
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Empty file")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large (max 25 MB)")

        suffix = Path(file.filename or "clip.wav").suffix or ".wav"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
                handle.write(data)
                tmp_path = handle.name
            result = identify_fn(
                tmp_path,
                top_k=top_k,
                threshold=threshold,
                model_id=model_id,
                device=device,
            )
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 — API boundary
            raise HTTPException(status_code=400, detail=f"Could not read audio: {exc}") from exc
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

        if not isinstance(result, Identification):
            raise HTTPException(status_code=500, detail="Identifier returned a bad result")
        payload = result.to_dict()
        payload["detected"] = result.animal is not None
        return payload

    return app


def launch(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    device: str | None = None,
    model_id: str | None = None,
    token: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
    preload: bool = True,
) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit(
            "The web UI needs uvicorn. Install it with:\n  pip install -e '.[ui]'"
        ) from exc

    if preload:
        from animal_id.pipeline import get_classifier

        print("Loading model (first run may download ~350 MB)...", flush=True)
        get_classifier(model_id=model_id, device=device)
        print("Model ready.", flush=True)

    app = create_app(
        token=token,
        device=device,
        model_id=model_id,
        threshold=threshold,
        top_k=top_k,
    )
    lan = _lan_ip()
    print(f"\nAnimal sound UI on http://{host}:{port}", flush=True)
    print(f"  this machine:     http://127.0.0.1:{port}", flush=True)
    if lan and host in {"0.0.0.0", "::"}:
        print(f"  another machine:  http://{lan}:{port}", flush=True)
    print(
        f"  SSH tunnel:       ssh -L {port}:127.0.0.1:{port} USER@HOST",
        flush=True,
    )
    if token or os.environ.get("ANIMAL_ID_TOKEN"):
        print("  auth:             access token required", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")


def _lan_ip() -> str | None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return None
    finally:
        sock.close()

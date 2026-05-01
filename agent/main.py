import logging
import mimetypes
import os

import uvicorn
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, FileResponse, Response
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles

from agent_runner import run_agent, ASSETS_DIR

load_dotenv(override=True)
logger = logging.getLogger("main")


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"})


async def chat(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "Invalid JSON body"}, status_code=400)

    message = body.get("message", "").strip()
    session_id = body.get("session_id", "default_session").strip()

    if not message:
        return JSONResponse({"detail": "Message cannot be empty"}, status_code=400)

    try:
        result = await run_agent(message, session_id)

        # If it's a local audio file, build the full URL so the client
        # can fetch it directly (e.g. /assets/tts_abc123.wav)
        if result.get("type") == "audio" and result.get("content", "").startswith("/assets/"):
            host = request.headers.get("host", "localhost")
            scheme = request.url.scheme
            result["content"] = f"{scheme}://{host}{result['content']}"

        return JSONResponse(result)
    except Exception as e:
        logger.exception("Error in chat route")
        return JSONResponse({"detail": str(e)}, status_code=500)


# ── Routes ─────────────────────────────────────────────────────────────────────
routes = [
    Route("/health", health, methods=["GET"]),
    Route("/chat",   chat,   methods=["POST"]),
    # Serve locally generated TTS audio files
    Mount("/assets", app=StaticFiles(directory=ASSETS_DIR), name="assets"),
]

app = Starlette(routes=routes)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8001)),
        reload=True,
    )
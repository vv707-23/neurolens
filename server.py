"""Neurolens – FastAPI server. Run:  python server.py   (or uvicorn server:app)"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from engine import Engine, prepare_image

STATIC = Path(__file__).resolve().parent / "static"
MAX_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = Engine()
    yield


app = FastAPI(title="Neurolens", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.middleware("http")
async def security_headers(request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/api/spec")
def spec():
    return app.state.engine.spec


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    try:
        img = prepare_image(raw)
    except Exception:
        raise HTTPException(400, "That file could not be read as an image.")
    return await run_in_threadpool(app.state.engine.predict, img)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))

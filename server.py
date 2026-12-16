"""
server.py - local web server for Focus Guard.

Serves the UI from ./static, pushes live status over a WebSocket, streams the
camera as MJPEG, and exposes a few JSON endpoints. Binds to 127.0.0.1 only.

Run for browser use:  python server.py   ->  http://127.0.0.1:8765
Or use app.py for a desktop window.
"""

import asyncio
import os
import re
from dataclasses import asdict
from datetime import date, datetime, timedelta

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from engine import BASE_DIR, SHAME_DIR, FocusEngine

HOST, PORT = "127.0.0.1", 8765
STATIC_DIR = os.path.join(BASE_DIR, "static")
SHAME_NAME = re.compile(r"^caught_[0-9_]+\.jpg$")

engine = FocusEngine()
app = FastAPI(title="Focus Guard")
os.makedirs(SHAME_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/shame", StaticFiles(directory=SHAME_DIR), name="shame")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


# ---- live status -------------------------------------------------------------

@app.websocket("/ws")
async def ws_status(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            await ws.send_json(engine.status())
            await asyncio.sleep(0.25)
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.get("/api/status")
def status():
    return engine.status()


@app.get("/video.mjpg")
async def video():
    async def frames():
        while True:
            jpg = engine.latest_jpeg()
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(0.08)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


# ---- timer controls ----------------------------------------------------------

@app.post("/api/start")
def start():
    try:
        engine.start()
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return engine.status()


@app.post("/api/pause")
def pause():
    engine.pause()
    return engine.status()


@app.post("/api/skip")
def skip():
    engine.skip()
    return engine.status()


@app.post("/api/mode/{mode}")
def set_mode(mode: str):
    try:
        engine.set_mode(mode)
    except ValueError:
        raise HTTPException(400, "Unknown mode")
    return engine.status()


# ---- settings ----------------------------------------------------------------

@app.get("/api/settings")
def get_settings():
    return asdict(engine.settings)


@app.put("/api/settings")
def put_settings(data: dict):
    return engine.update_settings(data)


# ---- report (kept deliberately small) ----------------------------------------

@app.get("/api/report")
def report():
    """Last 7 days: focused time, days studied, streak, times caught, and a daily chart."""
    store = engine.store
    today = date.today()
    since = (today - timedelta(days=6)).isoformat()
    rows = store.query(
        "SELECT substr(started_at,1,10) AS d, SUM(focus_s) AS focus_s, SUM(warnings) AS caught "
        "FROM sessions WHERE started_at >= ? GROUP BY d", (since,))
    by_day = {r["d"]: r for r in rows}

    daily = []
    for i in range(7):
        d = (today - timedelta(days=6 - i)).isoformat()
        daily.append({"date": d, "focus_min": round((by_day.get(d, {}).get("focus_s") or 0) / 60, 1)})

    studied = {r["d"] for r in store.query(
        "SELECT DISTINCT substr(started_at,1,10) AS d FROM sessions WHERE focus_s >= 60")}
    streak, d = 0, today
    if d.isoformat() not in studied:
        d -= timedelta(days=1)          # today not studied yet doesn't break the streak
    while d.isoformat() in studied:
        streak += 1
        d -= timedelta(days=1)

    return {
        "focus_min": round(sum((r["focus_s"] or 0) for r in rows) / 60),
        "days_studied": sum(1 for x in daily if x["focus_min"] >= 1),
        "streak": streak,
        "caught": sum((r["caught"] or 0) for r in rows),
        "daily": daily,
    }


# ---- hall of shame -----------------------------------------------------------

@app.get("/api/shame")
def shame_list():
    out = []
    for f in sorted((f for f in os.listdir(SHAME_DIR) if SHAME_NAME.match(f)), reverse=True):
        try:
            taken = datetime.strptime(f, "caught_%Y%m%d_%H%M%S.jpg").isoformat()
        except ValueError:
            taken = None
        out.append({"name": f, "url": f"/shame/{f}", "taken": taken})
    return out


@app.delete("/api/shame/{name}")
def shame_delete(name: str):
    if not SHAME_NAME.match(name):
        raise HTTPException(400, "Bad file name")
    path = os.path.join(SHAME_DIR, name)
    if not os.path.exists(path):
        raise HTTPException(404, "Not found")
    os.remove(path)
    return {"deleted": name}


@app.on_event("shutdown")
def _shutdown():
    engine.shutdown()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")

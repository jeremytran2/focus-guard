"""
engine.py - Focus Guard engine: a Pomodoro timer plus phone detection.

Timer: Focus -> Short break -> Focus ... with a Long break every N focus rounds.
While the timer runs, the camera is on. During Focus it watches for a phone:
distraction must last `debounce_s` -> chime, then `escalate_s` more -> siren.
Pausing the timer turns the camera off.

Each focus round is stored as a row in `sessions` (focus seconds, warnings,
sirens), which the report reads.
"""

import json
import os
import sqlite3
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from datetime import datetime

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Where settings, history and shame photos live. Override with FOCUS_GUARD_DATA_DIR
# (handy for testing without touching your real history).
DATA_DIR = os.environ.get("FOCUS_GUARD_DATA_DIR", BASE_DIR)
os.makedirs(DATA_DIR, exist_ok=True)
SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")
DB_FILE = os.path.join(DATA_DIR, "focus.db")
SHAME_DIR = os.path.join(DATA_DIR, "hall_of_shame")

COCO_CELL_PHONE = 67
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
EYE_CONF, EAR_CONF, NOSE_CONF = 0.3, 0.25, 0.3
CALIBRATE_S = 3.0
INFER_EVERY_N_FRAMES = 2
SAMPLE_RATE = 44100
MODES = ("focus", "short", "long")


# ----------------------------- settings --------------------------------------

@dataclass
class Settings:
    # shown in the UI
    focus_min: int = 25
    short_min: int = 5
    long_min: int = 15
    long_interval: int = 4         # long break after this many focus rounds
    auto_breaks: bool = False      # start breaks automatically
    auto_focus: bool = False       # start the next focus round automatically
    alarm_volume: float = 0.8      # 0..1; keep < 1 with headphones
    shame_mode: bool = True        # save a photo when the siren fires
    # not in the UI for the POC
    debounce_s: float = 4.0
    escalate_s: float = 4.0
    phone_conf: float = 0.40
    head_down_ears: float = 0.35
    head_down_nose: float = 0.12
    camera_index: int = 0

    @classmethod
    def load(cls):
        s = cls()
        if os.path.exists(SETTINGS_FILE):
            try:
                with open(SETTINGS_FILE, encoding="utf-8") as f:
                    s.update(json.load(f))
            except (OSError, ValueError):
                pass
        return s

    def save(self):
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    def update(self, data: dict):
        for f_ in fields(self):
            if f_.name not in data:
                continue
            cur, v = getattr(self, f_.name), data[f_.name]
            if isinstance(cur, bool):
                v = bool(v)
            elif isinstance(cur, int):
                v = int(v)
            elif isinstance(cur, float):
                v = float(v)
            setattr(self, f_.name, v)
        self.alarm_volume = min(max(self.alarm_volume, 0.0), 1.0)
        for k in ("focus_min", "short_min", "long_min", "long_interval"):
            setattr(self, k, max(1, min(getattr(self, k), 180)))

    def minutes(self, mode):
        return {"focus": self.focus_min, "short": self.short_min, "long": self.long_min}[mode]


# ----------------------------- storage ---------------------------------------

class Store:
    """Tiny SQLite wrapper. One connection per call keeps it thread-safe."""

    def __init__(self, path=DB_FILE):
        self.path = path
        self.lock = threading.Lock()
        with self._conn() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    focus_s REAL DEFAULT 0,
                    warnings INTEGER DEFAULT 0,
                    sirens INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    ts TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    detail TEXT
                );
            """)

    def _conn(self):
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        return c

    def execute(self, sql, args=()):
        with self.lock, self._conn() as c:
            return c.execute(sql, args).lastrowid

    def query(self, sql, args=()):
        with self.lock, self._conn() as c:
            return [dict(r) for r in c.execute(sql, args).fetchall()]


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


# ----------------------------- audio -----------------------------------------

def _tone(freqs, dur, sr=SAMPLE_RATE):
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    freqs = np.broadcast_to(freqs, t.shape)
    phase = 2 * np.pi * np.cumsum(freqs) / sr
    wave = np.sign(np.sin(phase)) * 0.6 + np.sin(phase) * 0.4
    return np.column_stack([(wave * 32767 * 0.9).astype(np.int16)] * 2)


def _bell(sr=SAMPLE_RATE):
    """Soft two-note bell for the end of a timer."""
    out = []
    for f in (660, 880):
        t = np.linspace(0, 0.6, int(sr * 0.6), endpoint=False)
        w = np.sin(2 * np.pi * f * t) * np.exp(-5 * t)
        out.append((w * 32767 * 0.7).astype(np.int16))
    w = np.concatenate(out)
    return np.column_stack([w, w])


class Alarm:
    def __init__(self):
        import pygame
        pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2)
        snd = lambda a: pygame.sndarray.make_sound(np.ascontiguousarray(a))
        chime = np.concatenate([_tone(880, 0.15), _tone(0, 0.08), _tone(880, 0.15)])
        sweep = 600 + 900 * (0.5 - 0.5 * np.cos(2 * np.pi * np.linspace(0, 1, SAMPLE_RATE)))
        self.chime, self.siren, self.bell = snd(chime), snd(_tone(sweep, 1.0)), snd(_bell())
        self.siren_on = False

    def play_chime(self, volume):
        self.chime.set_volume(volume * 0.6)
        self.chime.play()

    def play_bell(self, volume):
        self.bell.set_volume(max(0.2, volume * 0.6))
        self.bell.play()

    def start_siren(self, volume):
        if self.siren_on:
            return
        _raise_system_volume(volume)
        self.siren.set_volume(volume)
        self.siren.play(loops=-1)
        self.siren_on = True

    def stop_siren(self):
        self.siren.stop()
        self.siren_on = False


def _raise_system_volume(level):
    """Push Windows master volume up to `level` (needs pycaw). Best effort."""
    try:
        from ctypes import POINTER, cast
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        iface = AudioUtilities.GetSpeakers().Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        vol = cast(iface, POINTER(IAudioEndpointVolume))
        vol.SetMute(0, None)
        vol.SetMasterVolumeLevelScalar(level, None)
    except Exception:
        pass


# ----------------------------- detection -------------------------------------

def detect_phone(model, frame, conf):
    res = model(frame, classes=[COCO_CELL_PHONE], conf=conf, verbose=False)[0]
    return res.boxes.xyxy.cpu().numpy().astype(int) if len(res.boxes) else []


def head_pitch_metrics(pose_model, frame):
    """{"ears": v, "nose": v} for whichever are visible. Both drop when you look down.
    See focus_guard.py for the geometry."""
    res = pose_model(frame, verbose=False)[0]
    if res.keypoints is None or len(res.keypoints) == 0:
        return {}
    kp = res.keypoints.data[0].cpu().numpy()
    if kp[L_EYE, 2] < EYE_CONF or kp[R_EYE, 2] < EYE_CONF:
        return {}
    eye_y = (kp[L_EYE, 1] + kp[R_EYE, 1]) / 2
    eye_dist = np.linalg.norm(kp[L_EYE, :2] - kp[R_EYE, :2])
    if eye_dist < 5:
        return {}
    out = {}
    ears = [i for i in (L_EAR, R_EAR) if kp[i, 2] > EAR_CONF]
    if ears:
        out["ears"] = float((np.mean([kp[i, 1] for i in ears]) - eye_y) / eye_dist)
    if kp[NOSE, 2] > NOSE_CONF:
        out["nose"] = float(-(kp[NOSE, 1] - eye_y) / eye_dist)
    return out


# ----------------------------- engine ----------------------------------------

class FocusEngine:
    KINDS = ("ears", "nose")

    def __init__(self):
        self.settings = Settings.load()
        self.store = Store()
        self.lock = threading.RLock()
        self.models_ready = False
        self.error = None
        self.alarm = None
        self._jpeg = None

        # timer
        self.mode = "focus"
        self.running = False
        self.remaining = self.settings.focus_min * 60.0   # seconds left when not running
        self._run_from = None                              # (monotonic start, remaining at start)
        self.completed = 0                                 # focus rounds finished this sitting
        self.round_id = None                               # DB row of current focus round
        self.round_focus_s = 0.0
        self.round_warnings = 0
        self.round_sirens = 0

        # detection
        self._reset_distraction()
        self.phone_boxes = []
        self.head_down = False
        self.baselines = {}
        self.calib_samples = {k: [] for k in self.KINDS}
        self.calib_until = None

        threading.Thread(target=self._load_models, daemon=True).start()

    # ---- setup ----

    def _load_models(self):
        try:
            from ultralytics import YOLO
            self.det_model = YOLO(os.path.join(BASE_DIR, "yolo11n.pt"))
            self.pose_model = YOLO(os.path.join(BASE_DIR, "yolo11n-pose.pt"))
            self.alarm = Alarm()
            self.models_ready = True
            threading.Thread(target=self._camera_loop, daemon=True).start()
        except Exception as e:
            self.error = f"Could not load detection models or audio: {e}"

    def _reset_distraction(self):
        self.distracted_since = None
        self.stage = 0                       # 0 fine, 1 chimed, 2 siren
        if getattr(self, "alarm", None):
            self.alarm.stop_siren()

    # ---- timer controls ----

    def time_left(self):
        if self.running and self._run_from:
            t0, rem = self._run_from
            return max(0.0, rem - (time.monotonic() - t0))
        return self.remaining

    def start(self):
        with self.lock:
            if self.running:
                return
            if not self.models_ready:
                raise RuntimeError(self.error or "Still loading the detection models. Try again in a moment.")
            self.error = None
            if self.mode == "focus" and self.round_id is None:
                self._open_round()
            self._run_from = (time.monotonic(), self.remaining)
            self.running = True
            if not self.baselines:
                self.calib_until = time.time() + CALIBRATE_S

    def pause(self):
        with self.lock:
            if not self.running:
                return
            self.remaining = self.time_left()
            self.running = False
            self._run_from = None
            self._reset_distraction()

    def skip(self):
        with self.lock:
            self._finish(natural=False)

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        with self.lock:
            self.pause()
            if self.mode == "focus":
                self._close_round()
            self.mode = mode
            self.remaining = self.settings.minutes(mode) * 60.0

    def update_settings(self, data):
        with self.lock:
            # If the current timer hasn't been started, show the new length right away.
            untouched = not self.running and abs(self.remaining - self.settings.minutes(self.mode) * 60) < 1
            self.settings.update(data)
            self.settings.save()
            if untouched:
                self.remaining = self.settings.minutes(self.mode) * 60.0
            return asdict(self.settings)

    def shutdown(self):
        """Save the current focus round when the app closes."""
        with self.lock:
            self.pause()
            self._close_round()

    # ---- round bookkeeping (caller holds lock) ----

    def _open_round(self):
        self.round_id = self.store.execute("INSERT INTO sessions (started_at) VALUES (?)", (now_iso(),))
        self.round_focus_s, self.round_warnings, self.round_sirens = 0.0, 0, 0

    def _close_round(self):
        if self.round_id is None:
            return
        self.store.execute(
            "UPDATE sessions SET ended_at=?, focus_s=?, warnings=?, sirens=? WHERE id=?",
            (now_iso(), self.round_focus_s, self.round_warnings, self.round_sirens, self.round_id))
        self.round_id = None

    def _finish(self, natural):
        """End the current phase and move to the next one."""
        was = self.mode
        self._reset_distraction()
        if was == "focus":
            self._close_round()
            self.completed += 1
            nxt = "long" if self.completed % self.settings.long_interval == 0 else "short"
        else:
            nxt = "focus"
        if natural and self.alarm:
            self.alarm.play_bell(self.settings.alarm_volume)

        auto = self.settings.auto_breaks if nxt != "focus" else self.settings.auto_focus
        keep_running = self.running and auto
        self.mode = nxt
        self.remaining = self.settings.minutes(nxt) * 60.0
        if keep_running:
            if nxt == "focus":
                self._open_round()
            self._run_from = (time.monotonic(), self.remaining)
        else:
            self.running = False
            self._run_from = None

    # ---- status ----

    def latest_jpeg(self):
        return self._jpeg

    def status(self):
        with self.lock:
            left = self.time_left()
            if not self.running:
                state = "paused" if self.remaining < self.settings.minutes(self.mode) * 60 else "idle"
            elif self.mode != "focus":
                state = "break"
            elif self.stage == 2:
                state = "siren"
            elif self.stage == 1:
                state = "warning"
            elif self.distracted_since is not None:
                state = "distracted"
            else:
                state = "focused"
            return {
                "ready": self.models_ready,
                "error": self.error,
                "mode": self.mode,
                "running": self.running,
                "remaining": int(np.ceil(left)),
                "total": self.settings.minutes(self.mode) * 60,
                "round": self.completed + 1,
                "state": state,
                "distracted_for": round(time.time() - self.distracted_since, 1) if self.distracted_since else 0,
                "camera_on": self._jpeg is not None,
            }

    # ---- camera + detection loop (runs for the app's lifetime) ----

    def _camera_loop(self):
        cap = None
        pitch_hist = {k: deque(maxlen=5) for k in self.KINDS}
        frame_i, last_t, phone = 0, time.time(), False
        while True:
            # Timer tick: finish the phase when it hits zero.
            with self.lock:
                if self.running and self.time_left() <= 0:
                    self._finish(natural=True)
                running = self.running

            if not running:
                if cap is not None:
                    cap.release()
                    cap = None
                    self._jpeg = None
                time.sleep(0.1)
                continue

            if cap is None:
                cap = cv2.VideoCapture(self.settings.camera_index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap = None
                    with self.lock:
                        self.error = "Couldn't open the camera. Is another app using it?"
                    self.pause()
                    continue
                last_t = time.time()

            ok, frame = cap.read()
            if not ok:
                with self.lock:
                    self.error = "Lost the camera feed."
                self.pause()
                continue
            frame_i += 1
            now = time.time()
            dt, last_t = now - last_t, now
            s = self.settings
            in_focus = self.mode == "focus"

            if in_focus and frame_i % INFER_EVERY_N_FRAMES == 0:
                boxes = detect_phone(self.det_model, frame, s.phone_conf)
                phone = len(boxes) > 0
                metrics = head_pitch_metrics(self.pose_model, frame)
                with self.lock:
                    self.phone_boxes = boxes
                    self._update_head(metrics, pitch_hist, now)
            elif not in_focus:
                phone = False
                self.phone_boxes = []

            with self.lock:
                if self.running:
                    self._decide(now, dt, phone, frame)
                self._jpeg = self._annotate(frame)

    def _update_head(self, metrics, pitch_hist, now):
        for k, v in metrics.items():
            pitch_hist[k].append(v)
        if len(self.baselines) < len(self.KINDS) and self.calib_until:
            for k, v in metrics.items():
                if k not in self.baselines:
                    self.calib_samples[k].append(v)
            if now >= self.calib_until:
                for k in self.KINDS:
                    if k not in self.baselines and len(self.calib_samples[k]) >= 3:
                        self.baselines[k] = float(np.median(self.calib_samples[k]))
        self.head_down = False
        for k in self.KINDS:
            if k in self.baselines and k in metrics:
                delta = self.settings.head_down_ears if k == "ears" else self.settings.head_down_nose
                self.head_down = float(np.median(pitch_hist[k])) < self.baselines[k] - delta
                break

    def _decide(self, now, dt, phone, frame):
        """Debounce -> chime -> siren. Caller holds the lock."""
        if self.mode != "focus":
            return
        s = self.settings
        if phone:
            if self.distracted_since is None:
                self.distracted_since = now
            elapsed = now - self.distracted_since
            detail = "phone + head down" if self.head_down else "phone"
            if self.stage == 0 and elapsed >= s.debounce_s:
                self.stage = 1
                self.round_warnings += 1
                self.alarm.play_chime(s.alarm_volume)
                self._log("warning", detail)
            elif self.stage == 1 and elapsed >= s.debounce_s + s.escalate_s:
                self.stage = 2
                self.round_sirens += 1
                self.alarm.start_siren(s.alarm_volume)
                self._log("siren", detail)
                if s.shame_mode:
                    self._save_shame(frame)
        else:
            if self.distracted_since is not None:
                self._reset_distraction()
            self.round_focus_s += dt

    def _log(self, kind, detail=""):
        self.store.execute(
            "INSERT INTO events (session_id, ts, kind, detail) VALUES (?, ?, ?, ?)",
            (self.round_id, now_iso(), kind, detail))

    def _save_shame(self, frame):
        os.makedirs(SHAME_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(SHAME_DIR, datetime.now().strftime("caught_%Y%m%d_%H%M%S.jpg")), frame)

    def _annotate(self, frame):
        out = frame.copy()
        for (x1, y1, x2, y2) in self.phone_boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), (71, 70, 236), 3)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return buf.tobytes() if ok else None

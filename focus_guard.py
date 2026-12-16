"""
focus_guard.py - yells at you when you stop studying.

Signals:
  1. Phone in frame        (YOLO, COCO class 67 "cell phone")
  2. Head pitched down     (YOLO-pose keypoints, calibrated to *your* neutral pose)
  3. Distracting window    (active window title vs. a keyword blocklist)

Alarm logic:
  - A distraction must persist for DEBOUNCE_S seconds before anything happens.
  - Then a warning chime. If it keeps going for ESCALATE_S more seconds -> siren.
  - Press 'b' to toggle a break (detection paused), 'c' to recalibrate, 'q' to quit.

Everything runs locally; frames are never saved (unless you turn on SHAME_MODE).
"""

import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import pygame
from ultralytics import YOLO

try:
    import pygetwindow as gw  # Windows-only active window title
except ImportError:
    gw = None

# ----------------------------- config ---------------------------------------

CAMERA_INDEX = 0
DEBOUNCE_S = 4.0          # how long a distraction must last before the chime
ESCALATE_S = 4.0          # extra time after the chime before the siren
PHONE_CONF = 0.40         # YOLO confidence for "cell phone"
HEAD_DOWN_DELTA = {       # how far below your calibrated baseline counts as "looking down"
    "ears": 0.35,         # ear-based metric: strong signal
    "nose": 0.12,         # nose fallback: weaker signal, so a smaller threshold
}
CALIBRATE_S = 3.0         # look at your screen normally during this
EYE_CONF = 0.3            # how sure the pose model must be that it sees your eyes
EAR_CONF = 0.25
NOSE_CONF = 0.3
INFER_EVERY_N_FRAMES = 2  # skip frames to keep the CPU happy
ALARM_VOLUME = 0.8        # 0..1 of the app's output; keep <1 if you wear headphones
SHAME_MODE = True         # save a snapshot when the siren fires
SHAME_DIR = "hall_of_shame"
LOG_FILE = "distractions.csv"

# Tab/window check is paused: sites like YouTube and Reddit can be part of studying.
# Set to True to turn it back on.
TAB_CHECK_ENABLED = False

# Window titles containing any of these (case-insensitive) count as distractions.
BLOCKLIST = [
    "youtube", "reddit", "instagram", "tiktok", "twitter", " / x",
    "netflix", "twitch", "discord", "steam", "facebook",
]

COCO_CELL_PHONE = 67

# YOLO-pose keypoint indices (COCO order)
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4

# ----------------------------- audio -----------------------------------------

SAMPLE_RATE = 44100


def _tone(freqs, dur, sr=SAMPLE_RATE):
    """Make a stereo int16 buffer from a frequency curve (scalar or per-sample array)."""
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    freqs = np.broadcast_to(freqs, t.shape)
    phase = 2 * np.pi * np.cumsum(freqs) / sr
    wave = np.sign(np.sin(phase)) * 0.6 + np.sin(phase) * 0.4  # harsh square-ish
    wave = (wave * 32767 * 0.9).astype(np.int16)
    return np.column_stack([wave, wave])


def build_sounds():
    pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2)
    chime = np.concatenate([_tone(880, 0.15), _tone(0, 0.08), _tone(880, 0.15)])
    sweep_t = np.linspace(0, 1, SAMPLE_RATE)
    sweep = 600 + 900 * (0.5 - 0.5 * np.cos(2 * np.pi * sweep_t))  # 600->1500->600 Hz
    siren = _tone(sweep, 1.0)
    chime_snd = pygame.sndarray.make_sound(np.ascontiguousarray(chime))
    siren_snd = pygame.sndarray.make_sound(np.ascontiguousarray(siren))
    chime_snd.set_volume(ALARM_VOLUME * 0.6)
    siren_snd.set_volume(ALARM_VOLUME)
    return chime_snd, siren_snd


def max_system_volume():
    """Optional: push Windows master volume up (needs pycaw). Capped at ALARM_VOLUME."""
    try:
        from ctypes import cast, POINTER
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        dev = AudioUtilities.GetSpeakers()
        iface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        vol = cast(iface, POINTER(IAudioEndpointVolume))
        vol.SetMute(0, None)
        vol.SetMasterVolumeLevelScalar(ALARM_VOLUME, None)
    except Exception:
        pass  # pycaw not installed or no device - just use whatever volume is set

# ----------------------------- detection -------------------------------------


def detect_phone(model, frame):
    res = model(frame, classes=[COCO_CELL_PHONE], conf=PHONE_CONF, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy().astype(int) if len(res.boxes) else []
    return len(boxes) > 0, boxes


def head_pitch_metrics(pose_model, frame):
    """
    Returns {"ears": value, "nose": value} with whichever metrics are visible
    (possibly empty). Both go DOWN when you tilt your head down.

    ears: your ears sit behind your eyes, so looking down makes them rise
          relative to your eyes -> (ear_y - eye_y) / eye_dist shrinks. Strong signal.
    nose: your nose sits in front of your eyes, so looking down drops it a bit
          further below them -> -(nose_y - eye_y) / eye_dist shrinks. Weaker,
          but works when hair or headphones hide your ears.

    Each is compared to its own calibrated baseline, never to the other.
    """
    res = pose_model(frame, verbose=False)[0]
    if res.keypoints is None or len(res.keypoints) == 0:
        return {}
    kp = res.keypoints.data[0].cpu().numpy()  # (17, 3): x, y, conf
    if kp[L_EYE, 2] < EYE_CONF or kp[R_EYE, 2] < EYE_CONF:
        return {}
    eye_y = (kp[L_EYE, 1] + kp[R_EYE, 1]) / 2
    eye_dist = np.linalg.norm(kp[L_EYE, :2] - kp[R_EYE, :2])
    if eye_dist < 5:
        return {}

    out = {}
    ears = [i for i in (L_EAR, R_EAR) if kp[i, 2] > EAR_CONF]
    if ears:
        out["ears"] = (np.mean([kp[i, 1] for i in ears]) - eye_y) / eye_dist
    if kp[NOSE, 2] > NOSE_CONF:
        out["nose"] = -(kp[NOSE, 1] - eye_y) / eye_dist
    return out


def active_window_distraction():
    if not TAB_CHECK_ENABLED or gw is None:
        return None
    try:
        title = (gw.getActiveWindowTitle() or "").lower()
    except Exception:
        return None
    for word in BLOCKLIST:
        if word in title:
            return word.strip()
    return None

# ----------------------------- logging ---------------------------------------


def log_event(kind, detail=""):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        if new:
            f.write("timestamp,kind,detail\n")
        f.write(f"{datetime.now().isoformat(timespec='seconds')},{kind},{detail}\n")


def save_shame(frame):
    os.makedirs(SHAME_DIR, exist_ok=True)
    path = os.path.join(SHAME_DIR, datetime.now().strftime("caught_%Y%m%d_%H%M%S.jpg"))
    cv2.imwrite(path, frame)

# ----------------------------- main loop -------------------------------------


def main():
    print("Loading models (first run downloads ~10 MB)...")
    det_model = YOLO("yolo11n.pt")
    pose_model = YOLO("yolo11n-pose.pt")
    chime, siren = build_sounds()

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera.")

    kinds = ("ears", "nose")
    baselines = {}                         # kind -> calibrated neutral value
    calib_samples = {k: [] for k in kinds}
    calib_until = time.time() + CALIBRATE_S
    pitch_hist = {k: deque(maxlen=5) for k in kinds}  # smooth the noisy signal

    distracted_since = None
    stage = 0                  # 0 = fine, 1 = chimed, 2 = siren
    on_break = False
    frame_i = 0
    phone, phone_boxes, head_down, window_hit = False, [], False, None
    pitch, used_kind, face_seen = None, None, False

    print("Phone and tab checks are live. Calibrating head pose: look at your screen normally...")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_i += 1
        now = time.time()

        # ---- inference (every N frames) ----
        if frame_i % INFER_EVERY_N_FRAMES == 0:
            phone, phone_boxes = detect_phone(det_model, frame)
            window_hit = active_window_distraction()
            metrics = head_pitch_metrics(pose_model, frame)
            face_seen = bool(metrics)
            for k, v in metrics.items():
                pitch_hist[k].append(v)

            # Calibrate every kind that got enough samples; keep trying for any that didn't.
            if len(baselines) < len(kinds):
                for k, v in metrics.items():
                    if k not in baselines:
                        calib_samples[k].append(v)
                if now >= calib_until:
                    for k in kinds:
                        if k not in baselines and len(calib_samples[k]) >= 3:
                            baselines[k] = float(np.median(calib_samples[k]))
                            print(f"Calibrated {k} baseline = {baselines[k]:.2f}")

            # Prefer the stronger ear signal; fall back to nose.
            pitch, used_kind = None, None
            for k in kinds:
                if k in baselines and k in metrics:
                    pitch, used_kind = float(np.median(pitch_hist[k])), k
                    break
            head_down = (
                pitch is not None
                and pitch < baselines[used_kind] - HEAD_DOWN_DELTA[used_kind]
            )

        # ---- decide ----
        # Head down alone = probably writing notes. Phone alone or phone + head down = busted.
        reasons = []
        if phone:
            reasons.append("phone+head down" if head_down else "phone")
        if window_hit:
            reasons.append(f"tab:{window_hit}")
        # Phone/tab checks work right away; calibration only affects the head-down signal.
        distracted = bool(reasons) and not on_break

        if distracted:
            if distracted_since is None:
                distracted_since = now
            elapsed = now - distracted_since
            if stage == 0 and elapsed >= DEBOUNCE_S:
                stage = 1
                chime.play()
                log_event("warning", ";".join(reasons))
            elif stage == 1 and elapsed >= DEBOUNCE_S + ESCALATE_S:
                stage = 2
                max_system_volume()
                siren.play(loops=-1)
                log_event("siren", ";".join(reasons))
                if SHAME_MODE:
                    save_shame(frame)
        else:
            if stage == 2:
                siren.stop()
            distracted_since = None
            stage = 0

        # ---- draw ----
        for (x1, y1, x2, y2) in phone_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, "PHONE", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if on_break:
            status, color = "ON BREAK", (200, 200, 200)
        elif stage == 2:
            status, color = "GET BACK TO WORK", (0, 0, 255)
        elif distracted:
            status, color = f"distracted {now - distracted_since:.1f}s", (0, 165, 255)
        else:
            status, color = "focused", (0, 200, 0)

        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        if not baselines:
            dbg = "head check: calibrating" + ("" if face_seen else " (no face seen - face the camera)")
        elif pitch is None:
            dbg = "head check: no face seen"
        else:
            dbg = (f"head[{used_kind}] pitch={pitch:.2f} "
                   f"base={baselines[used_kind]:.2f} down={head_down}")
        cv2.putText(frame, dbg, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if reasons:
            cv2.putText(frame, " | ".join(reasons), (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        cv2.putText(frame, "[b] break  [c] recalibrate  [q] quit", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Focus Guard", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            on_break = not on_break
            siren.stop()
            stage, distracted_since = 0, None
            log_event("break_start" if on_break else "break_end")
        if key == ord("c"):
            baselines = {}
            calib_samples = {k: [] for k in kinds}
            calib_until = time.time() + CALIBRATE_S
            print("Recalibrating...")

    siren.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

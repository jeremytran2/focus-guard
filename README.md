# Focus Guard

A Pomodoro timer that watches you through your laptop camera and sounds a very loud alarm when you pick up your phone during a focus round.

Everything runs locally. Camera frames are never stored or sent anywhere, except a "Hall of Shame" photo saved to your own disk when the siren goes off (you can turn this off).

## How it works

- **Timer:** Focus, Short Break and Long Break, with a long break every few focus rounds.
- **Phone detection:** a pretrained YOLO model (COCO "cell phone" class) checks the camera during focus rounds. No training needed.
- **Alarm:** a phone in view for 4 seconds plays a warning chime; 4 more seconds starts a looping siren that also turns up the system volume. Putting the phone away stops it. Breaks never trigger alarms.
- **Head pose:** a YOLO pose model notes whether you're looking down, so the log can say "phone + head down". Looking down at a notebook alone never triggers the alarm.
- **Report:** focused time, days studied, day streak and times caught over the last 7 days.

## Run it

Requires Python 3.10+ and a webcam. Tested on Windows.

```
pip install -r requirements.txt
python app.py
```

`app.py` opens the app in its own window. To use a browser instead, run `python server.py` and open http://127.0.0.1:8765.

The first run downloads the two YOLO models (about 12 MB).

## Files

| File | What it does |
|---|---|
| `app.py` | Opens the desktop window |
| `server.py` | Local web server (127.0.0.1 only): live status, camera stream, settings, report, hall of shame |
| `engine.py` | Timer, camera loop, phone and head-pose detection, alarm, SQLite history |
| `static/` | The interface (plain HTML, CSS and JS) |
| `focus_guard.py` | The original standalone script with an OpenCV window |

Your settings, history (`focus.db`) and Hall of Shame photos are created next to the code and are git-ignored. Set `FOCUS_GUARD_DATA_DIR` to keep them somewhere else.

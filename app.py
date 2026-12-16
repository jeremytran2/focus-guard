"""
app.py - open Focus Guard in its own desktop window.

Starts the local server (server.py) in a background thread, then shows the UI
in a native window via pywebview. Closing the window ends any running session.
If pywebview isn't available, it opens your default browser instead.

    python app.py
"""

import threading
import time
import urllib.request
import webbrowser

import uvicorn

from server import HOST, PORT, app, engine

URL = f"http://{HOST}:{PORT}/"


def run_server():
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


def wait_until_up(timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(URL + "api/status", timeout=1)
            return True
        except OSError:
            time.sleep(0.2)
    return False


def main():
    threading.Thread(target=run_server, daemon=True).start()
    if not wait_until_up():
        raise SystemExit(f"Server didn't start on {URL}. Is something else using port {PORT}?")

    try:
        import webview
    except ImportError:
        print(f"pywebview not installed - opening {URL} in your browser. Ctrl+C to quit.")
        webbrowser.open(URL)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    else:
        webview.create_window("Focus Guard", URL, width=720, height=900, min_size=(420, 600))
        webview.start()
    engine.shutdown()


if __name__ == "__main__":
    main()

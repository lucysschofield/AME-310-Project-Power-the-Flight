"""Start the local Streamlit app from Spyder and open it in a browser."""
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

PROJECT_DIR = Path(__file__).resolve().parent
APP_FILE = PROJECT_DIR / "app.py"


def _open_when_ready(url: str, process: subprocess.Popen, timeout_s: float = 60.0) -> None:
    """Wait for Streamlit's health endpoint, then open its browser tab."""
    health_url = url.rstrip("/") + "/_stcore/health"
    deadline = time.monotonic() + timeout_s

    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as response:
                if response.status == 200:
                    webbrowser.open_new_tab(url)
                    print(f"Power the Flight is ready: {url}")
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            if process.poll() is not None:
                time.sleep(0.5)
            else:
                time.sleep(0.5)

    print(f"Streamlit did not become ready within {timeout_s:.0f} seconds.")
    print(f"Check the Spyder console for errors, then try opening {url} manually.")


def start_streamlit(port: int = 8501) -> subprocess.Popen:
    """Launch Streamlit with Spyder's interpreter and open it when ready."""
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_FILE),
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(port),
        "--server.headless",
        "true",
    ]
    process = subprocess.Popen(command, cwd=str(PROJECT_DIR))
    url = f"http://localhost:{port}"
    print(f"Starting Power the Flight. A browser tab will open when it is ready: {url}")

    # Wait in a background thread so Spyder remains responsive during startup.
    threading.Thread(
        target=_open_when_ready,
        args=(url, process),
        daemon=True,
        name="streamlit-browser-opener",
    ).start()
    return process


if __name__ == "__main__":
    start_streamlit()

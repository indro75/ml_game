import socket
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

DOCS_DIR = Path(__file__).resolve().parent / "docs"

app = FastAPI(title="ml_game Mobile Server")
app.mount("/", StaticFiles(directory=str(DOCS_DIR), html=True), name="static")


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


if __name__ == "__main__":
    lan_ip = get_lan_ip()
    print(f"Open on PC:     http://localhost:8000")
    print(f"Open on Mobile: http://{lan_ip}:8000 (same Wi-Fi)")
    uvicorn.run(app, host="0.0.0.0", port=8000)

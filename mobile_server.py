import argparse
import shutil
import socket
import subprocess
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
CERT_PATH = BASE_DIR / ".ssl_cert.pem"
KEY_PATH = BASE_DIR / ".ssl_key.pem"

app = FastAPI(title="ml_game Mobile Server")
app.mount("/", StaticFiles(directory=str(DOCS_DIR), html=True), name="static")


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def ensure_self_signed_cert(lan_ip: str) -> tuple[str, str]:
    if CERT_PATH.exists() and KEY_PATH.exists():
        return str(CERT_PATH), str(KEY_PATH)

    openssl = shutil.which("openssl") or r"C:\Program Files\Git\usr\bin\openssl.exe"
    if not Path(openssl).exists():
        raise RuntimeError("OpenSSL not found to generate local HTTPS certificate.")

    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(KEY_PATH),
            "-out",
            str(CERT_PATH),
            "-days",
            "365",
            "-subj",
            f"/CN={lan_ip}",
        ],
        check=True,
    )
    return str(CERT_PATH), str(KEY_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve ml_game web app.")
    parser.add_argument("--https", action="store_true", help="Serve with self-signed HTTPS for mobile camera access over LAN.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    lan_ip = get_lan_ip()
    if args.https:
        certfile, keyfile = ensure_self_signed_cert(lan_ip)
        print(f"Open on PC:     https://localhost:{args.port}")
        print(f"Open on Mobile: https://{lan_ip}:{args.port} (accept browser cert warning)")
        uvicorn.run(app, host="0.0.0.0", port=args.port, ssl_certfile=certfile, ssl_keyfile=keyfile)
    else:
        print(f"Open on PC:     http://localhost:{args.port}")
        print(f"Open on Mobile: https://indro75.github.io/ml_game/ (or run with --https for LAN)")
        uvicorn.run(app, host="0.0.0.0", port=args.port)

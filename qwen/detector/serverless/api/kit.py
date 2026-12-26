"""Opt-in Vercel Python function for a single JPEG. No external inference."""
import hashlib
import hmac
import tempfile
import json
import os
from http.server import BaseHTTPRequestHandler
from io import BytesIO
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from runtime.decode import VIEWS

model_path = Path(__file__).resolve().parents[1] / "runtime" / "drum.onnx"
parts = sorted(model_path.parent.glob("drum.[0-9][0-9][0-9]"))
session = None
lock = Lock()


def weights():
    # Multipart deployments keep the source files outside the public directory.
    if model_path.is_file():
        return model_path
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as output:
        for part in parts:
            data = part.read_bytes()
            digest.update(data)
            output.write(data)
    if digest.hexdigest() != "48acd5a8e127302d3467dfdc5dc8640f945efb4e8fab57b441c571fd74eb21d5":
        Path(output.name).unlink()
        raise ValueError("Unexpected INT4 model")
    return Path(output.name)


def password():
    value = os.getenv("QWEN_PASSWORD", "")
    if (os.getenv("QWEN_ENABLED") == "1" and len(value) >= 16 and
            value.isascii() and (model_path.is_file() or len(parts) == 17)):
        return value
    return None


class handler(BaseHTTPRequestHandler):
    def reply(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200, {"ready": bool(password()), "model": "Qwen3-VL INT4"})

    def do_POST(self):
        global session
        secret = password()
        if not secret:
            return self.reply(503, {"error": "Qwen is disabled."})
        supplied = self.headers.get("x-studio-password", "")
        if not hmac.compare_digest(supplied.encode(), secret.encode()):
            return self.reply(403, {"error": "Check your Qwen app password."})
        params = parse_qs(urlsplit(self.path).query)
        view = params.get("view", ["unknown"])[0]
        size = self.headers.get("Content-Length", "")
        if (self.headers.get("Content-Type") != "image/jpeg" or
                not size.isascii() or not size.isdigit() or len(size) > 7 or
                not 0 < int(size) <= 2_000_000 or view not in VIEWS):
            return self.reply(400, {"error": "Expected one small JPEG and a valid view."})
        if not lock.acquire(blocking=False):
            return self.reply(429, {"error": "Qwen is busy. Try the local model."})
        try:
            from PIL import Image
            try:
                with Image.open(BytesIO(self.rfile.read(int(size))), formats=["JPEG"]) as src:
                    if max(src.size) > 1920:
                        raise ValueError()
                    image = src.convert("RGB")
            except (OSError, ValueError, Image.DecompressionBombError):
                return self.reply(400, {"error": "Invalid JPEG or frame dimensions."})
            from runtime.inference import load, predict
            if session is None:
                path = weights()
                try:
                    session = load(path)
                finally:
                    if path != model_path:
                        path.unlink()
            result = predict(session, image, view, params.get("lefty") == ["1"],
                             params.get("mirror") == ["1"])
        finally:
            lock.release()
        self.reply(200, result)

"""Loopback test. Supply a real kit JPEG to exercise the model too."""
import http.client
import json
import os
from pathlib import Path
import sys
import threading
from http.server import HTTPServer
from unittest.mock import patch

from api.kit import handler


def main(image=None):
    secret = "only-for-an-offline-test"
    with HTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def request(method, code, data=None, token=secret):
            conn = http.client.HTTPConnection(*server.server_address, timeout=30)
            conn.request(method, "/api/kit?view=rear", data,
                         {"x-studio-password":token, "Content-Type":"image/jpeg"})
            response = conn.getresponse()
            result = json.load(response)
            assert response.status == code, (response.status, result)
            conn.close()
            return result

        with patch.dict(os.environ, QWEN_ENABLED="0", QWEN_PASSWORD=secret):
            assert not request("GET", 200)["ready"]
            request("POST", 503, b"invalid")
            with patch("api.kit.model_path", Path(__file__)):
                os.environ["QWEN_ENABLED"] = "1"
                assert request("GET", 200)["ready"]
                request("POST", 403, b"invalid", token="wrong")
                request("POST", 400, b"invalid")
            if image:
                result = request("POST", 200, Path(image).read_bytes())
                assert result and all(len(d["box"]) == 4 for d in result)
                print([d["name"] for d in result])
        server.shutdown()


if __name__ == "__main__":
    main(*sys.argv[1:])

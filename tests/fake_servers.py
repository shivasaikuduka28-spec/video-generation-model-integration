"""Stand-ins for fal.ai and Instagram, so the whole pipeline can be tested free and offline."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


class Fake:
    def __init__(self):
        self.calls, self.files, self.polls = [], {}, {}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                fake.handle(self, "GET", b"")

            def do_POST(self):
                fake.handle(self, "POST", self.rfile.read(int(self.headers.get("Content-Length") or 0)))

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def handle(self, h, method, body):
        u = urlparse(h.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        parts = u.path.strip("/").split("/")
        self.calls.append({"method": method, "path": u.path, "query": q, "body": body,
                           "auth": h.headers.get("Authorization"), "headers": dict(h.headers)})
        if parts[0] == "files":
            if parts[1] == "busy" and self.polls.setdefault("busy", 2):  # "slow down", twice
                self.polls["busy"] -= 1
                return h.send(429, {"error": "Too Many Requests"})
            if parts[1] not in self.files and parts[1] != "busy":
                return h.send(404, {"error": "Not Found"})
            return h.send(200, self.files.get(parts[1], b"done"), "application/octet-stream")
        if parts[0] == "ig" or parts[0] == "v25.0" or parts[0] == "upload":
            return self.instagram(h, method, parts, q, body)
        return self.fal(h, method, parts, body)

    # ------------------------------------------------------------------ fal
    def fal(self, h, method, parts, body):
        if method == "POST":
            model = "/".join(parts)
            if h.headers.get("Authorization") != "Key test-key":
                return h.send(401, {"detail": "Invalid key"})
            if model == "test/no-credit":
                return h.send(403, {"detail": "User is locked. Reason: Exhausted balance."})
            if model == "test/bad-input":
                return h.send(422, {"detail": [{"loc": ["body", "audio_url"], "msg": "audio too long"}]})
            name = model.replace("/", "-")
            return h.send(200, {"request_id": name, "status_url": f"{self.url}/jobs/{name}/status",
                                "response_url": f"{self.url}/jobs/{name}"})
        name = parts[1]
        if parts[-1] == "status":
            n = self.polls[name] = self.polls.get(name, 0) + 1
            if name == "test-flaky" and n == 1:
                return h.connection.close()       # the connection drops
            if name == "test-flaky" and n == 2:
                return h.send(503, {"detail": "try later"})
            if n < 2:
                return h.send(200, {"status": "IN_QUEUE", "queue_position": 0})
            if name == "test-fails":
                return h.send(200, {"status": "COMPLETED", "error": "No face detected", "logs": []})
            return h.send(200, {"status": "COMPLETED", "logs": []})
        kind = "audio" if "voice" in name else "video"
        return h.send(200, {kind: {"url": f"{self.url}/files/{kind}"}})

    # ------------------------------------------------------------ instagram
    def instagram(self, h, method, parts, q, body):
        if parts[-1] == "me":
            return h.send(200, {"user_id": "42", "username": "tester"})
        if parts[-1] == "media":
            return h.send(200, {"id": "c1", "uri": f"{self.url}/upload/c1"})
        if parts[0] == "upload":
            return h.send(200, {"success": True})
        if parts[-1] == "media_publish":
            return h.send(200, {"id": "m1"})
        return h.send(200, {"status_code": "FINISHED"})

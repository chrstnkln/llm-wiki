"""Local HTTP interface and streamed retrieval / compilation events."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .agent import EXAMPLES, MAX_CALLS, query
from .compiler import SAMPLE, compile_document
from .model import MISSING_KEY
from .wiki import Wiki

WEB = Path(__file__).with_name("web")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


def handler_for(workspace, model):
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, content_type, content):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(content)

        def json(self, result, status=200):
            self.send_bytes(status, "application/json; charset=utf-8",
                            json.dumps(result, ensure_ascii=False).encode())

        def do_GET(self):
            path = urlsplit(self.path)
            if path.path in STATIC:
                filename, content_type = STATIC[path.path]
                return self.send_bytes(200, content_type, (WEB / filename).read_bytes())
            revision, data = workspace.read()
            wiki = Wiki(data)
            if path.path == "/api/state":
                return self.json({
                    "pages": len(wiki.pages), "sources": len(wiki.sources),
                    "links": sum(len(page["links"]) for page in wiki.pages.values()) // 2,
                    "issues": len(data["issues"]), "revision": revision, "budget": MAX_CALLS,
                    "model": model.name if model else None, "examples": EXAMPLES, "sample": SAMPLE,
                    "categories": sorted({page["kind"] for page in wiki.pages.values()}),
                })
            if path.path == "/api/pages":
                q = parse_qs(path.query).get("q", [""])[0].strip()[:250]
                return self.json(wiki.search(q, limit=len(wiki.pages)) if q else wiki.catalog())
            if path.path.startswith("/api/pages/"):
                key = unquote(path.path.removeprefix("/api/pages/"))
                if key not in wiki.pages:
                    return self.json({"error": "Page not found."}, 404)
                return self.json({**wiki.read([key])[0], "markdown": wiki.markdown(key)})
            if path.path == "/api/errors":
                issues = [
                    {**{field: value for field, value in issue.items() if field != "candidate"},
                     "page_exists": issue["page"] in wiki.pages}
                    for issue in data["issues"].values()
                ]
                return self.json(sorted(issues, key=lambda issue: issue["updated"], reverse=True))
            return self.json({"error": "Route not found."}, 404)

        def do_POST(self):
            if self.path not in {"/api/query", "/api/compile"}:
                return self.json({"error": "Route not found."}, 404)
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if host.split(":", 1)[0].lower() not in {"localhost", "127.0.0.1"} or (
                origin is not None and origin.lower() != f"http://{host.lower()}"
            ):
                return self.json({"error": "Open the app on localhost to run requests."}, 403)
            if model is None:
                return self.json({"error": MISSING_KEY}, 503)
            try:
                if self.headers.get_content_type() != "application/json":
                    return self.json({"error": "Expected JSON."}, 415)
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 110_000:
                    return self.json({"error": "Request size is outside the allowed range."}, 413)
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object.")
                if "mode" in body:
                    raise ValueError("Remove the mode field. Requests use OpenAI.")
                if self.path == "/api/query":
                    question = body.get("question")
                    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 500:
                        raise ValueError("Enter a question between 1 and 500 characters.")
                    _, data = workspace.read()
                    stream = query(Wiki(data), question.strip(), model)
                else:
                    stream = compile_document(workspace, body.get("title"), body.get("text"), model)
            except ValueError as exc:
                return self.json({"error": str(exc)}, 400)
            self.stream(stream)

        def stream(self, events):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                try:
                    for event in events:
                        self.event(event)
                except (ValueError, RuntimeError) as exc:
                    self.event({"type": "error", "error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                return

        def event(self, event):
            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()

    return Handler


def serve(workspace, model, port):
    with ThreadingHTTPServer(("127.0.0.1", port), handler_for(workspace, model)) as server:
        print(f"LLM Wiki listening at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

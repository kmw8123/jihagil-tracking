"""Serve a read-only benchmark viewer at a loopback URL."""
import argparse
from functools import lru_cache
import gzip
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit
import webbrowser


HERE = Path(__file__).resolve().parent
SITES = ("gangnam", "ddp", "wangsimni")
STATIC = {
    "/": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/scene.js": ("scene.js", "text/javascript"),
    "/vendor/three.min.js": ("vendor/three.min.js", "text/javascript"),
    "/vendor/THREE-LICENSE.txt": ("vendor/THREE-LICENSE.txt", "text/plain"),
}
JSON = "application/json"


def encode(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


class Resources:
    """Construct once per server. Never accept filesystem paths from HTTP requests."""
    def __init__(self, site, run, data=None, api=None, facilities=None):
        self.facilities = facilities
        self.site, self.run = site, run
        self.data = data or (HERE.parent / "benchmarks" / "stations")
        if api is None:
            from benchmark import replay as api
        self.api = api
        self._routes = lru_cache(3)(self.get_routes)
        self._scene = lru_cache(8)(self.get_scene)
        self.lock = threading.Lock()

    def get_routes(self, site):
        available = None
        if self.run is not None:
            entries = self.api.predictions(site, str(self.run))[0]
            available = {(item[0], int(item[1])) for item in entries}
        result = []
        for index, route in enumerate(self.api.routes(site)):
            reps = [i for i in range(route["repeats"])
                    if available is None or (route["id"], i) in available]
            if reps:
                result.append(dict(route, route_index=index, available=reps))
        if not result:
            raise ValueError("No matching walks")
        return result

    def get_scene(self, site, i, rep):
        return encode(self.api.scene(site, i, rep, run=self.run))

    def request(self, url):
        u = urlsplit(url)
        if u.netloc or u.scheme:
            raise ValueError("relative URLs only")
        if u.path in STATIC:
            file, mime = STATIC[u.path]
            return (HERE / file).read_bytes(), mime
        if u.path == "/api/config":
            selectable = [s for s in SITES if self.run is None or (self.run / (s + ".npz")).is_file()]
            if not selectable:
                raise ValueError("No station predictions")
            return encode({"site": self.site if self.site in selectable else selectable[0],
                           "custom": bool(self.run), "sites": selectable}), JSON
        if u.path not in ("/api/map", "/api/routes", "/api/scene"):
            raise FileNotFoundError
        args = parse_qs(u.query, max_num_fields=3, strict_parsing=True)
        site = args.get("site", [None])[0]
        if site not in SITES:
            raise ValueError("station")
        if u.path == "/api/map":
            folder = self.data / site
            m = json.loads(gzip.decompress((folder / "map.json.gz").read_bytes()))
            if self.facilities:
                m["links"] = self.facilities(site)[0].tolist()
            edges = folder / "outline.json"
            m["outline"] = json.loads(edges.read_text(encoding="utf8")) if edges.exists() else {}
            return encode(m), JSON
        with self.lock:
            rows = self._routes(site)
            if u.path == "/api/routes":
                return encode(rows), JSON
            i, rep = (int(args.get(key, ["-1"])[0]) for key in ("route", "rep"))
            if not any(i == r["route_index"] and rep in r["available"] for r in rows):
                raise ValueError("run index")
            return self._scene(site, i, rep), JSON


class Request(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        pass

    def do_GET(self):
        port = self.server.server_port
        host = self.headers.get("Host", "")
        if (host not in (f"127.0.0.1:{port}", f"localhost:{port}") or
                self.headers.get("Sec-Fetch-Site") == "cross-site"):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        try:
            body, mime = self.server.resources.request(self.path)
        except FileNotFoundError:
            self.send_error(404, "Resource unavailable. Check the station benchmark files.")
            return
        except ValueError as e:
            print("Invalid query or input:", e, flush=True)
            self.send_error(400, "Invalid request or benchmark input")
            return
        except Exception as e:
            print("Replay failed:", e, flush=True)
            self.send_error(500, "Cannot replay this walk")
            return
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; img-src 'self' data:")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--site", choices=SITES, default="gangnam")
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--run", type=Path, help="Directory of alternative predictions")
    cli.add_argument("--open", action="store_true", help="Open a browser window")
    opt = cli.parse_args()
    if not 0 <= opt.port <= 65535:
        cli.error("invalid port")
    if opt.run and not opt.run.is_dir():
        cli.error("--run must point to an experiment directory")
    with ThreadingHTTPServer(("127.0.0.1", opt.port), Request) as http:
        from benchmark.export import facilities
        http.resources = Resources(opt.site, opt.run, facilities=facilities)
        address = f"http://127.0.0.1:{http.server_port}/"
        print(f"Jihagil viewer   {address}   (Ctrl+C to exit)", flush=True)
        if opt.open:
            webbrowser.open(address)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

"""DirectMe online viewer. Only the viewer and published snapshots are served."""
import asyncio
import gzip
import json
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from directme.mapping.analysis import replay_frames
from directme.mapping.stream import map_stream

HERE = Path(__file__).parent
SAMPLE = Path("tmp/online_replay_geom_v1")


class Feed:
    def __init__(self, mode):
        self.mode = mode
        self.segment = 0
        self.samples = []
        self.frames = []
        self.questions = None
        self.dataset = None
        self.intervals = []
        self.commits = []
        self.start = 0
        self.lock = threading.Lock()
        self.status = "Starting"

    def publish(self, data, commit=None):
        if data.get("segment", 0) != self.segment:
            self.samples.clear()
            self.segment = data["segment"]
        if data.get("points"):
            from .floor import estimate_floor
            step = max(1, len(data["points"]) // 600)
            self.samples = (self.samples + data["points"][::step])[-6000:]
            data["floor"] = estimate_floor(self.samples, data.get("path"))
        interval = self.dataset.interval(commit) if self.dataset else None
        body = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        with self.lock:
            self.frames.append(body)
            self.commits.append(commit)
            self.intervals.append(interval)
            if len(self.frames) > 120:
                self.frames.pop(0)
                self.commits.pop(0)
                self.intervals.pop(0)
                self.start += 1
        self.status = "Streaming"

    def run(self, args):
        try:
            if self.mode == "Replay":
                for data in replay_frames(args.replay_root):
                    self.publish(data)
                self.status = "Ready"
            else:
                with tempfile.TemporaryDirectory(prefix="directme-online-") as folder:
                    asyncio.run(map_stream(args, self, Path(folder)))
                if not self.status.startswith(("Error", "Rejected")):
                    self.status = "Finished" if self.frames else "No accepted frames"
        except Exception as exc:
            traceback.print_exc()
            self.status = f"Error: {exc}"


def handler(default, library=None):
    class Viewer(BaseHTTPRequestHandler):
        def target(self):
            from urllib.parse import parse_qs, urlsplit
            url = urlsplit(self.path)
            key = parse_qs(url.query).get("clip", [""])[0]
            return url.path, (library.get(key) if library and key else default)

        def do_POST(self):
            path, feed = self.target()
            if path not in ("/ask", "/load") or not feed or not feed.questions:
                self.send_error(404)
                return
            origin = self.headers.get("Origin")
            if (self.headers.get_content_type() != "application/json" or
                    (origin and origin != "http://" + self.headers.get("Host", "")) or
                    self.headers.get("Host", "").split(":")[0] not in {"localhost", "127.0.0.1"}):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8192:
                    raise ValueError
                req = json.loads(self.rfile.read(size))
                qid = req.get("qid")
                if path == "/load":
                    if not library or qid not in library.datasets:
                        raise ValueError
                    try:
                        library.load(qid)
                    except BlockingIOError:
                        self.send_error(409, "Mapping busy")
                        return
                    except FileNotFoundError:
                        self.send_error(422, "Missing source frames")
                        return
                    except RuntimeError:
                        self.send_error(503, "Mapping failed")
                        return
                    self.send_response(204)
                    self.end_headers()
                    return
                if type(req["commit"]) is not int:
                    raise ValueError
                with feed.lock:
                    if qid is not None:
                        if not feed.dataset or not any(
                            item["qid"] == qid and item["commit"] == req["commit"]
                            for item in feed.dataset.available(feed.intervals, feed.start)
                        ):
                            raise ValueError
                        question = feed.dataset.question(qid)
                    else:
                        question = req["question"].strip()
                        if not 0 < len(question) <= 500:
                            raise ValueError
                    i = req["commit"] - feed.start
                    if not 0 <= i < len(feed.commits):
                        raise ValueError
                    packed = feed.commits[i]
            except (ValueError, KeyError, TypeError, AttributeError):
                self.send_error(400, "Invalid question or expired snapshot")
                return
            try:
                options = feed.dataset.rows[qid]["options"] if qid is not None else None
                result = feed.questions.answer(packed, question, options)
                if qid is not None:
                    result["reference"] = feed.dataset.rows[qid]["answer_label"]
                body = json.dumps(result).encode()
            except Exception:
                traceback.print_exc()
                self.send_error(500, "Inference failed")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path, feed = self.target()
            if path in ("/", "/app.js", "/style.css"):
                file = HERE / ("index.html" if path == "/" else path[1:])
                body = file.read_bytes()
                mime = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}[file.suffix]
            elif path == "/catalog" and library:
                body = library.catalog
                mime = "application/json"
            elif not feed:
                self.send_error(410)
                return
            elif path == "/state":
                with feed.lock:
                    body = json.dumps(dict(mode=feed.mode, library=bool(library), qa=bool(feed.questions), start=feed.start,
                                           count=feed.start + len(feed.frames),
                                           dataset=feed.dataset.available(feed.intervals, feed.start) if feed.dataset else [],
                                           status=feed.status)).encode()
                mime = "application/json"
            elif path.startswith("/frame/") and path[7:].isdecimal() and len(path) < 18:
                with feed.lock:
                    index = int(path[7:]) - feed.start
                    body = feed.frames[index] if 0 <= index < len(feed.frames) else None
                if body is None:
                    self.send_error(404)
                    return
                mime = "application/json"
            else:
                self.send_error(404)
                return
            compress = len(body) > 2048 and "gzip" in self.headers.get("Accept-Encoding", "")
            if compress:
                body = gzip.compress(body, compresslevel=2)
            self.send_response(200)
            if compress:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Viewer


def main():
    from examples.run_real_pipeline import build_parser

    parser = build_parser()
    parser.description = "DirectMe online viewer. No input selects the recorded SCAL3R demo."
    parser.add_argument("--replay-root", type=Path, default=SAMPLE)
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--watch", action="store_true", help="Follow an append-only image directory")
    parser.add_argument("--chunk-size", type=int, default=1, help="New frames per commit (1 enables live seam recovery)")
    parser.add_argument("--seam-pnp", choices=("off", "gated", "always"),
                        help="Refine consecutive overlapping live chunks before graph fusion")
    parser.add_argument("--qwen", metavar="MODEL_PATH", help="Enable local Qwen3-VL for live commits")
    parser.add_argument("--qa-file", type=Path, help="UCS-Bench MCQ JSON matching the 1 fps source video")
    parser.add_argument("--library", type=Path, help="SpatialMemory root for on-demand UCS-Bench clips")
    args = parser.parse_args()
    if args.library and (not args.qa_file or args.watch):
        parser.error("--library requires an initial --qa-file and a finite input")
    if args.qa_file and (not args.qwen or args.fps != 1):
        parser.error("--qa-file requires --qwen and --fps 1")
    if args.qwen and not args.frames:
        parser.error("--qwen requires --frames")
    if args.chunk_size < 1 or args.fps <= 0 or (args.watch and not args.frames) or (args.frames and args.toy):
        parser.error("Use positive chunk size/fps, --watch with --frames, and only one source")
    feed = Feed("Synthetic" if args.toy else "Live" if args.frames else "Replay")
    if args.qa_file:
        from .dataset import Dataset
        feed.dataset = Dataset(args.qa_file, args.chunk_size)
    if args.qwen:
        from .questions import Questions
        feed.questions = Questions(args.qwen)
    library = None
    if args.library:
        from .library import Library
        library = Library(args, feed.questions, Feed)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(feed, library)) as server:
        threading.Thread(target=feed.run, args=(args,), daemon=True).start()
        print(f"DirectMe {feed.mode} http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

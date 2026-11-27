"""复核查看器（docs/training.md §16.3）：Python 标准库的 HTTP 服务与一个不加载外部资源的页面
（review_viewer.html），训练机可以离线使用。

只监听 127.0.0.1；在 scripts/train.sh 的容器中由它把端口映射到宿主的 127.0.0.1（容器内监听
DSF_REVIEW_HOST）。同一复核集同时只允许一个查看器（锁文件随进程退出释放）。每次决定立即原子写入
decisions.json，关闭页面不丢失；图片与标注只提供复核集中的那些，以及它们在同一采集组中的前后帧。

接口：
  GET  /                      页面
  GET  /api/review            复核项、决定、类别、来源的属性文件、是否盲审
  GET  /api/image/<n>         第 n 张图片（review.json 的 images 顺序）
  GET  /api/annotation/<n>    第 n 张图片当前的标注形状（画出其他框作为上下文）
  GET  /api/neighbors/<n>     第 n 张图片的前一帧与后一帧（同一来源、同一采集组，按文件名排序）及其标注
  GET  /api/frame/<n>/<side>  前一帧（previous）或后一帧（next）的图像
  POST /api/decision          {"id", "decision": {...} 或 null}：记下或撤销一项的决定
  POST /api/added             {"image": 键, "shape": {...}} 画一个新框，或 {"remove": id} 删去还没写回的
"""

from __future__ import annotations

import fcntl
import json
import mimetypes
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import labeling, paths, review, review_items, sources, spec as specs, xanylabeling
from .errors import TrainError

PORT = 8765
HOST_ENV = "DSF_REVIEW_HOST"
LOCK = ".viewer.lock"
PAGE = Path(__file__).with_name("review_viewer.html")


class Viewer:
    """一个复核集的查看器状态；HTTP 处理器只做解析与转发。"""

    def __init__(self, repo: Path, root: Path, name: str, blind: bool):
        self.root, self.name, self.blind = root, name, blind
        self.target = review.directory(root, name)
        record = review._record(self.target)
        if not review_items.is_items(record):
            raise TrainError(f"review {name} is an X-AnyLabeling folder; open {self.target} in X-AnyLabeling")
        self.record = record
        model = specs.load(repo, record["model"])
        # 标注框的类别：检测模型是它自己的类别，二级分类是父模型的类别（它的标注框是父类别框）。
        detector = model if model["task"] == "detect" else specs.load(repo, model["cascade"]["parent"])
        self.classes = detector["classes"]
        self.keys = list(record["images"])
        self.attributes = {}
        for source in sorted({info["source"] for info in record["images"].values()}):
            path = paths.source_dir(root, source) / f"{detector['id']}{labeling.ATTRIBUTES_SUFFIX}"
            found = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            self.attributes[source] = {label: values for label, values in found.items() if label != labeling.WIDGETS}
        self.lock = threading.Lock()
        self.lock_file = None
        self.frames: dict[str, tuple[dict[str, str], dict[str, list[str]]]] = {}  # 来源 → (图片 → 采集组, 采集组 → 图片)

    def acquire(self) -> None:
        """同一复核集只允许一个查看器：两个页面同时写决定会互相覆盖。"""
        self.lock_file = (self.target / LOCK).open("w")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock_file.close()
            raise TrainError(f"review {self.name} is open in another viewer already") from None

    def state(self) -> dict:
        _, decisions = review_items.load(self.target)
        return {"name": self.name, "model": self.record["model"], "run": self.record["run"],
                "task": self.record["task"], "attribute": self.record.get("attribute"), "blind": self.blind,
                "by": self.record.get("by"),
                "classes": self.classes, "attributes": self.attributes,
                "images": [{**self.record["images"][key], "key": key} for key in self.keys],
                "items": self.record["items"], "decisions": decisions["decisions"], "applied": decisions["applied"],
                "added": decisions["added"]}

    def image_path(self, index: int) -> Path:
        info = self.record["images"][self.keys[index]]
        return paths.source_dir(self.root, info["source"]) / info["image"]

    def annotation(self, index: int) -> dict:
        return self._shapes(self.image_path(index))

    def neighbor_path(self, index: int, side: str) -> Path | None:
        """前一帧或后一帧：同一来源、同一采集组中按文件名排序相邻的图片（视频抽帧按时间命名），不限于复核集中的。"""
        if side not in ("previous", "next"):
            raise LookupError(side)
        info = self.record["images"][self.keys[index]]
        source = info["source"]
        if source not in self.frames:
            images = sources.read_record(paths.source_dir(self.root, source))["images"]
            group_of = {name: str(entry.get("group") or "") for name, entry in images.items()}
            members: dict[str, list[str]] = {}
            for name in sorted(images):
                members.setdefault(group_of[name], []).append(name)
            self.frames[source] = (group_of, members)
        group_of, members = self.frames[source]
        if info["image"] not in group_of:
            return None
        names = members[group_of[info["image"]]]
        at = names.index(info["image"]) + (-1 if side == "previous" else 1)
        return paths.source_dir(self.root, source) / names[at] if 0 <= at < len(names) else None

    def neighbors(self, index: int) -> dict:
        found = {}
        source = self.record["images"][self.keys[index]]["source"]
        for side in ("previous", "next"):
            path = self.neighbor_path(index, side)
            key = f"{source}/{path.name}" if path else None
            found[side] = None if path is None else {
                "image": path.name, "review_index": self.keys.index(key) if key in self.record["images"] else None,
                **self._shapes(path)}
        return found

    def _shapes(self, image: Path) -> dict:
        path = xanylabeling.annotation_path(image)
        if not path.is_file():
            return {"shapes": []}
        found = xanylabeling.read(path)
        shapes = []
        for shape in found.shapes:
            if shape.shape_type == "rectangle" and len(shape.points) >= 2:
                xs, ys = [p[0] for p in shape.points], [p[1] for p in shape.points]
                shapes.append({"label": shape.label, "box": [min(xs), min(ys), max(xs), max(ys)],
                               "attributes": shape.attributes, "difficult": shape.difficult})
        return {"shapes": shapes}

    def add(self, body: dict) -> dict:
        with self.lock:
            decisions = review_items.add_shape(self.target, str(body.get("image")), body.get("shape"), self.classes,
                                               remove=body.get("remove"))
        return {"added": decisions["added"]}

    def decide(self, body: dict) -> dict:
        with self.lock:
            decisions = review_items.decide(self.target, str(body.get("id")), body.get("decision"), self.classes)
        return {"decisions": decisions["decisions"], "applied": decisions["applied"]}


def make_server(repo: Path, root: Path, name: str, port: int, blind: bool = False,
                host: str | None = None) -> tuple[ThreadingHTTPServer, Viewer]:
    viewer = Viewer(repo, root, name, blind)
    viewer.acquire()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # 每张图片一行日志只会淹没终端
            pass

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            try:
                if path == "/":
                    self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif path == "/api/review":
                    self._json(HTTPStatus.OK, viewer.state())
                elif path.startswith("/api/image/"):
                    image = viewer.image_path(self._index(path))
                    self._send(HTTPStatus.OK, image.read_bytes(),
                               mimetypes.guess_type(image.name)[0] or "application/octet-stream",
                               cache=True)
                elif path.startswith("/api/annotation/"):
                    self._json(HTTPStatus.OK, viewer.annotation(self._index(path)))
                elif path.startswith("/api/neighbors/"):
                    self._json(HTTPStatus.OK, viewer.neighbors(self._index(path)))
                elif path.startswith("/api/frame/"):
                    _, _, _, number, side = path.split("/")
                    image = viewer.neighbor_path(self._index(f"/{number}"), side)
                    if image is None:
                        raise LookupError(side)
                    self._send(HTTPStatus.OK, image.read_bytes(),
                               mimetypes.guess_type(image.name)[0] or "application/octet-stream", cache=True)
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": f"no such page {path}"})
            except (LookupError, ValueError):
                self._json(HTTPStatus.NOT_FOUND, {"error": f"no such image {path}"})
            except (TrainError, OSError) as error:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})

        def do_POST(self):
            if self.path not in ("/api/decision", "/api/added"):
                self._json(HTTPStatus.NOT_FOUND, {"error": f"no such action {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("the body must be an object")
                self._json(HTTPStatus.OK, viewer.decide(body) if self.path == "/api/decision" else viewer.add(body))
            except (ValueError, TrainError) as error:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})

        def _index(self, path: str) -> int:
            index = int(path.rsplit("/", 1)[1])
            if not 0 <= index < len(viewer.keys):
                raise IndexError(index)
            return index

        def _json(self, status, document) -> None:
            self._send(status, json.dumps(document, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _send(self, status, body: bytes, content_type: str, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((host or os.environ.get(HOST_ENV) or "127.0.0.1", port), Handler)
    return server, viewer


def serve(repo: Path, root: Path, name: str, port: int, blind: bool = False) -> None:
    server, viewer = make_server(repo, root, name, port, blind)
    record, decisions = review_items.load(viewer.target)
    print(f"review {name}: {review_items.progress(record, decisions)}")
    print(f"  open http://127.0.0.1:{port}/ (on a remote machine: ssh -L {port}:127.0.0.1:{port} <machine>)")
    print(f"  decisions are saved as you go; Ctrl-C to stop, then: train review apply {name}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

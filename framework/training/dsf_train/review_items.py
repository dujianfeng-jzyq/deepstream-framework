"""按项决定的复核集（docs/training.md §16.2）：一项是一个框上模型与标注的不一致，人在查看器中逐项决定，
apply 按决定写回来源。

reviews/<名称>/
  review.json      复核项与创建时的状态，创建后不再改变
  decisions.json   查看器写入的决定与 apply 的结果

图片与标注都直接从来源读取，复核集不复制图像。写回时按图片核对来源标注的 sha256：只有本复核集写过的
改动是预期的（每次写回后记下新的摘要），别处的修改使这张图片的全部项成为冲突。标注框按创建时记录的
类别与框找到（位置只是提示）：同一张图片先写回的项可能删除或增加了形状，位置会变，内容不会——一个
标注框最多属于一项。
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import paths, xanylabeling
from .errors import TrainError
from .tasks import detect

SCHEMA = 2
TYPE = "items"
RECORD = "review.json"
DECISIONS = "decisions.json"
ACTIONS = ("keep", "accept", "delete", "edit", "defer")
CHANGES = ("accept", "delete", "edit")   # 改动标注的决定：它们的比例是标注噪声的估计


def is_items(record: dict) -> bool:
    return record.get("type") == TYPE


def create(target: Path, model: str, run: str, dataset_id: str, task: str, attribute: str | None,
           errors: list[dict], root: Path) -> tuple[int, int]:
    """为 errors（runs.errors 的条目，已按分数排序）在 target 建立复核集，返回 (项数, 跳过数)。
    标注框在标注中已经找不到的项（数据集准备之后标注被改过）跳过：它们要先重新准备、评估。"""
    images, items, skipped = {}, [], 0
    for entry in errors:
        key = f"{entry['source']}/{entry['image']}"
        image_path = paths.source_dir(root, entry["source"]) / entry["image"]
        annotation_path = xanylabeling.annotation_path(image_path)
        if key not in images:
            if not annotation_path.is_file():
                skipped += 1
                continue
            annotation = xanylabeling.read(annotation_path)
            images[key] = {"source": entry["source"], "image": entry["image"], "width": annotation.width,
                           "height": annotation.height, "sha256": paths.sha256(annotation_path),
                           "annotation": annotation}
        labeled = entry["labeled"]
        if labeled is not None:
            index = _find(images[key]["annotation"], labeled["label"], labeled["box"], None)
            if index is None:
                skipped += 1
                continue
            labeled = {**labeled, "shape": index,
                       "attributes": dict(images[key]["annotation"].shapes[index].attributes),
                       "difficult": images[key]["annotation"].shapes[index].difficult}
        items.append({"id": f"{len(items) + 1:05d}", **{k: v for k, v in entry.items() if k != "crop"},
                      "labeled": labeled})
    used = {f"{item['source']}/{item['image']}" for item in items}
    record = {"schema": SCHEMA, "type": TYPE, "model": model, "run": run, "dataset": dataset_id, "task": task,
              "attribute": attribute, "created_at": _now(),
              "images": {key: {k: v for k, v in info.items() if k != "annotation"}
                         for key, info in images.items() if key in used},
              "items": items}
    target.mkdir(parents=True)
    paths.write_json(target / RECORD, record)
    paths.write_json(target / DECISIONS, {"decisions": {}, "applied": {}, "sha256": {}})
    return len(items), skipped


def load(target: Path) -> tuple[dict, dict]:
    record = json.loads((target / RECORD).read_text(encoding="utf-8"))
    path = target / DECISIONS
    decisions = (json.loads(path.read_text(encoding="utf-8")) if path.is_file()
                 else {"decisions": {}, "applied": {}, "sha256": {}})
    return record, decisions


def unapplied(record: dict, decisions: dict) -> list[dict]:
    """有决定、还没有写回的项。"""
    return [item for item in record["items"]
            if item["id"] in decisions["decisions"] and item["id"] not in decisions["applied"]]


def decide(target: Path, item_id: str, decision: dict | None, classes: list[str]) -> dict:
    """记下一项的决定（None 撤销），校验后原子写入 decisions.json，返回写入后的决定表。"""
    record, decisions = load(target)
    item = next((i for i in record["items"] if i["id"] == item_id), None)
    if item is None:
        raise TrainError(f"no item {item_id!r} in this review")
    if item_id in decisions["applied"]:
        raise TrainError(f"item {item_id} is applied already; change it in the source")
    if decision is None:
        decisions["decisions"].pop(item_id, None)
    else:
        image = record["images"][f"{item['source']}/{item['image']}"]
        decisions["decisions"][item_id] = {**validate(item, decision, classes, image, record.get("attribute")),
                                           "at": _now()}
    paths.write_json(target / DECISIONS, decisions)
    return decisions


def validate(item: dict, decision: dict, classes: list[str], image: dict, attribute: str | None) -> dict:
    """查看器送来的决定 → 规范的决定；不合规时报错。"""
    if not isinstance(decision, dict) or decision.get("action") not in ACTIONS:
        raise TrainError(f"a decision needs an action, one of {', '.join(ACTIONS)}")
    action = decision["action"]
    result: dict = {"action": action}
    if action == "accept":
        candidate = decision.get("candidate", 0)
        if not item["predicted"] or not isinstance(candidate, int) or not 0 <= candidate < len(item["predicted"]):
            raise TrainError(f"item {item['id']} has no candidate {candidate!r} to accept")
        result["candidate"] = candidate
    elif action == "delete" and item["labeled"] is None:
        raise TrainError(f"item {item['id']} has no labeled box to delete")
    elif action == "edit":
        result["shape"] = _shape(decision.get("shape"), classes, image, attribute)
    if decision.get("hard"):
        if action in ("delete", "defer") or (action == "keep" and item["labeled"] is None):
            raise TrainError("hard marks the box that stays; this decision leaves none")
        result["hard"] = True
    for key in ("blind", "first"):  # 盲审：第一次的决定（显示预测之前），只记录
        if key in decision:
            result[key] = decision[key]
    return result


def _shape(shape, classes: list[str], image: dict, attribute: str | None) -> dict:
    if not isinstance(shape, dict):
        raise TrainError("an edit needs the shape")
    label, box, attributes = shape.get("label"), shape.get("box"), shape.get("attributes") or {}
    if label not in classes:
        raise TrainError(f"unknown class {label!r}")
    if (not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) for v in box)):
        raise TrainError("box must be [x1, y1, x2, y2]")
    x1, y1, x2, y2 = (round(min(max(float(v), 0.0), limit), 2)
                      for v, limit in zip(box, (image["width"], image["height"]) * 2))
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise TrainError("the box is smaller than one pixel")
    if not isinstance(attributes, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                   for k, v in attributes.items()):
        raise TrainError("attributes must map names to values")
    return {"label": label, "box": [x1, y1, x2, y2], "attributes": attributes,
            "difficult": bool(shape.get("difficult"))}


@dataclass
class Applied:
    images: list[str] = field(default_factory=list)        # 写回的图片
    items: int = 0                                         # 写回（含转交）的项
    conflicts: list[str] = field(default_factory=list)
    deferred: list[dict] = field(default_factory=list)     # 本次转交的项
    stats: dict = field(default_factory=dict)              # 类型 → {"kept", "changed"}，全部已写回的项


def apply(target: Path, root: Path) -> Applied:
    """按决定写回：一张图片的全部决定一起应用；来源标注不是预期的内容时这张图片的项全部冲突，两边都不动。"""
    record, decisions = load(target)
    result = Applied()
    by_image: dict[str, list[dict]] = {}
    for item in unapplied(record, decisions):
        by_image.setdefault(f"{item['source']}/{item['image']}", []).append(item)
    attribute = record.get("attribute")
    for key, items in by_image.items():
        info = record["images"][key]
        path = xanylabeling.annotation_path(paths.source_dir(root, info["source"]) / info["image"])
        expected = decisions["sha256"].get(key, info["sha256"])
        if not path.is_file() or paths.sha256(path) != expected:
            result.conflicts.append(key)
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        annotation = xanylabeling.read(path)
        changed, deferred, removed, added = False, [], [], []
        shapes = document.get("shapes") or []
        for item in items:
            decision = decisions["decisions"][item["id"]]
            action = decision["action"]
            if action == "defer":
                deferred.append(item)
                continue
            index = None
            if item["labeled"] is not None:
                index = _find(annotation, item["labeled"]["label"], item["labeled"]["box"], item["labeled"]["shape"])
                if index is None:
                    raise TrainError(f"{key}: the labeled box of item {item['id']} is gone although the annotation "
                                     "is as expected")
            raw = shapes[index] if index is not None else None
            if action == "keep":
                if decision.get("hard") and raw is not None and not raw.get("difficult"):
                    raw["difficult"] = True
                    changed = True
                continue
            if action == "delete":
                removed.append(index)
            elif action == "accept":
                candidate = item["predicted"][decision["candidate"]]
                if "value" in candidate:            # 二级分类与提议：填上取值（多头：这一项的属性）
                    raw.setdefault("attributes", {})[item.get("attribute") or attribute] = candidate["value"]
                elif raw is None:                   # 多检：增加这个框
                    raw = xanylabeling.new_shape(candidate["label"], detect.SHAPE,
                                                 xanylabeling.rectangle_points(candidate["box"]))
                    added.append(raw)
                else:
                    raw["label"] = candidate["label"]
                    raw["points"] = xanylabeling.rectangle_points(candidate["box"])
            else:  # edit
                shape = decision["shape"]
                if raw is None:
                    raw = xanylabeling.new_shape(shape["label"], detect.SHAPE, [])
                    added.append(raw)
                raw["label"] = shape["label"]
                raw["points"] = xanylabeling.rectangle_points(shape["box"])
                raw["attributes"] = shape["attributes"]
                raw["difficult"] = shape["difficult"]
            if decision.get("hard") and raw is not None:
                raw["difficult"] = True
            changed = True
        if removed or added or changed:
            document["shapes"] = [s for i, s in enumerate(shapes) if i not in set(removed)] + added
            paths.write_json(path, document)
            decisions["sha256"][key] = paths.sha256(path)
            result.images.append(key)
        now = _now()
        for item in items:
            decisions["applied"][item["id"]] = {"at": now,
                                               "result": "deferred" if item in deferred else "written"}
        result.items += len(items)
        result.deferred += deferred
    if result.items:
        paths.write_json(target / DECISIONS, decisions)
    result.stats = statistics(record, decisions)
    return result


def statistics(record: dict, decisions: dict) -> dict:
    """已写回的项按类型：保留标注（模型错了）与改动标注的数量；转交的不计。"""
    stats: dict[str, Counter] = {}
    for item in record["items"]:
        applied = decisions["applied"].get(item["id"])
        if not applied or applied["result"] != "written":
            continue
        action = decisions["decisions"][item["id"]]["action"]
        stats.setdefault(item["kind"], Counter())["changed" if action in CHANGES else "kept"] += 1
    return {kind: dict(counter) for kind, counter in stats.items()}


def progress(record: dict, decisions: dict) -> str:
    total = len(record["items"])
    decided = sum(item["id"] in decisions["decisions"] for item in record["items"])
    return f"{total} items, {decided} decided, {len(decisions['applied'])} applied"


def _find(annotation, label: str, box: list[float], hint: int | None) -> int | None:
    """标注中类别与框（按数据集的规则裁剪、取两位小数）都相同的矩形；hint 处相同时优先取它。"""
    def same(index: int) -> bool:
        shape = annotation.shapes[index]
        return (shape.shape_type == detect.SHAPE and shape.label == label
                and detect.rectangle(shape, annotation)[0] == [round(v, 2) for v in box])
    if hint is not None and hint < len(annotation.shapes) and same(hint):
        return hint
    return next((index for index in range(len(annotation.shapes)) if same(index)), None)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

"""按项决定的复核集（docs/training.md §16.2）：一项是一个框上模型与标注的不一致，或者外部复核者对一个框的
修改建议（§16.7），人在查看器中逐项决定，apply 按决定写回来源。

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

from . import labeling, paths, sources, xanylabeling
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


# 建议文件（§16.7）的 kind → 复核项的类型。
SUGGESTIONS = {"class": "suggest-class", "box": "suggest-box", "missing": "suggest-add", "delete": "suggest-delete",
               "attribute": "suggest-attribute"}
CONFIDENCE = {"high": 1.0, "medium": 0.5}


def suggest(target: Path, model: str, by: str, classes: list[str], suggestions: list[dict], root: Path,
            default_source: str | None) -> tuple[int, list[str]]:
    """外部复核者（人或视觉代理）对检测标注的修改建议 → 复核集，返回 (项数, 跳过的建议及原因)。
    suggestions 是建议文件的各行（已解析，带行号 "_line"）。建议指向的形状按下标找到，类别要与来源当前的标注
    相同，否则跳过：建议之后标注被改过。同一个形状的改类与改框合为一项；改属性每个属性一项（只改属性，与改类、
    改框可以共存）。对同一个形状自相矛盾的建议（删除又修改、两个不同的改法）跳过。"""
    skipped: list[str] = []
    images: dict[str, dict] = {}
    by_shape: dict[tuple[str, int], list[dict]] = {}
    added: list[tuple[str, dict]] = []

    def skip(entry: dict, reason: str) -> None:
        skipped.append(f"line {entry['_line']}: {reason}")

    for entry in suggestions:
        kind = entry.get("kind")
        if kind not in SUGGESTIONS:
            raise TrainError(f"line {entry['_line']}: kind must be one of {', '.join(SUGGESTIONS)}")
        source = entry.get("source") or default_source
        if not source:
            raise TrainError(f"line {entry['_line']}: no source (give --source or a source field)")
        key = _suggested_image(root, source, str(entry.get("image") or entry.get("file") or ""), images)
        if key is None:
            skip(entry, f"no image {entry.get('image') or entry.get('file')!r} with an annotation in source {source}")
            continue
        info = images[key]
        for field_ in ("to_label",) if kind == "class" else ("label",) if kind == "missing" else ():
            if entry.get(field_) not in classes:
                raise TrainError(f"line {entry['_line']}: {field_} {entry.get(field_)!r} is not a class of {model}")
        if kind == "box" and entry.get("to_label") is not None and entry["to_label"] not in classes:
            raise TrainError(f"line {entry['_line']}: to_label {entry['to_label']!r} is not a class of {model}")
        if kind in ("box", "missing"):
            entry = {**entry, "box": _suggested_box(entry, info)}
        if kind == "attribute" and not (isinstance(entry.get("attribute"), str) and entry["attribute"]
                                        and isinstance(entry.get("to"), str) and entry["to"]):
            raise TrainError(f"line {entry['_line']}: an attribute suggestion needs attribute and to")
        if kind == "missing":
            added.append((key, entry))
            continue
        index = entry.get("shape")
        shapes = info["annotation"].shapes
        if not isinstance(index, int) or not 0 <= index < len(shapes):
            skip(entry, f"{key} has no shape {index!r}")
        elif shapes[index].label != entry.get("label") or shapes[index].shape_type != detect.SHAPE:
            skip(entry, f"shape {index} of {key} is {shapes[index].label}, not {entry.get('label')!r}: the annotation "
                        "changed since the suggestion")
        elif not detect.rectangle(shapes[index], info["annotation"])[0]:
            skip(entry, f"shape {index} of {key} is not a valid rectangle")
        elif kind == "attribute" and (problem := _attribute_problem(root, source, model, entry)):
            raise TrainError(f"line {entry['_line']}: {problem}")
        else:
            by_shape.setdefault((key, index), []).append(entry)

    items = []
    for (key, index), entries in by_shape.items():
        found = _shape_suggestions(images[key], index, entries)
        for entry in entries:
            if entry not in [e for _, used in found for e in used]:
                skip(entry, f"changes nothing or contradicts another suggestion for shape {index} of {key}")
        items += [(key, item) for item, _ in found]
    for key, entry in added:
        candidate = {"label": entry["label"], "box": entry["box"], "score": _score(entry)}
        if isinstance(entry.get("attributes"), dict):
            candidate["attributes"] = {str(k): str(v) for k, v in entry["attributes"].items()}
        items.append((key, {"kind": SUGGESTIONS["missing"], "labeled": None, "predicted": [candidate],
                            **_details([entry])}))
    # 同一张图片、同一组（例如拆框的改框与加框）的项相邻，便于连着看。
    items.sort(key=lambda pair: (pair[0], pair[1].get("group") or "", pair[1]["_line"]))
    record_items = []
    for key, item in items:
        info = images[key]
        record_items.append({"id": f"{len(record_items) + 1:05d}", "source": info["source"], "image": info["image"],
                             "split": "-", **{k: v for k, v in item.items() if k != "_line"}})
    if not record_items:
        return 0, skipped
    used = {f"{item['source']}/{item['image']}" for item in record_items}
    record = {"schema": SCHEMA, "type": TYPE, "model": model, "run": None, "by": by, "dataset": None,
              "task": "detect", "attribute": None, "created_at": _now(),
              "images": {key: {k: v for k, v in info.items() if k != "annotation"}
                         for key, info in images.items() if key in used},
              "items": record_items}
    target.mkdir(parents=True)
    paths.write_json(target / RECORD, record)
    paths.write_json(target / DECISIONS, {"decisions": {}, "applied": {}, "sha256": {}})
    return len(record_items), skipped


def _suggested_image(root: Path, source: str, name: str, images: dict) -> str | None:
    """建议中的图片名（图像名或标注名）→ images 的键；第一次遇到时读入标注。"""
    directory = paths.source_dir(root, source)
    stem = Path(name).stem if name.endswith(".json") else None
    for image in images.values():
        if image["source"] == source and (image["image"] == name or Path(image["image"]).stem == stem):
            return f"{source}/{image['image']}"
    found = [n for n in sources.read_record(directory)["images"] if n == name or Path(n).stem == stem]
    if len(found) != 1:
        return None
    path = xanylabeling.annotation_path(directory / found[0])
    if not path.is_file():
        return None
    annotation = xanylabeling.read(path)
    key = f"{source}/{found[0]}"
    images[key] = {"source": source, "image": found[0], "width": annotation.width, "height": annotation.height,
                   "sha256": paths.sha256(path), "annotation": annotation}
    return key


def _suggested_box(entry: dict, image: dict) -> list[float]:
    box = entry.get("box")
    if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) for v in box):
        raise TrainError(f"line {entry['_line']}: box must be [x1, y1, x2, y2]")
    x1, y1, x2, y2 = (round(min(max(float(v), 0.0), limit), 2)
                      for v, limit in zip(box, (image["width"], image["height"]) * 2))
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise TrainError(f"line {entry['_line']}: box {box} is smaller than one pixel inside the image")
    return [x1, y1, x2, y2]


def _score(entry: dict) -> float:
    return CONFIDENCE.get(entry.get("confidence"), CONFIDENCE["medium"])


def _details(entries: list[dict]) -> dict:
    """项上给人看的说明：理由、把握、分组（几条建议合为一项时连起来）。"""
    notes = [e["note"] for e in entries if e.get("note")]
    groups = [e["group"] for e in entries if e.get("group")]
    return {"score": max(_score(e) for e in entries), "note": "；".join(dict.fromkeys(notes)),
            "confidence": max((e.get("confidence") or "medium" for e in entries), key=lambda c: CONFIDENCE.get(c, 0)),
            "group": groups[0] if groups else None, "_line": min(e["_line"] for e in entries)}


def _attribute_problem(root: Path, source: str, model: str, entry: dict) -> str | None:
    """改属性的建议：来源的属性文件（§5.2）列出了这个类别的这个属性时，取值必须是其中之一。"""
    path = paths.source_dir(root, source) / f"{model}{labeling.ATTRIBUTES_SUFFIX}"
    if not path.is_file():
        return None
    known = json.loads(path.read_text(encoding="utf-8")).get(entry["label"]) or {}
    if not known:
        return None
    if entry["attribute"] not in known:
        return f"{entry['label']} has no attribute {entry['attribute']!r} in {path.name}"
    if entry["to"] not in known[entry["attribute"]]:
        return f"{entry['attribute']} of {entry['label']} has no value {entry['to']!r} in {path.name}"
    return None


def _shape_suggestions(image: dict, index: int, entries: list[dict]) -> list[tuple[dict, list[dict]]]:
    """一个形状上的建议 → [(项, 它用到的建议)]；不改变任何东西或自相矛盾的建议不在其中。"""
    annotation = image["annotation"]
    shape = annotation.shapes[index]
    box = detect.rectangle(shape, annotation)[0]
    labeled = {"label": shape.label, "box": box, "shape": index, "attributes": dict(shape.attributes),
               "difficult": shape.difficult}
    if any(e["kind"] == "delete" for e in entries):
        if any(e["kind"] != "delete" for e in entries):
            return []
        return [({"kind": SUGGESTIONS["delete"], "labeled": labeled, "predicted": [], **_details(entries)}, entries)]
    found = []
    geometry = [e for e in entries if e["kind"] in ("class", "box")]
    labels = {e["to_label"] for e in geometry if e.get("to_label")}
    boxes = {tuple(e["box"]) for e in geometry if e["kind"] == "box"}
    if geometry and len(labels) <= 1 and len(boxes) <= 1:
        label = labels.pop() if labels else shape.label
        new_box = list(boxes.pop()) if boxes else box
        if label != shape.label or new_box != box:
            kind = SUGGESTIONS["box"] if new_box != box else SUGGESTIONS["class"]
            found.append(({"kind": kind, "labeled": labeled,
                           "predicted": [{"label": label, "box": new_box,
                                          "score": max(_score(e) for e in geometry)}],
                           **_details(geometry)}, geometry))
    by_attribute: dict[str, list[dict]] = {}
    for entry in entries:
        if entry["kind"] == "attribute":
            by_attribute.setdefault(entry["attribute"], []).append(entry)
    for attribute, same in by_attribute.items():
        values = {e["to"] for e in same}
        if len(values) != 1 or shape.attributes.get(attribute) == next(iter(values)):
            continue
        found.append(({"kind": SUGGESTIONS["attribute"], "attribute": attribute,
                       "labeled": {**labeled, "value": shape.attributes.get(attribute)},
                       "predicted": [{"value": values.pop(), "score": max(_score(e) for e in same)}],
                       **_details(same)}, same))
    return found


def load(target: Path) -> tuple[dict, dict]:
    record = json.loads((target / RECORD).read_text(encoding="utf-8"))
    path = target / DECISIONS
    decisions = (json.loads(path.read_text(encoding="utf-8")) if path.is_file()
                 else {"decisions": {}, "applied": {}, "sha256": {}})
    decisions.setdefault("added", {})   # 查看器中画的新框（早于它的复核集没有这一项）
    return record, decisions


def unapplied(record: dict, decisions: dict) -> list[dict]:
    """有决定、还没有写回的项。"""
    return [item for item in record["items"]
            if item["id"] in decisions["decisions"] and item["id"] not in decisions["applied"]]


def unapplied_added(decisions: dict) -> list[dict]:
    """查看器中画的、还没有写回的新框。"""
    return [shape for shape in decisions["added"].values() if not shape.get("applied")]


def add_shape(target: Path, image_key: str, shape: dict | None, classes: list[str],
              remove: str | None = None) -> dict:
    """查看器中在复核集的一张图片上画一个新框（建议与模型都没有提到的漏标），或者删去一个还没写回的（remove）。
    它不属于任何项：apply 写回这张图片时一起加入，同样核对来源标注没有在别处改过。返回写入后的决定表。"""
    record, decisions = load(target)
    if remove is not None:
        found = decisions["added"].get(remove)
        if found is None:
            raise TrainError(f"no drawn box {remove!r} in this review")
        if found.get("applied"):
            raise TrainError(f"the drawn box {remove} is applied already; change it in the source")
        del decisions["added"][remove]
    else:
        image = record["images"].get(image_key)
        if image is None:
            raise TrainError(f"no image {image_key!r} in this review")
        number = max([int(k[1:]) for k in decisions["added"]] or [0]) + 1
        decisions["added"][f"n{number:04d}"] = {"source": image["source"], "image": image["image"],
                                                **_shape(shape, classes, image, None), "at": _now()}
    paths.write_json(target / DECISIONS, decisions)
    return decisions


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
    added: int = 0                                         # 写回的、查看器中画的新框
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
    drawn: dict[str, list[dict]] = {}
    for shape in unapplied_added(decisions):
        drawn.setdefault(f"{shape['source']}/{shape['image']}", []).append(shape)
        by_image.setdefault(f"{shape['source']}/{shape['image']}", [])
    attribute = record.get("attribute")
    for key, items in by_image.items():
        # 改属性的项最后应用：同一个框上的修改（edit 写入整组属性）不覆盖它
        items = sorted(items, key=lambda i: i["kind"] == SUGGESTIONS["attribute"])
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
                # 采用模型的候选框时带上模型的置信度（score）；建议的 score 只是把握的档位，不写进标注。
                model_score = candidate.get("score") if item["kind"] not in SUGGESTIONS.values() else None
                if "value" in candidate:            # 二级分类与提议：填上取值（多头：这一项的属性）
                    raw.setdefault("attributes", {})[item.get("attribute") or attribute] = candidate["value"]
                elif raw is None:                   # 多检、建议加框：增加这个框（建议可以带上属性）
                    raw = xanylabeling.new_shape(candidate["label"], detect.SHAPE,
                                                 xanylabeling.rectangle_points(candidate["box"]), model_score)
                    raw["attributes"] = dict(candidate.get("attributes") or {})
                    added.append(raw)
                else:
                    _move(raw, candidate["label"], candidate["box"])
                    if model_score is not None:     # 框换成了模型的框：置信度随之更新（键的位置按 4.0.6）
                        rest = {k: v for k, v in raw.items() if k not in ("label", "score")}
                        raw.clear()
                        raw.update({"label": candidate["label"], "score": round(float(model_score), 4), **rest})
            else:  # edit
                shape = decision["shape"]
                if raw is None:
                    raw = xanylabeling.new_shape(shape["label"], detect.SHAPE, [])
                    added.append(raw)
                _move(raw, shape["label"], shape["box"])
                raw["attributes"] = shape["attributes"]
                raw["difficult"] = shape["difficult"]
            if decision.get("hard") and raw is not None:
                raw["difficult"] = True
            changed = True
        for shape in drawn.get(key, []):
            raw = xanylabeling.new_shape(shape["label"], detect.SHAPE, xanylabeling.rectangle_points(shape["box"]))
            raw["attributes"], raw["difficult"] = dict(shape["attributes"]), shape["difficult"]
            added.append(raw)
        if removed or added or changed:
            document["shapes"] = [s for i, s in enumerate(shapes) if i not in set(removed)] + added
            paths.write_json(path, document)
            decisions["sha256"][key] = paths.sha256(path)
            result.images.append(key)
        now = _now()
        for item in items:
            decisions["applied"][item["id"]] = {"at": now,
                                               "result": "deferred" if item in deferred else "written"}
        for shape in drawn.get(key, []):
            shape["applied"] = now
        result.items += len(items)
        result.added += len(drawn.get(key, []))
        result.deferred += deferred
    if result.items or result.added:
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
    text = f"{total} items, {decided} decided, {len(decisions['applied'])} applied"
    drawn = decisions.get("added") or {}
    if drawn:
        text += f", {len(drawn)} boxes drawn ({len(unapplied_added(decisions))} not applied)"
    return text


def _move(raw: dict, label: str, box: list[float]) -> None:
    """改写形状的类别与框。类别或框变了时去掉原有的 score：那是模型对原来的类别与框的置信度，留着会让人以为
    改过的框也是模型给的。"""
    old = raw.get("points") or []
    before = ([round(v, 2) for v in (min(p[0] for p in old), min(p[1] for p in old),
                                     max(p[0] for p in old), max(p[1] for p in old))] if old else None)
    if raw.get("label") != label or before != [round(v, 2) for v in box]:
        raw.pop("score", None)
    raw["label"], raw["points"] = label, xanylabeling.rectangle_points(box)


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

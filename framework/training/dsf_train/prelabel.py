"""train prelabel：用已有模型给来源中还没有标注的图片写预标注（docs/training.md §5.4）。

预标注与人工标注走同一条规则：写出的文件一律 checked: false，人在 X-AnyLabeling 中修正并勾选后才进入
数据集。已有 JSON 的图片永不改动，唯一的例外是按类别预标注（--class，§15.4）：只在这个类别的复核名单中
仍未勾选的标注上追加候选框，已有的形状不动。sources/<来源>/prelabel.json 记录追溯信息：
  batches        每次预标注所用的模型（发布或 run）、权重 sha256、置信度阈值、时间，按类别时还有 class
  images         图像名 → 所属批次与写入的形状；人确认后与之对比，统计修正量
  class_images   图像名 → 类别 → 所属批次与追加的形状（按类别预标注）
  attribute_batches  二级模型的预标注：模型、权重、阈值、属性、时间、直接写入的图片数
它不影响收录。

二级模型（cascade）的标签是父类别框上的属性，它的预标注（prelabel_attribute）只填框上没有取值的属性（多头模型
逐个头），框与人给过的取值不动：
- 未勾选的图片直接写入来源：还没有人确认，与检测模型的预标注同一条规则。通常紧接在父模型的预标注之后运行，
  人在一遍中核对框与属性。
- 已勾选的图片不写来源：人已经确认过，每个框作为一项提议进入按项决定的复核集（review.propose），人在
  复核集中核对后 train review apply 写回。
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dsf_deploy import models

from . import backends, media, paths, runs, sources, tasks, xanylabeling
from .tasks import detect
from .errors import TrainError

SCHEMA = 1


@dataclass
class Result:
    model: dict                                   # 所用模型：{"release"?, "run", "weights_sha256"}
    written: int = 0
    boxes: int = 0
    skipped: Counter = field(default_factory=Counter)
    proposals: list = field(default_factory=list)  # 二级模型：已勾选图片上每个框的提议（review.propose）
    unsure: int = 0                               # 二级模型：低于 --conf、留空的框
    direct: int = 0                               # 二级模型：直接写入来源的未勾选图片数
    unlabeled: int = 0                            # 二级模型：还没有标注的图片（先预标注父模型）


def _usable(classes: list[str], spec: dict, label: str | None) -> str:
    """预标注模型的类别能否用于这个规格（按名称）；不能时返回原因。按类别预标注时模型只需认识这个类别，
    否则它的类别都要在规格中：新增类别之后，当前发布的模型仍可预标注旧类别。"""
    if label is not None:
        return "" if label in classes else f"it does not know {label}"
    unknown = [name for name in classes if name not in models.contract_classes(spec)]
    return f"it has classes that {spec['id']}/model.yaml does not ({', '.join(unknown)})" if unknown else ""


def weights(repo: Path, root: Path, spec: dict, run: str | None,
            label: str | None = None) -> tuple[Path, dict, dict]:
    """选择预标注的模型，返回 (权重, 模型记录, 该 run 的 run.json)。默认是 release.json 中的当前模型：
    它的权重按 sha256 在训练根目录的 run 中找到；--run 可以用任何完成的 run，包括未发布的。"""
    origin = {}
    if run is None:
        release_path = paths.model_dir(repo, spec["id"]) / models.RELEASE
        if not release_path.is_file():
            raise TrainError(f"{spec['id']} has no published model yet; prelabel with a run: --run <run>")
        release = json.loads(release_path.read_text(encoding="utf-8"))
        run = release["run"]["id"]
        origin["release"] = release["release"]
        reason = _usable(release.get("classes") or [], spec, label)
        if reason:
            raise TrainError(f"the published model of {spec['id']} cannot prelabel: {reason}; "
                             "prelabel with a run: --run <run>")
    try:
        run_dir, record = runs.load(root, spec["id"], run)
    except TrainError:
        if origin:
            raise TrainError(f"the published model was trained by run {run}, which is not in this training root "
                             f"({paths.run_dir(root, spec['id'], run)}); prelabel with a run: --run <run>") from None
        raise
    if record["status"] != "completed":
        raise TrainError(f"run {run} is {record['status']}; only completed runs can prelabel")
    reason = _usable(record["classes"], spec, label)
    if reason:
        raise TrainError(f"run {run} cannot prelabel: {reason}")
    best = run_dir / runs.TRAIN / backends.get(record["backend"]["name"], record["task"]).BEST
    digest = paths.sha256(best)
    if origin and digest != release["run"]["weights_sha256"]:
        raise TrainError(f"the weights of run {run} ({best}) differ from the published model's sha256")
    return best, {**origin, "run": run, "weights_sha256": digest}, record


def prelabel(repo: Path, root: Path, spec: dict, source: str, run: str | None, conf: float,
             device: str | None = None, label: str | None = None) -> Result:
    """给来源中还没有 JSON 的图片写预标注；给出 label 时改为按类别预标注（_prelabel_class）。中断时已写出的
    文件与它们的记录都保留，再次运行只处理剩下的。"""
    if not 0 < conf < 1:
        raise TrainError(f"--conf must be between 0 and 1, not {conf}")
    if not hasattr(tasks.get(spec["task"]), "prelabel_shapes"):
        raise TrainError(f"prelabel is not supported for task {spec['task']} yet; label the images in "
                         "X-AnyLabeling")
    if label is not None:
        return _prelabel_class(repo, root, spec, source, run, conf, device, label)
    task = tasks.get(spec["task"])
    directory = paths.source_dir(root, source)
    images = sources.read_record(directory)["images"]
    best, model, record = weights(repo, root, spec, run)
    backend = backends.get(record["backend"]["name"], task.NAME)
    options = runs.inference_options(record["options"], device)
    result = Result(model)
    pending = []
    for name in sorted(images):
        if not (directory / name).is_file():
            result.skipped["image missing"] += 1
        elif xanylabeling.annotation_path(directory / name).is_file():
            result.skipped["already labeled"] += 1
        else:
            pending.append(name)
    if not pending:
        return result

    log_path, log = _log(directory, source)
    batch = len(log["batches"])
    log["batches"].append({"at": _now(), "model": spec["id"], **model, "conf": conf, "images": 0})
    try:
        # 推理期间后端可能切换当前目录：这里只使用绝对路径。NMS 不区分类别：按类别分别抑制时，同一个目标
        # 被相邻候选判成不同类别会留下几乎重合的两个框，人要逐个删掉，修正量统计也会偏低。
        outputs = backend.predict(task.NAME, best, [directory / n for n in pending], options, conf,
                                  root / paths.PRETRAINED, agnostic=True)
        for name, predictions in zip(pending, outputs):
            info = images[name]
            shapes = task.prelabel_shapes(predictions, info["width"], info["height"], record["classes"])
            if not xanylabeling.create(xanylabeling.annotation_path(directory / name), name,
                                       info["width"], info["height"], shapes):
                result.skipped["labeled meanwhile"] += 1  # 推理期间人在工具中保存了这张图
                continue
            log["images"][name] = {"batch": batch, "shapes": [{"label": s["label"], "points": s["points"]}
                                                              for s in shapes]}
            result.written += 1
            result.boxes += len(shapes)
    finally:
        log["batches"][batch]["images"] = result.written
        if result.written:
            paths.write_json(log_path, log)
    return result


def prelabel_attribute(repo: Path, root: Path, spec: dict, source: str, run: str | None, conf: float,
                       device: str | None = None) -> Result:
    """二级模型：来源中没有取值的父类别框（不小于 min_size）裁剪推理，最高类别的概率不低于 conf 时填上取值，
    否则留空。多头模型逐个头处理：框上缺少哪些头的属性就填哪些，已有取值的头（包括“未知”）不动；所用模型
    （发布或 run）不认识的头不填。未勾选的图片直接写入来源（选中时记下标注的 sha256，写入前比对：人在工具中
    保存过的图片跳过）；已勾选图片上的每个（框, 头）作为提议返回给 review.propose，来源不变。boxes 为填上的
    取值数，unsure 为留空的取值数，written 为提议涉及的图片数，direct 为直接写入的图片数。"""
    task = tasks.get(spec["task"])
    if source not in spec["data"]["sources"]:
        raise TrainError(f"{source} is not a source of {spec['id']}: train update {spec['id']} source add {source}")
    if not 0.0 <= conf <= 1.0:
        raise TrainError(f"--conf must be between 0 and 1, not {conf}")
    directory = paths.source_dir(root, source)
    images = sources.read_record(directory)["images"]
    best, model, record = weights(repo, root, spec, run)
    backend = backends.get(record["backend"]["name"], task.NAME)
    min_size = task.from_parent(spec).get("min_size", task.DEFAULT_MIN_SIZE)
    multihead = task.multihead(spec)
    # 所用模型的头：(在模型输出中的序号, 属性, 取值)。单属性模型只有一个头，取值是 run 的类别。
    if multihead:
        wanted = {head["attribute"] for head in task.heads(spec)}
        known = [(index, head["attribute"], head["classes"]) for index, head in enumerate(record.get("heads") or [])
                 if head["attribute"] in wanted]
    else:
        known = [(0, task.from_parent(spec)["attribute"], record["classes"])]
    attributes = [attribute for _, attribute, _ in known]
    parents = set(task.source_labels(spec))
    result = Result(model)
    candidates = []  # (图片, 形状序号, 框, 父类别, 缺少取值的头在 known 中的序号)
    states = {}      # 图片 → (已勾选, 选中时标注的 sha256)
    for name in sorted(images):
        path = xanylabeling.annotation_path(directory / name)
        if not (directory / name).is_file():
            continue
        if not path.is_file():
            result.unlabeled += 1
            continue
        annotation = xanylabeling.read(path)
        for index, shape in enumerate(annotation.shapes):
            if shape.shape_type != task.SHAPE or shape.label not in parents:
                continue
            missing = [number for number, attribute in enumerate(attributes)
                       if shape.attributes.get(attribute) in (None, "")]
            if not missing:
                continue
            box, problem = detect.rectangle(shape, annotation)
            if problem:
                result.skipped["invalid boxes (train prepare reports them)"] += 1
            elif min(box[2] - box[0], box[3] - box[1]) < min_size:
                result.skipped[f"boxes smaller than {min_size} px (data.from_parent.min_size)"] += 1
            else:
                candidates.append((name, index, box, shape.label, missing))
                states.setdefault(name, (annotation.checked, paths.sha256(path)))
    if not candidates:
        return result
    width, height = spec["input"]["width"], spec["input"]["height"]
    with tempfile.TemporaryDirectory(prefix="prelabel-", dir=root) as temp:
        crops = []
        for number, (name, _, box, _, _) in enumerate(candidates):
            crops.append(Path(temp) / f"{number:06d}.png")
            media.crop(directory / name, box, width, height).save(crops[-1])
        predictions = list(backend.predict(task.NAME, best, crops, runs.inference_options(record["options"], device),
                                           0.0, root / paths.PRETRAINED, agnostic=False))
    by_image: dict[str, dict] = {}
    for (name, index, box, parent, missing), [prediction] in zip(candidates, predictions):
        if name not in by_image:
            document = json.loads(xanylabeling.annotation_path(directory / name).read_text(encoding="utf-8"))
            by_image[name] = {"source": source, "image": name, "document": document, "boxes": [], "filled": 0}
        outputs = prediction["heads"] if multihead else [prediction]
        shape = by_image[name]["document"]["shapes"][index]
        for number in missing:
            output_index, attribute, values = known[number]
            output = outputs[output_index]
            value = values[output["class"]] if output["score"] >= conf else None
            if value is not None:
                shape["attributes"] = {**(shape.get("attributes") or {}), attribute: value}
                by_image[name]["filled"] += 1
            by_image[name]["boxes"].append({"box": box, "parent": parent, "proposed": value, "attribute": attribute,
                                            "confidence": output["score"]})
    for name, entry in by_image.items():
        checked, digest = states[name]
        if checked:
            # 已勾选：每个（框, 头）是复核集中的一项提议（§16.5），模型没有把握时没有候选，人填或留空。
            result.proposals += [{"source": source, "image": name, "split": "-", "kind": "proposal",
                                  "score": round(box["confidence"], 4),
                                  **({"attribute": box["attribute"]} if multihead else {}),
                                  "labeled": {"label": box["parent"], "box": box["box"], "value": None},
                                  "predicted": ([{"value": box["proposed"], "score": round(box["confidence"], 4)}]
                                                if box["proposed"] is not None else [])}
                                 for box in entry["boxes"]]
        elif not entry["filled"]:
            pass                                       # 都没把握：来源不变
        elif paths.sha256(xanylabeling.annotation_path(directory / name)) != digest:
            result.skipped["images saved meanwhile (not written)"] += 1
            continue
        else:
            paths.write_json(xanylabeling.annotation_path(directory / name), entry["document"])
            result.direct += 1
        result.boxes += entry["filled"]
        result.unsure += len(entry["boxes"]) - entry["filled"]
    if result.direct:
        log_path, log = _log(directory, source)
        log.setdefault("attribute_batches", []).append({"at": _now(), "model": spec["id"], **model, "conf": conf,
                                                        "attribute": attributes if multihead else attributes[0],
                                                        "images": result.direct})
        paths.write_json(log_path, log)
    result.written = len({item["image"] for item in result.proposals})
    return result


def _log(directory: Path, source: str) -> tuple[Path, dict]:
    log_path = directory / paths.PRELABEL_RECORD
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else \
        {"schema": SCHEMA, "source": source, "batches": [], "images": {}}
    if log.get("schema") != SCHEMA:
        raise TrainError(f"{log_path}: unsupported schema {log.get('schema')!r}")
    return log_path, log


def _prelabel_class(repo: Path, root: Path, spec: dict, source: str, run: str | None, conf: float,
                    device: str | None, label: str) -> Result:
    """按类别预标注（§15.4）：只处理这个类别的复核名单中仍未勾选的图片，在已有标注上追加它的候选框。
    选中时记下标注文件的 sha256，写回前比对：人在工具中保存过的图片跳过。"""
    if label not in spec["classes"]:
        raise TrainError(f"{label} is not a class of {spec['id']}")
    task = tasks.get(spec["task"])
    directory = paths.source_dir(root, source)
    source_record = sources.read_record(directory)
    if label not in sources.class_list(directory, source_record):
        raise TrainError(f"source {source} has no class {label}: add it with train update {spec['id']} add {label}")
    listed = sorted({name for review in source_record.get("reviews") or []
                     if review.get("revoked") and review["class"] == label for name in review["files"]})
    if not listed:
        raise TrainError(f"source {source} has no review list for {label}: --class prelabels only the images "
                         f"that train update {spec['id']} add unchecked")
    best, model, record = weights(repo, root, spec, run, label)
    backend = backends.get(record["backend"]["name"], task.NAME)
    options = runs.inference_options(record["options"], device)
    result = Result(model)
    pending = []
    for name in listed:
        path = xanylabeling.annotation_path(directory / name)
        if not (directory / name).is_file():
            result.skipped["image missing"] += 1
        elif not path.is_file():
            result.skipped["annotation missing"] += 1
        elif xanylabeling.read(path).checked:
            result.skipped["already checked"] += 1
        else:
            pending.append((name, paths.sha256(path)))
    if not pending:
        return result

    log_path, log = _log(directory, source)
    batch = len(log["batches"])
    log["batches"].append({"at": _now(), "model": spec["id"], **model, "conf": conf, "class": label, "images": 0})
    images = source_record["images"]
    try:
        # 按类别分别做 NMS：不让别的类别的高分框压掉新类别的候选。
        outputs = backend.predict(task.NAME, best, [directory / name for name, _ in pending], options, conf,
                                  root / paths.PRETRAINED, agnostic=False)
        for (name, digest), predictions in zip(pending, outputs):
            path = xanylabeling.annotation_path(directory / name)
            wanted = [item for item in predictions if record["classes"][item["class"]] == label]
            shapes = task.prelabel_shapes(wanted, images[name]["width"], images[name]["height"], record["classes"])
            shapes = task.added_shapes(shapes, xanylabeling.read(path), label)
            if not shapes:
                result.skipped["no new candidates"] += 1
                continue
            if not xanylabeling.append_shapes(path, shapes, digest):
                result.skipped["saved meanwhile"] += 1
                continue
            log.setdefault("class_images", {}).setdefault(name, {})[label] = {
                "batch": batch, "shapes": [{"label": s["label"], "points": s["points"]} for s in shapes]}
            result.written += 1
            result.boxes += len(shapes)
    finally:
        log["batches"][batch]["images"] = result.written
        if result.written:
            paths.write_json(log_path, log)
    return result


def review(root: Path, spec: dict, source: str) -> list[str]:
    """预标注之后人改了多少：每个批次中已检查图片的预测框保留、删除与补充的数量。没有预标注时为空。"""
    directory = paths.source_dir(root, source)
    log_path = directory / paths.PRELABEL_RECORD
    task = tasks.get(spec["task"])
    # 共用来源中的预标注记录属于预标注它的模型（检测）；不支持预标注的任务没有可比较的修正量。
    if not log_path.is_file() or not hasattr(task, "corrections"):
        return []
    log = json.loads(log_path.read_text(encoding="utf-8"))
    totals = [Counter() for _ in log["batches"]]
    written = [(name, None, item) for name, item in log["images"].items()]
    written += [(name, label, item) for name, items in (log.get("class_images") or {}).items()
                for label, item in items.items()]
    for name, label, item in written:
        path = xanylabeling.annotation_path(directory / name)
        if not path.is_file():
            continue
        annotation = xanylabeling.read(path)
        if annotation.checked:
            totals[item["batch"]].update(task.corrections(item["shapes"], annotation, label), checked=1)
    lines = []
    for batch, counts in zip(log["batches"], totals):
        model = f"release {batch['release']}" if batch.get("release") else f"run {batch['run']}"
        if batch.get("class"):
            model += f" for {batch['class']}"
        predicted = counts["kept"] + counts["removed"]
        kept = f"{counts['kept'] / predicted:.0%}" if predicted else "-"
        lines.append(f"  prelabel of {source} by {model} at {batch['at']}: {counts['checked']} of "
                     f"{batch['images']} images checked; {counts['kept']} of {predicted} predicted boxes kept "
                     f"({kept}), {counts['removed']} removed, {counts['added']} added")
    return lines


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

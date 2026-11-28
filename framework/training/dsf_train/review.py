"""复核集（docs/training.md §16）。两种格式：

- 按项决定（review_items）：train eval --errors 的不一致（create）与二级模型对已勾选图片的预标注提议
  （propose，§16.5），在查看器中逐项决定，apply 按决定写回。
- X-AnyLabeling 目录（本模块）：只含需要核对的图片，在 X-AnyLabeling 中逐张（D 键）核对，改完再应用回来源。
  用于查看器中转交的项（§16.4，名称加 -xany）。

reviews/<名称>/
  <来源>__<图片>          来源图像的硬链接（工具不改图像）
  <来源>__<图片名>.json   标注的副本，imagePath 改为上面的文件名
  checklist.txt          每张图要核对的框
  <模型>.classes.txt、<模型>.attributes.json  来源中给标注工具的文件（多个来源时合成一份，取值取并集）
  review.json            每项的来源、图片、复制时来源标注与副本的 sha256

标注只能复制，不能链接：X-AnyLabeling 4.0.6 保存时写临时文件再 os.replace 到标注路径，链接会被替换成复核目录中
的新文件，改动永远到不了来源。所以改完要 train review apply：只写回改过的副本，且只在来源标注自复制以来没有
变化时写回，否则报告冲突、两边都不动，不会覆盖别处的修改。
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import labeling, paths, review_items, xanylabeling
from .runs import describe_error
from .errors import TrainError

REVIEWS = "reviews"
RECORD = "review.json"
CHECKLIST = "checklist.txt"
SCHEMA = 1


def directory(root: Path, name: str) -> Path:
    if not name or "/" in name or name.startswith("."):
        raise TrainError(f"invalid review name {name!r}")
    return root / REVIEWS / name


def create(root: Path, name: str, model: str, run: str, document: dict, errors: list[dict]) -> tuple[Path, int, int]:
    """为 errors（runs.errors 的条目，可以来自几个划分）建立按项决定的复核集，返回 (目录, 项数, 跳过数)。
    document 是其中一个划分的 runs.errors 结果（数据集、任务）。已有同名复核集时，有未写回的决定则拒绝。"""
    target = directory(root, name)
    _replaceable(target, name)
    errors = sorted(errors, key=lambda e: -e["score"])
    count, skipped = review_items.create(target, model, run, document["dataset"], document["task"],
                                         document.get("attribute"), errors, root)
    return target, count, skipped


def _deferred(root: Path, name: str, record: dict, items: list[dict]) -> Path:
    """查看器中转交的项所在的图片汇集为 X-AnyLabeling 复核目录 <名称>-xany（§16.4）。"""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for item in items:
        grouped.setdefault((item["source"], item["image"]), []).append(item)
    entries = [{"source": source, "image": image,
                "boxes": [{"id": item["id"], "kind": item["kind"]} for item in found],
                "lines": [describe_error(item, record.get("attribute")) for item in found]}
               for (source, image), found in sorted(grouped.items())]
    xany = f"{name}-xany"
    header = (f"# review {xany}: boxes deferred from review {name}. Open this folder in X-AnyLabeling, step "
              f"through with D,\n# fix and save; then run: train review apply {xany}")
    return _write(root, xany, record["model"], record["run"], entries, header)


def propose(root: Path, name: str, model: str, run: str, attribute: str,
            proposals: list[dict]) -> tuple[Path, int, int]:
    """二级模型对已勾选图片的预标注（train prelabel，§16.5）：每个没有 attribute 取值的框是一项提议，
    来源不变；人逐项采用、修改或留空，apply 只写回有决定的项。返回 (目录, 项数, 跳过数)。"""
    target = directory(root, name)
    _replaceable(target, name)
    proposals = sorted(proposals, key=lambda p: (p["source"], p["image"]))
    count, skipped = review_items.create(target, model, run, None, "classify", attribute, proposals, root)
    return target, count, skipped


def suggest(root: Path, name: str, model: dict, suggestions_file: Path, source: str | None,
            by: str) -> tuple[Path, int, list[str]]:
    """建议文件（JSON Lines，§16.7）→ 按项决定的复核集，返回 (目录, 项数, 跳过的建议及原因)。"""
    if model["task"] != "detect":
        raise TrainError(f"suggestions are for detection labels; {model['id']} is a {model['task']} model")
    entries = []
    try:
        lines = suggestions_file.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise TrainError(f"cannot read {suggestions_file}: {error}") from error
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError as error:
            raise TrainError(f"{suggestions_file} line {number}: not JSON ({error})") from error
        if not isinstance(entry, dict):
            raise TrainError(f"{suggestions_file} line {number}: a suggestion must be a JSON object")
        entries.append({**entry, "_line": number})
    if not entries:
        raise TrainError(f"{suggestions_file} has no suggestions")
    target = directory(root, name)
    _replaceable(target, name)
    count, skipped = review_items.suggest(target, model["id"], by, model["classes"], entries, root, source)
    return target, count, skipped


def _replaceable(target: Path, name: str) -> None:
    """已有同名复核集时，有未写回的修改或决定则拒绝，否则删除它。"""
    if (target / RECORD).is_file():
        count, noun = _unapplied(target)
        if count:
            raise TrainError(f"review {name} has {count} {noun} that are not applied yet: "
                             f"train review apply {name} (or delete {target})")
    if target.exists():
        shutil.rmtree(target)


def _write(root: Path, name: str, model: str, run: str, entries: list[dict], header: str) -> Path:
    """写出 X-AnyLabeling 复核目录。已有同名复核集时，有未应用的修改则拒绝，否则替换。"""
    target = directory(root, name)
    _replaceable(target, name)
    target.mkdir(parents=True)
    items, checklist = [], []
    for entry in entries:
        source, image = entry["source"], entry["image"]
        source_image = paths.source_dir(root, source) / image
        annotation = xanylabeling.annotation_path(source_image)
        name_in_review = f"{source}__{image}"
        paths.link_or_copy(source_image, target / name_in_review)
        copy = xanylabeling.annotation_path(target / name_in_review)
        document = json.loads(annotation.read_text(encoding="utf-8"))
        document = {**document, "imagePath": name_in_review}
        paths.write_json(copy, document)
        # 副本改写成 4.0.6 的格式：其他工具写的标注（缺 imageData 等字段）X-AnyLabeling 打不开。读到的内容不变，
        # 没改过的副本 apply 时不写回，来源保持原样；改写会改变内容（不应发生）时保留原样的副本。
        try:
            xanylabeling.normalize(copy)
        except TrainError:
            pass
        items.append({"file": name_in_review, "source": source, "image": image,
                      "source_sha256": paths.sha256(annotation), "copy_sha256": paths.sha256(copy),
                      "boxes": entry["boxes"]})
        checklist += [f"[ ] {name_in_review}  {line}" for line in entry["lines"]]
    # 类别与属性文件在来源中生成；带上它们，在复核目录中就能直接载入。图片来自多个来源时合成一份
    # （X-AnyLabeling 同一时间只载入一个属性文件），取值取并集。
    labeling.merge([paths.source_dir(root, s) for s in dict.fromkeys(e["source"] for e in entries)], target)
    paths.write_json(target / RECORD, {"schema": SCHEMA, "model": model, "run": run, "created_at": _now(),
                                       "items": items})
    (target / CHECKLIST).write_text(header + "\n\n" + "\n".join(checklist) + "\n", encoding="utf-8")
    return target


@dataclass
class Applied:
    written: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    unchanged: int = 0
    lines: list[str] = field(default_factory=list)   # 按项决定的复核集：写回结果的说明


def apply(root: Path, name: str) -> Applied:
    target = directory(root, name)
    record = _record(target)
    if review_items.is_items(record):
        return _apply_items(root, name, target, record)
    return _apply_copies(root, target, record)


def _apply_items(root: Path, name: str, target: Path, record: dict) -> Applied:
    done = review_items.apply(target, root)
    result = Applied(written=done.images, conflicts=done.conflicts)
    _, decisions = review_items.load(target)
    result.lines.append(f"review {name}: applied {done.items} decisions, wrote {len(done.images)} annotations "
                        f"back; {review_items.progress(record, decisions)}")
    if done.added:
        result.lines.append(f"  drawn     {done.added} new boxes added")
    if done.deferred:
        _, decisions = review_items.load(target)
        everything = [item for item in record["items"]
                      if (decisions["applied"].get(item["id"]) or {}).get("result") == "deferred"]
        xany = _deferred(root, name, record, everything)
        result.lines.append(f"  {len(done.deferred)} deferred boxes are in {xany}: open it in X-AnyLabeling, fix "
                            f"and save, then: train review apply {xany.name}")
    for kind, counts in done.stats.items():
        kept, changed = counts.get("kept", 0), counts.get("changed", 0)
        if kind == "proposal":  # 提议：保留是留空，不说明标注有错
            result.lines.append(f"  proposal  filled {changed}, left empty {kept}")
            continue
        result.lines.append(f"  {kind:9} label kept {kept}, label changed {changed} "
                            f"({changed / (kept + changed):.0%} of the decided ones were labeling errors)")
    return result


def _apply_copies(root: Path, target: Path, record: dict) -> Applied:
    """把改过的副本写回来源（imagePath 恢复为来源中的文件名）。来源标注自复制以来变了的报告为冲突，不写。
    写回后更新记录：再次 apply 不做任何事。"""
    result = Applied()
    for item in record["items"]:
        state = _state(target, item)
        if state == "unchanged":
            result.unchanged += 1
            continue
        annotation = xanylabeling.annotation_path(paths.source_dir(root, item["source"]) / item["image"])
        if not annotation.is_file() or paths.sha256(annotation) != item["source_sha256"]:
            result.conflicts.append(f"{item['source']}/{item['image']}")
            continue
        copy = xanylabeling.annotation_path(target / item["file"])
        document = json.loads(copy.read_text(encoding="utf-8"))
        document["imagePath"] = item["image"]
        paths.write_json(annotation, document)
        item["source_sha256"], item["copy_sha256"] = paths.sha256(annotation), paths.sha256(copy)
        result.written.append(f"{item['source']}/{item['image']}")
    if result.written:
        record["applied_at"] = _now()
        paths.write_json(target / RECORD, record)
    result.lines.append(f"review {target.name}: wrote {len(result.written)} annotations back, "
                        f"{result.unchanged} unchanged")
    result.lines += [f"  wrote {item}" for item in result.written]
    return result


def _unapplied(target: Path) -> tuple[int, str]:
    """复核集中未写回的数量与它的名称（X-AnyLabeling 目录是改过的副本，按项决定的是决定）。"""
    record = _record(target)
    if review_items.is_items(record):
        record, decisions = review_items.load(target)
        return (len(review_items.unapplied(record, decisions)) + len(review_items.unapplied_added(decisions)),
                "decisions")
    return sum(_state(target, item) == "edited" for item in record["items"]), "edited annotations"


def pending(root: Path, source_names) -> list[tuple[str, int, str]]:
    """涉及这些来源、有未写回的修改或决定的复核集：(名称, 数量, 名称)。"""
    wanted = set(source_names)
    found = []
    for path in sorted((root / REVIEWS).glob(f"*/{RECORD}")) if (root / REVIEWS).is_dir() else []:
        record = _record(path.parent)
        if review_items.is_items(record):
            record, decisions = review_items.load(path.parent)
            count = sum(item["source"] in wanted for item in [*review_items.unapplied(record, decisions),
                                                               *review_items.unapplied_added(decisions)])
            noun = "decisions"
        else:
            count = sum(item["source"] in wanted and _state(path.parent, item) == "edited"
                        for item in record["items"])
            noun = "edited annotations"
        if count:
            found.append((path.parent.name, count, noun))
    return found


def listing(root: Path) -> list[str]:
    lines = []
    for path in sorted((root / REVIEWS).glob(f"*/{RECORD}")) if (root / REVIEWS).is_dir() else []:
        record = _record(path.parent)
        if review_items.is_items(record):
            _, decisions = review_items.load(path.parent)
            lines.append(f"  {path.parent.name}: {review_items.progress(record, decisions)}  "
                         f"(train review serve {path.parent.name})")
            continue
        items = record["items"]
        edited = sum(_state(path.parent, item) == "edited" for item in items)
        applied = f", last applied {record['applied_at'][:16].replace('T', ' ')}" if record.get("applied_at") else ""
        lines.append(f"  {path.parent.name}: {len(items)} images, {edited} edited and not applied{applied}  "
                     f"({path.parent})")
    return lines or [f"no reviews under {root / REVIEWS}; train eval <id> <run> --errors creates one"]


def _record(target: Path) -> dict:
    if not (target / RECORD).is_file():
        raise TrainError(f"{target} is not a review (no {RECORD})")
    return json.loads((target / RECORD).read_text(encoding="utf-8"))


def _state(target: Path, item: dict) -> str:
    """副本自复制（或上次应用）以来是否被改过。被删除的副本视为没有改动：不能由此删除来源的标注。"""
    copy = xanylabeling.annotation_path(target / item["file"])
    if not copy.is_file():
        return "unchanged"
    if paths.sha256(copy) != item["copy_sha256"]:
        return "edited"
    return "unchanged"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

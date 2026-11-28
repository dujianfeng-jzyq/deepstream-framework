"""来源中给 X-AnyLabeling 的文件：每个检测模型一对（docs/training.md §5.2）。

  sources/<来源>/<模型>.classes.txt       模型的类别，后接 data.mask.classes（涂灰的标签），载入为预设类别
  sources/<来源>/<模型>.attributes.json   形状属性文件：模型的二级模型的属性，以及标注中已有的属性

二级模型没有自己的文件：它的类别是父模型框上的属性值，标注时载入父模型的一对文件，一次看全全部属性。
X-AnyLabeling 同一时间只载入一个属性文件，文件中没有的属性在工具中看不到、可能在保存时被覆盖，所以
二级模型的属性都合在父模型的文件中，而不是每个二级模型一份。

哪些模型有文件：data.sources 中有这个来源的检测模型，以及 data.sources 中有它的二级模型的父模型。文件由工具
生成、不手写，也没有单独的命令：train update、import、prelabel 与 prepare 顺带重新生成（输入经过工具的地方），
不会因为忘了刷新而过时；不再有模型使用的文件随之删除。属性文件的内容：
- 二级模型声明的属性（data.from_parent.attribute，多头模型的每个头）在它的 cascade.classes 上，取值是这个属性的
  classes 加忽略值；只计入 data.sources 中有这个来源的二级模型。
- 标注中已有的、父模型类别框上的属性全部保留（还没有模型使用的属性也是标注的一部分）。
- 属性按（类别, 属性）区分：不同类别上的同名属性（例如两种资产上都有的“破损”）各有各的取值。同一类别上的
  同名属性是同一个属性：在它上面声明这个属性的模型必须给出相同的取值，取值再并上这个类别的框上出现过的。
- 模型的每个类别都有一项，没有属性的类别是空项：X-AnyLabeling 4.0.6 要求属性文件列出全部类别。
  涂灰的标签（data.mask.classes）在类别文件中排在模型类别之后，属性文件中同样各有一项。

格式（X-AnyLabeling 的 shape-level 属性文件）：{类别: {属性: [取值…]}, "__widget_types__": {类别: {属性: 控件}}}。
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import paths, sources, spec as specs, xanylabeling
from .errors import TrainError

CLASSES_SUFFIX = ".classes.txt"
ATTRIBUTES_SUFFIX = ".attributes.json"
WIDGETS = "__widget_types__"
# 取值不多时用单选按钮（一眼看全、一次点击），多了用下拉框（X-AnyLabeling 的默认控件）。
MAX_RADIO = 6


@dataclass
class Pair:
    model: str
    classes_path: Path
    attributes_path: Path
    document: dict                                   # 属性文件的内容
    defined_by: dict[str, list[str]]                 # 属性 → 声明它的二级模型
    unexpected: dict[tuple[str, str], int] = field(default_factory=dict)  # (属性, 取值) → 模型不接受的框数


@dataclass
class Result:
    source: str
    pairs: list[Pair] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)   # 规格不成立、未计入的模型 → 原因


def files(directory: Path) -> list[Path]:
    """来源目录中生成的文件（复核集带上它们）。"""
    return sorted([*directory.glob(f"*{CLASSES_SUFFIX}"), *directory.glob(f"*{ATTRIBUTES_SUFFIX}")])


def _union(lists) -> list[str]:
    """按出现顺序合并几个有序列表：后面列表中新出现的值插在它在自己列表中的前一个值之后（例如来源 A 只见过
    [否, 未知]、来源 B 由模型声明了 [否, 是, 未知]，合并为 [否, 是, 未知]）。"""
    merged: list[str] = []
    for values in lists:
        position = 0
        for value in values:
            if value in merged:
                position = merged.index(value) + 1
            else:
                merged.insert(position, value)
                position += 1
    return merged


def merge(directories: list[Path], target: Path) -> list[Path]:
    """把几个来源中生成的文件合并写到 target（复核目录中的图片来自多个来源时）：同名文件合成一份。类别文件按出现
    顺序取并集；属性文件按（类别, 属性）取取值的并集，控件按合并后的取值数重新选择。来源中的文件都由 generate
    生成，同一模型的类别顺序相同，所以合并不改变任何一个来源中的顺序。"""
    by_name: dict[str, list[Path]] = defaultdict(list)
    for directory in directories:
        for path in files(directory):
            by_name[path.name].append(path)
    written = []
    for name, found in sorted(by_name.items()):
        path = target / name
        if name.endswith(CLASSES_SUFFIX):
            lists = [f.read_text(encoding="utf-8").splitlines() for f in found]
            path.write_text("".join(f"{c}\n" for c in _union(lists) if c), encoding="utf-8")
        else:
            documents = [json.loads(f.read_text(encoding="utf-8")) for f in found]
            labels = _union([[label for label in d if label != WIDGETS] for d in documents])
            document, widgets = {}, {}
            for label in labels:
                names = sorted({a for d in documents for a in d.get(label, {})})
                document[label] = {a: _union([d[label][a] for d in documents if a in d.get(label, {})])
                                   for a in names}
                widgets[label] = {a: "radiobutton" if len(v) <= MAX_RADIO else "combobox"
                                  for a, v in document[label].items()}
            document[WIDGETS] = widgets
            paths.write_json(path, document)
        written.append(path)
    return written


def _specs(repo: Path) -> tuple[dict[str, dict], dict[str, str]]:
    """逐个读取规格：这些文件是其他命令的附带结果，一个暂时不成立的规格（例如父类别改名后、cascade.classes
    还没改写的二级模型）不能让那个命令失败，只是这次不计入它。"""
    from dsf_deploy import layout
    models_root = repo / layout.MODELS
    loaded, skipped = {}, {}
    ids = sorted(p.name for p in models_root.iterdir() if (p / "model.yaml").is_file()) if models_root.is_dir() else []
    for model_id in ids:
        try:
            loaded[model_id] = specs.load(repo, model_id)
        except TrainError as error:
            skipped[model_id] = str(error).splitlines()[-1].strip()
    return loaded, skipped


def owners(models: dict[str, dict], source: str) -> list[str]:
    """在这个来源中有文件的检测模型。"""
    found = set()
    for model_id, spec in models.items():
        if source not in spec["data"]["sources"]:
            continue
        parent = (spec.get("cascade") or {}).get("parent")
        if parent is None:
            found.add(model_id)
        elif parent in models and not models[parent].get("cascade"):
            found.add(parent)
    return sorted(found)


def generate(repo: Path, root: Path, source: str) -> Result:
    directory = paths.source_dir(root, source)
    record = sources.read_record(directory)
    models, skipped = _specs(repo)
    result = Result(source, skipped=skipped)

    # 同一来源中同一类别上的同名属性是同一个属性：在这个类别上声明它的二级模型（不论父模型）必须给出相同的取值。
    from .tasks import classify
    allowed: dict[tuple[str, str], list[str]] = {}     # (类别, 属性) → 模型声明的取值（有序）
    owners_of: dict[tuple[str, str], list[str]] = defaultdict(list)
    defined_by: dict[str, list[str]] = defaultdict(list)
    declared: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))  # 父模型 → 类别 → 属性
    for model_id, spec in sorted(models.items()):
        if not spec.get("cascade") or source not in spec["data"]["sources"]:
            continue
        for head in classify.heads(spec):
            attribute = head["attribute"]
            values = [*head["classes"], *head["ignore_classes"]]
            for label in spec["cascade"]["classes"]:
                key = (label, attribute)
                if key in allowed and set(allowed[key]) != set(values):
                    raise TrainError(f"models {', '.join(owners_of[key])} and {model_id} give different values for "
                                     f"attribute {attribute} on {label} ({allowed[key]} vs {values}): one attribute "
                                     "of a class has one set of values in a source")
                allowed.setdefault(key, values)
                owners_of[key].append(model_id)
                declared[spec["cascade"]["parent"]][label].add(attribute)
            defined_by[attribute].append(model_id)

    observed: dict[tuple[str, str], list[str]] = defaultdict(list)  # (类别, 属性) → 标注中出现的取值（按首次出现）
    carried: dict[str, set[str]] = defaultdict(set)      # 类别 → 标注中它的框上出现的属性
    counts: dict[tuple[str, str, str], int] = defaultdict(int)       # (类别, 属性, 取值) → 框数
    for name in sorted(record["images"]):
        path = xanylabeling.annotation_path(directory / name)
        if not path.is_file():
            continue
        for shape in xanylabeling.read(path).shapes:
            for attribute, value in shape.attributes.items():
                value = str(value)
                if value == "":
                    continue
                carried[shape.label].add(attribute)
                if value not in observed[(shape.label, attribute)]:
                    observed[(shape.label, attribute)].append(value)
                counts[(shape.label, attribute, value)] += 1
    vocabulary = {}
    for key in sorted({*allowed, *observed}):
        known = allowed.get(key, [])
        vocabulary[key] = known + sorted(v for v in observed[key] if v not in known)

    wanted = owners(models, source)
    for model_id in wanted:
        classes = models[model_id]["classes"]
        mask = (models[model_id]["data"].get("mask") or {}).get("classes") or []
        labels = [*classes, *mask]
        document, widgets = {}, {}
        for label in labels:  # 按模型类别的顺序，涂灰的标签在后
            # 没有属性的类别也写一个空项：X-AnyLabeling 4.0.6 要求属性文件列出全部类别，缺项的类别在工具中出错。
            names = sorted(declared[model_id].get(label, set()) | carried.get(label, set()))
            document[label] = {a: vocabulary[(label, a)] for a in names}
            widgets[label] = {a: "radiobutton" if len(vocabulary[(label, a)]) <= MAX_RADIO else "combobox"
                              for a in names}
        document[WIDGETS] = widgets
        mine = {a: m for a, m in defined_by.items() if any(models[c]["cascade"]["parent"] == model_id for c in m)}
        unexpected: dict[tuple[str, str], int] = defaultdict(int)
        for (label, attribute), values in allowed.items():
            if attribute not in mine or label not in classes:
                continue
            for value in observed[(label, attribute)]:
                if value not in values:
                    unexpected[(attribute, value)] += counts[(label, attribute, value)]
        unexpected = dict(unexpected)
        classes_path = directory / f"{model_id}{CLASSES_SUFFIX}"
        classes_path.write_text("".join(f"{c}\n" for c in labels), encoding="utf-8")
        attributes_path = directory / f"{model_id}{ATTRIBUTES_SUFFIX}"
        paths.write_json(attributes_path, document)
        result.pairs.append(Pair(model_id, classes_path, attributes_path, document, mine, unexpected))
    keep = {directory / f"{m}{suffix}" for m in wanted for suffix in (CLASSES_SUFFIX, ATTRIBUTES_SUFFIX)}
    for path in files(directory):
        if path not in keep:
            path.unlink()
    return result


def refresh(repo: Path, root: Path, source_names) -> list[str]:
    """重新生成这些来源的文件，返回给人看的简短摘要（附在各命令的输出后）。"""
    lines, hint = [], False
    for source in dict.fromkeys(source_names):
        if not (paths.source_dir(root, source) / paths.SOURCE_RECORD).is_file():
            lines.append(f"  note: source {source} is in data.sources but not imported yet")  # prepare 报错
            continue
        result = generate(repo, root, source)
        if not result.pairs:
            lines.append(f"  note: no model uses source {source} yet: train update <model> source add {source}")
        for pair in result.pairs:
            labels = [label for label, names in pair.document.items() if label != WIDGETS and names]
            lines.append(f"  labeling {source} for {pair.model}: {pair.classes_path} and {pair.attributes_path.name} "
                         f"({len(labels)} classes with attributes)")
            hint = True
            for (attribute, value), count in sorted(pair.unexpected.items()):
                lines.append(f"  warning: {count} boxes of {source} have {attribute}={value}, which "
                             f"{', '.join(pair.defined_by[attribute])} does not accept: correct them, or add the "
                             "value to classes or data.ignore_classes")
        for model_id, reason in sorted(result.skipped.items()):
            lines.append(f"  note: {model_id} is left out of the labeling files of {source} until its model.yaml "
                         f"is valid again ({reason})")
    if hint:
        lines.append("  in X-AnyLabeling: load the .classes.txt as the predefined labels and the .attributes.json "
                     "via Image Classifier (Ctrl+3) → MultiTask → the upload icon beside the object selector")
    return lines


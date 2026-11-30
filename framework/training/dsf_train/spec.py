"""模型规格（models/<id>/model.yaml）的读取与训练相关的校验。

部署契约（类别、输入尺寸、输出布局）由 dsf_deploy.models.check_spec 检查，与打包时同一套规则；
这里补充训练才需要的部分：任务是否已支持、数据来源与划分参数。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from dsf_deploy import models

from . import backends, paths, tasks
from .errors import TrainError

# train init 生成的骨架。类别由命令行给出；其余是各任务在 Ultralytics 上的常用起点。
SKELETON = """# {model_id}：{display_name}。模型规格，人工维护；训练、发布与打包都从这里读取。
# 发布事实（产物、来源、指标）由发布工具写进 release.json，不手改。见 docs/training.md。
schema: 1
id: {model_id}
display_name: {display_name}
task: {task}

# 顺序即类别号，名称同时是标注中的类别名与 OSD 标签。用 train update 修改（docs/training.md §15），
# 它同时改写来源与共用来源的模型；手工新增或改名的类别无法 prepare。
classes:
{classes}
# 部署契约：网络输入尺寸与输出布局。输出布局由 nvinfer 配置使用的解析插件定义，按项目中的插件填写。
input: {{width: 640, height: 640}}
output_layout: xyxy-confidence-class_id

# 数据集：训练根目录 sources/ 下的来源，用 train update <id> source add|remove 增减。
data:
  sources: []
  ignore_classes: []
  split:
    val: 0.15
    test: 0.15
    seed: 42

# 训练：options 原样交给后端（Ultralytics 的 train 参数）。
train:
  backend: ultralytics
  weights: yolo11s.pt
  options:
    epochs: 200
    batch: 16
    imgsz: 640
    patience: 50

# 发布门槛：min 是绝对下限（首次发布没有可对照的旧模型，只看它）；regression 与当前发布比较。
evaluate:
  gate:
    min: {{}}
    regression: {{metric: map50_95, max_drop: 0.01}}

export:
  format: onnx
  opset: 17
  batch: 1
  dynamic: false
  simplify: true
"""


# 二级分类（docs/training.md §12）：类别是父类别框上一个属性的值，样本是这些框的裁剪。
CLASSIFY_SKELETON = """# {model_id}：{display_name}。二级分类模型规格，人工维护；训练、发布与打包都从这里读取。
# 发布事实（产物、来源、指标）由发布工具写进 release.json，不手改。见 docs/training.md §12。
schema: 1
id: {model_id}
display_name: {display_name}
task: classify

# 顺序即类别号，名称是 data.from_parent.attribute 的取值，同时是二级分类结果的标签（labels.txt）。
classes:
{classes}
# 作用于父模型检测到的这些类别的目标（nvinfer process-mode=2）。按名称写，打包时换算成父模型的类别号，
# 与二级模型 nvinfer 配置的 operate-on-class-ids 对照。
cascade:
  parent: {parent}
  classes:
{parent_classes}
# 部署契约：网络输入（正方形；目标框拉伸到这个尺寸，不保持宽高比）与输出布局（softmax 概率）。
input: {{width: 128, height: 128}}
output_layout: softmax

# 数据集：样本是来源中父类别框的裁剪，类别 = 框上 attribute 的值。来源通常与父模型相同，划分沿用
# 图片的采集组，两级模型的测试集来自同一批图片。ignore_classes 列出不收入的属性值（例如“未知”）。
# data.allow_unseen 可列出允许缺少训练样本的类别，默认 []。这些类别仍有输出。
# 不外扩：二级 nvinfer 裁剪的就是检测框本身，训练样本与现场一致。
data:
  sources: []
  ignore_classes: []
  from_parent:
    attribute: {attribute}
    min_size: 16
  split:
    val: 0.15
    test: 0.15
    seed: 42

train:
  backend: ultralytics
  weights: yolo11s-cls.pt
  options:
    epochs: 100
    batch: 64
    patience: 20

# recall 是各类别召回率的平均：类别不均衡时 accuracy 会被多数类掩盖。
evaluate:
  gate:
    min: {{}}
    regression: {{metric: recall, max_drop: 0.01}}

export:
  format: onnx
  opset: 17
  batch: 1
  dynamic: false
  simplify: true
"""
# 多头二级分类（docs/training.md §12.1）：每个头一个属性。类别权重写在头上，取值同 train.class_weights。
HEADS_SKELETON = """# {model_id}：{display_name}。多头二级分类模型规格，人工维护；训练、发布与打包都从这里读取。
# 发布事实（产物、来源、指标）由发布工具写进 release.json，不手改。见 docs/training.md §12.1。
schema: 1
id: {model_id}
display_name: {display_name}
task: classify

# 作用于父模型检测到的这些类别的目标（nvinfer process-mode=2），每个头都适用于它们。按名称写，打包时换算成
# 父模型的类别号，与 nvinfer 配置的 operate-on-class-ids 对照。
cascade:
  parent: {parent}
  classes:
{parent_classes}
# 每个头是父类别框上的一个属性：classes 是它的取值（顺序即取值号），ignore_classes 是只屏蔽这个头的取值
# （例如“未知”：框仍训练其他头）。allow_unseen 可列出允许缺少训练样本的取值，默认 []，这些取值仍有输出。
# class_weights（可选）是 balanced 或 {{取值: 权重}}。头的顺序即导出的输出层与
# labels.txt 的行序；增删、调换头要重新训练发布。取值用 train update {model_id} add|rename|retire … --head <属性> 修改。
heads:
{heads}
# 部署契约：网络输入（正方形；目标框拉伸到这个尺寸，不保持宽高比）与输出布局（每个头一个 softmax 输出层）。
input: {{width: 128, height: 128}}
output_layout: softmax

# 数据集：样本是来源中父类别框的裁剪，每个头取框上它的属性。来源通常与父模型相同，划分沿用图片的采集组。
# 不外扩：二级 nvinfer 裁剪的就是检测框本身，训练样本与现场一致。
data:
  sources: []
  from_parent:
    min_size: 16
  split:
    val: 0.15
    test: 0.15
    seed: 42

# 训练：torchvision 骨干加每个头一个线性层。weights 是 pretrained/ 中 torchvision 的 ImageNet 权重文件，
# 不在时从固定地址下载并校验文件名中的哈希。
train:
  backend: torchvision
  weights: resnet18-f37072fd.pth
  options:
    epochs: 60
    batch: 64
    patience: 15

# 不带前缀的指标表示每个头分别检查；<属性>.<指标> 只检查这个头。recall 是各取值召回率的平均。
evaluate:
  gate:
    min: {{}}
    regression: {{metric: recall, max_drop: 0.01}}

export:
  format: onnx
  opset: 17
  batch: 1
  dynamic: false
  simplify: true
"""
HEAD_KEYS = ("attribute", "classes", "ignore_classes", "allow_unseen", "class_weights")
FROM_PARENT_KEYS = ("attribute", "min_size")
# evaluate.slices 支持的分片：source 按来源（图片级的子集）。按形状属性的分片是目标级的子集，尚未实现。
SLICES = ("source",)
# train.class_weights 取它时按有训练样本的类别计算反比权重；零样本取值的权重为 1。
BALANCED = "balanced"


def load_all(repo: Path) -> dict[str, dict]:
    """仓库中全部模型的规格（按 id 排序）。任何一个规格不成立都报错：依赖它们的结果算不全。"""
    from dsf_deploy import layout
    root = repo / layout.MODELS
    found = {}
    for directory in sorted(p for p in root.iterdir() if (p / models.SPEC).is_file()) if root.is_dir() else []:
        found[directory.name] = load(repo, directory.name)
    return found


def classes(spec: dict) -> list[str]:
    """数据集、run 与发布记录比较的类别：检测与单属性模型的 classes，多头模型按头展开的“属性=取值”。"""
    return models.contract_classes(spec)


def path(repo: Path, model_id: str) -> Path:
    return paths.model_dir(repo, model_id) / models.SPEC


def load(repo: Path, model_id: str) -> dict:
    """读取并校验规格；部署契约与训练字段的问题一次列出。"""
    spec_path = path(repo, model_id)
    if not spec_path.is_file():
        raise TrainError(f"{spec_path} does not exist; create it with: train init {model_id} --task detect")
    from dsf import yamlio
    try:
        spec = yamlio.load(spec_path.read_text(encoding="utf-8")) or {}
    except Exception as error:
        raise TrainError(f"{spec_path}: {error}") from error
    problems = models.check_spec(model_id, spec)
    if not problems:
        problems = _check_training(spec)
    if not problems and spec["task"] == "classify":
        problems = _check_parent(repo, spec)
    if problems:
        raise TrainError(f"{spec_path}:\n  " + "\n  ".join(problems))
    return spec


def _check_training(spec: dict) -> list[str]:
    problems = []
    try:
        task = tasks.get(spec.get("task"))
    except TrainError as error:
        problems.append(str(error))
        task = None
    if task is not None:
        problems += _check_train(spec.get("train"), task.NAME, spec.get("classes"), "heads" in spec) \
            + _check_evaluate(spec.get("evaluate"), task, spec)
    problems += _check_export(spec.get("export"))
    data = spec.get("data")
    if not isinstance(data, dict):
        return problems + ["data must be a mapping"]
    if task is not None and task.NAME == "classify":
        problems += _check_classify(spec, data)
    else:
        problems += [f"{key} is only for second-stage classify models" for key, present in
                     (("cascade", spec.get("cascade") is not None), ("data.from_parent", "from_parent" in data),
                      ("data.allow_unseen", "allow_unseen" in data))
                     if present]
    sources = data.get("sources")
    if not isinstance(sources, list) or not all(isinstance(s, str) and s for s in sources):
        problems.append("data.sources must be a list of source names")
    ignore = data.get("ignore_classes", [])
    if "heads" in spec:
        if "ignore_classes" in data:
            problems.append("data.ignore_classes is per head in a multi-head model: heads[].ignore_classes")
    elif not isinstance(ignore, list) or set(ignore) & set(spec["classes"]):
        problems.append("data.ignore_classes must be a list of names that are not classes")
    if "mask" in data:
        problems += _check_mask(spec, data, task)
    split = data.get("split")
    if not isinstance(split, dict) or not isinstance(split.get("seed"), int):
        problems.append("data.split must give an integer seed")
    else:
        fractions = [split.get("val"), split.get("test")]
        if not all(isinstance(v, (int, float)) and 0 <= v < 1 for v in fractions) or sum(fractions) >= 1:
            problems.append("data.split val and test must be fractions whose sum is below 1")
    return problems


def _check_mask(spec: dict, data: dict, task) -> list[str]:
    """data.mask（docs/training.md §6.1）：视图中涂灰的框。只有检测有：二级分类的样本是框的裁剪，没有背景。"""
    mask = data["mask"]
    if task is not None and task.NAME != "detect":
        return ["data.mask is only for detect models"]
    if not isinstance(mask, dict):
        return ["data.mask must be a mapping: {classes: [<labels>], min_size: <pixels>, edge: <pixels>}"]
    problems = []
    unknown = sorted(set(mask) - {"classes", "min_size", "edge"})
    if unknown:
        problems.append(f"data.mask: unknown keys {', '.join(map(str, unknown))}")
    names = mask.get("classes", [])
    ignore = data.get("ignore_classes") if isinstance(data.get("ignore_classes"), list) else []
    if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names) or \
            len(set(names)) != len(names) or set(names) & set(spec.get("classes") or []) or set(names) & set(ignore):
        problems.append("data.mask.classes must list labels that are neither classes nor in data.ignore_classes")
    if "min_size" in mask and not (_integer(mask["min_size"]) and mask["min_size"] >= 1):
        problems.append("data.mask.min_size must be an integer >= 1 (pixels of the source image)")
    if "edge" in mask and not (_integer(mask["edge"]) and mask["edge"] >= 0):
        problems.append("data.mask.edge must be an integer >= 0 (pixels of the source image)")
    return problems


def _check_classify(spec: dict, data: dict) -> list[str]:
    """二级分类：cascade 指出父模型与触发的父类别，data.from_parent 指出作为类别的属性。整图分类还不支持。"""
    problems = []
    cascade = spec.get("cascade")
    if not isinstance(cascade, dict):
        problems.append("cascade is required: {parent: <model id>, classes: [<parent classes>]} "
                        "(whole-image classification is not supported yet)")
    else:
        parent, classes = cascade.get("parent"), cascade.get("classes")
        if not isinstance(parent, str) or not parent or parent == spec["id"]:
            problems.append("cascade.parent must name another model")
        if not isinstance(classes, list) or not classes or not all(isinstance(c, str) and c for c in classes) \
                or len(set(classes)) != len(classes):
            problems.append("cascade.classes must list parent classes by name, each once")
        unknown = sorted(set(cascade) - {"parent", "classes"})
        if unknown:
            problems.append(f"cascade: unknown keys {', '.join(unknown)}")
    settings = data.get("from_parent")
    multihead = "heads" in spec
    if multihead:
        problems += _check_heads(spec)
        if "allow_unseen" in data:
            problems.append("data.allow_unseen is per head in a multi-head model: heads[].allow_unseen")
        if isinstance(settings, dict) and "attribute" in settings:
            problems.append("data.from_parent.attribute is for one-attribute models; a multi-head model names "
                            "its attributes in heads")
    else:
        problems += _check_allow_unseen(data, spec["classes"], "data.allow_unseen")
    if not isinstance(settings, dict):
        problems.append("data.from_parent must be a mapping: {min_size: <pixels>}" if multihead else
                        "data.from_parent.attribute must name the box attribute whose values are the classes")
    elif not multihead and (not isinstance(settings.get("attribute"), str) or not settings["attribute"]):
        problems.append("data.from_parent.attribute must name the box attribute whose values are the classes")
    else:
        if "min_size" in settings and not (_integer(settings["min_size"]) and settings["min_size"] >= 1):
            problems.append("data.from_parent.min_size must be an integer >= 1 (pixels)")
        if "padding" in settings:
            problems.append("data.from_parent.padding is not supported: the second-stage nvinfer crops the "
                            "detected box itself, so training crops must not be padded")
        unknown = sorted(set(settings) - set(FROM_PARENT_KEYS) - {"padding"})
        if unknown:
            problems.append(f"data.from_parent: unknown keys {', '.join(unknown)}")
    if spec["input"]["width"] != spec["input"]["height"]:
        problems.append("input of a classify model must be square (the backend trains square inputs)")
    return problems


def _check_allow_unseen(settings: dict, classes: list[str], where: str) -> list[str]:
    values = settings.get("allow_unseen", [])
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        return [f"{where} must be a list of class names"]
    problems = []
    if len(values) != len(set(values)):
        problems.append(f"{where} must list each value only once")
    ignored = settings.get("ignore_classes", [])
    for value in values:
        if isinstance(ignored, list) and value in ignored:
            problems.append(f"{where}: {value!r} is in ignore_classes")
        elif value not in classes:
            problems.append(f"{where}: no class {value!r} in classes")
    return problems


def _check_heads(spec: dict) -> list[str]:
    """多头的训练字段（属性与取值已由部署契约检查）：忽略值不与取值重叠，类别权重，名称中不含分隔符。"""
    problems = []
    for index, item in enumerate(spec["heads"]):
        attribute = item.get("attribute")
        where = f"heads[{index}] ({attribute})"
        if isinstance(attribute, str) and (tasks.classify.METRIC_SEPARATOR in attribute or
                                           tasks.classify.VALUE_SEPARATOR in attribute):
            problems.append(f"{where}: an attribute name cannot contain {tasks.classify.METRIC_SEPARATOR!r} or "
                            f"{tasks.classify.VALUE_SEPARATOR!r} (they separate head metrics and values)")
        ignore = item.get("ignore_classes", [])
        if not isinstance(ignore, list) or not all(isinstance(v, str) and v for v in ignore) or \
                set(ignore) & set(item.get("classes") or []):
            problems.append(f"{where}: ignore_classes must be a list of values that are not classes")
        if item.get("class_weights") is not None:
            problems += [f"{where}: {problem}" for problem in
                         _check_class_weights(item["class_weights"], "classify", item.get("classes"))]
        problems += _check_allow_unseen(item, item["classes"], f"{where}: allow_unseen")
        unknown = sorted(set(item) - set(HEAD_KEYS))
        if unknown:
            problems.append(f"{where}: unknown keys {', '.join(unknown)}")
    return problems


def _check_parent(repo: Path, spec: dict) -> list[str]:
    """父模型存在、是检测模型，且有 cascade.classes 中的每个类别（按它当前的规格）。"""
    parent = spec["cascade"]["parent"]
    parent_path = path(repo, parent)
    if not parent_path.is_file():
        return [f"cascade.parent: model {parent} does not exist ({parent_path})"]
    from dsf import yamlio
    try:
        parent_spec = yamlio.load(parent_path.read_text(encoding="utf-8")) or {}
    except Exception as error:
        return [f"cascade.parent: {parent_path}: {error}"]
    if parent_spec.get("task") != "detect":
        return [f"cascade.parent: {parent} is a {parent_spec.get('task')} model; the parent must detect objects"]
    missing = [name for name in spec["cascade"]["classes"] if name not in (parent_spec.get("classes") or [])]
    if missing:
        return [f"cascade.classes: {parent} has no class {', '.join(missing)}"]
    return []


# train.checkpoint：训练后作为 run 权重的检查点。best 是验证划分上 fitness 最高的一轮；last 是最后一轮，适合
# fitness 被样本很少的类别左右、选中的轮次偏早的模型（Ultralytics 后端通常与 patience: 0 一起用，训满 epochs；
# torchvision 后端的 patience 至少为 1，要训满就设成不小于 epochs）。
CHECKPOINTS = ("best", "last")
CHECKPOINT_DEFAULT = "best"


def _check_train(train: object, task: str, classes: object = None, multihead: bool = False) -> list[str]:
    if not isinstance(train, dict):
        return ["train must be a mapping"]
    try:
        backend = backends.get(train.get("backend"), task)
    except TrainError as error:
        return [str(error)]
    problems = []
    if multihead and not getattr(backend, "HEADS", False):
        heads_backends = ", ".join(sorted(name for name, b in backends.BACKENDS.items() if getattr(b, "HEADS", False)))
        problems.append(f"train.backend {backend.NAME} trains one attribute per model; a model with heads needs "
                        f"one of: {heads_backends}")
    elif not multihead and getattr(backend, "HEADS", False) and task == "classify":
        problems.append(f"train.backend {backend.NAME} trains multi-head models: give heads, or use another backend")
    if multihead and train.get("class_weights") is not None:
        problems.append("train.class_weights is per head in a multi-head model: heads[].class_weights")
    weights = train.get("weights")
    if not isinstance(weights, str) or not weights:
        problems.append("train.weights must name the starting weights (a pretrained file name, run:<run> "
                        "or an absolute path)")
    if train.get("checkpoint", CHECKPOINT_DEFAULT) not in CHECKPOINTS:
        problems.append(f"train.checkpoint must be one of {', '.join(CHECKPOINTS)}, not {train['checkpoint']!r}")
    options = train.get("options", {})
    if not isinstance(options, dict):
        problems.append("train.options must be a mapping")
    else:
        problems += [f"train.options: {problem}" for problem in backend.check_options(options)]
    if train.get("class_weights") is not None and not multihead:
        problems += _check_class_weights(train["class_weights"], task, classes)
    return problems


def _check_class_weights(value: object, task: str, classes: object) -> list[str]:
    if task != "classify":
        return [f"train.class_weights: only classify models take class weights ({task} does not)"]
    if value == BALANCED:
        return []
    if not isinstance(value, dict) or not value:
        return [f"train.class_weights must be {BALANCED} or a mapping of class name to weight"]
    names = classes if isinstance(classes, list) else []
    problems = [f"train.class_weights: no class {name!r} in classes" for name in value if name not in names]
    problems += [f"train.class_weights: the weight of {name} must be a positive number"
                 for name, weight in value.items()
                 if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight <= 0]
    return problems


def _check_evaluate(evaluate: object, task, spec: dict | None = None) -> list[str]:
    """发布门槛只能引用任务定义的指标：写错名称时在训练前报告，而不是到发布时才发现门槛从未生效。"""
    if evaluate is None:
        return []
    gate = evaluate.get("gate", {}) if isinstance(evaluate, dict) else None
    if not isinstance(gate, dict):
        return ["evaluate.gate must be a mapping"]
    names = task.metric_names(spec) if spec is not None and hasattr(task, "metric_names") else task.METRICS
    known = ", ".join(names)
    problems = []
    minimum = gate.get("min") or {}
    if not isinstance(minimum, dict):
        problems.append("evaluate.gate.min must map metric names to lower bounds")
    else:
        for name, value in minimum.items():
            if name not in names:
                problems.append(f"evaluate.gate.min: unknown metric {name!r} (task {task.NAME}: {known})")
            elif not _number(value):
                problems.append(f"evaluate.gate.min.{name} must be a number")
    regression = gate.get("regression")
    if regression is not None:
        if not isinstance(regression, dict) or regression.get("metric") not in names or \
                not _number(regression.get("max_drop")) or regression["max_drop"] < 0:
            problems.append(f"evaluate.gate.regression must be {{metric: <{known}>, max_drop: <number >= 0>}}")
    slices = evaluate.get("slices", [])
    if not isinstance(slices, list) or any(item not in SLICES for item in slices):
        problems.append(f"evaluate.slices must list slice kinds out of: {', '.join(SLICES)} "
                        "(slices by shape attribute or difficult are not supported yet)")
    return problems


def _check_export(export: object) -> list[str]:
    """导出参数决定发布的 ONNX 签名（固定 batch 时 nvinfer 的 batch-size 必须与之相等），写错时在训练前报告。"""
    if not isinstance(export, dict):
        return ["export must be a mapping: {format: onnx, opset, batch, dynamic, simplify}"]
    problems = []
    if export.get("format") != "onnx":
        problems.append("export.format must be onnx")
    for key, check, text in (("opset", lambda v: _integer(v) and v >= 11, "an integer >= 11"),
                             ("batch", lambda v: _integer(v) and v >= 1, "an integer >= 1"),
                             ("dynamic", lambda v: isinstance(v, bool), "true or false"),
                             ("simplify", lambda v: isinstance(v, bool), "true or false")):
        if not check(export.get(key)):
            problems.append(f"export.{key} must be {text}")
    unknown = sorted(set(export) - {"format", "opset", "batch", "dynamic", "simplify"})
    if unknown:
        problems.append(f"export: unknown keys {', '.join(unknown)}")
    return problems


def _integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def write_classes(repo: Path, model_id: str, classes: list[str]) -> None:
    """改写 model.yaml 的 classes，其余文本（注释、其他字段）不变。块列表逐项改写：保留的项连同行尾注释不动，
    改名的项只换名称，删除的项连同行删去，新增的项追加在最后一项之后；流式列表整行换成块列表。改写后重新
    读取核对，结果不符时不写入，请人手改。"""
    from dsf import yamlio
    spec_path = path(repo, model_id)
    text = spec_path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if re.match(r"classes\s*:", line)), None)
    if start is None:
        raise TrainError(f"{spec_path}: no top-level classes: to rewrite")
    old = yamlio.load(text)["classes"]
    head, _, rest = lines[start].partition(":")
    block = "".join(f"  - {_scalar(name)}\n" for name in classes)
    if rest.split("#", 1)[0].strip():                      # classes: [a, b]
        lines[start:start + 1] = [f"{head}:\n", block]
    else:
        items, end = [], start + 1
        while end < len(lines) and (not lines[end].strip() or lines[end][0] in " \t#"):
            if re.match(r"\s+-\s", lines[end]):
                items.append(end)
            end += 1
        if len(items) != len(old):
            raise TrainError(f"{spec_path}: cannot locate each class on its own line; edit classes by hand")
        kept = {name: index for name, index in zip(old, items)}
        renamed = {}
        if len(old) == len(classes):
            renamed = {items[i]: classes[i] for i in range(len(old)) if old[i] != classes[i]}
        result = list(lines)
        for index, name in renamed.items():
            indent = re.match(r"(\s+-\s+)", lines[index]).group(1)
            comment = re.search(r"\s+#.*$", lines[index].rstrip("\n"))
            result[index] = f"{indent}{_scalar(name)}{comment.group(0) if comment else ''}\n"
        if not renamed:
            for name, index in kept.items():
                if name not in classes:
                    result[index] = ""
            appended = "".join(f"  - {_scalar(name)}\n" for name in classes if name not in kept)
            result[items[-1]] = result[items[-1]] + appended if result[items[-1]] else appended
        lines = result
    new_text = "".join(lines)
    try:
        written = yamlio.load(new_text).get("classes")
    except Exception:
        written = None
    if written != classes:
        raise TrainError(f"{spec_path}: rewriting classes did not give {classes}; edit classes by hand")
    fd, name = paths.temporary_file(spec_path)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(new_text)
    os.replace(name, spec_path)


def write_cascade_classes(repo: Path, model_id: str, mapping: dict[str, str]) -> list[str]:
    """按 mapping（旧父类别名 → 新名）改写 model.yaml 的 cascade.classes，返回改写后的列表；重复的名称只留
    第一个（合并时 A 改为已有的 B）。只改 cascade 段中的列表项（块列表逐行，流式列表整体），其余文本不变；
    改写后重新读取，除 cascade.classes 外与原来完全相同才写入，否则请人手改。"""
    from dsf import yamlio
    spec_path = path(repo, model_id)
    text = spec_path.read_text(encoding="utf-8")
    document = yamlio.load(text)
    old = list(document["cascade"]["classes"])
    expected = list(dict.fromkeys(mapping.get(name, name) for name in old))
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if re.match(r"cascade\s*:", line)), None)
    if start is None:
        raise TrainError(f"{spec_path}: no top-level cascade: to rewrite; edit cascade.classes by hand")
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].strip() and lines[i][0] not in " \t#"), len(lines))
    section = "".join(lines[start:end])
    flow = re.search(r"(classes\s*:\s*)\[[^\]]*\]", section)
    if flow:
        section = (section[:flow.start()] + flow.group(1) + "[" + ", ".join(_scalar(n) for n in expected) + "]"
                   + section[flow.end():])
    else:
        seen, rewritten = set(), []
        for line in lines[start:end]:
            item = re.match(r"(\s+-\s+)(.*?)(\s+#.*)?\n?$", line)
            value = yamlio.load(item.group(2)) if item else None
            if not item or value not in old:
                rewritten.append(line)
                continue
            name = mapping.get(value, value)
            if name in seen:
                continue
            seen.add(name)
            rewritten.append(f"{item.group(1)}{_scalar(name)}{item.group(3) or ''}\n")
        section = "".join(rewritten)
    new_text = "".join(lines[:start]) + section + "".join(lines[end:])
    try:
        written = yamlio.load(new_text)
    except Exception:
        written = None
    wanted = {**document, "cascade": {**document["cascade"], "classes": expected}}
    if written != wanted:
        raise TrainError(f"{spec_path}: rewriting cascade.classes did not give {expected}; edit it by hand")
    fd, name = paths.temporary_file(spec_path)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(new_text)
    os.replace(name, spec_path)
    return expected


def write_head_list(repo: Path, model_id: str, attribute: str, key: str, names: list[str]) -> None:
    """改写多头模型中一个头的取值列表，写成一行流式列表；其余文本不变。头按 `- attribute: <属性>`
    所在的块找到，键不存在时（ignore_classes）在 classes 之后插入一行。改写后重新读取，除这一项外与原来完全相同
    才写入，否则请人手改。"""
    from dsf import yamlio
    spec_path = path(repo, model_id)
    text = spec_path.read_text(encoding="utf-8")
    document = yamlio.load(text)
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if re.match(r"heads\s*:\s*(#.*)?$", line)), None)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() and lines[i][0] not in " \t#"),
               len(lines)) if start is not None else None
    begin = None
    if start is not None:
        for i in range(start + 1, end):
            match = re.match(r"(\s*)-\s+attribute\s*:\s*(.*?)\s*(#.*)?$", lines[i].rstrip("\n"))
            if match and match.group(2) and yamlio.load(match.group(2)) == attribute:
                begin, indent = i, match.group(1) + "  "
                break
    if begin is None:
        raise TrainError(f"{spec_path}: no head {attribute} found as `- attribute: {attribute}`; edit it by hand")
    stop = next((i for i in range(begin + 1, end) if re.match(r"\s*-\s", lines[i])
                 and len(lines[i]) - len(lines[i].lstrip()) <= len(indent) - 2), end)
    at = next((i for i in range(begin, stop) if re.match(rf"\s*(-\s+)?{key}\s*:", lines[i])), None)
    flow = "[" + ", ".join(_scalar(name) for name in names) + "]"
    if at is not None:
        if not lines[at].split("#", 1)[0].split(":", 1)[1].strip():
            raise TrainError(f"{spec_path}: heads {attribute} {key} is a block list; edit it by hand")
        comment = re.search(r"\s+#.*$", lines[at].rstrip("\n"))
        lines[at] = f"{indent}{key}: {flow}{comment.group(0) if comment else ''}\n"
    else:
        after = next((i for i in range(begin, stop) if re.match(r"\s*(-\s+)?classes\s*:", lines[i])), begin)
        lines.insert(after + 1, f"{indent}{key}: {flow}\n")
    new_text = "".join(lines)
    try:
        written = yamlio.load(new_text)
    except Exception:
        written = None
    wanted = {**document, "heads": [{**item, key: list(names)} if item.get("attribute") == attribute else item
                                    for item in document["heads"]]}
    if written != wanted:
        raise TrainError(f"{spec_path}: rewriting heads {attribute} {key} did not give {names}; edit it by hand")
    fd, name = paths.temporary_file(spec_path)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(new_text)
    os.replace(name, spec_path)


def write_sources(repo: Path, model_id: str, names: list[str]) -> None:
    """train update <id> source add|remove。"""
    write_data_list(repo, model_id, "sources", names)


def write_data_list(repo: Path, model_id: str, key: str, names: list[str]) -> None:
    """改写 model.yaml 的 data.<key> 列表，写成一行流式列表；data 段中的其他内容与
    文件的其余部分不变。改写后重新读取，除 data.<key> 外与原来完全相同才写入，否则请人手改。"""
    from dsf import yamlio
    spec_path = path(repo, model_id)
    text = spec_path.read_text(encoding="utf-8")
    document = yamlio.load(text)
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if re.match(r"data\s*:\s*(#.*)?$", line)), None)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() and lines[i][0] not in " \t#"),
               len(lines)) if start is not None else None
    at = next((i for i in range(start + 1, end) if re.match(rf"\s+{key}\s*:", lines[i])), None) \
        if start is not None else None
    if at is None:
        raise TrainError(f"{spec_path}: no data.{key} to rewrite; edit it by hand")
    indent = re.match(r"(\s+)", lines[at]).group(1)
    comment = re.search(r"\s+#.*$", lines[at].rstrip("\n"))   # 名称不含 #：行尾注释保留
    comment = comment.group(0) if comment else ""
    stop = at + 1
    if not lines[at].split("#", 1)[0].split(":", 1)[1].strip():   # 块列表：后面缩进更深的项一起换掉
        while stop < end and re.match(rf"{indent}\s*-\s", lines[stop]):
            stop += 1
    flow = "[" + ", ".join(_scalar(name) for name in names) + "]"
    new_text = "".join(lines[:at]) + f"{indent}{key}: {flow}{comment}\n" + "".join(lines[stop:])
    try:
        written = yamlio.load(new_text)
    except Exception:
        written = None
    if written != {**document, "data": {**document["data"], key: list(names)}}:
        raise TrainError(f"{spec_path}: rewriting data.{key} did not give {names}; edit it by hand")
    fd, name = paths.temporary_file(spec_path)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(new_text)
    os.replace(name, spec_path)


def skeleton(model_id: str, task: str, classes: list[str], display_name: str = "", parent: str = "",
             parent_classes: list[str] | None = None, attribute: str = "",
             heads: list[tuple[str, list[str]]] | None = None, ignore: list[str] | None = None) -> str:
    tasks.get(task)  # 尚未支持的任务在生成规格时就报告，而不是到训练时
    if heads:
        return _heads_skeleton(model_id, task, classes, display_name, parent, parent_classes, attribute, heads,
                               ignore or [])
    if ignore:
        raise TrainError("--ignore-class goes with --head")
    if not classes or len(set(classes)) != len(classes) or not all(c.strip() for c in classes):
        raise TrainError("give at least one class, each once (--class or --classes-file)")
    lines = "".join(f"  - {_scalar(name)}\n" for name in classes)
    second_stage = (parent, parent_classes, attribute)
    if task != "classify":
        if any(second_stage):
            raise TrainError("--parent, --parent-class and --attribute are only for --task classify")
        return SKELETON.format(model_id=model_id, display_name=display_name or model_id, task=task, classes=lines)
    if not all(second_stage):
        raise TrainError("a classify model is a second-stage model: give --parent <model>, --parent-class <class> "
                         "(repeat) and --attribute <box attribute whose values are the classes>")
    return CLASSIFY_SKELETON.format(
        model_id=model_id, display_name=display_name or model_id, classes=lines, parent=_scalar(parent),
        parent_classes="".join(f"    - {_scalar(name)}\n" for name in parent_classes), attribute=_scalar(attribute))


def _heads_skeleton(model_id: str, task: str, classes: list[str], display_name: str, parent: str,
                    parent_classes: list[str] | None, attribute: str, heads: list[tuple[str, list[str]]],
                    ignore: list[str]) -> str:
    if task != "classify" or classes or attribute:
        raise TrainError("--head is for --task classify and replaces --class and --attribute")
    if not parent or not parent_classes:
        raise TrainError("a multi-head model is a second-stage model: give --parent <model> and --parent-class "
                         "<class> (repeat)")
    if len({name for name, _ in heads}) != len(heads):
        raise TrainError("each --head names another attribute")
    blocks = []
    for name, values in heads:
        if len(values) < 2 or len(set(values)) != len(values) or not all(v.strip() for v in values):
            raise TrainError(f"--head {name}: give at least two values, each once (--head <attribute>=<v1>,<v2>…)")
        kept = [value for value in ignore if value not in values]
        blocks.append(f"  - attribute: {_scalar(name)}\n    classes: [{', '.join(_scalar(v) for v in values)}]\n"
                      f"    ignore_classes: [{', '.join(_scalar(v) for v in kept)}]\n")
    return HEADS_SKELETON.format(
        model_id=model_id, display_name=display_name or model_id, parent=_scalar(parent),
        parent_classes="".join(f"    - {_scalar(name)}\n" for name in parent_classes), heads="".join(blocks))


def _scalar(value: str) -> str:
    """类别名写成 YAML 标量：含有 YAML 特殊字符时加双引号。"""
    special = set(":#{}[],&*!|>'\"%@`") | {" "}
    try:
        float(value)
        numeric = True
    except ValueError:
        numeric = False
    if numeric or value != value.strip() or set(value) & special or \
            value.lower() in ("yes", "no", "on", "off", "true", "false", "null", "~"):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return value

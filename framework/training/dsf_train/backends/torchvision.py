"""torchvision 后端：多头二级分类（docs/training.md §12.1）。

Ultralytics 的分类是单标签（ImageFolder、一个分类头、一个 softmax），多头需要的数据集、头、损失、验证与导出它都
没有；这里用 torchvision 的 ImageNet 骨干加每个头一个线性层，训练循环、评估、推理与导出都在本后端内，只依赖
训练镜像中固定版本的 torch 与 torchvision。

模块级不导入 torch：视图、选项检查与预训练权重表在没有训练依赖的环境中也能测试；训练、评估、推理与导出在
torchvision_model 中，只在训练镜像中运行。

视图：<划分>/<来源>__<图片>__<对象序号>.png（裁剪拉伸到网络输入，与 nvinfer process-mode=2 相同）与
<划分>/labels.json（文件 → 各头的取值号，None 表示这个头被屏蔽），视图根目录的 view.json 记录各头与输入尺寸。
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import media, paths
from ..errors import TrainError
from ..tasks import classify

NAME = "torchvision"
TASKS = ("classify",)
HEADS = True   # 训练多头模型（model.yaml 的 heads）
LAYOUTS = {"classify": ("softmax",)}
BEST = "weights/best.pt"
LAST = "weights/last.pt"
VIEW_RECORD = "view.json"
LABELS = "labels.json"
# torchvision 0.20.1 的 ImageNet 权重：文件名（含 torch.hub 校验的哈希前缀）→ (架构, 下载地址)。
# 权重放在训练根目录的 pretrained/；不在时从这个固定地址下载，torch.hub 按文件名中的哈希前缀校验。
PRETRAINED = {
    "resnet18-f37072fd.pth": "resnet18",
    "resnet34-b627a593.pth": "resnet34",
    "resnet50-11ad3fa6.pth": "resnet50",
    "mobilenet_v3_large-5c1a4163.pth": "mobilenet_v3_large",
    "mobilenet_v3_small-047dcff4.pth": "mobilenet_v3_small",
    "efficientnet_b0_rwightman-7f5810bc.pth": "efficientnet_b0",
    "convnext_tiny-983f1562.pth": "convnext_tiny",
    "regnet_y_800mf-58fc7688.pth": "regnet_y_800mf",
}
PRETRAINED_URL = "https://download.pytorch.org/models/"
# train.options：名称 → (检查, 说明, 默认值)。本后端自己实现训练循环，只接受它认识的参数。
OPTIONS = {
    "epochs": (lambda v: _integer(v) and v >= 1, "an integer >= 1", 60),
    "batch": (lambda v: _integer(v) and v >= 1, "an integer >= 1", 64),
    "patience": (lambda v: _integer(v) and v >= 1, "an integer >= 1 (epochs without a better val recall)", 15),
    "lr": (lambda v: _number(v) and v > 0, "a positive number", 0.001),
    "weight_decay": (lambda v: _number(v) and v >= 0, "a number >= 0", 0.0001),
    "dropout": (lambda v: _number(v) and 0 <= v < 1, "a number in [0, 1)", 0.2),
    "workers": (lambda v: _integer(v) and v >= 0, "an integer >= 0", 4),
    "seed": (lambda v: _integer(v), "an integer", 0),
    "amp": (lambda v: isinstance(v, bool), "true or false", True),
    # 增强：随机裁取不小于 scale 的面积（宽高比 0.9–1.1）再拉伸回输入，水平翻转的概率，亮度/对比度/饱和度的抖动。
    "scale": (lambda v: _number(v) and 0 < v <= 1, "a number in (0, 1]", 0.8),
    "fliplr": (lambda v: _number(v) and 0 <= v <= 1, "a number in [0, 1]", 0.5),
    "jitter": (lambda v: _number(v) and 0 <= v < 1, "a number in [0, 1)", 0.2),
    "device": (lambda v: isinstance(v, (str, int)) and not isinstance(v, bool), "a device such as 0, 1 or cpu",
               None),
    # 训练尺寸只能是网络输入：视图中的裁剪已经拉伸到 input（train run 在没有给出时按 input 补上）。
    "imgsz": (lambda v: _integer(v) and v >= 1, "the input size", None),
}
# 一次推理的裁剪数。
PREDICT_CHUNK = 256


def _integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_options(options: dict) -> list[str]:
    problems = []
    for key, value in options.items():
        if key not in OPTIONS:
            problems.append(f"{key} is not an option of backend {NAME} (known: {', '.join(OPTIONS)})")
        elif not OPTIONS[key][0](value):
            problems.append(f"{key} must be {OPTIONS[key][1]}")
    return problems


def settings(options: dict) -> dict:
    """生效的参数：给出的值，其余取默认值。"""
    return {key: options.get(key, default) for key, (_, _, default) in OPTIONS.items()}


def pretrained(name: str) -> tuple[str, str, str]:
    """预训练权重文件名 → (架构, 下载地址, 哈希前缀)。"""
    if name not in PRETRAINED:
        raise TrainError(f"train.weights {name!r} is not a torchvision ImageNet weight file this backend knows "
                         f"({', '.join(PRETRAINED)}); or give run:<run> or an absolute path")
    return PRETRAINED[name], PRETRAINED_URL + name, Path(name).stem.rsplit("-", 1)[1]


def version() -> dict:
    import torch
    import torchvision
    return {"torch": torch.__version__, "torchvision": torchvision.__version__}


def sample_name(sample: dict) -> str:
    return f"{sample['source']}__{sample['image']}"


def data_path(task: str, view: Path) -> Path:
    return view


def write_view(task: str, manifest: dict, root: Path, view: Path, location: Path) -> None:
    """每个对象裁剪并拉伸到网络输入（manifest 的 input），按划分写出 PNG 与 labels.json。训练划分中某个头缺少
    某个取值时按该头的 allow_unseen 告警或报错。只含测试样本的视图（按来源的分片评估）不检查。"""
    if "heads" not in manifest:
        raise TrainError(f"backend {NAME} trains multi-head models; the dataset has no heads")
    width, height = manifest["input"]["width"], manifest["input"]["height"]
    heads = manifest["heads"]
    labels: dict[str, dict] = {split: {} for split in ("train", "val", "test")}
    counts = {split: [[0] * len(head["classes"]) for head in heads] for split in labels}
    for split in labels:
        (view / split).mkdir(parents=True, exist_ok=True)
    for sample in manifest["samples"]:
        image = paths.source_dir(root, sample["source"]) / sample["image"]
        stem = Path(sample_name(sample)).stem
        for number, item in enumerate(sample["objects"]):
            name = f"{stem}__{number}.png"
            media.crop(image, item["box"], width, height).save(view / sample["split"] / name)
            labels[sample["split"]][name] = item["values"]
            for index, value in enumerate(item["values"]):
                if value is not None:
                    counts[sample["split"]][index][value] += 1
    for split, found in labels.items():
        paths.write_json(view / split / LABELS, dict(sorted(found.items())))
    paths.write_json(view / VIEW_RECORD, {"heads": [{"attribute": h["attribute"], "classes": h["classes"]}
                                                    for h in heads], "input": manifest["input"]})
    if labels["train"]:
        missing = []
        for head, row in zip(heads, counts["train"]):
            attribute = head["attribute"]
            required = classify.missing_train_values(attribute, head["classes"], row, head.get("allow_unseen", []))
            missing.extend(classify.value_name(attribute, value) for value in required)
        if missing:
            raise TrainError(f"the train split has no samples of {', '.join(missing)}: label more boxes with these "
                             "values, or move the value to the ignore_classes of its head. To keep the value "
                             "without train samples, list it in that head's allow_unseen")


def view_record(view: Path) -> dict:
    return json.loads((view / VIEW_RECORD).read_text(encoding="utf-8"))


def crops(view: Path, split: str) -> list[tuple[Path, list[int | None]]]:
    """一个划分的样本：(文件, 各头的取值号)，按文件名排序。文件名是 <来源>__<图片名>__<对象序号>.png。"""
    path = view / split / LABELS
    if not path.is_file():
        return []
    found = json.loads(path.read_text(encoding="utf-8"))
    return [(view / split / name, values) for name, values in sorted(found.items())]


def train(task: str, data: Path, weights: Path, options: dict, directory: Path, resume: bool,
          workdir: Path, class_weights: list | None = None) -> Path:
    """训练到 directory，返回最佳权重。resume 时 weights 是中断时的 last.pt，从中恢复参数与进度。
    class_weights 按头给出（每个头一个按取值号的列表，或 None）。"""
    from . import torchvision_model
    return torchvision_model.train(data, weights, options, directory, resume, workdir, class_weights)


def evaluate(task: str, weights: Path, data: Path, split: str, options: dict, directory: Path,
             workdir: Path) -> dict:
    """在一个划分上评估：每个头的混淆矩阵写到 directory/confusion.json，返回 tasks.classify.head_metrics 的结果。"""
    found = crops(data, split)
    predictions = list(predict(task, weights, [path for path, _ in found], options, 0.0, workdir, agnostic=False))
    record = view_record(data)
    spec = {"heads": record["heads"]}
    outcomes = classify.head_outcomes(found, predictions)
    result = classify.head_metrics(outcomes, spec)
    directory.mkdir(parents=True, exist_ok=True)
    matrices = {}
    for head, items in zip(record["heads"], outcomes or [[] for _ in record["heads"]]):
        size = len(head["classes"])
        matrix = [[0] * size for _ in range(size)]
        for truth, probs in items:
            matrix[truth][max(range(size), key=lambda index: probs[index])] += 1
        matrices[head["attribute"]] = {"classes": head["classes"], "matrix[true][predicted]": matrix}
    paths.write_json(directory / "confusion.json", matrices)
    return result


def predict(task: str, weights: Path, images: list[Path], options: dict, conf: float, workdir: Path, *,
            agnostic: bool):
    """images 是已裁剪、已拉伸到输入尺寸的样本；每张产出一项 {"heads": [{"class", "score", "probs"}, …]}，
    按权重中各头的顺序。conf 与 agnostic 对分类没有意义。"""
    from . import torchvision_model
    yield from torchvision_model.predict(weights, images, options)


def export(task: str, weights: Path, layout: str, size: tuple[int, int], settings_: dict, target: Path,
           workdir: Path) -> None:
    """导出 ONNX：输入 input（RGB、0..1，ImageNet 归一化在图中），每个头一个 softmax 输出 output_<序号>。"""
    if layout not in LAYOUTS.get(task, ()):
        raise ValueError(f"backend {NAME} cannot export task {task} with output layout {layout}")
    from . import torchvision_model
    torchvision_model.export(weights, size, settings_, target)


def reference(task: str, weights: Path, layout: str, batch):
    """原生推理（PyTorch，CPU）：按头排列的 softmax 概率数组，与导出的 ONNX 比较。"""
    from . import torchvision_model
    return torchvision_model.reference(weights, batch)

"""torchvision 后端的模型、训练循环、推理与导出（docs/training.md §12.1）。只在训练镜像中导入。

模型：torchvision 的 ImageNet 骨干（去掉原分类层）→ dropout → 每个头一个线性层，输出各头的 logits。输入是 RGB、
取值 0..1（与 nvinfer 的 net-scale-factor=1/255 相同），ImageNet 的 mean/std 归一化在模型内：nvinfer 只能做
标量缩放与按通道减均值，不能按通道除以标准差。

损失：每个头的交叉熵只算这个头有取值的样本（取值号 -1 表示屏蔽），按头的类别权重加权，再对这一批中有样本的
头取平均。最佳检查点与早停按验证划分上各头宏平均 recall 的平均（与评估和门槛中的 recall 是同一个量）。

检查点（weights/best.pt 只含模型，weights/last.pt 另含优化器与进度，用于续训）：
  {"format", "version", "arch", "heads": [{"attribute", "classes"}], "input", "dropout", "state_dict", …}
"""

from __future__ import annotations

import csv
import os
import random
from pathlib import Path

import numpy
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch import nn
from torchvision.transforms import v2

from ..errors import TrainError
from ..tasks import classify
from . import torchvision as backend

FORMAT = "dsf-torchvision-heads"
VERSION = 1
MEAN = (0.485, 0.456, 0.406)   # torchvision ImageNet 权重的归一化
STD = (0.229, 0.224, 0.225)
RESULTS = "results.csv"


def _strip(model: nn.Module, arch: str) -> tuple[nn.Module, int]:
    """去掉 torchvision 分类网络的最后一层，返回 (骨干, 特征维数)。"""
    if arch.startswith(("resnet", "regnet")):
        dim = model.fc.in_features
        model.fc = nn.Identity()
    elif arch.startswith("mobilenet"):
        dim = model.classifier[0].in_features
        model.classifier = nn.Identity()
    elif arch.startswith("efficientnet"):
        dim = model.classifier[1].in_features
        model.classifier = nn.Identity()
    elif arch.startswith("convnext"):
        dim = model.classifier[2].in_features
        model.classifier[2] = nn.Identity()   # 保留 LayerNorm2d 与 Flatten
    else:
        raise TrainError(f"backend {backend.NAME} has no rule for architecture {arch}")
    return model, dim


class HeadsNet(nn.Module):
    def __init__(self, arch: str, sizes: list[int], dropout: float, pretrained: dict | None = None):
        super().__init__()
        model = getattr(torchvision.models, arch)(weights=None)
        if pretrained is not None:
            model.load_state_dict(pretrained)
        self.backbone, dim = _strip(model, arch)
        self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList(nn.Linear(dim, size) for size in sizes)

    def forward(self, inputs):
        features = torch.flatten(self.backbone((inputs - self.mean) / self.std), 1)
        features = self.dropout(features)
        return [head(features) for head in self.heads]


class Probabilities(nn.Module):
    """导出与一致性比较用：每个头的 softmax 概率（nvinfer 内置的分类解析把输出当作概率）。"""

    def __init__(self, net: HeadsNet):
        super().__init__()
        self.net = net

    def forward(self, inputs):
        return tuple(logits.softmax(dim=1) for logits in self.net(inputs))


def _device(value) -> torch.device:
    """train.options 的 device（例如 1、"0,1" 或 cpu）→ torch 设备；多卡只用第一张（模型小，不做数据并行）。"""
    if value is None or str(value).strip() == "":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    text = str(value).split(",")[0].strip()
    if text == "cpu":
        return torch.device("cpu")
    if "," in str(value):
        print(f"  note: backend {backend.NAME} trains on one device; using {text} of {value}", flush=True)
    return torch.device(f"cuda:{text}" if text.isdigit() else text)


def _load(weights: Path, device: torch.device) -> tuple[HeadsNet, dict]:
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != FORMAT:
        raise TrainError(f"{weights} is not a checkpoint of backend {backend.NAME}")
    net = HeadsNet(checkpoint["arch"], [len(h["classes"]) for h in checkpoint["heads"]], checkpoint["dropout"])
    net.load_state_dict(checkpoint["state_dict"])
    return net.to(device).eval(), checkpoint


def _pretrained(weights: Path) -> dict:
    """pretrained/ 中的 torchvision 权重；不在时从固定地址下载，torch.hub 按文件名中的哈希前缀校验。"""
    arch, url, prefix = backend.pretrained(weights.name)
    if not weights.is_file():
        weights.parent.mkdir(parents=True, exist_ok=True)
        temporary = weights.with_name(f".{weights.name}.download")
        print(f"  downloading {url} to {weights}", flush=True)
        torch.hub.download_url_to_file(url, str(temporary), hash_prefix=prefix, progress=False)
        os.replace(temporary, weights)
    return {"arch": arch, "state": torch.load(weights, map_location="cpu", weights_only=True)}


def _initial(weights: Path, heads: list[dict], dropout: float) -> tuple[HeadsNet, str]:
    """起点：torchvision 的 ImageNet 权重（按文件名），或本后端的检查点（run:<run>、绝对路径）。从检查点开始时
    骨干全部继承，头按属性名与取值都相同的继承，其余头重新初始化。"""
    sizes = [len(h["classes"]) for h in heads]
    if weights.name in backend.PRETRAINED:
        found = _pretrained(weights)
        return HeadsNet(found["arch"], sizes, dropout, found["state"]), found["arch"]
    previous, checkpoint = _load(weights, torch.device("cpu"))
    net = HeadsNet(checkpoint["arch"], sizes, dropout)
    net.backbone.load_state_dict(previous.backbone.state_dict())
    old = {(h["attribute"], tuple(h["classes"])): index for index, h in enumerate(checkpoint["heads"])}
    inherited = []
    for index, head in enumerate(heads):
        found = old.get((head["attribute"], tuple(head["classes"])))
        if found is not None:
            net.heads[index].load_state_dict(previous.heads[found].state_dict())
            inherited.append(head["attribute"])
    print(f"  starting from {weights}: backbone and heads {', '.join(inherited) or '(none)'} inherited", flush=True)
    return net, checkpoint["arch"]


class Crops(torch.utils.data.Dataset):
    def __init__(self, items: list[tuple[Path, list]], transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, values = self.items[index]
        with Image.open(path) as image:
            inputs = self.transform(image.convert("RGB"))
        return inputs, torch.tensor([-1 if v is None else v for v in values], dtype=torch.long)


def _plain():
    """与 media.as_input 相同：RGB、uint8 / 255。"""
    return v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])


def _augment(size: tuple[int, int], options: dict):
    jitter = options["jitter"]
    steps = [v2.ToImage()]
    if options["scale"] < 1:
        steps.append(v2.RandomResizedCrop((size[1], size[0]), scale=(options["scale"], 1.0), ratio=(0.9, 1.1),
                                          antialias=True))
    if options["fliplr"] > 0:
        steps.append(v2.RandomHorizontalFlip(options["fliplr"]))
    if jitter > 0:
        steps.append(v2.ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter))
    steps.append(v2.ToDtype(torch.float32, scale=True))
    return v2.Compose(steps)


def head_loss(logits: list, targets, weights: list) -> torch.Tensor:
    """每个头只算有取值的样本（-1 屏蔽），对这一批中有样本的头取平均。"""
    losses = []
    for index, (output, weight) in enumerate(zip(logits, weights)):
        target = targets[:, index]
        mask = target >= 0
        if mask.any():
            losses.append(F.cross_entropy(output[mask].float(), target[mask], weight=weight))
    if not losses:
        return sum(output.sum() for output in logits) * 0.0
    return torch.stack(losses).mean()


@torch.no_grad()
def _outcomes(net: HeadsNet, loader, device: torch.device, count: int) -> list[list]:
    """每个头的 (真实取值号, 概率)，只含有取值的样本。"""
    net.eval()
    result = [[] for _ in range(count)]
    for inputs, targets in loader:
        outputs = net(inputs.to(device, non_blocking=True))
        for index, output in enumerate(outputs):
            probs = output.float().softmax(dim=1).cpu().tolist()
            for truth, row in zip(targets[:, index].tolist(), probs):
                if truth >= 0:
                    result[index].append((truth, row))
    return result


def _recalls(outcomes: list[list], heads: list[dict]) -> dict[str, float]:
    found = classify.head_metrics(outcomes, {"heads": heads})["metrics"]
    return {h["attribute"]: found[f"{h['attribute']}{classify.METRIC_SEPARATOR}recall"]
            for h in heads if f"{h['attribute']}{classify.METRIC_SEPARATOR}recall" in found}


def _save(path: Path, document: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(document, temporary)
    os.replace(temporary, path)


def train(data: Path, weights: Path, options: dict, directory: Path, resume: bool, workdir: Path,
          class_weights: list | None) -> Path:
    record = backend.view_record(data)
    heads = record["heads"]
    size = (record["input"]["width"], record["input"]["height"])
    checkpoint = None
    if resume:
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        options, class_weights = checkpoint["options"], checkpoint["class_weights"]
    settings = backend.settings(options)
    if settings["imgsz"] not in (None, size[0]) or size[0] != size[1]:
        raise TrainError(f"backend {backend.NAME} trains on the input size {size[0]}x{size[1]} (the crops are "
                         f"stretched to it); imgsz {settings['imgsz']} differs")
    device = _device(settings["device"])
    random.seed(settings["seed"])
    numpy.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if checkpoint is None:
        net, arch = _initial(weights, heads, settings["dropout"])
    else:
        arch = checkpoint["arch"]
        net = HeadsNet(arch, [len(h["classes"]) for h in heads], settings["dropout"])
        net.load_state_dict(checkpoint["state_dict"])
    net.to(device)
    head_weights = [None if not w else torch.tensor(w, dtype=torch.float32, device=device)
                    for w in (class_weights or [None] * len(heads))]
    optimizer = torch.optim.AdamW(net.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"],
                                                           eta_min=settings["lr"] * 0.01)
    amp = settings["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best, stale = 0, -1.0, 0
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start, best, stale = checkpoint["epoch"] + 1, checkpoint["best_fitness"], checkpoint["stale"]
        torch.set_rng_state(checkpoint["rng"])
    generator = torch.Generator().manual_seed(settings["seed"] + start)
    train_set = Crops(backend.crops(data, "train"), _augment(size, settings))
    val_set = Crops(backend.crops(data, "val"), _plain())
    loader = torch.utils.data.DataLoader(train_set, batch_size=settings["batch"], shuffle=True, drop_last=False,
                                         num_workers=settings["workers"], generator=generator,
                                         pin_memory=device.type == "cuda",
                                         persistent_workers=settings["workers"] > 0)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=settings["batch"], shuffle=False,
                                             num_workers=settings["workers"], pin_memory=device.type == "cuda")
    (directory / "weights").mkdir(parents=True, exist_ok=True)
    base = {"format": FORMAT, "version": VERSION, "arch": arch, "heads": heads, "input": record["input"],
            "dropout": settings["dropout"]}
    results = directory / RESULTS
    names = [h["attribute"] for h in heads]
    if not results.is_file():
        with results.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(["epoch", "lr", "train/loss", "val/recall_mean",
                                         *[f"val/{name}/recall" for name in names]])
    print(f"  {len(train_set)} train and {len(val_set)} val crops, {len(heads)} heads, {arch} on {device}",
          flush=True)
    for epoch in range(start, settings["epochs"]):
        net.train()
        total, count = 0.0, 0
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = net(inputs)
            loss = head_loss(logits, targets, head_weights)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss) * len(inputs)
            count += len(inputs)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        recalls = _recalls(_outcomes(net, val_loader, device, len(heads)), heads)
        fitness = sum(recalls.values()) / len(recalls) if recalls else 0.0
        improved = fitness > best
        if improved:
            best, stale = fitness, 0
            _save(directory / backend.BEST, {**base, "epoch": epoch, "fitness": fitness,
                                             "state_dict": net.state_dict()})
        else:
            stale += 1
        _save(directory / backend.LAST, {**base, "epoch": epoch, "fitness": fitness, "state_dict": net.state_dict(),
                                         "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                         "scaler": scaler.state_dict(), "best_fitness": best, "stale": stale,
                                         "rng": torch.get_rng_state(), "options": options,
                                         "class_weights": class_weights})
        with results.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow([epoch + 1, f"{lr:.6g}", f"{total / max(count, 1):.5f}", f"{fitness:.5f}",
                                         *[f"{recalls[n]:.5f}" if n in recalls else "" for n in names]])
        heads_text = "  ".join(f"{n} {recalls[n]:.3f}" for n in names if n in recalls)
        print(f"  epoch {epoch + 1}/{settings['epochs']}  loss {total / max(count, 1):.4f}  val recall {heads_text}  "
              f"mean {fitness:.4f}{'  (best)' if improved else ''}", flush=True)
        if stale >= settings["patience"]:
            print(f"  stopping early: val recall has not improved for {stale} epochs (patience)", flush=True)
            break
    return directory / backend.BEST


def predict(weights: Path, images: list[Path], options: dict):
    device = _device(options.get("device"))
    net, _ = _load(weights, device)
    transform = _plain()
    with torch.no_grad():
        for start in range(0, len(images), backend.PREDICT_CHUNK):
            chunk = images[start:start + backend.PREDICT_CHUNK]
            batch = []
            for path in chunk:
                with Image.open(path) as image:
                    batch.append(transform(image.convert("RGB")))
            outputs = [output.float().softmax(dim=1).cpu().tolist() for output in net(torch.stack(batch).to(device))]
            for row in range(len(chunk)):
                heads = []
                for output in outputs:
                    probs = output[row]
                    top = max(range(len(probs)), key=probs.__getitem__)
                    heads.append({"class": top, "score": probs[top], "probs": probs})
                yield [{"heads": heads}]


def reference(weights: Path, batch) -> list:
    net, _ = _load(weights, torch.device("cpu"))
    with torch.no_grad():
        return [output.numpy() for output in Probabilities(net.float())(torch.from_numpy(batch))]


def export(weights: Path, size: tuple[int, int], settings: dict, target: Path) -> None:
    """在 CPU 上导出：输入 input [batch, 3, 高, 宽]，输出 output_<序号> [batch, 取值数]，顺序即头的顺序
    （nvinfer 按 engine 的输出顺序把第 n 个输出层对应 labels.txt 的第 n 行）。simplify 时用 onnxslim 化简。"""
    import onnx
    net, checkpoint = _load(weights, torch.device("cpu"))
    model = Probabilities(net.float()).eval()
    outputs = [f"output_{index}" for index in range(len(checkpoint["heads"]))]
    axes = {"input": {0: "batch"}, **{name: {0: "batch"} for name in outputs}} if settings["dynamic"] else None
    raw = target.with_name(f".{target.name}.raw")
    dummy = torch.zeros(settings["batch"], 3, size[1], size[0], dtype=torch.float32)
    try:
        torch.onnx.export(model, (dummy,), str(raw), input_names=["input"], output_names=outputs,
                          opset_version=settings["opset"], dynamic_axes=axes, do_constant_folding=True, dynamo=False)
        exported = onnx.load(str(raw))
        if settings["simplify"]:
            import onnxslim
            exported = onnxslim.slim(exported)
        found = [output.name for output in exported.graph.output]
        if found != outputs:
            raise ValueError(f"the exported outputs are {found}, expected {outputs} in head order")
        onnx.checker.check_model(exported)
        onnx.save(exported, str(target))
    finally:
        raw.unlink(missing_ok=True)

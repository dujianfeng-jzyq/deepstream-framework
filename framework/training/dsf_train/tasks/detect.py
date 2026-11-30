"""一级检测：矩形框。"""

from __future__ import annotations

from collections import Counter

from .. import xanylabeling
from ..xanylabeling import Annotation

NAME = "detect"
SHAPE = "rectangle"
# 标注工具在图像边缘取点时可能略微越界：容差内裁剪到图像内，超出容差视为标错。
EDGE_TOLERANCE = 2.0
# 测试划分上的指标：名称 → 比较方向。evaluate.gate 只能引用这些名称；每类指标是前两项与精确率、召回率。
METRICS = {"map50_95": "higher", "map50": "higher", "precision": "higher", "recall": "higher"}
# 支持的部署输出布局（由解析插件定义，插件在项目中提供）：唯一输出 [batch, 候选数, 6]，
# 每行 x1, y1, x2, y2, confidence, class_id，坐标为网络输入尺寸下的像素。
LAYOUTS = ("xyxy-confidence-class_id",)
# 导出一致性：原生推理与 ONNX 对同一输入的逐行差异上限。只比较置信度不低于 COMPARE_CONF 的候选
# （低分候选在现场被阈值丢弃）；类别号只在置信度不低于 CLASS_CONF 时比较，低分候选的最高类别分数常常相近。
CONSISTENCY = {"compare_conf": 0.05, "class_conf": 0.25, "max_box_diff": 0.5, "max_conf_diff": 0.001}
# 统计预标注的修正量时，同类别且 IoU 不低于它的人工框视为保留了这个预测。
KEPT_IOU = 0.5


def samples(annotation: Annotation, spec: dict, ignore: set[str]) -> tuple[list[dict], list[str], Counter, list]:
    """返回 (对象, 问题, 不收入的形状按原因计数, 涂灰的框)。对象与涂灰的框都是像素坐标 [x1, y1, x2, y2]。
    ignore 中的标签丢弃（来源中本模型不用的类别与 data.ignore_classes），其余不在 classes 中的标签是错误。
    data.mask（§6.1）的框不收入也不当背景：data.mask.classes 的标签，短边小于 data.mask.min_size 的类别框，
    以及离图像边缘不超过 data.mask.edge 像素的类别框（被画面截断的目标）。
    data.mask.classes 先于 ignore 判断：来源的类别表中可以有它们。"""
    classes = {name: index for index, name in enumerate(spec["classes"])}
    mask = spec["data"].get("mask") or {}
    mask_classes, min_size, edge = set(mask.get("classes") or []), mask.get("min_size", 0), mask.get("edge")
    objects, problems, ignored, masked = [], [], Counter(), []
    for shape in annotation.shapes:
        if shape.shape_type != SHAPE:
            ignored[f"{shape.shape_type or '(none)'} shapes (not used by task {NAME})"] += 1  # 同一来源可能还服务于分割等任务
            continue
        if shape.label not in mask_classes:
            if shape.label in ignore:
                continue
            if shape.label not in classes:
                problems.append(f"unknown class {shape.label!r}")
                continue
        box, problem = rectangle(shape, annotation)
        if problem:
            problems.append(problem)
            continue
        if shape.label in mask_classes:
            masked.append(box)
            ignored[f"boxes masked as {shape.label} (data.mask.classes)"] += 1
        elif min(box[2] - box[0], box[3] - box[1]) < min_size:
            masked.append(box)
            ignored[f"boxes masked for a shorter side below {min_size}px (data.mask.min_size)"] += 1
        elif edge is not None and (min(box[0], box[1]) <= edge or box[2] >= annotation.width - edge
                                   or box[3] >= annotation.height - edge):
            masked.append(box)
            ignored[f"boxes masked for touching the image edge (data.mask.edge {edge}px)"] += 1
        else:
            objects.append({"class": classes[shape.label], "box": box,
                            "difficult": shape.difficult, "attributes": dict(sorted(shape.attributes.items()))})
    return objects, problems, ignored, masked


def rectangle(shape, annotation: Annotation) -> tuple[list[float], str]:
    """矩形形状 → (像素坐标 [x1, y1, x2, y2]，问题)。容差内的越界裁剪到图像内；有问题时框为空。"""
    if len(shape.points) < 2:
        return [], f"{shape.label}: a rectangle needs at least two points"
    xs, ys = [p[0] for p in shape.points], [p[1] for p in shape.points]
    box = [min(xs), min(ys), max(xs), max(ys)]
    limits = (annotation.width, annotation.height)
    if min(box) < -EDGE_TOLERANCE or box[2] > limits[0] + EDGE_TOLERANCE or box[3] > limits[1] + EDGE_TOLERANCE:
        return [], f"{shape.label}: box {[round(v, 1) for v in box]} is outside the {limits[0]}x{limits[1]} image"
    box = [min(max(box[0], 0.0), limits[0]), min(max(box[1], 0.0), limits[1]),
           min(max(box[2], 0.0), limits[0]), min(max(box[3], 0.0), limits[1])]
    if box[2] - box[0] < 1 or box[3] - box[1] < 1:
        return [], f"{shape.label}: box {[round(v, 1) for v in box]} is smaller than one pixel"
    return [round(v, 2) for v in box], ""


def manifest_fields(spec: dict) -> dict:
    """数据集清单中除样本外决定训练结果的规格字段：检测的样本是整图，没有额外字段。"""
    return {}


def source_labels(spec: dict) -> list[str]:
    """来源中必须存在的标签（类别依赖，§15.1）：检测模型的类别就是标注中的类别名。"""
    return spec["classes"]


def consistency_inputs(root, samples: list[dict], spec: dict, limit: int) -> list:
    """导出一致性比较的输入：前 limit 张图片按网络输入尺寸 letterbox。"""
    from .. import media, paths
    width, height = spec["input"]["width"], spec["input"]["height"]
    return [media.letterbox(paths.source_dir(root, s["source"]) / s["image"], width, height) for s in samples[:limit]]


def statistics(samples_: list[dict], spec: dict) -> Counter:
    """类别名 → 实例数。"""
    return Counter(spec["classes"][o["class"]] for sample in samples_ for o in sample["objects"])


def prelabel_shapes(predictions: list[dict], width: int, height: int, classes: list[str]) -> list[dict]:
    """后端的预测 → X-AnyLabeling 矩形，类别号按预标注模型的 classes 换成名称。框裁剪到图像内，坐标保留两位小数，
    置信度写进 score。"""
    shapes = []
    for item in predictions:
        x1, y1, x2, y2 = item["box"]
        box = [round(min(max(x1, 0.0), width), 2), round(min(max(y1, 0.0), height), 2),
               round(min(max(x2, 0.0), width), 2), round(min(max(y2, 0.0), height), 2)]
        shapes.append(xanylabeling.new_shape(classes[item["class"]], SHAPE,
                                             xanylabeling.rectangle_points(box), item.get("score")))
    return shapes


def added_shapes(shapes: list[dict], annotation: Annotation, label: str) -> list[dict]:
    """按类别预标注（§15.4）：标注中已有同类别框（IoU 不低于 KEPT_IOU）的候选不写，重复运行不会叠加。"""
    existing = [_box(s.points) for s in annotation.shapes
                if s.shape_type == SHAPE and s.label == label and len(s.points) >= 2]
    added = []
    for shape in shapes:
        box = _box(shape["points"])
        if all(_iou(box, other) < KEPT_IOU for other in existing):
            added.append(shape)
            existing.append(box)
    return added


def corrections(predicted: list[dict], annotation: Annotation, label: str | None = None) -> Counter:
    """预标注写入的形状与人确认后的标注相比：kept（保留，可能微调了位置）、removed（删除或改了类别）、
    added（人补上的框）。按 IoU 从高到低贪心配对。给出 label 时只看这个类别的框：按类别预标注只写了它。"""
    final = [(shape.label, _box(shape.points)) for shape in annotation.shapes
             if shape.shape_type == SHAPE and len(shape.points) >= 2 and label in (None, shape.label)]
    proposed = [(shape["label"], _box(shape["points"])) for shape in predicted]
    pairs = sorted(((_iou(a[1], b[1]), i, j) for i, a in enumerate(proposed) for j, b in enumerate(final)
                    if a[0] == b[0]), reverse=True)
    used_p, used_f = set(), set()
    for iou, i, j in pairs:
        if iou < KEPT_IOU:
            break
        if i not in used_p and j not in used_f:
            used_p.add(i)
            used_f.add(j)
    return Counter(kept=len(used_p), removed=len(proposed) - len(used_p), added=len(final) - len(used_f))


# 错误复核（docs/training.md §16.1）：模型与标注不一致的框。
GROUP_IOU = 0.5     # 不同类别的预测重叠到这个程度视为模型对同一个目标给出的几个类别
MATCH_IOU = 0.5     # 候选组与标注框配对
LOOSE_IOU = 0.3     # 配不上的组与标注框重叠到这个程度为“框不准”
COVERED = 0.5       # 预测有这么多面积落在忽略、涂灰的框里，就算落在它上面
CONTAINED = 0.8     # 一个框有这么多面积落在另一个里，算包含
CONTAINED_MIN = 0.3  # 包含时小框至少占大框这么多，才算同一个目标
CANDIDATE_FLOOR = 0.01  # 推理保留的最低分数：漏检项附带低于 --conf 的最高同类候选


def mismatches(labeled: list[dict], ignored: list[list[float]], predictions: list[dict], conf: float,
               min_size: float = 0) -> list[dict]:
    """一张图片上预测与标注的不一致。labeled 是标注框 [{"class", "box"}]，ignored 是 data.ignore_classes 与涂灰的框，
    predictions 是按类别分别做 NMS 的预测 [{"class", "box", "score"}]（可以含低于 conf 的低分候选）。
    min_size 是 data.mask.min_size：短边小于它的目标不必标，这样的预测不列为多检。
    返回 [{"kind", "score", "labeled": 标注框的下标或 None, "predicted": [预测，按分数从高到低], "candidate"}]，
    kind 为 class、duplicate、loose、extra、missed；score 是模型的反对程度；candidate 只用于漏检。"""
    confident = sorted((p for p in predictions if p["score"] >= conf), key=lambda p: -p["score"])
    # 落在忽略、涂灰的框上的预测不参与配对：与它相关（_related：重叠或包含，例如贴边的框被预测多框了一截背景），
    # 或者一半以上的面积在框里（小框错开几个像素 IoU 就低于 MATCH_IOU）。例外是它与某个标注框的 IoU 达到 MATCH_IOU、
    # 且不低于与任何忽略框的 IoU：那是标注目标上的预测（标注框紧挨或落在忽略框里），丢掉它会把这个目标误报为漏检。
    def on_target(p: dict) -> bool:
        aside = max((_iou(p["box"], box) for box in ignored), default=0.0)
        return any(_iou(p["box"], item["box"]) >= max(MATCH_IOU, aside) for item in labeled)

    confident = [p for p in confident if on_target(p) or
                 not any(_related(p["box"], box) or _covered(p["box"], box) >= COVERED for box in ignored)]
    # 候选组：按分数从高到低，与某组最高的框重叠到 GROUP_IOU 的并入该组。按类别 NMS 之后同一类别仍可能留下
    # 重叠的框（后端的 NMS 阈值高于 GROUP_IOU），组内每个类别只保留分数最高的一个。
    groups: list[list[dict]] = []
    for prediction in confident:
        group = next((g for g in groups if _iou(g[0]["box"], prediction["box"]) >= GROUP_IOU), None)
        if group is None:
            groups.append([prediction])
        elif all(member["class"] != prediction["class"] for member in group):
            group.append(prediction)

    def overlap(group: list[dict], box: list[float]) -> float:
        return max(_iou(member["box"], box) for member in group)

    def related(group: list[dict], box: list[float]) -> bool:
        return any(_related(member["box"], box) for member in group)

    found, free_groups, free_labels = [], [], set(range(len(labeled)))
    taken: dict[int, int | None] = {}   # 已配上的标注框 → 它在 found 中的项（配上且全对时为 None）
    matched: dict[int, list[dict]] = {}  # 已配上的标注框 → 配给它的组
    for group in groups:
        best = max(free_labels, key=lambda j: (overlap(group, labeled[j]["box"]), -j), default=None)
        if best is None or overlap(group, labeled[best]["box"]) < MATCH_IOU:
            free_groups.append(group)
            continue
        free_labels.discard(best)
        label = labeled[best]["class"]
        others = [member for member in group if member["class"] != label]
        taken[best] = len(found) if others else None
        matched[best] = group
        if not others:
            continue
        if len(others) < len(group):
            found.append({"kind": "duplicate", "score": others[0]["score"], "labeled": best, "predicted": group})
        else:
            found.append({"kind": "class", "score": group[0]["score"], "labeled": best, "predicted": group})
    pairs = sorted(((overlap(group, labeled[j]["box"]), i, j) for i, group in enumerate(free_groups)
                    for j in free_labels
                    if overlap(group, labeled[j]["box"]) >= LOOSE_IOU or related(group, labeled[j]["box"])),
                   key=lambda pair: (-pair[0], pair[1], pair[2]))
    loose_groups = set()
    for value, i, j in pairs:
        if i not in loose_groups and j in free_labels:
            loose_groups.add(i)
            free_labels.discard(j)
            group = free_groups[i]
            taken[j] = len(found)
            matched[j] = group
            found.append({"kind": "loose", "score": group[0]["score"], "labeled": j, "predicted": group})
    for i, group in enumerate(free_groups):
        if i in loose_groups:
            continue
        # 与已配上的标注框相关（重叠或包含）的组：模型在这个目标上多给的框（任何类别，例如只框了组合中的主牌），
        # 并到那一项里，不算多检
        near = [j for j in taken if related(group, labeled[j]["box"])]
        if near:
            j = max(near, key=lambda k: (overlap(group, labeled[k]["box"]), -k))
            if taken[j] is None:
                taken[j] = len(found)
                found.append({"kind": "duplicate", "score": group[0]["score"], "labeled": j,
                              "predicted": list(matched[j])})
            entry = found[taken[j]]
            entry["predicted"] = sorted(entry["predicted"] + group, key=lambda p: -p["score"])
            if entry["kind"] == "duplicate":
                entry["score"] = max(entry["score"], group[0]["score"])
            continue
        box = group[0]["box"]
        if min(box[2] - box[0], box[3] - box[1]) >= min_size:
            found.append({"kind": "extra", "score": group[0]["score"], "labeled": None, "predicted": group})
    # 漏检的候选只取低于 conf 的预测：高于它的都已在某个组中，配给了别的框（例如同一目标上重复的标注框，
    # 那正是要人看的），不能说明模型看到了这一个。
    for j in sorted(free_labels):
        scores = [p["score"] for p in predictions if p["score"] < conf and p["class"] == labeled[j]["class"]
                  and _iou(p["box"], labeled[j]["box"]) >= MATCH_IOU]
        candidate = max(scores, default=None)
        found.append({"kind": "missed", "score": 1.0 - (candidate or 0.0), "labeled": j, "predicted": [],
                      "candidate": candidate})
    return found


def _box(points) -> list[float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _related(a: list[float], b: list[float]) -> bool:
    """两个框是否框的是同一个目标：IoU 达到 MATCH_IOU，或者一个大半落在另一个里（CONTAINED）且占到另一个的
    CONTAINED_MIN 以上（只框了组合中的主牌、或者多框了附牌）。后一条防止大框里另一块没标的小牌被当成同一个目标。"""
    if _iou(a, b) >= MATCH_IOU:
        return True
    in_a, in_b = _covered(a, b), _covered(b, a)
    return max(in_a, in_b) >= CONTAINED and min(in_a, in_b) >= CONTAINED_MIN


def _covered(box: list[float], by: list[float]) -> float:
    """box 的面积中落在 by 里的比例。"""
    w = min(box[2], by[2]) - max(box[0], by[0])
    h = min(box[3], by[3]) - max(box[1], by[1])
    area = (box[2] - box[0]) * (box[3] - box[1])
    return w * h / area if w > 0 and h > 0 and area > 0 else 0.0


def _iou(a: list[float], b: list[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def labels_text(classes: list[str]) -> str:
    """nvinfer 检测网络的 labels.txt：每行一个类别名，行号即类别号。"""
    return "".join(f"{name}\n" for name in classes)


def compare(layout: str, native, exported) -> dict:
    """比较原生推理与导出 ONNX 的输出（同一批输入，形状 [batch, 候选数, 6]），返回差异摘要，passed 为是否一致。
    候选按行对齐：同一个输入位置在两边是同一行。"""
    import numpy
    if layout not in LAYOUTS:
        raise ValueError(f"task {NAME} has no comparison for layout {layout}")
    limits = CONSISTENCY
    if native.shape != exported.shape:
        return {"passed": False, "reason": f"output shapes differ: {list(native.shape)} vs {list(exported.shape)}",
                "limits": limits}
    native, exported = native.reshape(-1, 6).astype(numpy.float64), exported.reshape(-1, 6).astype(numpy.float64)
    rows = numpy.maximum(native[:, 4], exported[:, 4]) >= limits["compare_conf"]
    confident = rows & (native[:, 4] >= limits["class_conf"])
    box = float(numpy.abs(native[rows, :4] - exported[rows, :4]).max()) if rows.any() else 0.0
    conf = float(numpy.abs(native[rows, 4] - exported[rows, 4]).max()) if rows.any() else 0.0
    classes = int((native[confident, 5] != exported[confident, 5]).sum())
    finite = bool(numpy.isfinite(exported).all())
    passed = finite and box <= limits["max_box_diff"] and conf <= limits["max_conf_diff"] and classes == 0
    return {"passed": passed, "candidates": int(rows.sum()), "confident": int(confident.sum()),
            "max_box_diff": box, "max_conf_diff": conf, "class_mismatches": classes, "finite": finite,
            "limits": limits}


def macro_resolution(counts: dict[str, int]) -> tuple[float, str | None]:
    """各类指标的平均（宏平均）中，一个测试实例能造成的最大变化：稀有类别的一个实例使它的指标变化约 1/n，
    平均之后再除以类别数。返回 (变化量, 最稀有的类别)；只算测试划分中有实例的类别。"""
    present = {name: n for name, n in counts.items() if n}
    if not present:
        return 0.0, None
    rarest = min(present, key=lambda name: (present[name], name))
    return 1 / (len(present) * present[rarest]), rarest


def resolution(metric: str, counts: dict[str, int]) -> tuple[float, str | None]:
    """发布门槛能分辨的最小变化（见 publish.check_gate）：检测的全部指标都是各类的平均。"""
    return macro_resolution(counts)

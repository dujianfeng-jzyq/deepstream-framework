"""二级分类：一级模型检测到的目标再分类（docs/training.md §12）。

样本从父模型来源中父类别的矩形框裁出，类别是框上一个属性的值（data.from_parent.attribute）。一张图片是
manifest 中的一个样本，它的每个对象是一个裁剪；划分沿用图片的采集组，两级模型的测试集来自同一批图片。
不支持整图分类：现在没有需要它的模型，需要时再增加样本的另一种来源。

多头（model.yaml 的 heads，docs/training.md §12.1）：一个模型声明几个属性，每个属性是一个头（自己的取值、忽略值与
类别权重），导出为一个 softmax 输出层。对象的 values 按头给出取值号，取值缺失或被该头忽略时为 None：只屏蔽这个头，
样本仍训练其他头。全部头都为 None 的框不收入。多头模型的“类别”是按头展开的“属性=取值”（classes(spec)），
数据集、run 与发布记录用它判断类别是否相同，统计与每类指标也按它给出；单属性模型就是它的 classes。
总体指标按头命名为 <属性>.<指标>；门槛中不带前缀的指标表示每个头分别检查。
"""

from __future__ import annotations

from collections import Counter

from dsf_deploy import models

from ..xanylabeling import Annotation
from . import detect

NAME = "classify"
SHAPE = detect.SHAPE
# 测试划分上的指标：accuracy 是全部裁剪的 top-1 准确率；recall 与 precision 是各类别的平均（宏平均）。
# 类别常常极不均衡（“遮挡=是”只占百分之几），全猜多数类也有很高的 accuracy，门槛应看 recall。
# 每类只有 recall 与 precision，accuracy 为空。
METRICS = {"accuracy": "higher", "recall": "higher", "precision": "higher"}
# 部署输出布局：唯一输出 [batch, 类别数] 的 softmax 概率（nvinfer 内置的分类解析按概率与
# classifier-threshold 比较）。后端的分类头输出 logits，导出时追加 Softmax。
LAYOUTS = ("softmax",)
# 导出一致性：原生推理与 ONNX 的概率差异上限；最高类别只在它领先第二名超过 max_prob_diff 时比较。
CONSISTENCY = {"max_prob_diff": 0.001}
# nvinfer 只在最高类别的 softmax 概率不低于 classifier-threshold 时给目标分类结果，低于时目标没有结果。
# 评估在这些阈值上扫描（thresholds），发布时对照 nvinfer 配置中的取值（docs/training.md §7）。
THRESHOLD_KEY = "classifier-threshold"
THRESHOLDS = tuple(round(0.05 * step, 2) for step in range(1, 20))
# data.from_parent.min_size 的默认值：短边小于它的框不收入（现场同样太小，无法可靠分类）。
DEFAULT_MIN_SIZE = 16


# 多头：门槛中 <属性>.<指标> 的分隔符；展开的类别名“属性=取值”的分隔符。
METRIC_SEPARATOR = "."
VALUE_SEPARATOR = "="


def from_parent(spec: dict) -> dict:
    return spec["data"]["from_parent"]


def multihead(spec: dict) -> bool:
    return "heads" in spec


def heads(spec: dict) -> list[dict]:
    """单属性模型也按一个头读取。忽略值和允许缺少训练样本的取值在 data 中，类别权重在 train 中。"""
    if multihead(spec):
        return [{"attribute": item["attribute"], "classes": list(item["classes"]),
                 "ignore_classes": list(item.get("ignore_classes") or []),
                 "allow_unseen": list(item.get("allow_unseen", [])), "class_weights": item.get("class_weights")}
                for item in spec["heads"]]
    return [{"attribute": from_parent(spec)["attribute"], "classes": list(spec["classes"]),
             "ignore_classes": list(spec["data"].get("ignore_classes") or []),
             "allow_unseen": list(spec["data"].get("allow_unseen", [])),
             "class_weights": (spec.get("train") or {}).get("class_weights")}]


def head(spec: dict, attribute: str) -> dict:
    found = next((item for item in heads(spec) if item["attribute"] == attribute), None)
    if found is None:
        raise KeyError(attribute)
    return found


def classes(spec: dict) -> list[str]:
    """类别名：单属性模型的 classes；多头模型按头展开为“属性=取值”（与 models.lock.json 相同）。"""
    return models.contract_classes(spec)


def value_name(attribute: str, value: str) -> str:
    return f"{attribute}{VALUE_SEPARATOR}{value}"


def manifest_fields(spec: dict) -> dict:
    """裁剪拉伸到的尺寸与裁剪的来源进入数据集清单：它们变了，同样的标注得到不同的样本。多头另记各头的
    属性、取值与忽略值。allow_unseen 影响视图校验，只在非空时写入，以兼容已有数据集标识。"""
    fields = {"input": spec["input"], "cascade": spec["cascade"], "from_parent": from_parent(spec)}
    if multihead(spec):
        fields["heads"] = [{"attribute": item["attribute"], "classes": item["classes"],
                            "ignore_classes": item["ignore_classes"],
                            **({"allow_unseen": item["allow_unseen"]} if item["allow_unseen"] else {})}
                           for item in heads(spec)]
    elif spec["data"].get("allow_unseen"):
        fields["allow_unseen"] = spec["data"]["allow_unseen"]
    return fields


def missing_train_values(attribute: str, classes: list[str], counts: list[int], allow_unseen: list[str]) -> list[str]:
    """按取值号检查一个头的训练计数。允许缺少的取值逐项告警，其余缺项交给后端一起报错。"""
    missing = []
    for name, count in zip(classes, counts):
        if count:
            continue
        if name in allow_unseen:
            print(f"  {attribute}={name}: no train samples (allow_unseen); the model will not learn it", flush=True)
        else:
            missing.append(name)
    return missing


def metric_names(spec: dict) -> dict:
    """规格可用的指标名 → 比较方向：单属性模型是 METRICS；多头另有每个头的 <属性>.<指标>，不带前缀的名字
    表示每个头。"""
    if not multihead(spec):
        return dict(METRICS)
    names = dict(METRICS)
    for item in spec["heads"]:
        names.update({f"{item['attribute']}{METRIC_SEPARATOR}{name}": way for name, way in METRICS.items()})
    return names


def gated_metrics(spec: dict, name: str) -> list[str]:
    """门槛中的一个指标名实际要检查的指标：多头模型不带前缀时是每个头的同名指标。"""
    if multihead(spec) and name in METRICS:
        return [f"{item['attribute']}{METRIC_SEPARATOR}{name}" for item in heads(spec)]
    return [name]


def source_labels(spec: dict) -> list[str]:
    """来源中必须存在的标签：裁剪来自父模型的这些类别（cascade.classes），模型自己的类别是属性值。"""
    return spec["cascade"]["classes"]


def samples(annotation: Annotation, spec: dict, ignore: set[str]) -> tuple[list[dict], list[str], Counter, list]:
    """返回 (对象, 问题, 不收入的框按原因计数, 涂灰的框：二级分类没有，总是空)。对象是父类别框的裁剪：box 为像素坐标，class 为属性值的类别号。
    ignore 是本模型不用的标签（来源中的其他类别）；data.ignore_classes 是不收入的属性值（例如“未知”）。"""
    if multihead(spec):
        return (*_head_samples(annotation, spec, ignore), [])
    classes = {name: index for index, name in enumerate(spec["classes"])}
    parents = set(source_labels(spec))
    settings = from_parent(spec)
    attribute, min_size = settings["attribute"], settings.get("min_size", DEFAULT_MIN_SIZE)
    ignored_values = set(spec["data"].get("ignore_classes") or [])
    objects, problems, ignored = [], [], Counter()
    for shape in annotation.shapes:
        if shape.shape_type != SHAPE:
            ignored[f"{shape.shape_type or '(none)'} shapes (not used by task {NAME})"] += 1
            continue
        if shape.label in ignore:
            continue
        if shape.label not in parents:
            problems.append(f"unknown class {shape.label!r}")
            continue
        value = shape.attributes.get(attribute)
        if value is None or value == "":
            ignored[f"boxes without attribute {attribute}"] += 1
            continue
        value = str(value)
        if value in ignored_values:
            ignored[f"boxes with {attribute}={value} (data.ignore_classes)"] += 1
            continue
        if value not in classes:
            problems.append(f"{shape.label}: {attribute}={value!r} is neither a class nor in data.ignore_classes")
            continue
        box, problem = detect.rectangle(shape, annotation)
        if problem:
            problems.append(problem)
            continue
        if min(box[2] - box[0], box[3] - box[1]) < min_size:
            ignored[f"boxes smaller than {min_size} px (data.from_parent.min_size)"] += 1
            continue
        objects.append({"class": classes[value], "box": box, "parent": shape.label, "difficult": shape.difficult})
    return objects, problems, ignored, []


def _head_samples(annotation: Annotation, spec: dict, ignore: set[str]) -> tuple[list[dict], list[str], Counter]:
    """多头：对象的 values 按头给出取值号；取值缺失或在该头的 ignore_classes 中时为 None（只屏蔽这个头）。
    任何一个头的取值不被接受都是错误；屏蔽只按收入的框计数。"""
    parents = set(source_labels(spec))
    min_size = from_parent(spec).get("min_size", DEFAULT_MIN_SIZE)
    all_heads = heads(spec)
    indices = [{name: index for index, name in enumerate(item["classes"])} for item in all_heads]
    objects, problems, ignored = [], [], Counter()
    for shape in annotation.shapes:
        if shape.shape_type != SHAPE:
            ignored[f"{shape.shape_type or '(none)'} shapes (not used by task {NAME})"] += 1
            continue
        if shape.label in ignore:
            continue
        if shape.label not in parents:
            problems.append(f"unknown class {shape.label!r}")
            continue
        values, masked, wrong = [], [], False
        for item, index in zip(all_heads, indices):
            attribute = item["attribute"]
            value = shape.attributes.get(attribute)
            if value is None or value == "":
                values.append(None)
                masked.append(f"{attribute}: boxes without the attribute (only this head is masked)")
                continue
            value = str(value)
            if value in item["ignore_classes"]:
                values.append(None)
                masked.append(f"{attribute}: boxes with {attribute}={value} (ignore_classes; only this head is masked)")
                continue
            if value not in index:
                problems.append(f"{shape.label}: {attribute}={value!r} is neither a class nor in the ignore_classes of "
                                "that head")
                wrong = True
                continue
            values.append(index[value])
        if wrong:
            continue
        box, problem = detect.rectangle(shape, annotation)
        if problem:
            problems.append(problem)
            continue
        if min(box[2] - box[0], box[3] - box[1]) < min_size:
            ignored[f"boxes smaller than {min_size} px (data.from_parent.min_size)"] += 1
            continue
        if all(value is None for value in values):
            ignored["boxes whose every head is missing or ignored"] += 1
            continue
        ignored.update(masked)
        objects.append({"values": values, "box": box, "parent": shape.label, "difficult": shape.difficult})
    return objects, problems, ignored


def statistics(samples_: list[dict], spec: dict) -> Counter:
    """类别名 → 裁剪数；多头时按“属性=取值”计（每个头只计它有取值的裁剪）。"""
    if multihead(spec):
        counts = Counter()
        all_heads = heads(spec)
        for sample in samples_:
            for item in sample["objects"]:
                for definition, value in zip(all_heads, item["values"]):
                    if value is not None:
                        counts[value_name(definition["attribute"], definition["classes"][value])] += 1
        return counts
    return Counter(spec["classes"][o["class"]] for sample in samples_ for o in sample["objects"])


def targets(item: dict) -> list[int | None]:
    """对象在各头上的取值号（单属性模型只有一个头）。"""
    return item["values"] if "values" in item else [item["class"]]


def head_outcomes(found: list[tuple[object, list[int | None]]], predictions: list[list[dict]]) -> list[list]:
    """每个头的 (真实取值号, 概率)：found 是裁剪的 (文件, 各头取值号)，predictions 是后端对每个裁剪的输出
    [{"heads": [{"probs"}, …]}]。取值为 None 的头不计。"""
    result: list[list] = []
    for (_, values), [prediction] in zip(found, predictions):
        if not result:
            result = [[] for _ in values]
        for index, (value, output) in enumerate(zip(values, prediction["heads"])):
            if value is not None:
                result[index].append((value, output["probs"]))
    return result


def head_metrics(outcomes: list[list], spec: dict) -> dict:
    """多头：每个头的 (真实取值号, 概率) → {"metrics", "classes"}。总体指标为 <属性>.<指标>（测试划分中这个头
    没有样本时没有），每类指标按展开的类别号。"""
    result, per_class, offset = {}, {}, 0
    all_heads = heads(spec)
    for definition, items in zip(all_heads, outcomes or [[] for _ in all_heads]):
        size = len(definition["classes"])
        matrix = [[0] * size for _ in range(size)]
        for truth, probs in items:
            matrix[truth][max(range(size), key=lambda index: probs[index])] += 1
        found = metrics(matrix)
        if items:
            result.update({f"{definition['attribute']}{METRIC_SEPARATOR}{name}": value
                           for name, value in found["metrics"].items()})
        per_class.update({offset + index: value for index, value in found["classes"].items()})
        offset += size
    return {"metrics": result, "classes": per_class}


def head_thresholds(outcomes: list[list], spec: dict) -> dict:
    """多头：每个头一份阈值扫描。nvinfer 的 classifier-threshold 对每个输出层分别生效（一个头没过阈值只是这个
    头没有结果）。"""
    all_heads = heads(spec)
    return {definition["attribute"]: thresholds(items, definition["classes"])
            for definition, items in zip(all_heads, outcomes or [[] for _ in all_heads])}


def metrics(matrix: list[list[int]]) -> dict:
    """混淆矩阵（matrix[真实][预测] 的计数）→ {"metrics", "classes"}，格式与后端的 evaluate 相同。
    每类只列出测试划分中有样本的类别；宏平均也只算这些类别（没有样本的类别 recall 无从谈起）。"""
    size = len(matrix)
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(size))
    classes = {}
    for index in range(size):
        actual = sum(matrix[index])
        if not actual:
            continue
        predicted = sum(matrix[row][index] for row in range(size))
        classes[index] = {"accuracy": None, "recall": matrix[index][index] / actual,
                          "precision": matrix[index][index] / predicted if predicted else 0.0}
    present = list(classes.values())
    return {"metrics": {"accuracy": correct / total if total else 0.0,
                        "recall": sum(c["recall"] for c in present) / len(present) if present else 0.0,
                        "precision": sum(c["precision"] for c in present) / len(present) if present else 0.0},
            "classes": classes}


def thresholds(outcomes: list[tuple[int, list[float]]], classes: list[str]) -> list[dict]:
    """outcomes 是测试划分每个裁剪的 (真实类别号, softmax 概率)。每个阈值一行：labeled 是得到类别的裁剪
    比例；每类 recall 的分母是该类的全部裁剪（没有得到类别的算未召回），precision 只看得到类别的裁剪，
    该类一个也没有得到时为 None。宏平均与 metrics 相同，只算测试划分中有样本的类别（precision 另外跳过
    None）。与 nvinfer 内置的分类解析相同，最高概率严格大于阈值才得到类别。低于 1/类别数的阈值与不设阈值等效
    （最高概率不会更低），不列出；1/类别数这一行只比不设阈值少了恰好等于它的裁剪。"""
    size = len(classes)
    actual = Counter(truth for truth, _ in outcomes)
    rows = []
    for threshold in THRESHOLDS:
        if threshold * size < 1 - 1e-9:
            continue
        matrix = [[0] * size for _ in range(size)]
        labeled = 0
        for truth, probs in outcomes:
            best = max(range(size), key=lambda index: probs[index])
            if probs[best] > threshold:
                matrix[truth][best] += 1
                labeled += 1
        per_class = {}
        for index in range(size):
            if not actual[index]:
                continue
            predicted = sum(matrix[row][index] for row in range(size))
            per_class[classes[index]] = {"recall": matrix[index][index] / actual[index],
                                         "precision": matrix[index][index] / predicted if predicted else None}
        recalls = [item["recall"] for item in per_class.values()]
        precisions = [item["precision"] for item in per_class.values() if item["precision"] is not None]
        rows.append({"threshold": threshold, "labeled": labeled / len(outcomes) if outcomes else 0.0,
                     "recall": sum(recalls) / len(recalls) if recalls else 0.0,
                     "precision": sum(precisions) / len(precisions) if precisions else None,
                     "classes": per_class})
    return rows


def threshold_lines(rows: list[dict]) -> list[str]:
    """阈值扫描的表格：每行一个阈值，每类给出 recall/precision。"""
    if not rows:
        return []
    from ..dataset import pad
    names = list(rows[0]["classes"])
    lines = [f"  {THRESHOLD_KEY} sweep (crops below it get no class in nvinfer):",
             "    threshold  labeled   recall  precision  " + "  ".join(pad(f"{name} r/p", 9) for name in names)]
    for row in rows:
        lines.append(f"    {row['threshold']:9.2f}  {row['labeled']:6.1%}  {row['recall']:7.4f}  "
                     f"{_number(row['precision']):>9}  " + "  ".join(
                         f"{_number(row['classes'][n]['recall'], 2)}/{_number(row['classes'][n]['precision'], 2)}"
                         for n in names))
    return lines


def threshold_row(rows: list[dict], value: float) -> dict | None:
    return next((row for row in rows if abs(row["threshold"] - value) < 1e-9), None)


def _number(value, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def labels_text(classes: list[str]) -> str:
    """nvinfer 分类网络的 labels.txt：每个输出层一行，类别名以 ; 分隔，位置即类别号。"""
    return ";".join(classes) + "\n"


def labels(spec: dict) -> str:
    """模型的 labels.txt：每个头（输出层）一行。"""
    return "".join(labels_text(names) for names in models.output_classes(spec))


def compare(layout: str, native, exported) -> dict:
    """比较原生推理与导出 ONNX 的 softmax 输出（同一批输入，形状 [batch, 类别数]），返回差异摘要。"""
    import numpy
    if layout not in LAYOUTS:
        raise ValueError(f"task {NAME} has no comparison for layout {layout}")
    limits = CONSISTENCY
    if native.shape != exported.shape:
        return {"passed": False, "reason": f"output shapes differ: {list(native.shape)} vs {list(exported.shape)}",
                "limits": limits}
    native, exported = native.astype(numpy.float64), exported.astype(numpy.float64)
    diff = float(numpy.abs(native - exported).max()) if native.size else 0.0
    ordered = numpy.sort(native, axis=1)
    decided = (ordered[:, -1] - ordered[:, -2] > limits["max_prob_diff"]) if native.shape[1] > 1 else \
        numpy.ones(len(native), dtype=bool)
    mismatches = int((native.argmax(1) != exported.argmax(1))[decided].sum())
    finite = bool(numpy.isfinite(exported).all())
    passed = finite and diff <= limits["max_prob_diff"] and mismatches == 0
    return {"passed": passed, "crops": int(len(native)), "max_prob_diff": diff, "class_mismatches": mismatches,
            "finite": finite, "limits": limits}


def compare_heads(layout: str, native: list, exported: list, attributes: list[str]) -> dict:
    """多头：逐个输出层比较（native 与 exported 是按头排列的 [batch, 取值数] 数组），全部一致才通过。"""
    if len(native) != len(exported):
        return {"passed": False, "reason": f"{len(native)} native outputs vs {len(exported)} exported outputs",
                "limits": CONSISTENCY}
    found = {attribute: compare(layout, one, other) for attribute, one, other in zip(attributes, native, exported)}
    failed = [item for item in found.values() if "reason" in item]
    if failed:
        return {"passed": False, "reason": failed[0]["reason"], "limits": CONSISTENCY, "heads": found}
    return {"passed": all(item["passed"] for item in found.values()),
            "crops": max(item["crops"] for item in found.values()),
            "max_prob_diff": max(item["max_prob_diff"] for item in found.values()),
            "class_mismatches": sum(item["class_mismatches"] for item in found.values()),
            "finite": all(item["finite"] for item in found.values()), "limits": CONSISTENCY, "heads": found}


def consistency_inputs(root, samples: list[dict], spec: dict, limit: int) -> list:
    """导出一致性比较的输入：按顺序取图片中的裁剪，最多 limit 个，与训练样本的生成方式相同。"""
    from .. import media, paths
    width, height = spec["input"]["width"], spec["input"]["height"]
    inputs = []
    for sample in samples:
        image = paths.source_dir(root, sample["source"]) / sample["image"]
        for item in sample["objects"][:limit - len(inputs)]:
            inputs.append(media.as_input(media.crop(image, item["box"], width, height)))
        if len(inputs) >= limit:
            break
    return inputs


def resolution(metric: str, counts: dict[str, int]) -> tuple[float, str | None]:
    """发布门槛能分辨的最小变化（见 publish.check_gate）：accuracy 按全部裁剪计，一个裁剪变化 1/总数；
    recall、precision 是各类的平均。多头的 <属性>.<指标> 只看这个头的取值（counts 的键是“属性=取值”）。"""
    attribute, separator, base = metric.rpartition(METRIC_SEPARATOR)
    if separator and base in METRICS:
        prefix = attribute + VALUE_SEPARATOR
        counts = {name: count for name, count in counts.items() if name.startswith(prefix)}
        metric = base
    if metric == "accuracy":
        total = sum(counts.values())
        return (1 / total if total else 0.0), None
    return detect.macro_resolution(counts)

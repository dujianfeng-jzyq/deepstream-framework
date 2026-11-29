"""train run / train eval：在准备好的数据集上训练，在测试划分上评估（docs/training.md §7）。

runs/<模型>/<run>/
  run.json             规格摘要、数据集、源码版本、后端版本、起点权重、生效的训练参数、状态与评估摘要
  model.yaml           训练时规格的副本
  train/               后端的输出：检查点（best、last）、曲线与日志；train.checkpoint 选定其中一个作为这次 run
                       的权重（weights_path()）
  eval/<数据集标识>/    该数据集测试划分上的 metrics.json 与后端的图表
训练完成后 train/ 不再改变；train eval 只在 eval/ 下增加结果。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from dsf_deploy import models, naming

from . import backends, dataset, paths, spec as specs, tasks, xanylabeling
from .errors import TrainError

SCHEMA = 1
RECORD = "run.json"
SPEC_COPY = "model.yaml"
TRAIN = "train"
EVAL = "eval"
METRICS = "metrics.json"
# 这台训练机默认使用的设备（例如 1，或 0,1），由 scripts/train.sh 传入容器。设备属于机器而不是 run：
# 评估与推理按 --device、TRAIN_DEVICE、run 训练时的设备依次取第一个，训练时 model.yaml 与 --option 没有
# 给出 device 才用它（记入 run.json 的 options）。
DEVICE_ENV = "TRAIN_DEVICE"

# train.weights 以它开头时指另一次完成的 run 的权重：在已有模型上用新数据继续训练。
RUN_WEIGHTS = "run:"


def weights_path(run_dir: Path, record: dict) -> Path:
    """这次 run 的权重：train.checkpoint 选定的检查点。评估、错误复核、预标注、发布与 run:<run> 起点都用它，
    record["weights"]["best_sha256"] 是它的摘要（字段名沿用）。记录中没有 checkpoint 的旧 run 是 best。"""
    backend = backends.get(record["backend"]["name"], record["task"])
    chosen = record.get("weights", {}).get("checkpoint", specs.CHECKPOINT_DEFAULT)
    return run_dir / TRAIN / (backend.LAST if chosen == "last" else backend.BEST)


def start(repo: Path, root: Path, spec: dict, dataset_id: str | None, overrides: dict, command: list[str]) -> str:
    """开始一次训练，返回 run 标识。参数与起点权重的问题在创建 run 目录之前报告。"""
    task = tasks.get(spec["task"])
    backend = backends.get(spec["train"]["backend"], task.NAME)
    problems = backend.check_options(overrides)
    if problems:
        raise TrainError("--option: " + "; ".join(problems))
    dataset_id, directory, manifest = dataset.locate(root, spec, dataset_id)
    if task.NAME == "classify":
        _check_prepared_values(spec, manifest)
    if not any(sample["split"] == "val" for sample in manifest["samples"]):
        raise TrainError(f"the val split of dataset {dataset_id} is empty; training needs validation images "
                         "(import more capture groups, or raise data.split.val)")
    options = {**(spec["train"].get("options") or {}), **overrides}
    # 没有给出训练尺寸时按部署契约的输入尺寸训练。
    options.setdefault("imgsz", max(spec["input"]["width"], spec["input"]["height"]))
    if machine_device():
        options.setdefault("device", machine_device())
    weights, weights_sha256 = _start_weights(root, spec)
    class_weights = _class_weights(spec, task, manifest)

    spec_text = (paths.model_dir(repo, spec["id"]) / models.SPEC).read_text(encoding="utf-8")
    now = datetime.now(timezone.utc)
    digest = hashlib.sha256(json.dumps([spec_text, dataset_id, overrides], ensure_ascii=False,
                                       sort_keys=True).encode("utf-8")).hexdigest()
    run = f"{now:%Y%m%d-%H%M%S}-{digest[:6]}"
    run_dir = paths.run_dir(root, spec["id"], run)
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError:
        raise TrainError(f"{run_dir} already exists; start the run again") from None
    (run_dir / SPEC_COPY).write_text(spec_text, encoding="utf-8")
    record = {
        "schema": SCHEMA, "model": spec["id"], "run": run, "task": task.NAME, "classes": models.contract_classes(spec),
        **({"heads": models.heads(spec)} if "heads" in spec else {}),
        "spec_sha256": hashlib.sha256(spec_text.encode("utf-8")).hexdigest(),
        "dataset": dataset_id, "source_revision": naming.source_revision(repo),
        "backend": {"name": backend.NAME, **backend.version()},
        "weights": {"start": spec["train"]["weights"], "start_sha256": weights_sha256,
                    "checkpoint": spec["train"].get("checkpoint", specs.CHECKPOINT_DEFAULT), "best_sha256": ""},
        "options": options, "overrides": overrides, "command": command, "class_weights": class_weights,
        "status": "running", "error": "", "created_at": _now(), "resumed_at": [], "finished_at": "",
        "evaluations": {},
    }
    # 训练可能持续数小时：先告诉人 run 在哪里、中断后怎样继续。
    print(f"run {run}: {run_dir}\n  if it stops early, continue with: train run {spec['id']} --resume {run}",
          flush=True)
    if class_weights and "heads" in spec:
        for head, weights_ in zip(spec["heads"], class_weights):
            if weights_:
                print(f"  class weights of {head['attribute']}: " + ", ".join(
                    f"{name} {weight:.3g}" for name, weight in zip(head["classes"], weights_)), flush=True)
    elif class_weights:
        print("  class weights: " + ", ".join(f"{name} {weight:.3g}" for name, weight in
                                              zip(spec["classes"], class_weights)), flush=True)
    _train(root, run_dir, record, backend, directory, weights, resume=False)
    return run


def resume(root: Path, spec: dict, run: str) -> None:
    """从中断或失败时的最近检查点继续；参数与数据集沿用这次 run 的记录。"""
    run_dir, record = load(root, spec["id"], run)
    if record["status"] == "completed":
        raise TrainError(f"run {run} is already completed")
    backend = backends.get(record["backend"]["name"], record["task"])
    last = run_dir / TRAIN / backend.LAST
    if not last.is_file():
        raise TrainError(f"run {run} has no checkpoint to resume from ({last}); start a new run")
    dataset_id, directory, _ = dataset.locate(root, spec, record["dataset"])
    record["resumed_at"].append(_now())
    _train(root, run_dir, record, backend, directory, last, resume=True)


def _train(root: Path, run_dir: Path, record: dict, backend, directory: Path, weights: Path, resume: bool) -> None:
    """运行后端，并把结果如实记入 run.json：中断与失败也留下记录，之后可以续训。"""
    record.update(status="running", error="")
    paths.write_json(run_dir / RECORD, record)
    data = backend.data_path(record["task"], directory / paths.VIEW / backend.NAME)
    try:
        best = backend.train(record["task"], data, weights, record["options"], run_dir / TRAIN, resume,
                             root / paths.PRETRAINED, class_weights=record.get("class_weights"))
        if not best.is_file():
            raise TrainError(f"the backend finished without writing {best}")
    except KeyboardInterrupt:
        record.update(status="interrupted", finished_at=_now())
        paths.write_json(run_dir / RECORD, record)
        raise
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}", finished_at=_now())
        paths.write_json(run_dir / RECORD, record)
        raise
    if not record["weights"]["start_sha256"] and weights.is_file():
        record["weights"]["start_sha256"] = paths.sha256(weights)  # 预训练权重在训练时才下载
    chosen = weights_path(run_dir, record)
    if not chosen.is_file():
        record.update(status="failed", error=f"the backend finished without writing {chosen}", finished_at=_now())
        paths.write_json(run_dir / RECORD, record)
        raise TrainError(f"the backend finished without writing {chosen} (train.checkpoint)")
    record["weights"]["best_sha256"] = paths.sha256(chosen)
    record.update(status="completed", finished_at=_now())
    paths.write_json(run_dir / RECORD, record)


def _check_prepared_values(spec: dict, manifest: dict) -> None:
    """显式指定旧数据集时不重建视图。旧清单允许缺少、而当前规格要求存在的取值须按实际训练计数复查。"""
    from .tasks import classify
    required = []
    for head, prepared in zip(classify.heads(spec), manifest.get("heads", [manifest])):
        for name in prepared.get("allow_unseen", []):
            if name not in head["allow_unseen"]:
                required.append(classify.value_name(head["attribute"], name) if "heads" in spec else name)
    if required:
        counts = classify.statistics([s for s in manifest["samples"] if s["split"] == "train"], spec)
        missing = [name for name in required if not counts[name]]
        if missing:
            raise TrainError(f"the train split has no samples of {', '.join(missing)}: the current model.yaml "
                             "must allow those values in allow_unseen to train on this dataset")


def _class_weights(spec: dict, task, manifest: dict) -> list | None:
    """train.class_weights → 按类别号排列的损失权重；没有设置时 None（不加权）。mapping 中没有的类别权重为 1。
    多头模型按头给出（heads[].class_weights，每个头一个列表或 None；都没有设置时 None）。"""
    counts = task.statistics([s for s in manifest["samples"] if s["split"] == "train"], spec)
    if "heads" in spec:
        from .tasks import classify
        found = [_weights(head["class_weights"], head["classes"], counts, head["attribute"])
                 for head in classify.heads(spec)]
        return found if any(found) else None
    return _weights(spec["train"].get("class_weights"), spec["classes"], counts)


def _weights(value, classes: list[str], counts, attribute: str | None = None) -> list[float] | None:
    if value is None:
        return None
    if value != specs.BALANCED:
        return [float(value.get(name, 1.0)) for name in classes]
    keys = [name if attribute is None else f"{attribute}={name}" for name in classes]
    present = [key for key in keys if counts[key]]
    total = sum(counts[key] for key in present)
    # 只对有训练样本的取值做反比加权。缺样本的取值没有损失目标，保留中性权重 1，避免除零。
    return [total / (len(present) * counts[key]) if counts[key] else 1.0 for key in keys]


def _start_weights(root: Path, spec: dict) -> tuple[Path, str]:
    """train.weights → (权重路径, sha256)。预训练权重的文件名在 pretrained/ 下查找，没有时由后端下载，
    sha256 在训练后补记。"""
    value = spec["train"]["weights"]
    if value.startswith(RUN_WEIGHTS):
        run = value[len(RUN_WEIGHTS):]
        run_dir, record = load(root, spec["id"], run)
        if record["status"] != "completed":
            raise TrainError(f"train.weights: run {run} is {record['status']}, not completed")
        chosen = weights_path(run_dir, record)
        return chosen, paths.sha256(chosen)
    path = Path(value)
    if path.is_absolute():
        if not path.is_file():
            raise TrainError(f"train.weights: {path} does not exist")
        return path, paths.sha256(path)
    if len(path.parts) != 1:
        raise TrainError(f"train.weights: {value!r} must be a pretrained file name, run:<run> or an absolute path")
    path = root / paths.PRETRAINED / value
    return path, paths.sha256(path) if path.is_file() else ""


def load(root: Path, model_id: str, run: str) -> tuple[Path, dict]:
    run_dir = paths.run_dir(root, model_id, run)
    if not (run_dir / RECORD).is_file():
        raise TrainError(f"run {run} of {model_id} does not exist under {run_dir.parent}")
    return run_dir, json.loads((run_dir / RECORD).read_text(encoding="utf-8"))


def machine_device() -> str | None:
    return os.environ.get(DEVICE_ENV, "").strip() or None


def inference_options(options: dict, device: str | None = None) -> dict:
    """评估与推理用的参数：run 的参数，设备换成 device 或这台机器的默认设备（都没有时沿用训练时的设备，
    训练时的 GPU 可能已被别的任务占用）。"""
    device = device or machine_device()
    return {**options, **({"device": device} if device else {})}


def evaluate(root: Path, spec: dict, run: str, dataset_id: str | None = None, device: str | None = None) -> dict:
    """在数据集（默认最近一次 prepare）的测试划分上评估一次完成的 run，写入 eval/<数据集>/metrics.json。
    换用新数据集评估旧 run，是比较新旧模型的方式：测试集只增不换（§6）。device 只改变这次评估用的设备。"""
    run_dir, record = load(root, spec["id"], run)
    if record["status"] != "completed":
        raise TrainError(f"run {run} is {record['status']}; only completed runs can be evaluated")
    if record["classes"] != models.contract_classes(spec):
        raise TrainError(f"run {run} was trained with other classes than {spec['id']}/model.yaml has now")
    dataset_id, directory, manifest = dataset.locate(root, spec, dataset_id)
    test = [sample for sample in manifest["samples"] if sample["split"] == "test"]
    if not test:
        raise TrainError(f"the test split of dataset {dataset_id} is empty; nothing to evaluate on "
                         "(import more capture groups, or raise data.split.test)")
    task = tasks.get(record["task"])
    backend = backends.get(record["backend"]["name"], task.NAME)
    output = run_dir / EVAL / dataset_id
    result = backend.evaluate(task.NAME, weights_path(run_dir, record),
                              backend.data_path(task.NAME, directory / paths.VIEW / backend.NAME), "test",
                              inference_options(record["options"], device),
                              output / backend.NAME, root / paths.PRETRAINED)
    sweep = _thresholds(root, spec, task, backend, run_dir, directory, record, device)
    slices = _slices(root, spec, task, backend, run_dir, manifest, test, record, device, output)
    instances = task.statistics(test, spec)
    classes = []
    for index, name in enumerate(models.contract_classes(spec)):
        found = result["classes"].get(index)
        classes.append({"name": name, "instances": instances[name],
                        **{metric: (found or {}).get(metric) for metric in task.METRICS}})
    document = {"schema": SCHEMA, "run": run, "dataset": dataset_id, "split": "test", "images": len(test),
                "groups": len({sample["group"] for sample in test}), "metrics": result["metrics"],
                "classes": classes, **({"task": task.NAME, "thresholds": sweep} if sweep is not None else {}),
                **({"slices": slices} if slices else {}),
                "backend": {"name": backend.NAME, **backend.version()}, "evaluated_at": _now()}
    paths.write_json(output / METRICS, document)
    record["evaluations"][dataset_id] = result["metrics"]
    paths.write_json(run_dir / RECORD, record)
    return document


def _slices(root: Path, spec: dict, task, backend, run_dir: Path, manifest: dict, test: list[dict],
            record: dict, device: str | None, output: Path) -> dict:
    """evaluate.slices 中的分片：按来源时，测试划分有两个以上来源才逐个来源评估（只有一个来源时就是总体）。
    每个来源写一份只含它的测试图片的视图，评估后删除。返回 {"source": {来源: {"images", "metrics", "classes"}}}。"""
    wanted = (spec.get("evaluate") or {}).get("slices") or []
    by_source: dict[str, list[dict]] = {}
    for sample in test:
        by_source.setdefault(sample["source"], []).append(sample)
    if "source" not in wanted or len(by_source) < 2:
        return {}
    result = {}
    for source, samples in sorted(by_source.items()):
        base = output / "slices" / f"source-{source}"
        view = base / paths.VIEW / backend.NAME
        shutil.rmtree(view, ignore_errors=True)
        backend.write_view(task.NAME, {**task.manifest_fields(spec), "classes": record["classes"],
                                       "samples": samples}, root, view, view)
        evaluated = backend.evaluate(task.NAME, weights_path(run_dir, record), backend.data_path(task.NAME, view),
                                     "test", inference_options(record["options"], device), base / backend.NAME,
                                     root / paths.PRETRAINED)
        shutil.rmtree(base / paths.VIEW, ignore_errors=True)
        instances = task.statistics(samples, spec)
        result[source] = {"images": len(samples), "metrics": evaluated["metrics"],
                          "classes": [{"name": name, "instances": instances[name],
                                       **{m: (evaluated["classes"].get(index) or {}).get(m) for m in task.METRICS}}
                                      for index, name in enumerate(models.contract_classes(spec))
                                      if instances[name]]}
    return {"source": result}


def _thresholds(root: Path, spec: dict, task, backend, run_dir: Path, directory: Path, record: dict,
                device: str | None) -> list[dict] | None:
    """任务有部署时的置信度阈值（分类的 classifier-threshold）时，在测试划分上逐个裁剪推理并扫描阈值。
    多头模型每个头一份（{属性: 扫描}）。"""
    if not hasattr(task, "thresholds"):
        return None
    found = backend.crops(directory / paths.VIEW / backend.NAME, "test")
    predictions = backend.predict(task.NAME, weights_path(run_dir, record), [path for path, _ in found],
                                  inference_options(record["options"], device), 0.0, root / paths.PRETRAINED,
                                  agnostic=False)
    if "heads" in spec:
        return task.head_thresholds(task.head_outcomes(found, list(predictions)), spec)
    outcomes = [(actual, prediction["probs"]) for (_, actual), [prediction] in zip(found, predictions)]
    return task.thresholds(outcomes, spec["classes"])


def evaluate_as(root: Path, spec: dict, run: str, dataset_id: str, mapping: dict[str, str],
                device: str | None = None) -> dict:
    """在按当前类别准备的数据集上评估类别不同的 run（当前发布，§15.6）。mapping 是 run 的类别名 → 规格的类别名
    （共有类别）：测试划分的对象换成 run 的类别号，不在 mapping 中的对象去掉，写一份只含测试划分的视图评估。
    每类指标按规格的类别名给出；结果按数据集与 mapping 缓存在 eval/<数据集>-as-<摘要>/。"""
    run_dir, record = load(root, spec["id"], run)
    if record["status"] != "completed":
        raise TrainError(f"run {run} is {record['status']}; only completed runs can be evaluated")
    dataset_id, _, manifest = dataset.locate(root, spec, dataset_id)
    test = [sample for sample in manifest["samples"] if sample["split"] == "test"]
    if not test:
        raise TrainError(f"the test split of dataset {dataset_id} is empty; nothing to evaluate on")
    task = tasks.get(record["task"])
    backend = backends.get(record["backend"]["name"], task.NAME)
    key = json.dumps(sorted(mapping.items()), ensure_ascii=False)
    output = run_dir / EVAL / f"{dataset_id}-as-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:8]}"
    if (output / METRICS).is_file():
        return json.loads((output / METRICS).read_text(encoding="utf-8"))
    to_run = {spec["classes"].index(new): record["classes"].index(old) for old, new in mapping.items()}
    samples = [{**sample, "objects": [{**item, "class": to_run[item["class"]]} for item in sample["objects"]
                                      if item["class"] in to_run]} for sample in test]
    view = output / paths.VIEW / backend.NAME
    shutil.rmtree(view, ignore_errors=True)
    backend.write_view(task.NAME, {**task.manifest_fields(spec), "classes": record["classes"], "samples": samples},
                       root, view, view)
    result = backend.evaluate(task.NAME, weights_path(run_dir, record), backend.data_path(task.NAME, view), "test",
                              inference_options(record["options"], device),
                              output / backend.NAME, root / paths.PRETRAINED)
    shutil.rmtree(output / paths.VIEW, ignore_errors=True)
    instances = task.statistics(test, spec)
    classes = []
    for old, new in mapping.items():
        found = result["classes"].get(record["classes"].index(old)) or {}
        classes.append({"name": new, "run_name": old, "instances": instances[new],
                        **{metric: found.get(metric) for metric in task.METRICS}})
    document = {"schema": SCHEMA, "run": run, "dataset": dataset_id, "split": "test", "images": len(test),
                "mapping": mapping, "metrics": result["metrics"], "classes": classes,
                "backend": {"name": backend.NAME, **backend.version()}, "evaluated_at": _now()}
    paths.write_json(output / METRICS, document)
    return document


KINDS = ("class", "duplicate", "loose", "extra", "missed")


def errors(root: Path, spec: dict, run: str, dataset_id: str | None = None, split_name: str = "test",
           device: str | None = None, conf: float = 0.25) -> dict:
    """模型与标注在一个划分上不一致的框，按模型的反对程度从高到低：反对得越强，越可能是标错了
    （docs/training.md §16.1）。写入 eval/<数据集>/errors-<划分>.json。训练划分上的结果偏乐观
    （模型见过这些样本），仍能找出与模型强烈不一致的标注。conf 只用于检测。

    每项：{"source", "image", "split", "kind", "score", "labeled", "predicted"}。检测的 labeled 是
    {"label", "box"}（多检时为 None），predicted 是候选组 [{"label", "box", "score"}]，漏检另有 "candidate"；
    二级分类的 labeled 是 {"label": 父类别, "box", "value": 标注的取值}，predicted 是 [{"value", "score"}]。"""
    task = tasks.get(spec["task"])
    if task.NAME not in ("classify", "detect"):
        raise TrainError(f"--errors is not supported for task {task.NAME}")
    if not 0.0 < conf <= 1.0:
        raise TrainError(f"--conf must be in (0, 1], not {conf}")
    run_dir, record = load(root, spec["id"], run)
    if record["status"] != "completed":
        raise TrainError(f"run {run} is {record['status']}; only completed runs can be evaluated")
    if record["classes"] != models.contract_classes(spec):
        raise TrainError(f"run {run} was trained with other classes than {spec['id']}/model.yaml has now")
    dataset_id, directory, manifest = dataset.locate(root, spec, dataset_id)
    backend = backends.get(record["backend"]["name"], task.NAME)
    options = inference_options(record["options"], device)
    weights = weights_path(run_dir, record)
    if task.NAME == "classify" and "heads" in spec:
        found, counted = _head_errors(root, spec, backend, weights, options, directory, manifest, split_name)
        document = {"crops": counted, "attribute": None}
    elif task.NAME == "classify":
        found, counted = _classify_errors(root, spec, backend, weights, options, directory, manifest, split_name)
        document = {"crops": counted, "attribute": spec["data"]["from_parent"]["attribute"]}
    else:
        found, counted = _detect_errors(root, spec, backend, weights, options, manifest, split_name, conf)
        document = {"images": counted, "conf": conf}
    if not counted:
        raise TrainError(f"the {split_name} split of dataset {dataset_id} is empty")
    found.sort(key=lambda e: -e["score"])
    document = {"schema": SCHEMA, "run": run, "task": task.NAME, "dataset": dataset_id, "split": split_name,
                **document, "errors": found, "evaluated_at": _now()}
    paths.write_json(run_dir / EVAL / dataset_id / f"errors-{split_name}.json", document)
    return document


def _classify_errors(root, spec, backend, weights, options, directory, manifest, split_name):
    """二级分类：父类别框的裁剪上最高类别与标注不同。"""
    found = backend.crops(directory / paths.VIEW / backend.NAME, split_name)
    samples = {Path(sample["source"] + "__" + sample["image"]).stem: sample for sample in manifest["samples"]}
    classes = spec["classes"]
    wrong = []
    predictions = backend.predict("classify", weights, [path for path, _ in found], options, 0.0,
                                  root / paths.PRETRAINED, agnostic=False)
    for (path, actual), [prediction] in zip(found, predictions):
        if prediction["class"] == actual:
            continue
        stem, _, number = path.stem.rpartition("__")
        sample = samples[stem]
        item = sample["objects"][int(number)]
        score = round(prediction["score"], 4)
        wrong.append({"source": sample["source"], "image": sample["image"], "split": split_name, "kind": "class",
                      "score": score,
                      "labeled": {"label": item.get("parent"), "box": item["box"], "value": classes[actual]},
                      "predicted": [{"value": classes[prediction["class"]], "score": score}],
                      "crop": str(path)})
    return wrong, len(found)


def _head_errors(root, spec, backend, weights, options, directory, manifest, split_name):
    """多头：每个裁剪上每个有取值的头，最高类别与标注不同为一项（带 attribute，复核写回这个属性）。"""
    from .tasks import classify
    found = backend.crops(directory / paths.VIEW / backend.NAME, split_name)
    samples = {Path(sample["source"] + "__" + sample["image"]).stem: sample for sample in manifest["samples"]}
    heads = classify.heads(spec)
    wrong = []
    predictions = backend.predict("classify", weights, [path for path, _ in found], options, 0.0,
                                  root / paths.PRETRAINED, agnostic=False)
    for (path, values), [prediction] in zip(found, predictions):
        stem, _, number = path.stem.rpartition("__")
        sample = samples[stem]
        item = sample["objects"][int(number)]
        for head, actual, output in zip(heads, values, prediction["heads"]):
            if actual is None or output["class"] == actual:
                continue
            score = round(output["score"], 4)
            wrong.append({"source": sample["source"], "image": sample["image"], "split": split_name, "kind": "class",
                          "score": score, "attribute": head["attribute"],
                          "labeled": {"label": item.get("parent"), "box": item["box"],
                                      "value": head["classes"][actual]},
                          "predicted": [{"value": head["classes"][output["class"]], "score": score}],
                          "crop": str(path)})
    return wrong, len(found)


def _detect_errors(root, spec, backend, weights, options, manifest, split_name, conf):
    """检测：按类别分别做 NMS（与评估和现场相同），候选组与标注框配对（tasks.detect.mismatches）。"""
    task = tasks.get("detect")
    samples = [sample for sample in manifest["samples"] if sample["split"] == split_name]
    classes = spec["classes"]
    ignore = set(spec["data"].get("ignore_classes") or [])
    min_size = (spec["data"].get("mask") or {}).get("min_size", 0)   # 来源像素，与预测框相同
    images = [paths.source_dir(root, sample["source"]) / sample["image"] for sample in samples]
    predictions = backend.predict("detect", weights, images, options, min(conf, task.CANDIDATE_FLOOR),
                                  root / paths.PRETRAINED, agnostic=False)
    found = []
    for sample, path, predicted in zip(samples, images, predictions):
        width, height = sample["width"], sample["height"]
        predicted = [{**p, "box": [min(max(p["box"][0], 0.0), width), min(max(p["box"][1], 0.0), height),
                                   min(max(p["box"][2], 0.0), width), min(max(p["box"][3], 0.0), height)]}
                     for p in predicted]
        # 涂灰的框在评估视图中看不到，这里推理的是来源原图：与它们重叠的预测同样不算多检。
        ignored = (_ignored_boxes(path, ignore) if ignore else []) + sample.get("masked", [])
        for item in task.mismatches(sample["objects"], ignored, predicted, conf, min_size):
            labeled = sample["objects"][item["labeled"]] if item["labeled"] is not None else None
            entry = {"source": sample["source"], "image": sample["image"], "split": split_name,
                     "kind": item["kind"], "score": round(item["score"], 4),
                     "labeled": {"label": classes[labeled["class"]], "box": labeled["box"]} if labeled else None,
                     "predicted": [{"label": classes[p["class"]], "box": [round(v, 2) for v in p["box"]],
                                    "score": round(p["score"], 4)} for p in item["predicted"]]}
            if item["kind"] == "missed":
                entry["candidate"] = None if item["candidate"] is None else round(item["candidate"], 4)
            found.append(entry)
    return found, len(samples)


def _ignored_boxes(image: Path, ignore: set[str]) -> list[list[float]]:
    """标注中 data.ignore_classes 的框（不进入数据集，例如“待定”）：与它们重叠的预测不算多检。"""
    annotation = xanylabeling.annotation_path(image)
    if not annotation.is_file():
        return []
    shapes = xanylabeling.read(annotation).shapes
    return [[min(p[0] for p in s.points), min(p[1] for p in s.points), max(p[0] for p in s.points),
             max(p[1] for p in s.points)] for s in shapes
            if s.label in ignore and s.shape_type == "rectangle" and len(s.points) >= 2]


def describe_error(entry: dict, attribute: str | None = None) -> str:
    """一项错误（或预标注提议，attribute 是它的属性名）的一行说明（报告与复核清单共用），不含来源与图片。"""
    labeled, predicted = entry["labeled"], entry["predicted"]
    attribute = entry.get("attribute") or attribute   # 多头：每项带它的属性
    if entry["kind"] == "proposal":
        value = (f"{attribute}={predicted[0]['value']} proposed ({predicted[0]['score']:.2f})" if predicted
                 else f"{attribute} left empty (model unsure, {entry['score']:.2f})")
        return f"[{_box_text(labeled['box'])}] {labeled['label']}  {value}"
    if labeled and "value" in labeled:  # 二级分类
        name = f"{attribute}=" if entry.get("attribute") else ""
        return (f"[{_box_text(labeled['box'])}] {labeled['label'] or ''}  labeled {name}{labeled['value']}, model "
                f"says {predicted[0]['value']} ({predicted[0]['score']:.2f})  {entry['split']}")
    candidates = ", ".join(f"{p['label']} {p['score']:.2f}" for p in predicted)
    kind = entry["kind"]
    if kind == "extra":
        text = f"[{_box_text(predicted[0]['box'])}] not labeled; model says {candidates} (a missing box?)"
    elif kind == "missed":
        seen = (f"best {labeled['label']} candidate {entry['candidate']:.2f}" if entry.get("candidate") is not None
                else "no candidate at all")
        text = f"[{_box_text(labeled['box'])}] labeled {labeled['label']}; model found nothing ({seen})"
    elif kind == "loose":
        text = (f"[{_box_text(labeled['box'])}] labeled {labeled['label']}; model's box "
                f"[{_box_text(predicted[0]['box'])}] says {candidates}")
    elif kind == "duplicate":
        text = f"[{_box_text(labeled['box'])}] labeled {labeled['label']}; model says {candidates} (also other classes)"
    else:
        text = f"[{_box_text(labeled['box'])}] labeled {labeled['label']}; model says {candidates}"
    return f"{kind:9} {text}  {entry['split']}"


def _box_text(box: list[float]) -> str:
    return ", ".join(f"{v:.0f}" for v in box)


def errors_report(document: dict, root: Path, limit: int = 40) -> list[str]:
    errors_ = document["errors"]
    if document["task"] == "classify" and any(e.get("attribute") for e in errors_):
        heads = sorted({e["attribute"] for e in errors_})
        counts = ", ".join(f"{sum(e['attribute'] == h for e in errors_)} {h}" for h in heads)
        lines = [f"{len(errors_)} head values on {document['crops']} crops in the {document['split']} split are "
                 f"misclassified by run {document['run']} ({counts}; most confident first; check these labels):"]
    elif document["task"] == "classify":
        lines = [f"{len(errors_)} of {document['crops']} crops in the {document['split']} split are misclassified "
                 f"by run {document['run']} (most confident first; check these labels):"]
    else:
        counts = {kind: sum(e["kind"] == kind for e in errors_) for kind in KINDS}
        lines = [f"{len(errors_)} boxes in the {document['split']} split ({document['images']} images) disagree with "
                 f"run {document['run']} at --conf {document['conf']}: "
                 + ", ".join(f"{counts[kind]} {kind}" for kind in KINDS)]
        lines += _class_table(errors_)
        lines.append("  most disagreeing first (most likely mislabeled):")
    for entry in errors_[:limit]:
        lines.append(f"  {describe_error(entry)}  {paths.source_dir(root, entry['source']) / entry['image']}")
    if len(errors_) > limit:
        lines.append(f"  … and {len(errors_) - limit} more")
    return lines


def _class_table(errors_: list[dict]) -> list[str]:
    """检测：每个类别各类错误的数量；多检计在模型给出的类别上，其余计在标注的类别上。"""
    rows: dict[str, dict[str, int]] = {}
    for entry in errors_:
        name = entry["labeled"]["label"] if entry["labeled"] else entry["predicted"][0]["label"]
        row = rows.setdefault(name, dict.fromkeys(KINDS, 0))
        row[entry["kind"]] += 1
    if not rows:
        return []
    width = max(dataset.display_width(name) for name in [*rows, "class"])
    lines = [f"  {dataset.pad('class', width)}  " + " ".join(f"{kind:>9}" for kind in KINDS)]
    for name, row in sorted(rows.items(), key=lambda item: -sum(item[1].values())):
        lines.append(f"  {dataset.pad(name, width)}  " + " ".join(f"{row[kind]:9d}" for kind in KINDS))
    return lines


def test_split_empty(root: Path, spec: dict, run: str) -> bool:
    _, record = load(root, spec["id"], run)
    _, _, manifest = dataset.locate(root, spec, record["dataset"])
    return not any(sample["split"] == "test" for sample in manifest["samples"])


def report(document: dict) -> list[str]:
    """评估结果的摘要：总体指标与每类指标；测试划分中没有实例的类别无法评估，单独列出。"""
    metrics = document["metrics"]
    names = list(metrics)
    lines = [f"evaluated run {document['run']} on the test split of dataset {document['dataset']} "
             f"({document['images']} images, {document['groups']} groups)"]
    heads = document["thresholds"] if isinstance(document.get("thresholds"), dict) else None
    if heads is not None:
        # 多头：每个头一行总体指标；每类指标的列是任务的基本指标。
        from .tasks import classify
        names = list(classify.METRICS)
        for attribute in heads:
            values = "  ".join(f"{name} {metrics[f'{attribute}.{name}']:.4f}" for name in names
                               if f"{attribute}.{name}" in metrics)
            lines.append(f"  {attribute}: {values or 'no test crops with a value'}")
    else:
        lines.append("  " + "  ".join(f"{name} {metrics[name]:.4f}" for name in names))
    width = max(dataset.display_width(c["name"]) for c in [*document["classes"], {"name": "class"}])
    lines.append(f"  {dataset.pad('class', width)}  {'inst':>5} " + " ".join(f"{name:>9}" for name in names))
    missing = []
    for item in document["classes"]:
        if not item["instances"]:
            missing.append(item["name"])
            continue
        values = " ".join(f"{item[name]:9.4f}" if item[name] is not None else f"{'-':>9}" for name in names)
        lines.append(f"  {dataset.pad(item['name'], width)}  {item['instances']:5d} {values}")
    if missing:
        lines.append(f"  not evaluated (no test instances): {', '.join(missing)}")
    if heads is not None:
        for attribute, rows in heads.items():
            lines += [line.replace("  classifier-threshold sweep", f"  {attribute}: classifier-threshold sweep", 1)
                      for line in tasks.get(document["task"]).threshold_lines(rows)]
    elif document.get("thresholds"):
        lines += tasks.get(document["task"]).threshold_lines(document["thresholds"])
    by_source = (document.get("slices") or {}).get("source") or {}
    if by_source:
        columns = [f"{attribute}.recall" for attribute in heads] if heads is not None else names
        width = max(dataset.display_width(name) for name in [*by_source, "source"])
        lines.append("  by source (evaluate.slices):")
        lines.append(f"    {dataset.pad('source', width)}  {'images':>6} " + " ".join(f"{n:>9}" for n in columns))
        for source, item in by_source.items():
            values = " ".join(f"{item['metrics'][n]:9.4f}" if n in item["metrics"] else f"{'-':>9}" for n in columns)
            lines.append(f"    {dataset.pad(source, width)}  {item['images']:6d} {values}")
    return lines


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

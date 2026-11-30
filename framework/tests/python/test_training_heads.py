"""多头二级分类（docs/training.md §12.1）：规格、样本解读与屏蔽、数据集与视图、指标与门槛、属性文件、取值修改、
预标注、错误复核与发布，以及部署契约（dsf_deploy）。

训练、推理与导出用假的多头后端（接口与 torchvision 后端相同），视图与选项检查用真实的 torchvision 后端模块
（它在模块级不导入 torch）；torch 本身只在训练机上验证。
"""

import json
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from deploy_support import write_model
from dsf_deploy import models
from dsf_train import backends, dataset, labeling, publish, review_items, runs, spec, update, xanylabeling
from dsf_train.backends import torchvision as torchvision_backend
from dsf_train.errors import TrainError
from dsf_train.tasks import classify
from test_training import CLASSES, TrainingTestCase, boxes, groups_in, image, needs_numpy, numpy

PARENT = CLASSES[2]   # 防撞桶
HEADS = [("破损", ["否", "是"]), ("数量", ["一个", "两个", "三个"])]


class FakeHeadsBackend(types.ModuleType):
    """多头后端的替身：视图与选项用真实的 torchvision 后端，推理总是给每个头的 0 号取值（二值 0.9，三值 0.8）。"""
    NAME = "fakeheads"
    TASKS = ("classify",)
    HEADS = True
    BEST = torchvision_backend.BEST
    LAST = torchvision_backend.LAST
    LAYOUTS = torchvision_backend.LAYOUTS
    write_view = staticmethod(torchvision_backend.write_view)
    data_path = staticmethod(torchvision_backend.data_path)
    crops = staticmethod(torchvision_backend.crops)
    check_options = staticmethod(torchvision_backend.check_options)

    def __init__(self):
        super().__init__("fakeheads")
        self.calls = []

    def version(self):
        return {"fake": "1.0"}

    def train(self, task, data, weights, options, directory, resume, workdir, class_weights=None):
        self.calls.append(("train", weights, dict(options)))
        self.class_weights = class_weights
        (directory / "weights").mkdir(parents=True, exist_ok=True)
        (directory / self.LAST).write_bytes(b"last")
        (directory / self.BEST).write_bytes(f"best {directory}".encode())
        return directory / self.BEST

    @staticmethod
    def _probs(size):
        return [0.9, 0.1] if size == 2 else [0.8] + [0.2 / (size - 1)] * (size - 1)

    def predict(self, task, weights, images, options, conf, workdir, *, agnostic):
        self.calls.append(("predict", list(images)))
        for _ in images:
            yield [{"heads": [{"class": 0, "score": self._probs(len(values))[0], "probs": self._probs(len(values))}
                              for _, values in HEADS]}]

    def evaluate(self, task, weights, data, split_name, options, directory, workdir):
        return _evaluate(self, weights, data, split_name, options, directory, workdir)

    def export(self, task, weights, layout, size, settings, target, workdir):
        self.calls.append(("export", layout, size))
        target.write_bytes(b"onnx of " + weights.read_bytes())

    def reference(self, task, weights, layout, batch):
        means = numpy.array([float(item.mean()) for item in batch])
        return [numpy.stack([0.5 + 0.4 * means, 0.5 - 0.4 * means], axis=1).astype(numpy.float32),
                numpy.stack([0.4 + 0.4 * means, 0.3 - 0.2 * means, 0.3 - 0.2 * means], axis=1).astype(numpy.float32)]


def _evaluate(backend, weights, data, split_name, options, directory, workdir):
    """与 torchvision 后端的 evaluate 相同的计算，推理换成替身。"""
    found = torchvision_backend.crops(data, split_name)
    predictions = list(backend.predict("classify", weights, [p for p, _ in found], options, 0.0, workdir,
                                       agnostic=False))
    record = torchvision_backend.view_record(data)
    return classify.head_metrics(classify.head_outcomes(found, predictions), {"heads": record["heads"]})


class HeadsTestCase(TrainingTestCase):
    """父模型 m（检测，CLASSES）与多头二级模型 st：作用于“防撞桶”，头为 破损 与 数量。"""

    def setUp(self):
        super().setUp()
        code, out, err = self.train("init", "st", "--task", "classify", "--parent", "m", "--parent-class", PARENT,
                                    *[a for name, values in HEADS for a in ("--head", f"{name}={','.join(values)}")],
                                    "--ignore-class", "未知")
        self.assertEqual(code, 0, err)
        self.edit("  sources: []", '  sources: ["batch-01"]')

    def edit(self, old, new, model="st"):
        path = spec.path(self.repo, model)
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1), encoding="utf-8")

    def st(self):
        return spec.load(self.repo, "st")

    def image_boxes(self):
        """每张图：两头都有取值、破损=未知（只屏蔽破损）、没有数量（只屏蔽数量）、两头都没有（不收入）、
        太小（不收入）、两头都有取值。"""
        return [(PARENT, [10, 10, 110, 90], {"破损": "是", "数量": "两个"}),
                (PARENT, [200, 50, 260, 130], {"破损": "未知", "数量": "一个"}),
                (PARENT, [300, 50, 360, 130], {"破损": "否"}),
                (PARENT, [400, 50, 460, 130], {"破损": "未知"}),
                (PARENT, [500, 50, 510, 60], {"破损": "否", "数量": "一个"}),
                (PARENT, [520, 300, 600, 400], {"破损": "否", "数量": "三个"}),
                (CLASSES[1], [10, 300, 60, 400], {"破损": "是"})]

    def labeled_groups(self, per_split=(("train", 2), ("val", 1), ("test", 1))):
        for split_name, count in per_split:
            for group in groups_in(split_name, count):
                shade = int(group[1:]) * 3 % 256
                image(self.raw / group / f"{group}.jpg", (shade, 80, 120), size=(640, 480))
                boxes(self.raw / group / f"{group}.json", self.image_boxes())
        self.import_(self.raw)


class HeadsSpecTest(HeadsTestCase):
    def test_init_writes_a_valid_multi_head_spec(self):
        st = self.st()
        self.assertNotIn("classes", st)
        self.assertEqual([(h["attribute"], h["classes"], h["ignore_classes"]) for h in st["heads"]],
                         [("破损", ["否", "是"], ["未知"]), ("数量", ["一个", "两个", "三个"], ["未知"])])
        self.assertEqual((st["train"]["backend"], st["data"]["from_parent"]), ("torchvision", {"min_size": 16}))
        self.assertEqual(models.check_spec("st", st), [])
        self.assertEqual(models.heads(st), [{"attribute": "破损", "classes": ["否", "是"]},
                                            {"attribute": "数量", "classes": ["一个", "两个", "三个"]}])
        self.assertEqual(spec.classes(st), ["破损=否", "破损=是", "数量=一个", "数量=两个", "数量=三个"])
        self.assertEqual(classify.labels(st), "否;是\n一个;两个;三个\n")
        self.assertEqual([h["allow_unseen"] for h in classify.heads(st)], [[], []])

    def test_init_arguments_are_checked(self):
        code, _, err = self.train("init", "x", "--task", "classify", "--parent", "m", "--parent-class", PARENT,
                                  "--head", "破损=否")
        self.assertIn("--head 破损: give at least two values", err)
        code, _, err = self.train("init", "x", "--task", "classify", "--parent", "m", "--parent-class", PARENT,
                                  "--head", "破损=否,是", "--class", "否")
        self.assertIn("--head is for --task classify and replaces --class and --attribute", err)
        code, _, err = self.train("init", "x", "--task", "classify", "--head", "破损=否,是")
        self.assertIn("give --parent <model> and --parent-class", err)
        self.assertFalse(spec.path(self.repo, "x").exists())

    def test_multi_head_fields_are_checked(self):
        cases = [
            ("    ignore_classes: [未知]\n", "    ignore_classes: [否]\n", "ignore_classes must be a list of values that "
                                                                         "are not classes"),
            ("  - attribute: 数量", "  - attribute: 破损", "each attribute can be one head only"),
            ("  - attribute: 数量", "  - attribute: 数.量", "cannot contain '.' or '='"),
            ("    classes: [否, 是]", "    classes: [否]", r"heads\[0\] \(破损\) needs at least two classes"),
            ("    classes: [否, 是]", "    classes: [否, 是]\n    class_weights: {有: 2}", "no class '有'"),
            ("    classes: [否, 是]", "    classes: [否, 是]\n    colour: red", "unknown keys colour"),
            ("    classes: [否, 是]", "    classes: [否, 是]\n    allow_unseen: 是", "allow_unseen must be a list"),
            ("    classes: [否, 是]", "    classes: [否, 是]\n    allow_unseen: null", "allow_unseen must be a list"),
            ("    classes: [否, 是]", "    classes: [否, 是]\n    allow_unseen: [[是]]", "allow_unseen must be a list"),
            ("    classes: [否, 是]", "    classes: [否, 是]\n    allow_unseen: [其它]", "allow_unseen: no class '其它'"),
            ("    classes: [否, 是]", "    classes: [否, 是]\n    allow_unseen: [是, 是]", "allow_unseen.*each value only once"),
            ("    classes: [否, 是]", "    classes: [否, 是]\n    allow_unseen: [未知]", "'未知' is in ignore_classes"),
            ("  from_parent:\n", "  ignore_classes: [未知]\n  from_parent:\n", "data.ignore_classes is per head"),
            ("  from_parent:\n", "  allow_unseen: [是]\n  from_parent:\n", "data.allow_unseen is per head"),
            ("    min_size: 16", "    min_size: 16\n    attribute: 破损", "data.from_parent.attribute is for "
                                                                       "one-attribute models"),
            ("  options:\n", "  class_weights: balanced\n  options:\n", "train.class_weights is per head"),
            ("backend: torchvision", "backend: ultralytics", "trains one attribute per model; a model with heads "
                                                             "needs one of: torchvision"),
            ("min: {}", "min: {未知头.recall: 0.5}", "unknown metric '未知头.recall'"),
            ("heads:\n", "classes: [a, b]\nheads:\n", "give either classes .one attribute. or heads, not both"),
        ]
        path = spec.path(self.repo, "st")
        original = path.read_text(encoding="utf-8")
        for old, new, message in cases:
            with self.subTest(new=new):
                self.edit(old, new)
                with self.assertRaisesRegex(TrainError, message):
                    self.st()
            path.write_text(original, encoding="utf-8")
        self.edit("min: {}", "min: {破损.recall: 0.5, precision: 0.2}")   # 某个头，或不带前缀的每个头
        self.assertEqual(self.st()["evaluate"]["gate"]["min"], {"破损.recall": 0.5, "precision": 0.2})

    def test_a_one_attribute_model_cannot_use_the_multi_head_backend(self):
        code, _, err = self.train("init", "occ", "--task", "classify", "--class", "否", "--class", "是",
                                  "--parent", "m", "--parent-class", PARENT, "--attribute", "破损")
        self.assertEqual(code, 0, err)
        self.edit("backend: ultralytics", "backend: torchvision", model="occ")
        with self.assertRaisesRegex(TrainError, "train.backend torchvision trains multi-head models: give heads"):
            spec.load(self.repo, "occ")

    def test_torchvision_options_and_weights(self):
        self.assertEqual(torchvision_backend.check_options({"epochs": 3, "lr": 0.01, "device": "1"}), [])
        self.assertEqual(torchvision_backend.check_options({"epochs": 0, "mosaic": 1}),
                         ["epochs must be an integer >= 1", "mosaic is not an option of backend torchvision (known: "
                          + ", ".join(torchvision_backend.OPTIONS) + ")"])
        self.assertEqual(torchvision_backend.settings({"epochs": 3})["batch"], 64)
        self.assertEqual(torchvision_backend.pretrained("resnet18-f37072fd.pth"),
                         ("resnet18", "https://download.pytorch.org/models/resnet18-f37072fd.pth", "f37072fd"))
        with self.assertRaisesRegex(TrainError, "is not a torchvision ImageNet weight file"):
            torchvision_backend.pretrained("yolo11s-cls.pt")
        self.edit("    epochs: 60", "    epochs: 60\n    mosaic: 1")
        with self.assertRaisesRegex(TrainError, "mosaic is not an option of backend torchvision"):
            self.st()


class HeadsDatasetTest(HeadsTestCase):
    def test_a_masked_head_keeps_the_box_for_the_other_heads(self):
        self.labeled_groups()
        code, out, err = self.train("prepare", "st")
        self.assertEqual(code, 0, err)
        result = dataset.prepare(self.repo, self.root, self.st())
        manifest = result.manifest
        self.assertEqual(manifest["classes"], spec.classes(self.st()))
        self.assertEqual(manifest["heads"], [{"attribute": "破损", "classes": ["否", "是"], "ignore_classes": ["未知"]},
                                             {"attribute": "数量", "classes": ["一个", "两个", "三个"],
                                              "ignore_classes": ["未知"]}])
        sample = next(s for s in manifest["samples"] if s["objects"])
        self.assertEqual([(o["values"], o["box"]) for o in sample["objects"]],
                         [([1, 1], [10, 10, 110, 90]), ([None, 0], [200, 50, 260, 130]),
                          ([0, None], [300, 50, 360, 130]), ([0, 2], [520, 300, 600, 400])])
        # 统计按“属性=取值”，每个头只计它有取值的裁剪；屏蔽与不收入按原因报告。
        self.assertIn("  破损=否         4      2      2", out)
        self.assertIn("  数量=三个       2      1      1", out)
        self.assertIn("ignored 4 破损: boxes with 破损=未知 (ignore_classes; only this head is masked)", out)
        self.assertIn("ignored 4 数量: boxes without the attribute (only this head is masked)", out)
        self.assertIn("ignored 4 boxes whose every head is missing or ignored", out)
        self.assertIn("ignored 4 boxes smaller than 16 px", out)
        # 视图：每个裁剪一个 PNG，labels.json 给出各头的取值号（None 为屏蔽）。
        view = result.directory / "view" / "fakeheads"
        self.assertFalse(view.exists())   # 规格的后端是 torchvision：视图在它的目录下
        view = result.directory / "view" / "torchvision"
        found = torchvision_backend.crops(view, "test")
        self.assertEqual([values for _, values in found], [[1, 1], [None, 0], [0, None], [0, 2]])
        self.assertTrue(all(path.is_file() for path, _ in found))
        self.assertEqual(torchvision_backend.view_record(view)["heads"], models.heads(self.st()))

    def test_labels_the_parent_masks_or_ignores_are_not_errors(self):
        """父模型涂灰（data.mask.classes）与丢弃（data.ignore_classes，这里是“待定”）的标签不是父类别，二级模型读取时忽略。"""
        self.labeled_groups()
        [group] = groups_in("test", 1)
        boxes(self.source() / f"{group}.json", [(PARENT, [10, 10, 110, 90], {"破损": "否", "数量": "一个"}),
                                                ("忽略", [200, 50, 260, 130], {}), ("待定", [300, 50, 360, 130], {})])
        code, _, err = self.train("prepare", "st")
        self.assertNotEqual(code, 0)
        self.assertIn("unknown class '忽略'", err)
        self.assertNotIn("待定", err)
        self.set_mask("{classes: [忽略]}")
        code, out, err = self.train("prepare", "st")
        self.assertEqual(code, 0, err)

    def test_unknown_values_are_errors_and_missing_test_values_are_reported(self):
        self.labeled_groups()
        [group] = groups_in("test", 1)
        boxes(self.source() / f"{group}.json", [(PARENT, [10, 10, 110, 90], {"破损": "否", "数量": "很多"})])
        code, _, err = self.train("prepare", "st")
        self.assertIn("数量='很多' is neither a class nor in the ignore_classes of that head", err)
        boxes(self.source() / f"{group}.json", [(PARENT, [10, 10, 110, 90], {"破损": "否", "数量": "一个"})])
        code, out, err = self.train("prepare", "st")
        self.assertEqual(code, 0, err)
        self.assertIn("warning: 3 classes have no test instances (破损=是, 数量=两个, 数量=三个)", out)

    def test_a_value_missing_from_the_train_split_cannot_be_learned(self):
        self.labeled_groups()
        for group in groups_in("train", 2):
            boxes(self.source() / f"{group}.json", [(PARENT, [10, 10, 110, 90], {"破损": "否", "数量": "一个"})])
        with self.assertRaisesRegex(TrainError, "the train split has no samples of 破损=是, 数量=两个, 数量=三个.*allow_unseen"):
            dataset.prepare(self.repo, self.root, self.st())

        self.edit("    classes: [一个, 两个, 三个]", "    classes: [一个, 两个, 三个]\n    allow_unseen: [两个, 三个]")
        code, _, err = self.train("prepare", "st")
        self.assertNotEqual(code, 0)
        self.assertIn("no samples of 破损=是:", err)
        self.edit("    classes: [否, 是]", "    classes: [否, 是]\n    allow_unseen: [是]")
        code, out, err = self.train("prepare", "st")
        self.assertEqual(code, 0, err)
        for name in ("破损=是", "数量=两个", "数量=三个"):
            self.assertIn(f"  {name}: no train samples (allow_unseen); the model will not learn it", out.splitlines())
            self.assertRegex(out, rf"{name}\s+0\s+1\s+1")
        result = dataset.prepare(self.repo, self.root, self.st())
        self.assertTrue(result.reused)
        self.assertEqual(torchvision_backend.view_record(result.directory / "view/torchvision")["heads"],
                         models.heads(self.st()))
        self.edit("    allow_unseen: [是]\n", "")
        code, _, err = self.train("run", "st", "--dataset", result.dataset_id)
        self.assertNotEqual(code, 0)
        self.assertIn("no samples of 破损=是", err)

    def test_a_test_only_view_does_not_check_train_counts(self):
        self.labeled_groups(per_split=(("test", 1),))
        code, out, err = self.train("prepare", "st")
        self.assertEqual(code, 0, err)
        self.assertNotIn("no train samples", out)

    def test_a_one_attribute_manifest_keeps_its_format(self):
        """单属性模型的清单格式不变（没有 heads，对象是 class）：已有数据集的标识不因多头而改变。"""
        code, _, err = self.train("init", "occ", "--task", "classify", "--class", "否", "--class", "是",
                                  "--parent", "m", "--parent-class", PARENT, "--attribute", "破损")
        self.assertEqual(code, 0, err)
        self.edit("  sources: []", '  sources: ["batch-01"]', model="occ")
        self.edit("  ignore_classes: []", '  ignore_classes: ["未知"]', model="occ")
        self.labeled_groups()
        manifest = dataset.prepare(self.repo, self.root, spec.load(self.repo, "occ")).manifest
        self.assertEqual(sorted(manifest), ["cascade", "classes", "from_parent", "input", "model", "samples", "schema",
                                            "split", "task"])
        sample = next(s for s in manifest["samples"] if s["objects"])
        self.assertEqual(sample["objects"][0], {"class": 1, "box": [10, 10, 110, 90], "parent": PARENT,
                                                "difficult": False})


class HeadsMetricsTest(unittest.TestCase):
    SPEC = {"heads": [{"attribute": "破损", "classes": ["否", "是"]},
                      {"attribute": "数量", "classes": ["一个", "两个", "三个"]}]}

    def test_balanced_weights_use_only_values_with_train_samples(self):
        spec_ = {"heads": [self.SPEC["heads"][0], {**self.SPEC["heads"][1], "class_weights": "balanced",
                                                   "allow_unseen": ["两个"]}]}
        samples = [{"split": "train", "objects": [{"values": [0, n]} for n in (0, 0, 0, 2)]},
                   {"split": "test", "objects": [{"values": [1, 1]}]}]
        self.assertEqual(runs._class_weights(spec_, classify, {"samples": samples}), [None, [4 / 6, 1.0, 2.0]])

    def test_metrics_sweep_and_gate_with_absent_or_never_predicted_values(self):
        spec_ = {**self.SPEC, "task": "classify", "evaluate": {"gate": {"min": {"数量.recall": 0.5}}}}
        outcomes = [[], [(0, [0.8, 0.1, 0.1]), (1, [0.8, 0.1, 0.1])]]
        result = classify.head_metrics(outcomes, spec_)
        self.assertNotIn(4, result["classes"])   # 数量=三个没有测试样本
        self.assertEqual(result["classes"][3], {"accuracy": None, "recall": 0.0, "precision": 0.0})
        self.assertEqual(result["metrics"]["数量.recall"], 0.5)
        rows = classify.head_thresholds(outcomes, spec_)["数量"]
        self.assertNotIn("三个", rows[0]["classes"])
        self.assertEqual(rows[0]["classes"]["两个"], {"recall": 0.0, "precision": None})
        self.assertIsNone(rows[-1]["precision"])   # 此阈值下所有裁剪都没有预测
        gate = publish.check_gate(None, None, spec_, {"dataset": "d", "metrics": result["metrics"]}, None, False)
        self.assertTrue(gate["min"]["数量.recall"]["passed"])
        self.assertEqual(classify.resolution("数量.recall", {"数量=一个": 1, "数量=两个": 1, "数量=三个": 0}),
                         (0.5, "数量=一个"))

    def test_each_head_has_its_metrics_and_sweep(self):
        outcomes = [[(0, [0.9, 0.1]), (1, [0.3, 0.7]), (1, [0.6, 0.4])],
                    [(0, [0.8, 0.1, 0.1]), (2, [0.2, 0.2, 0.6])]]
        result = classify.head_metrics(outcomes, self.SPEC)
        self.assertAlmostEqual(result["metrics"]["破损.accuracy"], 2 / 3)
        self.assertAlmostEqual(result["metrics"]["破损.recall"], 0.75)
        self.assertEqual(result["metrics"]["数量.recall"], 1.0)
        self.assertEqual(sorted(result["classes"]), [0, 1, 2, 4])   # 展开的类别号；“两个”没有测试样本
        self.assertEqual(result["classes"][4], {"accuracy": None, "recall": 1.0, "precision": 1.0})
        empty = classify.head_metrics([outcomes[0], []], self.SPEC)
        self.assertNotIn("数量.recall", empty["metrics"])            # 这个头没有测试样本：没有它的指标
        sweep = classify.head_thresholds(outcomes, self.SPEC)
        self.assertEqual(list(sweep), ["破损", "数量"])
        self.assertEqual(sweep["数量"][0]["threshold"], 0.35)         # 1/3 以下与不设阈值等效
        found = [(None, [0, None]), (None, [1, 2])]
        predictions = [[{"heads": [{"probs": [0.9, 0.1]}, {"probs": [1, 0, 0]}]}],
                       [{"heads": [{"probs": [0.2, 0.8]}, {"probs": [0, 0, 1]}]}]]
        self.assertEqual(classify.head_outcomes(found, predictions),
                         [[(0, [0.9, 0.1]), (1, [0.2, 0.8])], [(2, [0, 0, 1])]])

    def test_the_sweep_needs_a_probability_above_the_threshold(self):
        """与 nvinfer 内置的分类解析相同：最高概率严格大于 classifier-threshold 才得到类别。"""
        rows = classify.thresholds([(0, [0.5, 0.5]), (1, [0.3, 0.7])], ["否", "是"])
        self.assertEqual(rows[0]["labeled"], 0.5)
        self.assertEqual(classify.threshold_row(rows, 0.7)["labeled"], 0.0)

    def test_gate_metrics_name_a_head_or_every_head(self):
        spec_ = {**self.SPEC, "heads": [{**h, "ignore_classes": []} for h in self.SPEC["heads"]]}
        self.assertEqual(classify.gated_metrics(spec_, "recall"), ["破损.recall", "数量.recall"])
        self.assertEqual(classify.gated_metrics(spec_, "数量.precision"), ["数量.precision"])
        self.assertIn("数量.accuracy", classify.metric_names(spec_))
        counts = {"破损=否": 40, "破损=是": 5, "数量=一个": 10, "数量=两个": 2, "数量=三个": 0}
        self.assertEqual(classify.resolution("破损.recall", counts), (1 / (2 * 5), "破损=是"))
        self.assertEqual(classify.resolution("数量.accuracy", counts), (1 / 12, None))

    @needs_numpy
    def test_every_output_layer_is_compared(self):
        native = [numpy.array([[0.9, 0.1]], dtype=numpy.float32), numpy.array([[0.7, 0.2, 0.1]], dtype=numpy.float32)]
        result = classify.compare_heads("softmax", native, [n.copy() for n in native], ["破损", "数量"])
        self.assertEqual((result["passed"], result["crops"], sorted(result["heads"])), (True, 1, ["数量", "破损"]))
        swapped = [native[0], numpy.array([[0.1, 0.2, 0.7]], dtype=numpy.float32)]
        result = classify.compare_heads("softmax", native, swapped, ["破损", "数量"])
        self.assertEqual((result["passed"], result["class_mismatches"]), (False, 1))
        self.assertIn("1 native outputs vs 2 exported outputs",
                      classify.compare_heads("softmax", native[:1], native, ["破损"])["reason"])


class HeadsLabelingTest(HeadsTestCase):
    def test_the_same_attribute_on_other_classes_keeps_its_own_values(self):
        """属性按（类别, 属性）区分：另一个模型在另一个父类别上声明同名属性“破损”，取值不同也能共存。"""
        code, _, err = self.train("init", "gantry", "--task", "classify", "--parent", "m", "--parent-class",
                                  CLASSES[1], "--head", "破损=无,轻微,严重", "--head", "倾斜=否,是")
        self.assertEqual(code, 0, err)
        self.edit("  sources: []", '  sources: ["batch-01"]', model="gantry")
        self.labeled_groups(per_split=(("train", 1),))
        result = labeling.generate(self.repo, self.root, "batch-01")
        [pair] = result.pairs
        self.assertEqual(pair.document[PARENT], {"数量": ["一个", "两个", "三个", "未知"], "破损": ["否", "是", "未知"]})
        self.assertEqual(pair.document[CLASSES[1]], {"倾斜": ["否", "是"], "破损": ["无", "轻微", "严重", "是"]})
        self.assertEqual(pair.unexpected, {("破损", "是"): 1})   # 龙门架A 的框上是“是”，gantry 不接受
        self.assertEqual(pair.document["__widget_types__"][PARENT]["数量"], "radiobutton")
        # 同一个类别上的同名属性是同一个属性：取值不同时拒绝。
        self.edit(f"    - {CLASSES[1]}\n", f"    - {PARENT}\n", model="gantry")
        with self.assertRaisesRegex(TrainError, f"models gantry and st give different values for attribute 破损 on "
                                                f"{PARENT.replace('(', '.').replace(')', '.')}"):
            labeling.generate(self.repo, self.root, "batch-01")


class HeadsUpdateTest(HeadsTestCase):
    def setUp(self):
        super().setUp()
        image(self.raw / "g/a.jpg", "red", size=(640, 480))
        boxes(self.raw / "g/a.json", [(PARENT, [10, 10, 110, 90], {"破损": "是", "数量": "两个"}),
                                      (CLASSES[1], [300, 50, 360, 130], {"破损": "是"})])
        self.import_(self.raw)

    def values(self, attribute):
        return [s.attributes.get(attribute) for s in xanylabeling.read(self.source() / "a.json").shapes]

    def test_values_of_one_head_change_with_head(self):
        self.edit("    classes: [否, 是]", "    classes: [否, 是]\n    allow_unseen: [是]")
        self.edit("    classes: [一个, 两个, 三个]", "    classes: [一个, 两个, 三个]\n    allow_unseen: [两个]")
        self.assertIn("name the head whose values change with --head <attribute> (破损、数量)",
                      self.train("update", "st", "rename", "是", "坏了")[2])
        self.assertIn("has no head '颜色'", self.train("update", "st", "rename", "是", "坏了", "--head", "颜色")[2])
        stale = self.repo / "models/st" / f"{update.STAGING_PREFIX}old"   # 上次被强行结束时留下的
        (stale / "models/st").mkdir(parents=True)
        code, out, err = self.train("update", "st", "rename", "是", "坏了", "--head", "破损")
        self.assertEqual(code, 0, err)
        self.assertIn("1 boxes with 破损=是 rewritten", out)
        self.assertEqual(sorted(p.name for p in (self.repo / "models/st").iterdir()
                                if p.name.startswith(update.STAGING_PREFIX)), [])
        self.assertEqual(self.values("破损"), ["坏了", "是"])           # 只改 cascade.classes 上的框
        self.assertEqual(self.st()["heads"][0]["classes"], ["否", "坏了"])
        self.assertEqual(self.st()["heads"][0]["allow_unseen"], ["坏了"])
        code, out, err = self.train("update", "st", "add", "四个", "--head", "数量")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.st()["heads"][1]["classes"], ["一个", "两个", "三个", "四个"])
        code, out, err = self.train("update", "st", "retire", "四个", "--head", "数量")
        self.assertEqual(code, 0, err)
        self.assertEqual((self.st()["heads"][1]["classes"], self.st()["heads"][1]["ignore_classes"]),
                         (["一个", "两个", "三个"], ["未知", "四个"]))
        code, out, err = self.train("update", "st", "retire", "两个", "--head", "数量", "--into", "一个")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.values("数量"), ["一个", None])
        self.assertEqual(self.st()["heads"][1]["classes"], ["一个", "三个"])
        self.assertEqual(self.st()["heads"][1]["allow_unseen"], [])
        self.assertIn("a classifier needs two", self.train("update", "st", "retire", "三个", "--head", "数量")[2])
        self.assertIn("--head goes with add, rename or retire on a model with heads",
                      self.train("update", "m", "rename", CLASSES[0], "x", "--head", "破损")[2])
        status = self.train("update", "st")[1]
        self.assertIn("    0 破损: 否, 坏了 (ignored: 未知)", status)

    def test_a_head_without_ignore_classes_gets_the_line(self):
        self.edit("    ignore_classes: [未知]\n  - attribute: 数量", "  - attribute: 数量")
        spec.write_head_list(self.repo, "st", "破损", "ignore_classes", ["未知", "旧"])
        self.assertEqual(self.st()["heads"][0]["ignore_classes"], ["未知", "旧"])
        self.assertEqual(self.st()["heads"][1]["ignore_classes"], ["未知"])


@needs_numpy
class HeadsRunTest(HeadsTestCase):
    """假的多头后端训练、评估、复核、预标注与发布；父模型 m 以最小的已发布目录代替。"""

    def setUp(self):
        super().setUp()
        self.backend = FakeHeadsBackend()
        backends.BACKENDS["fakeheads"] = self.backend
        self.addCleanup(backends.BACKENDS.pop, "fakeheads")
        self.edit("backend: torchvision", "backend: fakeheads")
        self.edit("    epochs: 60\n    batch: 64\n    patience: 15\n", "    epochs: 3\n")
        self.labeled_groups()
        parent = self.repo / "models/m"
        (parent / "release.json").write_text(json.dumps({"classes": CLASSES}))
        (parent / "nvinfer.txt").write_text("[property]\ngie-unique-id=1\n")
        self.model_dir = self.repo / "models/st"
        (self.model_dir / "nvinfer.txt").write_text(
            "[property]\nonnx-file=artifacts/model.onnx\nlabelfile-path=artifacts/labels.txt\n"
            "model-engine-file=/data/engines/st/model_b1_gpu0_fp16.engine\nbatch-size=1\nnetwork-type=1\n"
            "process-mode=2\ngie-unique-id=2\noperate-on-gie-id=1\noperate-on-class-ids=2\n"
            "classifier-threshold=0.25\n", encoding="utf-8")
        onnx = types.SimpleNamespace(
            signature=lambda path: {"inputs": [{"name": "input", "shape": [1, 3, 128, 128]}],
                                    "outputs": [{"name": "output_0", "shape": [1, 2]},
                                                {"name": "output_1", "shape": [1, 3]}]},
            run_all=lambda path, batch: self.backend.reference("classify", None, "softmax", batch))
        patcher = mock.patch.object(publish, "onnxio", onnx)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_once(self):
        directory = self.root / "runs/st"
        before = set(directory.glob("*"))
        code, out, err = self.train("run", "st")
        self.assertEqual(code, 0, err)
        [created] = set(directory.iterdir()) - before
        return out, created.name

    def test_train_evaluate_and_publish(self):
        self.edit("    ignore_classes: [未知]\n", "    ignore_classes: [未知]\n    class_weights: {是: 3}\n")
        out, run = self.run_once()
        self.assertEqual(self.backend.class_weights, [[1.0, 3.0], None])   # 按头：数量没有设置
        self.assertIn("class weights of 破损: 否 1, 是 3", out)
        # 测试划分一张图：破损 [是, 否, 否]，数量 [两个, 一个, 三个]；替身总是给 0 号取值。
        self.assertIn("  破损: accuracy 0.6667  recall 0.5000  precision 0.3333", out)
        self.assertIn("  数量: accuracy 0.3333  recall 0.3333  precision 0.1111", out)
        self.assertIn("数量: classifier-threshold sweep", out)
        record = runs.load(self.root, "st", run)[1]
        self.assertEqual((record["classes"], record["heads"]), (spec.classes(self.st()), models.heads(self.st())))
        [dataset_id] = [p.name for p in (self.root / "runs/st" / run / "eval").iterdir()]
        metrics = json.loads((self.root / "runs/st" / run / "eval" / dataset_id / "metrics.json").read_text())
        self.assertEqual(sorted(metrics["thresholds"]), ["数量", "破损"])
        self.assertEqual([c["name"] for c in metrics["classes"]], spec.classes(self.st()))
        self.assertIn("破损.recall", publish.candidates(self.root, self.st(), None, self.repo)[1])

        # 门槛：不带前缀的指标对每个头分别检查。
        self.edit("min: {}", "min: {recall: 0.4}")
        code, _, err = self.train("publish", "st", run)
        self.assertIn("数量.recall 0.3333 does not reach evaluate.gate.min 0.4", err)
        self.edit("min: {recall: 0.4}", "min: {破损.recall: 0.5}")
        code, out, err = self.train("publish", "st", run)
        self.assertEqual(code, 0, err)
        self.assertIn("gate min: 破损.recall 0.5000 >= 0.5", out)
        self.assertIn("4 crops compared, max probability difference 0.00000, 0 class mismatches", out)
        self.assertIn("nvinfer.txt: 破损 classifier-threshold=0.25 is below 1/2: every crop gets a class", out)
        self.assertIn("nvinfer.txt: 数量 classifier-threshold=0.25 is below 1/3", out)
        release = json.loads((self.model_dir / "release.json").read_text(encoding="utf-8"))
        self.assertNotIn("classes", release)
        self.assertEqual(release["heads"], models.heads(self.st()))
        self.assertTrue(release["consistency"]["passed"])
        self.assertEqual(sorted(release["consistency"]["heads"]), ["数量", "破损"])
        self.assertEqual(release["training_data"]["batch-01"]["instances"]["数量=三个"], 4)   # 4 张图各一个
        self.assertEqual((self.model_dir / "artifacts/labels.txt").read_text(encoding="utf-8"), "否;是\n一个;两个;三个\n")
        self.assertEqual(models.check_model(self.model_dir), [])
        self.assertEqual(models.contract_classes(release), spec.classes(self.st()))

        # 第二次发布与当前发布在每个头上比较。
        out, second = self.run_once()
        code, out, err = self.train("publish", "st", second)
        self.assertEqual(code, 0, err)
        self.assertIn(f"gate regression: 破损.recall 0.5000 vs release {release['release']} 0.5000 (improved by", out)
        self.assertIn("gate regression: 数量.recall 0.3333", out)
        # 头变了（这里调换了取值顺序）：无法比较，需要 --accept-metrics。
        current = json.loads((self.model_dir / "release.json").read_text(encoding="utf-8"))
        changed = self.st()
        changed["heads"][1]["classes"] = ["一个", "三个", "两个"]
        gate = publish.check_gate(self.repo, self.root, changed, {"dataset": dataset_id, "metrics": metrics["metrics"],
                                                                 "classes": metrics["classes"]},
                                  current, accept_metrics=True)
        self.assertEqual(gate["regression"], {"skipped": "its heads differ from model.yaml (a head was added, "
                                                         "removed, moved or changed its classes)"})

    def test_errors_are_listed_per_head_and_the_review_writes_that_attribute(self):
        out, run = self.run_once()
        code, out, err = self.train("eval", "st", run, "--errors", "--split", "train")
        self.assertEqual(code, 0, err)
        self.assertIn("6 head values on 8 crops in the train split are misclassified", out)
        self.assertIn("labeled 数量=两个, model says 一个 (0.80)", out)
        name = f"st-{run}-train"
        folder = self.root / "reviews" / name
        record = json.loads((folder / "review.json").read_text(encoding="utf-8"))
        [group, *_] = groups_in("train", 2)
        item = next(i for i in record["items"] if i["image"] == f"{group}.jpg" and i["attribute"] == "数量"
                    and i["labeled"]["value"] == "三个")
        review_items.decide(folder, item["id"], {"action": "accept"}, CLASSES)
        code, out, err = self.train("review", "apply", name)
        self.assertEqual(code, 0, err)
        shapes = json.loads((self.source() / f"{group}.json").read_text(encoding="utf-8"))["shapes"]
        self.assertEqual(shapes[5]["attributes"], {"破损": "否", "数量": "一个"})   # 只改这一项的属性

    def test_prelabel_fills_only_the_missing_heads(self):
        out, run = self.run_once()
        unchecked = self.tmp / "unchecked" / "u"
        image(unchecked / "u.jpg", (4, 5, 6), size=(640, 480))
        boxes(unchecked / "u.json", [(PARENT, [300, 300, 400, 400], {"破损": "未知"})], checked=False)
        checked = self.tmp / "checked" / "c"
        image(checked / "c.jpg", (7, 8, 9), size=(640, 480))
        boxes(checked / "c.json", [(PARENT, [300, 300, 400, 400], {})])
        self.import_(self.tmp / "unchecked")
        self.import_(self.tmp / "checked")
        before = (self.source() / "c.json").read_bytes()
        code, out, err = self.train("prelabel", "st", "--source", "batch-01", "--run", run)
        self.assertEqual(code, 0, err)
        # 已有的图片上也有缺少数量的框（每张图两个）：它们同样得到提议。
        self.assertIn(f"prelabeled 破损、数量 with run {run}: 11 values filled, 0 left empty", out)
        # 未勾选：直接写入缺少的头，人给过的“未知”不动。
        self.assertEqual(xanylabeling.read(self.source() / "u.json").shapes[0].attributes, {"破损": "未知", "数量": "一个"})
        # 已勾选：来源不变，每个（框, 头）一项提议。
        self.assertEqual((self.source() / "c.json").read_bytes(), before)
        folder = self.root / "reviews/st-prelabel-batch-01"
        items = [i for i in json.loads((folder / "review.json").read_text(encoding="utf-8"))["items"]
                 if i["image"] == "c.jpg"]
        self.assertEqual(sorted((i["attribute"], i["predicted"][0]["value"]) for i in items),
                         [("数量", "一个"), ("破损", "否")])
        for item in items:
            review_items.decide(folder, item["id"], {"action": "accept"}, CLASSES)
        code, out, err = self.train("review", "apply", "st-prelabel-batch-01")
        self.assertEqual(code, 0, err)
        self.assertEqual(xanylabeling.read(self.source() / "c.json").shapes[0].attributes, {"破损": "否", "数量": "一个"})


class HeadsDeployTest(unittest.TestCase):
    """打包时的契约：多个输出层的签名、每个头一行的 labels.txt、发布记录的 heads 与服务的锁定。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="dsf-heads-"))
        write_model(self.tmp / "models/m")
        with (self.tmp / "models/m/nvinfer.txt").open("a") as stream:
            stream.write("gie-unique-id=1\n")
        self.child = self.tmp / "models/st"
        (self.child / "artifacts").mkdir(parents=True)
        (self.child / "artifacts/model.onnx").write_bytes(b"onnx")
        (self.child / "artifacts/labels.txt").write_text("否;是\n一个;两个;三个\n")
        (self.child / "model.yaml").write_text(
            "schema: 1\nid: st\ntask: classify\ncascade: {parent: m, classes: [person]}\n"
            "heads:\n  - {attribute: 破损, classes: [否, 是], ignore_classes: [未知]}\n"
            "  - {attribute: 数量, classes: [一个, 两个, 三个]}\n"
            "input: {width: 32, height: 32}\noutput_layout: softmax\n", encoding="utf-8")
        self.release = {
            "schema": 1, "model": "st", "release": "r1", "input": {"width": 32, "height": 32},
            "heads": [{"attribute": "破损", "classes": ["否", "是"]}, {"attribute": "数量", "classes": ["一个", "两个", "三个"]}],
            "output_layout": "softmax",
            "onnx": {"batch": 1, "dynamic": False, "inputs": [{"name": "input", "shape": [1, 3, 32, 32]}],
                     "outputs": [{"name": "output_0", "shape": [1, 2]}, {"name": "output_1", "shape": [1, 3]}]},
            "artifacts": {}}
        self.write_release()
        (self.child / "nvinfer.txt").write_text(
            "[property]\nonnx-file=artifacts/model.onnx\nlabelfile-path=artifacts/labels.txt\n"
            "model-engine-file=/data/engines/st/model_b1_gpu0_fp16.engine\nbatch-size=1\n"
            "network-type=1\nprocess-mode=2\ngie-unique-id=2\noperate-on-gie-id=1\noperate-on-class-ids=1\n")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write_release(self, **changes):
        release = {**self.release, **changes}
        release["artifacts"] = {name: models.sha256(self.child / name)
                                for name in ("artifacts/model.onnx", "artifacts/labels.txt")}
        (self.child / "release.json").write_text(json.dumps(release, ensure_ascii=False), encoding="utf-8")

    def test_a_published_multi_head_model_passes(self):
        self.assertEqual(models.check_model(self.child), [])
        self.assertEqual(models.published_classes(self.tmp, "st"),
                         ["破损=否", "破损=是", "数量=一个", "数量=两个", "数量=三个"])

    def test_outputs_labels_and_heads_must_match(self):
        (self.child / "artifacts/labels.txt").write_text("否;是\n")
        self.write_release(onnx={**self.release["onnx"], "outputs": [{"name": "output_0", "shape": [1, 3]},
                                                                     {"name": "output_1", "shape": [1, 2]}]})
        self.assertEqual(models.check_model(self.child), [
            "artifacts/labels.txt must have one line per head with its classes separated by ;",
            "softmax needs 2 outputs [batch, 2], [batch, 3] in head order (one probability per class), "
            "got [[1, 3], [1, 2]]"])
        (self.child / "artifacts/labels.txt").write_text("否;是\n一个;两个;三个\n")
        self.write_release(heads=list(reversed(self.release["heads"])))
        self.assertEqual(models.check_model(self.child), [
            "heads in model.yaml differ from the published release; retrain and publish, or restore the published "
            "value"])

    def test_the_spec_and_the_config_are_checked(self):
        self.assertEqual(models.check_spec("st", {"schema": 1, "id": "st", "task": "classify", "classes": ["a", "b"],
                                                  "heads": [{"attribute": "x", "classes": ["a"]}],
                                                  "input": {"width": 1, "height": 1}, "output_layout": "softmax",
                                                  "cascade": {"parent": "m", "classes": ["p"]}}),
                         ["model.yaml: give either classes (one attribute) or heads, not both",
                          "model.yaml: heads[0] (x) needs at least two classes"])
        with (self.child / "nvinfer.txt").open("a") as stream:
            stream.write("num-detected-classes=2\n")
        self.assertEqual(models.check_model(self.child), [
            "nvinfer.txt: num-detected-classes is for detectors; a multi-head classifier takes its heads from "
            "labels.txt"])


if __name__ == "__main__":
    unittest.main()

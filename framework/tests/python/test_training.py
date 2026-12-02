"""训练工具：规格、导入、X-AnyLabeling 读写、批量确认、划分、数据集准备，训练与评估的记录，预标注与发布。

用真实的 Pillow、ffmpeg 与 numpy（builder 中已安装），以及 X-AnyLabeling 实际保存的样例文件。训练、评估、
推理与导出用假后端，ONNX 的签名与推理也用替身：这里验证记录、门槛、一致性判断与模型目录的写入；
Ultralytics、onnx 与 onnxruntime 本身只在训练机上验证。
"""

import io
import json
import os
import shutil
import subprocess
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from deploy_support import ROOT
from dsf_deploy import classes as class_diff, models
from dsf_train import (backends, cli, dataset, labeling, media, paths, publish, review_items, review_viewer, runs,
                       sources, spec, split, update, xanylabeling)
from dsf_train.backends import ultralytics
from dsf_train.tasks import classify, detect
from dsf_train.errors import TrainError

SAMPLES = Path(__file__).resolve().parent / "data/x-anylabeling-4.0.6"
NEGATIVE = SAMPLES / "20260808_102138_00023000.json"
LABELED = SAMPLES / "20260808_102827_00058000.json"   # 一个“标志牌(圆牌)”矩形框，带属性
CLASSES = ["标志牌(圆牌)", "龙门架A", "防撞桶"]

try:
    import numpy
except ModuleNotFoundError:  # 宿主可能没有；builder 中有，DSF_FORBID_SKIPS 使跳过计为失败
    numpy = None
needs_numpy = unittest.skipUnless(numpy is not None, "numpy not installed")


def image(path: Path, color: str, size=(1920, 1080)) -> Path:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def annotation(path: Path, template: Path, checked: bool, **changes) -> Path:
    """以真实样例为模板写一份标注（imagePath 指向同名图像）。"""
    document = json.loads(template.read_text(encoding="utf-8"))
    document.update({"imagePath": path.with_suffix(".jpg").name, "checked": checked, **changes})
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def new_file_mode() -> int:
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


class TrainingTestCase(unittest.TestCase):
    def setUp(self):
        # 训练机上设置的 TRAIN_DEVICE 不影响用例；需要它的用例自己设置。
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(runs.DEVICE_ENV, None)
        self.tmp = Path(tempfile.mkdtemp(prefix="dsf-train-")).resolve()
        self.repo = self.tmp / "repo"
        self.root = self.tmp / "training"
        self.raw = self.tmp / "raw"
        (self.repo / "models/m").mkdir(parents=True)
        spec.path(self.repo, "m").write_text(spec.skeleton("m", "detect", CLASSES), encoding="utf-8")
        self.set_data(sources=["batch-01"], ignore_classes=["待定"])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def set_data(self, **data):
        path = spec.path(self.repo, "m")
        text = path.read_text(encoding="utf-8")
        for key, value in data.items():
            old = next(line for line in text.splitlines() if line.startswith(f"  {key}:"))
            text = text.replace(old, f"  {key}: {json.dumps(value, ensure_ascii=False)}")
        path.write_text(text, encoding="utf-8")

    def spec(self):
        return spec.load(self.repo, "m")

    def set_mask(self, mask: str):
        """写一行 data.mask（流式映射）：替换已有的，没有时写在 data.ignore_classes 之后。"""
        path = spec.path(self.repo, "m")
        lines = path.read_text(encoding="utf-8").splitlines()
        lines = [line for line in lines if not line.startswith("  mask:")]
        at = next(i for i, line in enumerate(lines) if line.startswith("  ignore_classes:"))
        lines.insert(at + 1, f"  mask: {mask}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def train(self, *argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.main(["--repo", str(self.repo), "--train-root", str(self.root), *argv])
        return code, stdout.getvalue(), stderr.getvalue()

    def import_(self, *paths_, source="batch-01", **options):
        """导入，新来源记下 CLASSES（相当于 train update m source add 对来源的作用）。"""
        importer = sources.Importer(self.root, source, **options)
        importer.run([Path(p) for p in paths_])
        record = sources.read_record(self.source(source))
        if not record["classes"]:
            record["classes"] = list(CLASSES)
            paths.write_json(self.source(source) / paths.SOURCE_RECORD, record)
        return importer

    def source(self, name="batch-01"):
        return paths.source_dir(self.root, name)


class SpecTest(TrainingTestCase):
    def test_skeleton_is_a_valid_spec(self):
        model = self.spec()
        self.assertEqual(model["classes"], CLASSES)
        self.assertEqual(models.check_spec("m", model), [])  # 也满足打包时的部署契约

    def test_class_names_that_need_quoting_stay_strings(self):
        names = ["1", "yes", "a: b", " padded", "标志牌(绿底矩形)"]
        text = spec.skeleton("n", "detect", names)
        (self.repo / "models/n").mkdir()
        spec.path(self.repo, "n").write_text(text, encoding="utf-8")
        self.assertEqual(spec.load(self.repo, "n")["classes"], names)

    def test_tasks_that_are_not_implemented_are_reported_early(self):
        with self.assertRaisesRegex(TrainError, "task segment is not supported yet"):
            spec.skeleton("n", "segment", ["a"])
        with self.assertRaisesRegex(TrainError, "unknown task 'track'"):
            spec.skeleton("n", "track", ["a"])
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text() + "cascade: {parent: x, classes: [a]}\n")
        with self.assertRaisesRegex(TrainError, "cascade is only for second-stage classify models"):
            self.spec()

    def test_init_creates_the_spec_once(self):
        code, out, _ = self.train("init", "new", "--task", "detect", "--class", "a", "--class", "b")
        self.assertEqual(code, 0, out)
        self.assertEqual(spec.load(self.repo, "new")["classes"], ["a", "b"])
        code, _, err = self.train("init", "new", "--task", "detect", "--class", "a")
        self.assertEqual((code, "already exists" in err), (1, True))
        code, _, err = self.train("init", "other", "--task", "detect")
        self.assertIn("give at least one class", err)

    def test_split_fractions_are_checked(self):
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("val: 0.15", "val: 0.9"))
        with self.assertRaisesRegex(TrainError, "val and test must be fractions whose sum is below 1"):
            self.spec()


class ReaderTest(unittest.TestCase):
    def test_reads_the_files_saved_by_x_anylabeling(self):
        negative = xanylabeling.read(NEGATIVE)
        self.assertEqual((negative.width, negative.height, negative.shapes, negative.checked), (1920, 1080, [], False))
        labeled = xanylabeling.read(LABELED)
        [shape] = labeled.shapes
        self.assertEqual((shape.label, shape.shape_type, len(shape.points)), ("标志牌(圆牌)", "rectangle", 4))
        self.assertEqual(shape.attributes, {"遮挡": "否", "脏污": "否", "破损": "否", "歪斜": "否"})

    def test_update_keeps_every_other_field(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "a.json"
            shutil.copy(LABELED, path)
            before = json.loads(path.read_text())
            xanylabeling.update(path, checked=True)
            after = json.loads(path.read_text())
            self.assertEqual(list(after), list(before))  # 键的顺序不变
            self.assertEqual(after, {**before, "checked": True})
            self.assertEqual(path.stat().st_mode & 0o777, new_file_mode())  # 不因原子替换变成 0600


class ImportTest(TrainingTestCase):
    def test_images_are_deduplicated_and_bring_their_annotations(self):
        image(self.raw / "cam1/20260808_102827_00000001.jpg", "red")
        image(self.raw / "cam1/20260808_102827_00000002.jpg", "blue")
        annotation(self.raw / "cam1/20260808_102827_00000001.json", LABELED, checked=True)
        shutil.copy(self.raw / "cam1/20260808_102827_00000001.jpg", self.raw / "copy.jpg")
        (self.raw / "broken.jpg").write_bytes(b"not an image")
        (self.raw / "notes.txt").write_text("x")
        importer = self.import_(self.raw)
        self.assertEqual(importer.report["images imported"], 2)
        self.assertEqual(importer.report["duplicates skipped"], 1)
        self.assertEqual(importer.report["unreadable images skipped"], 1)
        self.assertEqual(importer.report["other files skipped"], 1)
        record = sources.read_record(self.source())
        info = record["images"]["20260808_102827_00000001.jpg"]
        self.assertEqual((info["width"], info["height"], info["group"]), (1920, 1080, "dir:batch-01/cam1"))
        self.assertEqual(info["origin"], str(self.raw / "cam1/20260808_102827_00000001.jpg"))
        imported = xanylabeling.read(self.source() / "20260808_102827_00000001.json")
        self.assertEqual((imported.image, imported.checked), ("20260808_102827_00000001.jpg", True))
        self.assertEqual(list(self.source().glob("*.txt")), [])   # 导入不涉及模型，不写类别文件
        # 同一张图不能进入另一个来源（可能一边训练一边测试）
        again = self.import_(self.raw / "cam1", source="batch-02")
        self.assertEqual((again.report["images imported"], again.report["duplicates skipped"]), (0, 2))

    def test_capture_groups(self):
        image(self.raw / "20260808_102138_00023000.jpg", "red")
        image(self.raw / "20260808_102138_00024000.jpg", "blue")
        image(self.raw / "single.jpg", "green")
        self.import_(self.raw, group_by="filename_prefix")
        groups = {n: i["group"] for n, i in sources.read_record(self.source())["images"].items()}
        self.assertEqual(groups, {"20260808_102138_00023000.jpg": "prefix:20260808_102138",
                                  "20260808_102138_00024000.jpg": "prefix:20260808_102138",
                                  "single.jpg": "prefix:single"})

    def test_same_name_from_different_directories(self):
        image(self.raw / "a/frame.jpg", "red")
        image(self.raw / "b/frame.jpg", "blue")
        self.import_(self.raw)
        names = sorted(sources.read_record(self.source())["images"])
        self.assertEqual(names[0], "frame.jpg")
        self.assertRegex(names[1], r"^frame_[0-9a-f]{8}\.jpg$")

    def test_video_frames_are_sampled_and_near_duplicates_dropped(self):
        video = self.raw / "clip.mp4"
        video.parent.mkdir(parents=True)
        # 前 3 秒静止画面，后 3 秒每秒一种颜色：静止部分只保留一帧
        colors = "color=c=gray:s=320x240:d=3,format=yuv420p[a];" \
                 "color=c=red:s=320x240:d=1[r];color=c=blue:s=320x240:d=1[b];color=c=green:s=320x240:d=1[g];" \
                 "[r][b][g]concat=n=3,format=yuv420p,drawgrid=w=40:h=40:c=white[c];[a][c]concat=n=2[v]"
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", "nullsrc",
                        "-filter_complex", colors, "-map", "[v]", "-r", "10", str(video)], check=True)
        importer = self.import_(video)
        record = sources.read_record(self.source())
        frames = sorted(record["images"])
        self.assertEqual(frames[0], "clip_00000000.jpg")
        self.assertGreaterEqual(importer.report["similar frames skipped"], 2)
        self.assertEqual(len({record["images"][f]["group"] for f in frames}), 1)
        self.assertTrue(record["images"][frames[0]]["group"].startswith("video:"))
        self.assertEqual(record["images"]["clip_00000000.jpg"]["time_ms"], 0)
        self.assertFalse(any(p.name.startswith(".dsf-frames") for p in self.source().iterdir()))
        limited = self.import_(video, source="batch-02", dedupe=-1, max_frames=2)
        self.assertEqual(limited.report["video frames imported"], 0)  # 已全部导入过的帧按内容去重
        self.assertGreater(limited.report["duplicates skipped"], 0)


class AcceptTest(TrainingTestCase):
    def setUp(self):
        super().setUp()
        for index in range(3):
            image(self.raw / f"f_{index}.jpg", ["red", "blue", "green"][index])
        annotation(self.raw / "f_0.json", LABELED, checked=False)
        annotation(self.raw / "f_1.json", NEGATIVE, checked=False)
        self.import_(self.raw)

    def test_accept_named_images(self):
        code, out, _ = self.train("accept", "batch-01", "f_0")
        self.assertEqual((code, out.strip()), (0, "marked 1 annotations of batch-01 as checked"))
        self.assertTrue(xanylabeling.read(self.source() / "f_0.json").checked)
        self.assertFalse(xanylabeling.read(self.source() / "f_1.json").checked)
        record = sources.read_record(self.source())
        self.assertEqual(record["accepted"][0]["images"], ["f_0.jpg"])
        code, _, err = self.train("accept", "batch-01", "f_2.jpg")
        self.assertEqual(code, 1)
        self.assertIn("have no annotation yet, label them first: f_2.jpg", err)

    def test_accept_all_skips_unlabeled_images(self):
        self.assertEqual(sources.accept(self.root, "batch-01", [], everything=True), (2, []))
        self.assertEqual(sources.accept(self.root, "batch-01", [], everything=True), (0, []))
        with self.assertRaisesRegex(TrainError, "name the images to accept, or pass --all"):
            sources.accept(self.root, "batch-01", [])

    def test_images_that_failed_the_check_stay_out_and_are_not_accepted(self):
        # X-AnyLabeling 4.3 的第三种状态：检查不通过（checked: "failed"）
        xanylabeling.update(self.source() / "f_1.json", checked="failed")
        failed = xanylabeling.read(self.source() / "f_1.json")
        self.assertEqual((failed.checked, failed.failed), (False, True))
        self.assertEqual(dataset.skip_reason("f_1.jpg", failed, {"f_1.jpg": ["x"]}), "check failed")
        code, _, err = self.train("accept", "batch-01", "f_1")
        self.assertEqual(code, 1)
        self.assertIn("1 of these images failed the check in X-AnyLabeling (f_1.jpg): fix them and mark them passed "
                      "there", err)
        code, out, err = self.train("accept", "batch-01", "--all")
        self.assertEqual(code, 0, err)
        self.assertIn("marked 1 annotations of batch-01 as checked", out)
        self.assertIn("left 1 images that failed the check in X-AnyLabeling as they are", out)
        self.assertEqual(json.loads((self.source() / "f_1.json").read_text(encoding="utf-8"))["checked"], "failed")


class RegroupTest(TrainingTestCase):
    def setUp(self):
        super().setUp()
        image(self.raw / "lap1/f_0.jpg", "red")
        image(self.raw / "lap1/f_1.jpg", "blue")
        image(self.raw / "lap2/f_2.jpg", "green")
        annotation(self.raw / "lap1/f_0.json", LABELED, checked=True)
        self.import_(self.raw)
        self.map = self.tmp / "groups.json"

    def write_map(self, mapping):
        self.map.write_text(json.dumps(mapping), encoding="utf-8")

    def groups(self):
        return {n: i["group"] for n, i in sources.read_record(self.source())["images"].items()}

    def test_listed_images_get_the_mapped_group_and_keep_the_imported_one(self):
        self.write_map({"f_0.jpg": "seg01", "f_2.jpg": "seg01"})
        code, out, err = self.train("regroup", "batch-01", "--map", str(self.map), "--dry-run")
        self.assertEqual(code, 0, err)
        self.assertIn("would change the capture group of 2 images of batch-01", out)
        self.assertEqual(self.groups()["f_0.jpg"], "dir:batch-01/lap1")   # --dry-run 不写
        code, out, err = self.train("regroup", "batch-01", "--map", str(self.map))
        self.assertEqual(code, 0, err)
        self.assertIn("changed the capture group of 2 images of batch-01", out)
        self.assertRegex(out, r"  m: (no image changes split|\d+ images move from \w+ to \w+ \(\d checked\))")
        record = sources.read_record(self.source())
        self.assertEqual(self.groups(), {"f_0.jpg": "map:seg01", "f_1.jpg": "dir:batch-01/lap1",
                                         "f_2.jpg": "map:seg01"})
        self.assertEqual(record["images"]["f_2.jpg"]["import_group"], "dir:batch-01/lap2")
        self.assertNotIn("import_group", record["images"]["f_1.jpg"])
        self.assertEqual(record["regroups"][0]["images"], 2)
        self.assertEqual(record["regroups"][0]["sha256"], paths.sha256(self.map))
        # 再次改写：import_group 仍是导入时的组；没有变化的图像不计入
        self.write_map({"f_0.jpg": "seg01", "f_2.jpg": "seg02"})
        self.assertEqual(sources.regroup(self.root, "batch-01", self.map),
                         {"f_2.jpg": ("map:seg01", "map:seg02")})
        record = sources.read_record(self.source())
        self.assertEqual(record["images"]["f_2.jpg"]["import_group"], "dir:batch-01/lap2")
        self.assertEqual(len(record["regroups"]), 2)

    def test_split_moves_are_reported_per_model(self):
        # 找一个使 f_0（已勾选）换划分的组名，确认报告计入已勾选的图像
        params = self.spec()["data"]["split"]
        before = split.assign("dir:batch-01/lap1", params["seed"], params["val"], params["test"])
        target = next(f"seg{i}" for i in range(1000)
                      if split.assign(f"map:seg{i}", params["seed"], params["val"], params["test"]) != before)
        after = split.assign(f"map:{target}", params["seed"], params["val"], params["test"])
        self.write_map({"f_0.jpg": target})
        code, out, err = self.train("regroup", "batch-01", "--map", str(self.map))
        self.assertEqual(code, 0, err)
        self.assertIn(f"  m: 1 images move from {before} to {after} (1 checked)", out)

    def test_bad_maps_are_rejected_without_writing(self):
        for mapping, message in (({"nope.jpg": "seg01"}, "1 names are not images of source batch-01: nope.jpg"),
                                 ({"f_0.jpg": " seg01"}, "must be a non-empty name without surrounding spaces"),
                                 ({"f_0.jpg": 3}, "must be a non-empty name"),
                                 (["f_0.jpg"], r"expected a JSON object")):
            self.write_map(mapping)
            with self.assertRaisesRegex(TrainError, message):
                sources.regroup(self.root, "batch-01", self.map)
        self.assertNotIn("regroups", sources.read_record(self.source()))
        self.assertEqual(self.groups()["f_0.jpg"], "dir:batch-01/lap1")


class TrainRootTest(unittest.TestCase):
    def test_default_is_under_the_shared_projects_home(self):
        # 自带 project.env：builder 在非 profiles 用例跑完之后才复制项目的 project.env。
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as repo, \
                mock.patch.dict(os.environ, {"HOME": home}):
            os.environ.pop("TRAIN_ROOT", None)
            (Path(repo) / "project.env").write_text("PROJECT_NAME=demo\n")
            self.assertEqual(paths.train_root(Path(repo)), Path(home) / "projects" / "demo" / "training")

    def test_explicit_root_wins(self):
        with mock.patch.dict(os.environ, {"TRAIN_ROOT": "/srv/train"}):
            self.assertEqual(paths.train_root(ROOT), Path("/srv/train"))
            self.assertEqual(paths.train_root(ROOT, "/srv/other"), Path("/srv/other"))


class SplitTest(unittest.TestCase):
    def test_assignment_depends_only_on_the_group(self):
        groups = [f"video:{i:04d}" for i in range(4000)]
        first = [split.assign(g, 42, 0.15, 0.15) for g in groups]
        self.assertEqual(first, [split.assign(g, 42, 0.15, 0.15) for g in groups])
        for name, expected in (("train", 0.7), ("val", 0.15), ("test", 0.15)):
            self.assertAlmostEqual(first.count(name) / len(groups), expected, delta=0.03)
        self.assertNotEqual(first, [split.assign(g, 7, 0.15, 0.15) for g in groups])


class PrepareTest(TrainingTestCase):
    def setUp(self):
        super().setUp()
        image(self.raw / "a/f_0.jpg", "red")
        image(self.raw / "a/f_1.jpg", "blue")
        image(self.raw / "a/f_2.jpg", "green")
        annotation(self.raw / "a/f_0.json", LABELED, checked=True)
        annotation(self.raw / "a/f_1.json", NEGATIVE, checked=True)
        annotation(self.raw / "a/f_2.json", LABELED, checked=False)

    def prepare(self):
        return dataset.prepare(self.repo, self.root, self.spec())

    def test_only_checked_images_enter_the_dataset(self):
        self.import_(self.raw)
        result = self.prepare()
        samples = {s["image"]: s for s in result.manifest["samples"]}
        self.assertEqual(sorted(samples), ["f_0.jpg", "f_1.jpg"])
        self.assertEqual(samples["f_1.jpg"]["objects"], [])  # 已检查的负样本
        [box] = samples["f_0.jpg"]["objects"]
        self.assertEqual(box["class"], 0)
        self.assertEqual(box["box"], [1345.79, 456.12, 1379.87, 491.62])
        self.assertEqual(box["attributes"]["遮挡"], "否")
        self.assertEqual(result.skipped[("batch-01", "not checked")], 1)
        lines = dataset.report(result, self.spec())
        self.assertIn("  skipped 1 images of batch-01: not checked", lines)

    def test_the_view_is_a_yolo_dataset_of_hard_links(self):
        self.import_(self.raw)
        result = self.prepare()
        view = result.directory / paths.VIEW / "ultralytics"
        split_name = result.manifest["samples"][0]["split"]
        labels = (view / "labels" / split_name / "batch-01__f_0.txt").read_text().split()
        self.assertEqual(labels[0], "0")
        self.assertAlmostEqual(float(labels[1]), (1345.79 + 1379.87) / 2 / 1920, places=5)
        self.assertEqual((view / "labels" / split_name / "batch-01__f_1.txt").read_text(), "")
        linked = view / "images" / split_name / "batch-01__f_0.jpg"
        self.assertEqual(linked.stat().st_ino, (self.source() / "f_0.jpg").stat().st_ino)
        data_yaml = (view / "data.yaml").read_text(encoding="utf-8")
        self.assertIn(f"path: {view}\n", data_yaml)
        self.assertIn('  0: "标志牌(圆牌)"\n', data_yaml)
        self.assertEqual((self.root / "datasets/m/latest").read_text().strip(), result.dataset_id)

    def test_a_view_of_one_split_still_names_train_and_val(self):
        # 旧发布在新数据集上评估时（§15.6）视图只有测试划分；Ultralytics 校验检测数据集时要求 train 与 val 键。
        self.import_(self.raw)
        manifest = self.prepare().manifest
        only_test = {**manifest, "samples": [{**s, "split": "test"} for s in manifest["samples"]]}
        view = self.root / "one-split"
        ultralytics.write_view("detect", only_test, self.root, view, view)
        keys = dict(line.split(": ", 1) for line in (view / "data.yaml").read_text(encoding="utf-8").splitlines()
                    if line.startswith(("train:", "val:", "test:")))
        self.assertEqual(keys, {"train": "images/test", "val": "images/test", "test": "images/test"})

    def test_images_the_backend_rewrites_are_copied_into_the_view(self):
        # 结尾不是 FF D9 的 JPEG 能解码，但 Ultralytics 会原地“修复”它：经硬链接会改动来源。
        with (self.raw / "a/f_1.jpg").open("ab") as stream:
            stream.write(b"\x00\x00")
        self.import_(self.raw)
        result = self.prepare()
        sample = next(s for s in result.manifest["samples"] if s["image"] == "f_1.jpg")
        copied = result.directory / paths.VIEW / "ultralytics/images" / sample["split"] / "batch-01__f_1.jpg"
        self.assertNotEqual(copied.stat().st_ino, (self.source() / "f_1.jpg").stat().st_ino)
        self.assertEqual(copied.read_bytes(), (self.source() / "f_1.jpg").read_bytes())
        copied.write_bytes(b"rewritten")                                          # 重写视图不影响来源
        self.assertEqual(paths.sha256(self.source() / "f_1.jpg"), sample["sha256"])

    def test_the_identity_follows_the_content(self):
        self.import_(self.raw)
        first = self.prepare()
        again = self.prepare()
        self.assertEqual((again.dataset_id, again.reused), (first.dataset_id, True))
        document = json.loads((self.source() / "f_0.json").read_text())
        document["shapes"][0]["points"][0][0] -= 5
        (self.source() / "f_0.json").write_text(json.dumps(document, ensure_ascii=False))
        changed = self.prepare()
        self.assertNotEqual(changed.dataset_id, first.dataset_id)
        self.assertFalse(changed.reused)

    def test_new_sources_do_not_move_existing_samples(self):
        self.import_(self.raw)
        before = {s["image"]: s["split"] for s in self.prepare().manifest["samples"]}
        for index in range(20):
            path = image(self.tmp / f"more/g{index}/x_{index}.jpg", "#%06x" % (index * 4000))
            annotation(path.with_suffix(".json"), NEGATIVE, checked=True)
        self.import_(self.tmp / "more", source="batch-02")
        self.set_data(sources=["batch-01", "batch-02"])
        after = {s["image"]: s["split"] for s in self.prepare().manifest["samples"] if s["source"] == "batch-01"}
        self.assertEqual(after, before)

    def test_annotation_problems_are_listed_together(self):
        annotation(self.raw / "a/f_0.json", LABELED, checked=True,
                   shapes=[{"label": "标志牌(方牌)", "points": [[1, 1], [9, 9]], "shape_type": "rectangle"},
                           {"label": "龙门架A", "points": [[1, 1], [5000, 9]], "shape_type": "rectangle"},
                           {"label": "待定", "points": [[1, 1], [9, 9]], "shape_type": "rectangle"},
                           {"label": "防撞桶", "points": [[1, 1], [9, 1], [9, 9]], "shape_type": "polygon"}])
        self.import_(self.raw)
        with self.assertRaisesRegex(TrainError, "2 problems in the checked annotations(.|\n)*"
                                                "batch-01/f_0.jpg: unknown class '标志牌\\(方牌\\)'(.|\n)*"
                                                "batch-01/f_0.jpg: 龙门架A: box .* is outside the 1920x1080 image"):
            self.prepare()
        annotation(self.source() / "f_0.json", LABELED, checked=True,
                   shapes=[{"label": "待定", "points": [[1, 1], [9, 9]], "shape_type": "rectangle"},
                           {"label": "防撞桶", "points": [[1, 1], [9, 1], [9, 9]], "shape_type": "polygon"}])
        result = self.prepare()
        self.assertEqual(result.ignored_shapes, {"polygon shapes (not used by task detect)": 1})  # 忽略的类别与其他任务的形状不是错误
        self.assertEqual(next(s for s in result.manifest["samples"] if s["image"] == "f_0.jpg")["objects"], [])

    def test_images_changed_after_import_are_rejected(self):
        self.import_(self.raw)
        image(self.source() / "f_1.jpg", "white")  # 链接被替换成另一张图
        with self.assertRaisesRegex(TrainError, "batch-01/f_1.jpg: the image changed after it was imported"):
            self.prepare()

    def test_nothing_checked_or_no_sources(self):
        self.set_data(sources=[])
        with self.assertRaisesRegex(TrainError, "data.sources of m is empty"):
            self.prepare()
        self.set_data(sources=["batch-01"])
        with self.assertRaisesRegex(TrainError, "batch-01 is not a source"):
            self.prepare()
        image(self.tmp / "other/x.jpg", "red")
        self.import_(self.tmp / "other")
        with self.assertRaisesRegex(TrainError, "no checked images in batch-01"):
            self.prepare()


class MaskTest(TrainingTestCase):
    """data.mask（docs/training.md §6.1）：忽略标签与过小的框在视图中涂灰，既不是目标也不是背景。"""
    SIGN = [1345.79, 456.12, 1379.87, 491.62]   # LABELED 中的标志牌，短边约 34px

    def setUp(self):
        super().setUp()
        image(self.raw / "a/f_0.jpg", "red")
        image(self.raw / "a/f_1.jpg", "blue")
        self.shapes = [
            {"label": "标志牌(圆牌)", "points": [[100, 100], [300, 260]], "shape_type": "rectangle"},
            {"label": "龙门架A", "points": [[600, 600], [620, 625]], "shape_type": "rectangle"},    # 短边 20
            {"label": "忽略", "points": [[250, 200], [400, 300]], "shape_type": "rectangle"}]     # 压在标志牌上
        annotation(self.raw / "a/f_0.json", LABELED, checked=True, shapes=self.shapes)
        annotation(self.raw / "a/f_1.json", LABELED, checked=True)
        self.import_(self.raw)

    def prepare(self):
        return dataset.prepare(self.repo, self.root, self.spec())

    def test_mask_labels_and_small_boxes_are_grayed_and_left_out(self):
        self.set_mask("{classes: [忽略], min_size: 32}")
        result = self.prepare()
        samples = {s["image"]: s for s in result.manifest["samples"]}
        self.assertEqual([o["box"] for o in samples["f_0.jpg"]["objects"]], [[100, 100, 300, 260]])
        self.assertEqual(samples["f_0.jpg"]["masked"], [[600, 600, 620, 625], [250, 200, 400, 300]])
        self.assertEqual([o["box"] for o in samples["f_1.jpg"]["objects"]], [self.SIGN])   # 34px ≥ 32
        self.assertNotIn("masked", samples["f_1.jpg"])
        self.assertEqual(result.ignored_shapes, {"boxes masked as 忽略 (data.mask.classes)": 1,
                                                 "boxes masked for a shorter side below 32px (data.mask.min_size)": 1})
        self.assertIn("  ignored 1 boxes masked as 忽略 (data.mask.classes)", dataset.report(result, self.spec()))

        from PIL import Image
        view = result.directory / paths.VIEW / "ultralytics/images"
        grayed = view / samples["f_0.jpg"]["split"] / "batch-01__f_0.jpg"
        self.assertNotEqual(grayed.stat().st_ino, (self.source() / "f_0.jpg").stat().st_ino)
        with Image.open(grayed) as picture:
            self.assertEqual(picture.size, (1920, 1080))
            pixel = lambda x, y: picture.getpixel((x, y))
            # JPEG 按 8×8 块（色度 16×16）编码，边缘几个像素会互相渗透：只看离边缘远的点。
            for x, y in ((610, 612), (360, 250), (330, 285)):          # 涂灰：小框，忽略框伸出标志牌的部分
                self.assertTrue(all(abs(v - 114) <= 6 for v in pixel(x, y)), (x, y, pixel(x, y)))
            for x, y in ((275, 230), (150, 150), (50, 50), (650, 660)):  # 原样：标志牌内（与忽略框重叠处）与框外
                red, green, blue = pixel(x, y)
                self.assertTrue(red > 240 and green < 15 and blue < 15, (x, y, pixel(x, y)))
        linked = view / samples["f_1.jpg"]["split"] / "batch-01__f_1.jpg"
        self.assertEqual(linked.stat().st_ino, (self.source() / "f_1.jpg").stat().st_ino)   # 没有涂灰的仍是链接
        self.assertEqual(paths.sha256(self.source() / "f_0.jpg"), samples["f_0.jpg"]["sha256"])

        self.set_mask("{min_size: 40}")   # 只按尺寸：忽略标签不再被接受，f_1 的 34px 标志牌被涂灰
        with self.assertRaisesRegex(TrainError, "batch-01/f_0.jpg: unknown class '忽略'"):
            self.prepare()

    def test_boxes_at_the_image_edge_are_masked(self):
        self.shapes = [
            {"label": "标志牌(圆牌)", "points": [[0, 300], [80, 380]], "shape_type": "rectangle"},       # 贴左边
            {"label": "防撞桶", "points": [[1000, 1000], [1100, 1077]], "shape_type": "rectangle"},    # 离下边 3px
            {"label": "龙门架A", "points": [[1800, 0], [1916, 60]], "shape_type": "rectangle"},       # 离右边 4px，贴上边
            {"label": "标志牌(圆牌)", "points": [[4, 500], [100, 600]], "shape_type": "rectangle"}]   # 离左边 4px
        annotation(self.source() / "f_0.json", LABELED, checked=True, shapes=self.shapes)
        self.set_mask("{edge: 3}")
        result = self.prepare()
        sample = next(s for s in result.manifest["samples"] if s["image"] == "f_0.jpg")
        self.assertEqual([o["box"] for o in sample["objects"]], [[4, 500, 100, 600]])
        self.assertEqual(sample["masked"], [[0, 300, 80, 380], [1000, 1000, 1100, 1077], [1800, 0, 1916, 60]])
        self.assertEqual(result.ignored_shapes, {"boxes masked for touching the image edge (data.mask.edge 3px)": 3})
        self.set_mask("{edge: -1}")
        with self.assertRaisesRegex(TrainError, "data.mask.edge must be an integer >= 0"):
            self.spec()

    def test_mask_labels_are_offered_in_the_labeling_files(self):
        self.set_mask("{classes: [忽略, 待定]}")
        self.set_data(ignore_classes=[])
        labeling.generate(self.repo, self.root, "batch-01")
        self.assertEqual(read_lines(self.source() / "m.classes.txt"), [*CLASSES, "忽略", "待定"])
        document = json.loads((self.source() / "m.attributes.json").read_text(encoding="utf-8"))
        self.assertEqual((document["忽略"], document["待定"]), ({}, {}))

    def test_grayed_copies_keep_the_exif_orientation(self):
        from PIL import Image
        from dsf_train import media
        source, target = self.tmp / "o.jpg", self.tmp / "out/o.jpg"
        exif = Image.Exif()
        exif[0x0112] = 6   # Orientation：顺时针转 90°
        Image.new("RGB", (64, 32), (255, 0, 0)).save(source, exif=exif.tobytes())
        media.masked_copy(source, target, [[0, 0, 16, 16]], [])
        with Image.open(target) as picture:
            self.assertEqual(picture.getexif().get(0x0112), 6)

    def test_labels_another_model_masks_in_a_shared_source_are_not_errors(self):
        # n 与 m 共用 batch-01：m 涂灰的“忽略”写进了标注，n 读取时忽略它
        (self.repo / "models/n").mkdir()
        spec.path(self.repo, "n").write_text(spec.skeleton("n", "detect", CLASSES[:1]), encoding="utf-8")
        text = spec.path(self.repo, "n").read_text(encoding="utf-8").replace("  sources: []", "  sources: [batch-01]")
        spec.path(self.repo, "n").write_text(text, encoding="utf-8")
        other = spec.load(self.repo, "n")
        with self.assertRaisesRegex(TrainError, "batch-01/f_0.jpg: unknown class '忽略'"):
            dataset.prepare(self.repo, self.root, other)
        self.set_mask("{classes: [忽略]}")
        sample = next(s for s in dataset.prepare(self.repo, self.root, other).manifest["samples"]
                      if s["image"] == "f_0.jpg")
        self.assertEqual([o["box"] for o in sample["objects"]], [[100, 100, 300, 260]])
        self.assertNotIn("masked", sample)   # 涂灰是 m 的规格，n 只是不报错

    def test_a_mask_with_nothing_to_mask_keeps_the_dataset(self):
        annotation(self.source() / "f_0.json", LABELED, checked=True)
        first = self.prepare().dataset_id
        self.set_mask("{classes: [忽略], min_size: 16}")
        again = self.prepare()
        self.assertEqual((again.dataset_id, again.reused), (first, True))

    def test_invalid_masks_are_spec_errors(self):
        for mask, message in (("[忽略]", "data.mask must be a mapping"),
                              ("{classes: [龙门架A]}", "data.mask.classes must list labels that are neither"),
                              ("{classes: [待定]}", "data.mask.classes must list labels that are neither"),
                              ("{min_size: 0}", "data.mask.min_size must be an integer >= 1"),
                              ("{min_size: 1.5}", "data.mask.min_size must be an integer >= 1"),
                              ("{size: 3}", "data.mask: unknown keys size")):
            path = spec.path(self.repo, "m")
            saved = path.read_text(encoding="utf-8")
            self.set_mask(mask)
            with self.assertRaisesRegex(TrainError, message):
                self.spec()
            path.write_text(saved, encoding="utf-8")

    def test_a_mask_label_cannot_become_a_class(self):
        self.set_mask("{classes: [忽略]}")
        with self.assertRaisesRegex(TrainError, "忽略 is in data.mask.classes of m: remove it from there first"):
            update.add(self.repo, self.root, self.spec(), "忽略")


class MergeLabelingFilesTest(unittest.TestCase):
    def test_files_of_several_sources_merge_into_one_with_the_union_of_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, target = Path(tmp, "a"), Path(tmp, "b"), Path(tmp, "review")
            for d in (a, b, target):
                d.mkdir()
            # a 中的防撞桶只见过 否/未知（没有模型声明），b 中由二级模型声明了全部取值；数量只在 a 中出现
            (a / "m.classes.txt").write_text("防撞桶\n标志牌\n", encoding="utf-8")
            (b / "m.classes.txt").write_text("防撞桶\n标志牌\n忽略\n", encoding="utf-8")
            (a / "m.attributes.json").write_text(json.dumps({
                "防撞桶": {"破损": ["否", "未知"], "数量": ["一个"]}, "标志牌": {},
                labeling.WIDGETS: {"防撞桶": {"破损": "radiobutton", "数量": "radiobutton"}, "标志牌": {}}}),
                encoding="utf-8")
            (b / "m.attributes.json").write_text(json.dumps({
                "防撞桶": {"破损": ["否", "是", "未知"]},
                "标志牌": {"主色": ["白", "黄", "绿", "蓝", "红", "褐", "未知"]}, "忽略": {},
                labeling.WIDGETS: {"防撞桶": {"破损": "radiobutton"}, "标志牌": {"主色": "combobox"}, "忽略": {}}}),
                encoding="utf-8")

            written = labeling.merge([a, b], target)

            self.assertEqual([p.name for p in written], ["m.attributes.json", "m.classes.txt"])
            self.assertEqual((target / "m.classes.txt").read_text(encoding="utf-8"), "防撞桶\n标志牌\n忽略\n")
            document = json.loads((target / "m.attributes.json").read_text(encoding="utf-8"))
            self.assertEqual(document["防撞桶"], {"数量": ["一个"], "破损": ["否", "是", "未知"]})
            self.assertEqual(list(document)[:3], ["防撞桶", "标志牌", "忽略"])
            self.assertEqual(document[labeling.WIDGETS]["标志牌"], {"主色": "combobox"})
            self.assertEqual(document[labeling.WIDGETS]["防撞桶"], {"数量": "radiobutton", "破损": "radiobutton"})


class ReviewFolderTest(unittest.TestCase):
    def test_copies_are_written_in_the_x_anylabeling_layout_and_sources_stay_as_they_are(self):
        from dsf_train import review as folders
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = paths.source_dir(root, "s")
            source.mkdir(parents=True)
            (source / "a.jpg").write_bytes(b"jpeg")
            # 别的工具写的标注：缺 version、flags、imageData，矩形两个点，形状缺字段
            legacy = {"shapes": [{"label": "防撞桶", "shape_type": "rectangle", "points": [[10, 20], [30, 40]],
                                  "flags": {}}],
                      "imageWidth": 64, "imageHeight": 48, "imagePath": "a.jpg", "checked": False, "extra": 1}
            (source / "a.json").write_text(json.dumps(legacy), encoding="utf-8")
            before = (source / "a.json").read_bytes()

            target = folders._write(root, "r", "m", "run", [{"source": "s", "image": "a.jpg", "boxes": [],
                                                            "lines": ["check"]}], "header")

            copy = json.loads((target / "s__a.json").read_text(encoding="utf-8"))
            self.assertEqual(list(copy), list(xanylabeling.TOP_FIELDS))
            self.assertEqual((copy["imagePath"], copy["imageData"]), ("s__a.jpg", None))
            self.assertEqual(copy["shapes"][0]["points"], [[10, 20], [30, 20], [30, 40], [10, 40]])
            self.assertEqual(list(copy["shapes"][0]), [k for k in xanylabeling.SHAPE_FIELDS if k != "score"])
            self.assertEqual((source / "a.json").read_bytes(), before)
            applied = folders.apply(root, "r")                       # 没改过的副本不写回
            self.assertEqual((applied.written, applied.unchanged), ([], 1))
            self.assertEqual((source / "a.json").read_bytes(), before)


class ClassDiffTest(unittest.TestCase):
    def test_differences_by_name_and_position(self):
        self.assertEqual(class_diff.diff(["a", "b"], ["a", "b"]), [])
        self.assertEqual(class_diff.diff(["a", "b"], ["a", "b", "c"]), ["added c (class 2)"])
        self.assertEqual(class_diff.diff(["a", "b", "c"], ["a", "x", "c"]), ["class 1: b -> x"])
        self.assertEqual(class_diff.diff(["a", "b", "c"], ["b", "c"]),
                         ["removed a (was class 0)", "renumbered b 1->0, c 2->1"])


class ClassDependencyTest(TrainingTestCase):
    """来源 → 模型的类别依赖：模型的类别必须在每个来源的 classes 中（docs/training.md §15.1）。"""
    def setUp(self):
        super().setUp()
        image(self.raw / "a/f_0.jpg", "red")
        image(self.raw / "a/f_1.jpg", "blue")
        annotation(self.raw / "a/f_0.json", LABELED, checked=True)
        annotation(self.raw / "a/f_1.json", NEGATIVE, checked=True)
        self.import_(self.raw)

    def prepare(self):
        return dataset.prepare(self.repo, self.root, self.spec())

    def set_source_classes(self, names, source="batch-01"):
        record = sources.read_record(self.source(source))
        record["classes"] = names
        paths.write_json(self.source(source) / paths.SOURCE_RECORD, record)

    def test_classes_of_the_source_the_model_does_not_use_are_ignored(self):
        self.set_source_classes(CLASSES + ["护栏"])
        annotation(self.source() / "f_0.json", LABELED, checked=True,
                   shapes=[{"label": "护栏", "points": [[1, 1], [9, 9]], "shape_type": "rectangle"}])
        sample = next(s for s in self.prepare().manifest["samples"] if s["image"] == "f_0.jpg")
        self.assertEqual(sample["objects"], [])
        annotation(self.source() / "f_0.json", LABELED, checked=True,
                   shapes=[{"label": "护拦", "points": [[1, 1], [9, 9]], "shape_type": "rectangle"}])
        with self.assertRaisesRegex(TrainError, "batch-01/f_0.jpg: unknown class '护拦'"):
            self.prepare()  # 两边都没有的标签仍是错误：拼写错误不会悄悄变成新类别

    def test_every_class_of_the_model_must_be_in_every_source(self):
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("  - 防撞桶\n", "  - 防撞桶\n  - 新类别\n"))  # 手改规格
        with self.assertRaisesRegex(TrainError, "source batch-01 has no class 新类别(.|\n)*train update m add"):
            self.prepare()
        self.assertIn("  source batch-01 has no class 新类别", self.train("update", "m")[1])
        image(self.tmp / "more/x.jpg", "white")
        sources.Importer(self.root, "batch-01").run([self.tmp / "more"])
        self.assertEqual(sources.read_record(self.source())["classes"], CLASSES)  # 导入不改来源的类别

    def test_classes_another_model_adds_to_a_shared_source_are_ignored(self):
        first = self.prepare().dataset_id
        self.set_source_classes(CLASSES + ["新类别"])  # 另一个模型给共用的来源新增了类别
        self.assertEqual(self.prepare().dataset_id, first)

class WriteClassesTest(TrainingTestCase):
    def test_classes_are_rewritten_in_place(self):
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("  - 龙门架A\n", "  - 龙门架A  # 门架\n"))
        spec.write_classes(self.repo, "m", ["标志牌(圆牌)", "门架", "防撞桶"])
        text = path.read_text()
        self.assertIn("  - 门架  # 门架\n", text)
        self.assertIn("# 顺序即类别号", text)  # 注释与其他字段不变
        spec.write_classes(self.repo, "m", ["标志牌(圆牌)", "防撞桶"])
        self.assertEqual(self.spec()["classes"], ["标志牌(圆牌)", "防撞桶"])
        self.assertNotIn("门架", path.read_text())  # 删除的项连同行尾注释删去
        spec.write_classes(self.repo, "m", ["标志牌(圆牌)", "防撞桶", "a: b"])
        self.assertEqual(self.spec()["classes"], ["标志牌(圆牌)", "防撞桶", "a: b"])
        text = path.read_text()
        start = text.index("classes:\n")
        end = text.index("\n\n", start)
        path.write_text(text[:start] + "classes: [x, y]" + text[end:])  # 流式列表
        spec.write_classes(self.repo, "m", ["x"])
        self.assertEqual(self.spec()["classes"], ["x"])


class UpdateTest(TrainingTestCase):
    """train update rename / retire（docs/training.md §15.3）。m 与 m2 共用 batch-01，m2 只用其中两类。"""
    def setUp(self):
        super().setUp()
        image(self.raw / "a/f_0.jpg", "red")
        image(self.raw / "a/f_1.jpg", "blue")
        annotation(self.raw / "a/f_0.json", LABELED, checked=True)  # 一个 标志牌(圆牌) 框
        annotation(self.raw / "a/f_1.json", LABELED, checked=False,
                   shapes=[{"label": "龙门架A", "points": [[1, 1], [9, 9]], "shape_type": "rectangle"}])
        image(self.raw / "a/f_2.jpg", "green")
        annotation(self.raw / "a/f_2.json", NEGATIVE, checked=True)
        self.import_(self.raw)
        (self.repo / "models/m2").mkdir()
        text = spec.skeleton("m2", "detect", ["龙门架A", "防撞桶"]).replace("  sources: []", "  sources: [batch-01]")
        spec.path(self.repo, "m2").write_text(text, encoding="utf-8")
        for model_id in ("m", "m2"):
            dataset.prepare(self.repo, self.root, spec.load(self.repo, model_id))

    def labels(self, name):
        return [s.label for s in xanylabeling.read(self.source() / name).shapes]

    def source_classes(self):
        return sources.read_record(self.source())["classes"]

    def test_rename_rewrites_the_sources_and_follows_the_models_sharing_them(self):
        code, out, err = self.train("update", "m", "rename", "标志牌(圆牌)", "圆牌")
        self.assertEqual(code, 0, err)
        self.assertIn("  source batch-01: 1 annotations rewritten", out)
        self.assertEqual(self.labels("f_0.json"), ["圆牌"])
        self.assertTrue(xanylabeling.read(self.source() / "f_0.json").checked)  # checked 不变
        renamed = ["圆牌", "龙门架A", "防撞桶"]
        self.assertEqual(self.source_classes(), renamed)
        self.assertEqual(self.spec()["classes"], renamed)
        self.assertEqual(read_lines(self.source() / "m.classes.txt"), renamed)
        self.assertEqual(spec.load(self.repo, "m2")["classes"], ["龙门架A", "防撞桶"])  # 不用它的模型不变
        for model_id in ("m", "m2"):
            dataset.prepare(self.repo, self.root, spec.load(self.repo, model_id))
        # 共用的类别：m2 一起改名
        code, out, err = self.train("update", "m", "rename", "龙门架A", "门架")
        self.assertEqual(code, 0, err)
        self.assertEqual(spec.load(self.repo, "m2")["classes"], ["门架", "防撞桶"])
        self.assertIn("  model m2: class 0 renamed", out)
        self.assertEqual(self.labels("f_1.json"), ["门架"])
        dataset.prepare(self.repo, self.root, spec.load(self.repo, "m2"))

    def test_rename_conflicts_are_found_before_anything_changes(self):
        code, _, err = self.train("update", "m", "rename", "龙门架A", "防撞桶")
        self.assertIn("m already has a class 防撞桶", err)
        record = sources.read_record(self.source())
        record["classes"] = CLASSES + ["圆牌"]
        paths.write_json(self.source() / paths.SOURCE_RECORD, record)
        code, _, err = self.train("update", "m", "rename", "标志牌(圆牌)", "圆牌")
        self.assertIn("source batch-01 already has a class 圆牌", err)
        self.assertEqual(self.labels("f_0.json"), ["标志牌(圆牌)"])

    def test_retire_removes_the_class_from_the_model_only(self):
        code, out, err = self.train("update", "m", "retire", "标志牌(圆牌)")
        self.assertEqual(code, 0, err)
        self.assertIn("龙门架A is now class 0", out)
        self.assertEqual(self.spec()["classes"], ["龙门架A", "防撞桶"])
        self.assertEqual(self.source_classes(), CLASSES)  # 来源不变
        self.assertEqual(self.labels("f_0.json"), ["标志牌(圆牌)"])
        sample = next(s for s in dataset.prepare(self.repo, self.root, self.spec()).manifest["samples"]
                      if s["image"] == "f_0.jpg")
        self.assertEqual(sample["objects"], [])  # 读取时忽略

    def test_retire_into_merges_in_the_sources(self):
        code, _, err = self.train("update", "m", "retire", "龙门架A", "--into", "防撞桶")
        self.assertEqual(code, 1)
        self.assertIn("model m2 has 龙门架A as a class of its own", err)
        code, out, err = self.train("update", "m", "retire", "标志牌(圆牌)", "--into", "防撞桶")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.labels("f_0.json"), ["防撞桶"])
        self.assertEqual(self.source_classes(), ["龙门架A", "防撞桶"])
        self.assertEqual(self.spec()["classes"], ["龙门架A", "防撞桶"])
        self.assertIn("  note: m2 also has 防撞桶: its 防撞桶 boxes in the shared sources now include the former "
                      "标志牌(圆牌) boxes", out)
        dataset.prepare(self.repo, self.root, self.spec())
        sample = next(s for s in dataset.prepare(self.repo, self.root, spec.load(self.repo, "m2")).manifest["samples"]
                      if s["image"] == "f_0.jpg")
        self.assertEqual([o["class"] for o in sample["objects"]], [1])  # m2 的 防撞桶

    def checked(self, name):
        return xanylabeling.read(self.source() / f"{name}.json").checked

    def reviews(self):
        return sources.read_record(self.source())["reviews"]

    def test_add_unchecks_the_checked_images_for_review(self):
        code, out, err = self.train("update", "m", "add", "防撞墩")
        self.assertEqual(code, 0, err)
        self.assertIn("added 防撞墩 to m as class 3", out)
        self.assertIn("  source batch-01: class added, 2 checked images unchecked for review", out)
        self.assertIn("  note: m2 also uses batch-01: the unchecked images leave its dataset too until they are "
                      "checked again", out)
        self.assertEqual((self.checked("f_0"), self.checked("f_2")), (False, False))
        self.assertEqual(self.labels("f_0.json"), ["标志牌(圆牌)"])  # 只改 checked
        [review] = self.reviews()
        self.assertEqual((review["class"], review["from"], review["files"], review["revoked"]),
                         ("防撞墩", None, ["f_0.jpg", "f_2.jpg"], True))
        self.assertEqual(self.source_classes(), CLASSES + ["防撞墩"])
        self.assertEqual(self.spec()["classes"], CLASSES + ["防撞墩"])
        with self.assertRaisesRegex(TrainError, "no checked images"):
            dataset.prepare(self.repo, self.root, self.spec())
        xanylabeling.update(self.source() / "f_0.json", checked=True)  # 人补框后重新勾选
        result = dataset.prepare(self.repo, self.root, self.spec())
        self.assertEqual(result.skipped[("batch-01", "waiting for review of 防撞墩")], 1)
        self.assertEqual(result.skipped[("batch-01", "not checked")], 1)
        self.assertIn("    review of 防撞墩 since ", self.train("update", "m")[1])
        self.assertIn(": 1 of 2 checked again", self.train("update", "m")[1])
        # 名单中的图片不能批量确认，除非给出理由
        code, _, err = self.train("accept", "batch-01", "f_2")
        self.assertIn("1 of these images wait for review of 防撞墩 (f_2.jpg)", err)
        code, _, err = self.train("accept", "batch-01", "--all", "--reason", "夜间画面，没有防撞墩")
        self.assertEqual(code, 0, err)
        [accepted] = self.reviews()[0]["accepted"]
        self.assertEqual((accepted["reason"], accepted["images"]), ("夜间画面，没有防撞墩", ["f_2.jpg"]))

    def test_adding_where_a_retired_last_class_was_is_pointed_out(self):
        paths.write_json(self.repo / "models/m/release.json", {"classes": CLASSES})
        self.assertEqual(self.train("update", "m", "retire", "防撞桶")[0], 0)
        code, out, err = self.train("update", "m", "add", "防撞墩")
        self.assertEqual(code, 0, err)
        self.assertIn("  note: class 2 was 防撞桶 in the current release, so publish compares 防撞墩 with it as if "
                      "防撞桶 had been renamed to 防撞墩", out)
        self.assertNotIn("note: class", self.train("update", "m", "add", "护栏")[1])

    def test_add_lists_the_images_that_failed_the_check_and_keeps_their_state(self):
        xanylabeling.update(self.source() / "f_1.json", checked="failed")
        self.assertEqual(self.train("update", "m", "add", "防撞墩")[0], 0)
        self.assertEqual(self.reviews()[0]["files"], ["f_0.jpg", "f_1.jpg", "f_2.jpg"])  # 修正时也要看新类别
        self.assertEqual(json.loads((self.source() / "f_1.json").read_text(encoding="utf-8"))["checked"], "failed")

    def test_add_from_a_class_unchecks_only_the_images_with_it(self):
        code, out, err = self.train("update", "m", "add", "标志牌(方牌)", "--from", "标志牌(圆牌)")
        self.assertEqual(code, 0, err)
        self.assertIn("1 checked images with 标志牌(圆牌) boxes unchecked", out)
        self.assertEqual((self.checked("f_0"), self.checked("f_2")), (False, True))
        self.assertEqual(self.reviews()[0]["from"], "标志牌(圆牌)")

    def test_add_with_a_skipped_source_unchecks_nothing(self):
        code, _, err = self.train("update", "m", "add", "防撞墩", "--skip-source", "batch-01")
        self.assertIn("--skip-source and --reason go together", err)
        code, out, err = self.train("update", "m", "add", "防撞墩", "--skip-source", "batch-01",
                                    "--reason", "隧道内素材")
        self.assertEqual(code, 0, err)
        self.assertIn("class added, nothing unchecked (隧道内素材)", out)
        self.assertEqual((self.checked("f_0"), self.checked("f_2")), (True, True))
        self.assertEqual(self.reviews()[0]["skipped"], "隧道内素材")
        self.assertEqual(self.source_classes(), CLASSES + ["防撞墩"])

    def test_a_source_that_has_the_class_already_is_not_reviewed_again(self):
        self.assertEqual(self.train("update", "m2", "add", "防撞墩")[0], 0)
        xanylabeling.update(self.source() / "f_0.json", checked=True)
        code, out, err = self.train("update", "m", "add", "防撞墩")
        self.assertEqual(code, 0, err)
        self.assertIn("  source batch-01: already has 防撞墩, unchanged", out)
        self.assertTrue(self.checked("f_0"))
        self.assertEqual(len(self.reviews()), 1)

    def test_an_interrupted_add_continues_with_its_list(self):
        original = xanylabeling.update

        def once(path, **fields):
            original(path, **fields)
            raise KeyboardInterrupt
        with mock.patch.object(xanylabeling, "update", once):
            with self.assertRaises(KeyboardInterrupt):
                update.add(self.repo, self.root, self.spec(), "防撞墩")
        self.assertEqual((self.checked("f_0"), self.checked("f_2")), (False, True))
        self.assertFalse(self.reviews()[0]["revoked"])
        update.add(self.repo, self.root, self.spec(), "防撞墩")
        self.assertEqual((self.checked("f_0"), self.checked("f_2")), (False, False))
        [review] = self.reviews()
        self.assertEqual((review["files"], review["revoked"]), (["f_0.jpg", "f_2.jpg"], True))
        self.assertEqual(self.spec()["classes"], CLASSES + ["防撞墩"])

    def test_an_interrupted_update_completes_when_run_again(self):
        original = spec.write_classes

        def interrupted(*args):
            raise KeyboardInterrupt
        with mock.patch.object(spec, "write_classes", interrupted):
            with self.assertRaises(KeyboardInterrupt):
                update.rename(self.repo, self.root, self.spec(), "龙门架A", "门架")
        self.assertEqual(self.source_classes(), ["标志牌(圆牌)", "门架", "防撞桶"])  # 来源已改，规格未改
        with self.assertRaisesRegex(TrainError, "unknown class '门架'|has no class 龙门架A"):
            dataset.prepare(self.repo, self.root, self.spec())
        self.assertIs(spec.write_classes, original)
        update.rename(self.repo, self.root, self.spec(), "龙门架A", "门架")
        self.assertEqual(self.spec()["classes"], ["标志牌(圆牌)", "门架", "防撞桶"])
        self.assertEqual(spec.load(self.repo, "m2")["classes"], ["门架", "防撞桶"])
        for model_id in ("m", "m2"):
            dataset.prepare(self.repo, self.root, spec.load(self.repo, model_id))


class FakeBackend(types.ModuleType):
    """记录调用的假后端；fail 设为异常时训练在写出 last 之后抛出它。"""
    NAME = "fake"
    TASKS = ("detect", "classify")
    BEST = ultralytics.BEST
    LAST = ultralytics.LAST
    RESERVED = ultralytics.RESERVED

    def __init__(self):
        super().__init__("fake")
        self.calls, self.fail = [], None
        self.during_predict = None  # 推理每张图之前调用，模拟人同时在工具中保存
        self.map50_95 = {}          # run → 评估得到的 map50_95（默认 0.5）

    LAYOUTS = ultralytics.LAYOUTS

    write_view = staticmethod(ultralytics.write_view)
    data_path = staticmethod(ultralytics.data_path)
    crops = staticmethod(ultralytics.crops)
    check_options = staticmethod(ultralytics.check_options)

    def version(self):
        return {"fake": "1.0"}

    def train(self, task, data, weights, options, directory, resume, workdir, class_weights=None):
        self.calls.append(("train", weights, dict(options), resume))
        self.class_weights = class_weights
        if not weights.exists() and weights.parent == workdir:  # 模拟下载预训练权重
            workdir.mkdir(parents=True, exist_ok=True)
            weights.write_bytes(b"pretrained")
        (directory / "weights").mkdir(parents=True, exist_ok=True)
        (directory / self.LAST).write_bytes(b"last")
        if self.fail is not None:
            error, self.fail = self.fail, None
            raise error
        (directory / self.BEST).write_bytes(f"best {data} {directory}".encode())  # 每次 run 的权重不同
        return directory / self.BEST

    def evaluate(self, task, weights, data, split_name, options, directory, workdir):
        self.calls.append(("evaluate", weights, data, split_name, options.get("device")))
        directory.mkdir(parents=True, exist_ok=True)
        value = self.map50_95.get(weights.parents[2].name, 0.5)  # runs/m/<run>/train/weights/best.pt
        if task == "classify":
            return classify.metrics([[8, 2], [1, 3]])
        return {"metrics": {"map50_95": value, "map50": 0.7, "precision": 0.8, "recall": 0.6},
                "classes": {0: {"map50_95": value, "map50": 0.7, "precision": 0.8, "recall": 0.6}}}

    def export(self, task, weights, layout, size, settings, target, workdir):
        self.calls.append(("export", weights, layout, size, dict(settings)))
        target.write_bytes(b"onnx of " + weights.read_bytes())

    def reference(self, task, weights, layout, batch):
        """检测：每张图 4 个候选，坐标来自图像均值，两个高分、两个低分。分类：概率来自图像均值。"""
        if task == "classify":
            means = numpy.array([float(item.mean()) for item in batch])
            return numpy.stack([0.25 + 0.5 * means, 0.75 - 0.5 * means], axis=1).astype(numpy.float32)
        rows = []
        for item in batch:
            mean = float(item.mean()) * 100
            rows.append([[mean, mean, mean + 10, mean + 10, 0.9, 1.0], [1, 2, 3, 4, 0.3, 2.0],
                         [5, 6, 7, 8, 0.02, 0.0], [0, 0, 1, 1, 0.01, 1.0]])
        return numpy.array(rows, dtype=numpy.float32)


    def predict(self, task, weights, images, options, conf, workdir, *, agnostic):
        self.calls.append(("predict", weights, list(images), dict(options), conf, agnostic))
        if task == "classify":  # 总是预测 0 号类别：标成其他类别的裁剪都是错分
            for path in images:
                yield [{"class": 0, "score": 0.9, "probs": [0.9, 0.1]}]
            return
        for path in images:
            if self.during_predict:
                self.during_predict(path)
            # 一个越界的框（裁剪到图像内）与一个龙门架A。
            yield [{"class": 0, "box": [1345.8, 456.1, 1379.9, 491.6], "score": 0.9},
                   {"class": 1, "box": [-3.0, 10.0, 400.0, 1100.0], "score": 0.4}]


class RunTestCase(TrainingTestCase):
    """假后端与一个三个划分都有样本的数据集。"""
    def setUp(self):
        super().setUp()
        self.backend = FakeBackend()
        backends.BACKENDS["fake"] = self.backend
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("backend: ultralytics", "backend: fake"))
        # 选出三个划分各至少一组的采集组，每组一张带框、已检查的图片。
        covered, index = set(), 0
        while covered != set(split.SPLITS):
            group = f"g{index}"
            name = split.assign(f"dir:batch-01/{group}", 42, 0.15, 0.15)
            if name not in covered or index < 6:
                covered.add(name)
                image(self.raw / group / f"{group}.jpg", (index * 7 % 256, index, 0))
                annotation(self.raw / group / f"{group}.json", LABELED, checked=True)
            index += 1
        self.import_(self.raw)
        self.dataset_id = dataset.prepare(self.repo, self.root, self.spec()).dataset_id

    def tearDown(self):
        del backends.BACKENDS["fake"]
        super().tearDown()

    def record(self, run):
        return runs.load(self.root, "m", run)[1]

    def only_run(self):
        [run] = [p.name for p in (self.root / "runs/m").iterdir()]
        return run


class RunTest(RunTestCase):
    def test_a_run_prepares_the_dataset_from_the_checked_annotations_first(self):
        code, out, err = self.train("run", "m")
        self.assertEqual(code, 0, err)
        self.assertIn(f"dataset {self.dataset_id} (reused)", out)   # 标注没变：同一个数据集
        image(self.tmp / "late/late.jpg", "white")                   # 之后又勾选了一张
        annotation(self.tmp / "late/late.json", LABELED, checked=True)
        self.import_(self.tmp / "late")
        code, out, err = self.train("run", "m")
        self.assertEqual(code, 0, err)
        [newer] = [r for r in (self.root / "runs/m").iterdir() if self.record(r.name)["dataset"] != self.dataset_id]
        self.assertIn(f"dataset {self.record(newer.name)['dataset']} (created)", out)
        # 指定数据集时不准备（--option 使 run 标识与第一次不同：同一秒内同样的输入得到同一个标识）
        code, out, err = self.train("run", "m", "--dataset", self.dataset_id, "--option", "epochs=1")
        self.assertEqual(code, 0, err)
        self.assertNotIn("dataset ", out.split("run ")[0])
        self.assertEqual(sorted(self.record(r.name)["dataset"] for r in (self.root / "runs/m").iterdir()).count(
            self.dataset_id), 2)

    def test_a_run_is_recorded_and_evaluated_on_the_test_split(self):
        code, out, err = self.train("run", "m", "--option", "epochs=3")
        self.assertEqual(code, 0, err)
        run = self.only_run()
        record = self.record(run)
        self.assertEqual((record["status"], record["dataset"], record["classes"]), ("completed", self.dataset_id, CLASSES))
        self.assertEqual(record["options"]["epochs"], 3)          # 覆盖值生效并记录
        self.assertEqual(record["overrides"], {"epochs": 3})
        self.assertEqual(record["options"]["patience"], 50)       # 其余来自 model.yaml
        self.assertEqual(record["backend"], {"name": "fake", "fake": "1.0"})
        pretrained = self.root / paths.PRETRAINED / "yolo11s.pt"
        self.assertEqual(record["weights"]["start_sha256"], paths.sha256(pretrained))  # 下载后补记
        self.assertEqual(record["weights"]["best_sha256"],
                         paths.sha256(self.root / "runs/m" / run / "train" / ultralytics.BEST))
        self.assertEqual((self.root / "runs/m" / run / "model.yaml").read_text(), spec.path(self.repo, "m").read_text())
        self.assertRegex(run, r"^\d{8}-\d{6}-[0-9a-f]{6}$")

        [_, (_, weights, data, split_name, _)] = self.backend.calls
        self.assertEqual((weights.name, split_name), ("best.pt", "test"))
        self.assertEqual(data, self.root / "datasets/m" / self.dataset_id / "view/fake/data.yaml")
        metrics = json.loads((self.root / "runs/m" / run / "eval" / self.dataset_id / "metrics.json").read_text())
        test = [s for s in json.loads((self.root / "datasets/m" / self.dataset_id / "manifest.json").read_text())
                ["samples"] if s["split"] == "test"]
        self.assertEqual(metrics["classes"][0], {"name": CLASSES[0], "instances": len(test), "map50_95": 0.5,
                                                 "map50": 0.7, "precision": 0.8, "recall": 0.6})
        self.assertEqual(metrics["classes"][1]["map50"], None)    # 测试划分中没有的类别不给指标
        self.assertEqual(self.record(run)["evaluations"][self.dataset_id]["map50"], 0.7)
        self.assertIn("not evaluated (no test instances): 龙门架A, 防撞桶", out)

    def test_interrupted_and_failed_runs_are_recorded_and_resumable(self):
        self.backend.fail = KeyboardInterrupt()
        code, out, _ = self.train("run", "m")
        self.assertEqual(code, 130)
        run = self.only_run()
        self.assertIn(f"train run m --resume {run}", out)
        self.assertEqual(self.record(run)["status"], "interrupted")
        self.assertIn("--resume continues with the run's own dataset",
                      self.train("run", "m", "--resume", run, "--option", "epochs=1")[2])
        self.backend.fail = RuntimeError("CUDA out of memory")
        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
            runs.resume(self.root, self.spec(), run)
        record = self.record(run)
        self.assertEqual((record["status"], record["error"]), ("failed", "RuntimeError: CUDA out of memory"))
        code, _, err = self.train("run", "m", "--resume", run)
        self.assertEqual(code, 0, err)
        record = self.record(run)
        self.assertEqual((record["status"], record["error"], len(record["resumed_at"])), ("completed", "", 2))
        resumed = [call for call in self.backend.calls if call[0] == "train"][-1]
        self.assertEqual((resumed[1], resumed[3]), (self.root / "runs/m" / run / "train" / ultralytics.LAST, True))
        code, _, err = self.train("run", "m", "--resume", run)
        self.assertIn("already completed", err)

    def test_reserved_options_and_unknown_gate_metrics_are_rejected(self):
        code, _, err = self.train("run", "m", "--option", "project=/tmp/elsewhere")
        self.assertIn("project is set by the training tool", err)
        self.assertFalse((self.root / "runs").exists())           # 预检失败不创建 run
        path = spec.path(self.repo, "m")
        text = path.read_text()
        path.write_text(text.replace("    patience: 50", "    patience: 50\n    data: other.yaml")
                        .replace("min: {}", "min: {map75: 0.5}"))
        with self.assertRaisesRegex(TrainError, "train.options: data is set(.|\n)*unknown metric 'map75'"):
            self.spec()

    def test_weights_can_continue_from_another_run(self):
        self.assertEqual(self.train("run", "m")[0], 0)
        first = self.only_run()
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("weights: yolo11s.pt", f"weights: run:{first}"))
        self.assertEqual(self.train("run", "m")[0], 0)
        second = next(p.name for p in (self.root / "runs/m").iterdir() if p.name != first)
        record = self.record(second)
        best = self.root / "runs/m" / first / "train" / ultralytics.BEST
        self.assertEqual((record["weights"]["start"], record["weights"]["start_sha256"]),
                         (f"run:{first}", paths.sha256(best)))
        path.write_text(path.read_text().replace(f"run:{first}", "sub/dir.pt"))
        self.assertIn("must be a pretrained file name", self.train("run", "m")[2])

    def test_the_last_checkpoint_can_be_the_weights_of_a_run(self):
        path = spec.path(self.repo, "m")
        text = path.read_text()
        path.write_text(text.replace("weights: yolo11s.pt", "weights: yolo11s.pt\n  checkpoint: last"))
        self.assertEqual(self.train("run", "m")[0], 0)
        first = self.only_run()
        record = self.record(first)
        last = self.root / "runs/m" / first / "train" / ultralytics.LAST
        self.assertEqual(record["weights"]["checkpoint"], "last")
        self.assertEqual(record["weights"]["best_sha256"], paths.sha256(last))
        [_, (_, weights, _, split_name, _)] = self.backend.calls
        self.assertEqual((weights, split_name), (last, "test"))   # 评估用最后一轮
        # 以它为起点继续训练时也取最后一轮
        path.write_text(path.read_text().replace("weights: yolo11s.pt", f"weights: run:{first}"))
        self.assertEqual(self.train("run", "m")[0], 0)
        second = next(p.name for p in (self.root / "runs/m").iterdir() if p.name != first)
        self.assertEqual(self.record(second)["weights"]["start_sha256"], paths.sha256(last))
        # 记录中没有 checkpoint 的旧 run 是 best
        del record["weights"]["checkpoint"]
        self.assertEqual(runs.weights_path(self.root / "runs/m" / first, record).name, "best.pt")
        path.write_text(text.replace("weights: yolo11s.pt", "weights: yolo11s.pt\n  checkpoint: newest"))
        with self.assertRaisesRegex(TrainError, "train.checkpoint must be one of best, last, not 'newest'"):
            self.spec()

    def test_slices_by_source_evaluate_each_source_of_the_test_split(self):
        for group in groups_in("test", 2, source="batch-02"):
            image(self.tmp / "b2" / group / f"{group}.jpg", (int(group[1:]) % 256, 9, 9))
            annotation(self.tmp / "b2" / group / f"{group}.json", LABELED, checked=True)
        self.import_(self.tmp / "b2", source="batch-02")
        self.set_data(sources=["batch-01", "batch-02"])
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("evaluate:\n", "evaluate:\n  slices: [source]\n"))
        self.assertEqual(self.train("prepare", "m")[0], 0)
        code, out, err = self.train("run", "m")
        self.assertEqual(code, 0, err)
        evaluations = [call for call in self.backend.calls if call[0] == "evaluate"]
        self.assertEqual(len(evaluations), 3)                       # 总体与两个来源
        self.assertTrue(all("slices/source-" in str(call[2]) for call in evaluations[1:]))
        run = self.only_run()
        [dataset_id] = [p.name for p in (self.root / "runs/m" / run / "eval").iterdir()]
        metrics = json.loads((self.root / "runs/m" / run / "eval" / dataset_id / "metrics.json").read_text())
        by_source = metrics["slices"]["source"]
        self.assertEqual(sorted(by_source), ["batch-01", "batch-02"])
        self.assertEqual(by_source["batch-02"]["images"], 2)
        self.assertEqual(by_source["batch-02"]["metrics"]["map50"], 0.7)
        self.assertIn("by source (evaluate.slices):", out)
        self.assertRegex(out, r"batch-02 +2 +0\.5000")
        self.assertFalse(list((self.root / "runs/m" / run / "eval").rglob("view")))   # 视图评估后删除
        path.write_text(path.read_text().replace("slices: [source]", "slices: [遮挡]"))
        with self.assertRaisesRegex(TrainError, "evaluate.slices must list slice kinds out of: source"):
            self.spec()

    def test_an_old_run_is_evaluated_on_a_newer_dataset(self):
        self.assertEqual(self.train("run", "m")[0], 0)
        run = self.only_run()
        image(self.tmp / "more/x/x.jpg", "white")
        annotation(self.tmp / "more/x/x.json", LABELED, checked=True)
        self.import_(self.tmp / "more")
        newer = dataset.prepare(self.repo, self.root, self.spec()).dataset_id
        code, out, err = self.train("eval", "m", run)
        self.assertEqual(code, 0, err)
        self.assertEqual(sorted(self.record(run)["evaluations"]), sorted([self.dataset_id, newer]))
        self.assertIn(f"on the test split of dataset {newer}", out)

    def test_the_device_belongs_to_the_machine_not_to_the_run(self):
        os.environ[runs.DEVICE_ENV] = "1"
        self.assertEqual(self.train("run", "m")[0], 0)
        run = self.only_run()
        self.assertEqual(self.record(run)["options"]["device"], "1")             # model.yaml 没有 device
        self.assertEqual(self.backend.calls[-1][-1], "1")
        os.environ[runs.DEVICE_ENV] = "0,1"
        self.assertEqual(self.train("run", "m", "--option", "device=0")[0], 0)   # --option 优先
        second = next(p.name for p in (self.root / "runs/m").iterdir() if p.name != run)
        self.assertEqual(self.record(second)["options"]["device"], 0)
        # 评估不沿用训练时的设备：--device，其次 TRAIN_DEVICE，都没有时才用 run 的设备。
        self.assertEqual(self.train("eval", "m", run)[0], 0)
        self.assertEqual(self.backend.calls[-1][-1], "0,1")
        self.assertEqual(self.train("eval", "m", run, "--device", "cpu")[0], 0)
        self.assertEqual(self.backend.calls[-1][-1], "cpu")
        del os.environ[runs.DEVICE_ENV]
        self.assertEqual(self.train("eval", "m", run)[0], 0)
        self.assertEqual(self.backend.calls[-1][-1], "1")
        self.assertIn("--split and --conf go with --errors", self.train("eval", "m", run, "--split", "val")[2])

    def test_the_dataset_must_match_the_classes(self):
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("  - 防撞桶\n", "  - 防撞桶\n  - 新类别\n"))
        code, _, err = self.train("run", "m")          # 先 prepare：来源中没有这个类别
        self.assertIn("source batch-01 has no class 新类别", err)
        self.assertEqual(list((self.root / "runs").glob("m/*")), [])
        code, _, err = self.train("run", "m", "--dataset", self.dataset_id)
        self.assertIn("prepared with other classes", err)
        code, _, err = self.train("run", "m", "--dataset", "nope")
        self.assertIn("dataset 'nope' of m does not exist", err)


class DetectErrorsTest(RunTestCase):
    """检测的 --errors：假后端在每张图上给出与标注重合的“标志牌(圆牌)”0.9 和一个越界的“龙门架A”0.4。"""

    def test_boxes_the_model_disagrees_with_are_listed_and_reviewed(self):
        self.assertEqual(self.train("run", "m")[0], 0)
        run = self.only_run()
        test_images = [s for s in json.loads((self.root / "datasets/m" / self.dataset_id / "manifest.json")
                                             .read_text())["samples"] if s["split"] == "test"]
        code, out, err = self.train("eval", "m", run, "--errors", "--device", "1")
        self.assertEqual(code, 0, err)
        count = len(test_images)
        self.assertIn(f"{count} boxes in the test split ({count} images) disagree with run {run} at --conf 0.25: "
                      f"0 class, 0 duplicate, 0 loose, {count} extra, 0 missed", out)
        self.assertIn("extra     [0, 10, 400, 1080] not labeled; model says 龙门架A 0.40 (a missing box?)  test", out)
        [(_, _, images, options, conf, agnostic)] = [c for c in self.backend.calls if c[0] == "predict"]
        self.assertEqual((len(images), options["device"], conf, agnostic), (count, "1", detect.CANDIDATE_FLOOR, False))
        document = json.loads((self.root / "runs/m" / run / "eval" / self.dataset_id / "errors-test.json").read_text())
        self.assertEqual({(e["kind"], e["labeled"], e["predicted"][0]["label"]) for e in document["errors"]},
                         {("extra", None, "龙门架A")})
        name = f"m-{run}-test"
        record = json.loads((self.root / "reviews" / name / "review.json").read_text(encoding="utf-8"))
        self.assertEqual([(i["kind"], i["labeled"], i["predicted"][0]["label"]) for i in record["items"]],
                         [("extra", None, "龙门架A")] * count)
        self.assertIn(f"train review serve {name}", out)

        shutil.rmtree(self.root / "reviews" / name)
        code, out, err = self.train("eval", "m", run, "--errors", "--conf", "0.5")
        self.assertEqual(code, 0, err)
        self.assertIn(f"0 boxes in the test split ({count} images)", out)
        self.assertFalse((self.root / "reviews" / name).exists())
        self.assertIn("--conf must be in (0, 1]", self.train("eval", "m", run, "--errors", "--conf", "0")[2])
        self.assertIn("--split and --conf go with --errors", self.train("eval", "m", run, "--conf", "0.5")[2])

    def test_predictions_on_masked_boxes_are_not_extra(self):
        # 标志牌短边约 34px：涂灰后不再是标注框；推理用的是原图，模型照样在那里给出 0.9，不算多检。
        self.set_mask("{min_size: 40}")
        self.dataset_id = dataset.prepare(self.repo, self.root, self.spec()).dataset_id
        self.assertEqual(self.train("run", "m")[0], 0)
        run = self.only_run()
        code, out, err = self.train("eval", "m", run, "--errors")
        self.assertEqual(code, 0, err)
        document = json.loads((self.root / "runs/m" / run / "eval" / self.dataset_id / "errors-test.json").read_text())
        self.assertEqual({(e["kind"], e["predicted"][0]["label"]) for e in document["errors"]}, {("extra", "龙门架A")})


class ItemReviewTest(RunTestCase):
    """按项决定的复核集（§16.2）与查看器（§16.3）。每张图片有一个“标志牌(圆牌)”框（LABELED）；假后端按图片
    给出不同的预测，得到各类不一致。"""
    SIGN = [1345.79, 456.12, 1379.87, 491.62]
    FAR = [100.0, 100.0, 200.0, 200.0]

    def setUp(self):
        super().setUp()
        self.assertEqual(self.train("run", "m")[0], 0)
        self.run_id = self.only_run()
        manifest = json.loads((self.root / "datasets/m" / self.dataset_id / "manifest.json").read_text())
        names = sorted(Path(s["image"]).stem for s in manifest["samples"])
        sign = {"class": 0, "box": self.SIGN, "score": 0.9}
        self.scenario = {
            names[0]: [{"class": 1, "box": self.SIGN, "score": 0.8}],                        # 错类
            names[1]: [sign, {"class": 2, "box": self.FAR, "score": 0.7}],                   # 多检
            names[2]: [],                                                                    # 漏检
            names[3]: [sign, {"class": 1, "box": self.SIGN, "score": 0.6}],                  # 重复
            names[4]: [{"class": 1, "box": self.SIGN, "score": 0.8},
                       {"class": 2, "box": self.FAR, "score": 0.7}],                         # 同一张图上两项
        }
        self.names = names

        def predict(task, weights, images, options, conf, workdir, *, agnostic):
            for path in images:
                yield self.scenario.get(path.stem, [sign])
        self.backend.predict = predict
        code, out, err = self.train("eval", "m", self.run_id, "--errors", "--split", "train", "--split", "val",
                                    "--split", "test")
        self.assertEqual(code, 0, err)
        self.name = f"m-{self.run_id}-train-val-test"
        self.folder = self.root / "reviews" / self.name
        self.items = json.loads((self.folder / "review.json").read_text(encoding="utf-8"))["items"]

    def item(self, index, kind):
        return next(i for i in self.items if i["image"] == f"{self.names[index]}.jpg" and i["kind"] == kind)

    def decide(self, index, kind, decision):
        return review_items.decide(self.folder, self.item(index, kind)["id"], decision, CLASSES)

    def shapes(self, index):
        return json.loads((self.source() / f"{self.names[index]}.json").read_text(encoding="utf-8"))["shapes"]

    def test_items_are_ordered_by_score_and_point_at_their_shape(self):
        self.assertEqual([(i["kind"], round(i["score"], 2)) for i in self.items],
                         [("missed", 1.0), ("class", 0.8), ("class", 0.8), ("extra", 0.7), ("extra", 0.7),
                          ("duplicate", 0.6)])
        self.assertEqual([i["id"] for i in self.items], ["00001", "00002", "00003", "00004", "00005", "00006"])
        missed = self.item(2, "missed")
        self.assertEqual((missed["labeled"]["shape"], missed["labeled"]["attributes"]["遮挡"], missed["candidate"]),
                         (0, "否", None))

    def test_decisions_are_written_back_and_counted(self):
        self.decide(0, "class", {"action": "accept"})
        self.decide(1, "extra", {"action": "edit", "shape": {"label": "防撞桶", "box": [100, 100, 210.123, 200],
                                                             "attributes": {"破损": "否"}}})
        self.decide(2, "missed", {"action": "delete"})
        self.decide(3, "duplicate", {"action": "keep", "hard": True})
        before = [(self.source() / f"{n}.json").read_bytes() for n in self.names[5:]]
        code, out, err = self.train("review", "apply", self.name)
        self.assertEqual(code, 0, err)
        self.assertIn("applied 4 decisions, wrote 4 annotations back; 6 items, 4 decided, 4 applied", out)
        self.assertIn("class     label kept 0, label changed 1", out)
        self.assertIn("duplicate label kept 1, label changed 0 (0% of", out)
        self.assertEqual([s["label"] for s in self.shapes(0)], ["龙门架A"])
        self.assertEqual(self.shapes(0)[0]["attributes"]["遮挡"], "否")       # 换类别时属性保留
        self.assertEqual(list(self.shapes(0)[0])[:2], ["label", "score"])    # 采用模型的框：带上它的置信度
        self.assertEqual(self.shapes(0)[0]["score"], 0.8)
        [kept, added] = self.shapes(1)
        self.assertEqual((added["label"], added["points"], added["attributes"], added["shape_type"]),
                         ("防撞桶", [[100.0, 100.0], [210.12, 100.0], [210.12, 200.0], [100.0, 200.0]],
                          {"破损": "否"}, "rectangle"))
        self.assertNotIn("score", added)                                     # 人画的框没有置信度
        self.assertEqual(self.shapes(2), [])
        self.assertTrue(self.shapes(3)[0]["difficult"])
        self.assertTrue(json.loads((self.source() / f"{self.names[0]}.json").read_text())["checked"])
        self.assertEqual([(self.source() / f"{n}.json").read_bytes() for n in self.names[5:]], before)
        self.assertIn("applied 0 decisions", self.train("review", "apply", self.name)[1])
        self.assertIn("item 00002 is applied already",
                      self.train_error(lambda: self.decide(0, "class", {"action": "keep"})))

    def train_error(self, call):
        with self.assertRaises(TrainError) as caught:
            call()
        return str(caught.exception)

    def test_later_decisions_on_an_image_apply_after_earlier_ones(self):
        self.decide(4, "class", {"action": "delete"})
        self.assertEqual(self.train("review", "apply", self.name)[0], 0)
        self.decide(4, "extra", {"action": "accept"})
        code, out, err = self.train("review", "apply", self.name)
        self.assertEqual(code, 0, out + err)
        self.assertEqual([(s["label"], s["points"][0], s["score"]) for s in self.shapes(4)],
                         [("防撞桶", [100.0, 100.0], 0.7)])

    def test_invalid_decisions_are_refused(self):
        for index, kind, decision, message in [
                (1, "extra", {"action": "delete"}, "no labeled box to delete"),
                (2, "missed", {"action": "accept"}, "has no candidate 0 to accept"),
                (0, "class", {"action": "accept", "candidate": 3}, "has no candidate 3"),
                (0, "class", {"action": "edit", "shape": {"label": "nope", "box": [0, 0, 9, 9]}}, "unknown class"),
                (0, "class", {"action": "edit", "shape": {"label": "龙门架A", "box": [5, 5, 5.5, 9]}},
                 "smaller than one pixel"),
                (0, "class", {"action": "delete", "hard": True}, "this decision leaves none"),
                (1, "extra", {"action": "keep", "hard": True}, "this decision leaves none"),
                (0, "class", {"action": "nope"}, "a decision needs an action")]:
            self.assertIn(message, self.train_error(lambda: self.decide(index, kind, decision)))
        self.assertEqual(json.loads((self.folder / "decisions.json").read_text())["decisions"], {})

    def test_deferred_boxes_go_to_an_x_anylabeling_folder(self):
        self.decide(1, "extra", {"action": "defer"})
        before = (self.source() / f"{self.names[1]}.json").read_bytes()
        code, out, err = self.train("review", "apply", self.name)
        self.assertEqual(code, 0, err)
        xany = self.root / "reviews" / f"{self.name}-xany"
        self.assertIn(f"1 deferred boxes are in {xany}", out)
        image_name = f"batch-01__{self.names[1]}.jpg"
        self.assertEqual(sorted(p.name for p in xany.iterdir()),
                         sorted([image_name, image_name[:-4] + ".json", "checklist.txt", "review.json",
                                 "m.attributes.json", "m.classes.txt"]))
        self.assertIn(f"[ ] {image_name}  extra     [100, 100, 200, 200] not labeled; model says 防撞桶 0.70",
                      (xany / "checklist.txt").read_text(encoding="utf-8"))
        self.assertEqual((self.source() / f"{self.names[1]}.json").read_bytes(), before)   # 转交不改来源
        self.assertIn("wrote 0 annotations back, 1 unchanged", self.train("review", "apply", f"{self.name}-xany")[1])

    def test_the_viewer_serves_the_items_and_records_decisions(self):
        import threading
        import urllib.error
        import urllib.request
        server, viewer = review_viewer.make_server(self.repo, self.root, self.name, 0, blind=True, host="127.0.0.1")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            page = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
            self.assertIn("<canvas", page)
            self.assertNotIn("http://", page.replace("http://127.0.0.1", ""))   # 不加载外部资源
            state = json.loads(urllib.request.urlopen(f"{base}/api/review").read())
            self.assertEqual((state["classes"], state["blind"], len(state["items"]), state["decisions"]),
                             (CLASSES, True, 6, {}))
            index = next(i for i, info in enumerate(state["images"]) if info["image"] == f"{self.names[1]}.jpg")
            self.assertEqual(urllib.request.urlopen(f"{base}/api/image/{index}").read(),
                             (self.source() / f"{self.names[1]}.jpg").read_bytes())
            shapes = json.loads(urllib.request.urlopen(f"{base}/api/annotation/{index}").read())["shapes"]
            self.assertEqual([s["label"] for s in shapes], ["标志牌(圆牌)"])

            def post(body):
                request = urllib.request.Request(f"{base}/api/decision", data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json"})
                return json.loads(urllib.request.urlopen(request).read())
            item_id = self.item(0, "class")["id"]
            result = post({"id": item_id, "decision": {"action": "keep", "blind": True, "first": "keep"}})
            self.assertEqual({k: v for k, v in result["decisions"][item_id].items() if k != "at"},
                             {"action": "keep", "blind": True, "first": "keep"})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                post({"id": item_id, "decision": {"action": "delete", "hard": True}})
            self.assertEqual(caught.exception.code, 400)
            self.assertIn("leaves none", json.loads(caught.exception.read())["error"])
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(f"{base}/api/image/99")
            self.assertEqual(caught.exception.code, 404)
            self.assertEqual(post({"id": item_id, "decision": None})["decisions"], {})
            self.assertIn("open in another viewer already", self.train_error(
                lambda: review_viewer.make_server(self.repo, self.root, self.name, 0, host="127.0.0.1")))
        finally:
            server.shutdown()
            server.server_close()
            viewer.lock_file.close()
        self.assertIn("is an X-AnyLabeling folder", self.train_error(lambda: self.legacy_viewer()))

    def legacy_viewer(self):
        self.decide(1, "extra", {"action": "defer"})
        self.assertEqual(self.train("review", "apply", self.name)[0], 0)
        review_viewer.make_server(self.repo, self.root, f"{self.name}-xany", 0, host="127.0.0.1")


class DescribeErrorTest(unittest.TestCase):
    def test_a_proposal_names_the_attribute(self):
        item = {"kind": "proposal", "split": "-", "score": 0.4, "labeled": {"label": "标志牌(圆牌)",
                "box": [1, 2, 30, 40], "value": None}, "predicted": [{"value": "是", "score": 0.9}]}
        self.assertEqual(runs.describe_error(item, "遮挡"), "[1, 2, 30, 40] 标志牌(圆牌)  遮挡=是 proposed (0.90)")
        self.assertEqual(runs.describe_error({**item, "predicted": []}, "遮挡"),
                         "[1, 2, 30, 40] 标志牌(圆牌)  遮挡 left empty (model unsure, 0.40)")


class DetectMismatchTest(unittest.TestCase):
    """预测与标注的配对（docs/training.md §16.1）。类别 0、1、2；框单位为像素。"""
    A, B = 0, 1

    def run_(self, labeled, predictions, ignored=(), conf=0.25, min_size=0):
        found = detect.mismatches([{"class": c, "box": b} for c, b in labeled], list(ignored),
                                  [{"class": c, "box": b, "score": s} for c, b, s in predictions], conf, min_size)
        return [(f["kind"], round(f["score"], 4), f["labeled"], [(p["class"], p["score"]) for p in f["predicted"]],
                 f.get("candidate")) for f in found]

    BOX = [0, 0, 100, 100]
    NEAR = [2, 2, 102, 102]       # 与 BOX 的 IoU 约 0.92

    def test_a_matching_prediction_is_not_listed(self):
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.A, self.NEAR, 0.9)]), [])

    def test_another_class_on_the_same_object_is_a_duplicate_whichever_ranks_first(self):
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.A, self.BOX, 0.6), (self.B, self.NEAR, 0.4)]),
                         [("duplicate", 0.4, 0, [(self.A, 0.6), (self.B, 0.4)], None)])
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.B, self.BOX, 0.7), (self.A, self.NEAR, 0.5)]),
                         [("duplicate", 0.7, 0, [(self.B, 0.7), (self.A, 0.5)], None)])

    def test_a_group_without_the_labeled_class_is_a_wrong_class(self):
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.B, self.NEAR, 0.8), (2, self.BOX, 0.3)]),
                         [("class", 0.8, 0, [(self.B, 0.8), (2, 0.3)], None)])

    def test_a_poorly_overlapping_prediction_is_a_loose_box(self):
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.A, [40, 0, 140, 100], 0.7)]),   # IoU 0.43
                         [("loose", 0.7, 0, [(self.A, 0.7)], None)])

    def test_unmatched_predictions_are_extra_and_unmatched_labels_missed(self):
        far = [500, 500, 600, 600]
        self.assertEqual(self.run_([(self.A, self.BOX), (self.B, [200, 200, 300, 300])],
                                   [(self.A, far, 0.9), (self.B, far, 0.5), (self.A, self.NEAR, 0.1)]),
                         [("extra", 0.9, None, [(self.A, 0.9), (self.B, 0.5)], None),
                          ("missed", 0.9, 0, [], 0.1),          # 模型看到了，分数低于 conf
                          ("missed", 1.0, 1, [], None)])        # 完全没看到

    def test_predictions_on_ignored_boxes_are_not_extra(self):
        self.assertEqual(self.run_([], [(self.A, self.BOX, 0.9)], ignored=[self.NEAR]), [])

    def test_a_small_prediction_mostly_on_an_ignored_box_is_not_extra(self):
        # 16px 的涂灰框与错开 4px 的 17px 预测：IoU 只有约 0.43，但预测大半落在框里
        self.assertEqual(self.run_([], [(self.A, [982, 492, 999, 509], 0.6)], ignored=[[986, 496, 1002, 513]]), [])
        # 贴边涂灰的框整个落在预测里、预测多框了一截背景：IoU 与落在框里的比例都是 0.49，按包含关系算落在它上面
        self.assertEqual(self.run_([], [(self.A, [1869, 227, 1920, 527], 0.44)], ignored=[[1893, 236, 1920, 515]]), [])
        # 大框里的一个小涂灰框不能遮住整个预测
        self.assertEqual(len(self.run_([], [(self.A, self.BOX, 0.9)], ignored=[[0, 0, 20, 20]])), 1)

    def test_a_prediction_on_a_labeled_box_next_to_an_ignored_box_still_matches(self):
        # 标注框占了忽略框的大半（相关），预测与标注框重合：仍配给标注框，不报漏检
        ignored = [0, 0, 100, 150]
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.A, self.NEAR, 0.9)], ignored=[ignored]), [])
        # 预测更像是忽略框上的目标（与它的 IoU 更高）：照旧不参与配对，标注框漏检
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.A, [0, 0, 100, 145], 0.9)], ignored=[ignored]),
                         [("missed", 1.0, 0, [], None)])

    def test_predictions_smaller_than_min_size_are_not_extra(self):
        self.assertEqual(self.run_([], [(self.A, [0, 0, 31, 60], 0.9)], min_size=32), [])
        self.assertEqual(self.run_([], [(self.A, [0, 0, 32, 60], 0.9)], min_size=32),
                         [("extra", 0.9, None, [(self.A, 0.9)], None)])
        # 小于 min_size 的预测仍然参与配对：它与标注框配上时照常判错类
        self.assertEqual(self.run_([(self.A, [0, 0, 20, 20])], [(self.B, [0, 0, 20, 20], 0.8)], min_size=32),
                         [("class", 0.8, 0, [(self.B, 0.8)], None)])

    def test_extra_boxes_on_a_matched_object_join_its_item(self):
        # 验收路段的圆牌 + 附牌：只框圆牌的高分预测先配上标注框，框整组的低分预测（与前者 IoU 0.47）并进来
        label = [1482, 452, 1526, 520]
        self.assertEqual(self.run_([(self.A, label)], [(self.A, [1483, 452, 1521, 496], 0.74),
                                                       (self.A, [1481, 451, 1522, 537], 0.32)]),
                         [("duplicate", 0.32, 0, [(self.A, 0.74), (self.A, 0.32)], None)])
        # 别的类别、只框了一部分的框同样并进来
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.A, self.NEAR, 0.9), (self.B, [0, 0, 100, 40], 0.6)]),
                         [("duplicate", 0.6, 0, [(self.A, 0.9), (self.B, 0.6)], None)])
        # 已有的错类项把多给的框也带上
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.B, self.NEAR, 0.9), (self.B, [0, 0, 100, 40], 0.6)]),
                         [("class", 0.9, 0, [(self.B, 0.9), (self.B, 0.6)], None)])

    def test_a_small_unlabeled_object_inside_a_labeled_box_stays_extra(self):
        # 大指路牌里另一块没标的小牌：落在大框里，但只占它 4%，不是同一个目标
        self.assertEqual(self.run_([(self.A, [0, 0, 200, 100])], [(self.A, [1, 1, 201, 101], 0.9),
                                                                  (self.B, [10, 10, 50, 30], 0.7)]),
                         [("extra", 0.7, None, [(self.B, 0.7)], None)])

    def test_a_prediction_partly_outside_but_mostly_inside_a_free_label_is_a_loose_box(self):
        # 预测 86% 在标注框里、占标注框 31%，IoU 只有 0.295（< LOOSE_IOU）：按包含关系算同一个目标，判框不准
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.A, [0, -5, 100, 31], 0.8)]),
                         [("loose", 0.8, 0, [(self.A, 0.8)], None)])
        # 只占标注框 25%：不算同一个目标，多检加漏检
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.A, [0, -3, 100, 25], 0.8)]),
                         [("extra", 0.8, None, [(self.A, 0.8)], None), ("missed", 1.0, 0, [], None)])

    def test_a_same_class_overlap_left_by_the_nms_stays_in_its_group(self):
        self.assertEqual(self.run_([(self.A, self.BOX)], [(self.A, self.BOX, 0.9), (self.A, [0, 0, 100, 150], 0.5)]),
                         [])

    def test_each_label_takes_one_group(self):
        other = [0, 0, 100, 90]   # 与 BOX 的 IoU 0.9：重复的标注框，模型只给了一个框
        self.assertEqual(self.run_([(self.A, self.BOX), (self.A, other)],
                                   [(self.A, self.BOX, 0.9), (self.A, [200, 0, 300, 100], 0.8)]),
                         [("extra", 0.8, None, [(self.A, 0.8)], None), ("missed", 1.0, 1, [], None)])


class PrelabelTest(RunTestCase):
    def setUp(self):
        super().setUp()
        self.assertEqual(self.train("run", "m")[0], 0)
        self.run_id = self.only_run()
        for index in range(3):
            image(self.tmp / "batch-02" / f"n_{index}.jpg", (0, 0, 100 + index * 40))
        annotation(self.tmp / "batch-02/n_2.json", NEGATIVE, checked=False)  # 人已经开始标的图
        self.import_(self.tmp / "batch-02", source="batch-02")
        self.directory = self.source("batch-02")

    def release(self, run, digest):
        record = {"schema": 1, "model": "m", "release": "r1", "classes": CLASSES,
                  "run": {"id": run, "weights_sha256": digest}}
        (self.repo / "models/m/release.json").write_text(json.dumps(record), encoding="utf-8")

    def test_only_unlabeled_images_get_unchecked_annotations_in_the_saved_format(self):
        code, out, err = self.train("prelabel", "m", "--source", "batch-02", "--run", self.run_id,
                                    "--conf", "0.3", "--device", "1")
        self.assertEqual(code, 0, err)
        self.assertIn(f"prelabeled 2 images of batch-02 with run {self.run_id}: 4 boxes", out)
        self.assertIn("skipped 1 images: already labeled", out)
        [(_, weights, images, options, conf, agnostic)] = [c for c in self.backend.calls if c[0] == "predict"]
        self.assertEqual(weights, self.root / "runs/m" / self.run_id / "train" / ultralytics.BEST)
        self.assertEqual([p.name for p in images], ["n_0.jpg", "n_1.jpg"])
        self.assertEqual((options["device"], conf, agnostic), ("1", 0.3, True))  # 一个目标只留一个框
        self.assertEqual(json.loads((self.directory / "n_2.json").read_text())["shapes"], [])  # 未被改动

        written = json.loads((self.directory / "n_0.json").read_text(encoding="utf-8"))
        sample = json.loads(LABELED.read_text(encoding="utf-8"))
        self.assertEqual(list(written), list(sample))                 # 字段与键的顺序同 4.0.6 保存的文件
        # 形状字段同 4.0.6，另有模型的置信度 score（X-AnyLabeling 中显示，normalize 保留）
        self.assertEqual(list(written["shapes"][0]), list(xanylabeling.SHAPE_FIELDS))
        self.assertEqual([s["score"] for s in written["shapes"]], [0.9, 0.4])
        self.assertFalse(xanylabeling.normalize(self.directory / "n_0.json", dry_run=True))
        self.assertEqual((written["checked"], written["imagePath"]), (False, "n_0.jpg"))
        self.assertEqual((self.directory / "n_0.json").stat().st_mode & 0o777, new_file_mode())
        found = xanylabeling.read(self.directory / "n_0.json")
        self.assertEqual([(s.label, s.shape_type) for s in found.shapes],
                         [("标志牌(圆牌)", "rectangle"), ("龙门架A", "rectangle")])
        self.assertEqual(found.shapes[1].points, [(0.0, 10.0), (400.0, 10.0), (400.0, 1080.0), (0.0, 1080.0)])

        log = json.loads((self.directory / paths.PRELABEL_RECORD).read_text(encoding="utf-8"))
        [batch] = log["batches"]
        self.assertEqual((batch["run"], batch["images"], batch["conf"]), (self.run_id, 2, 0.3))
        self.assertEqual(batch["weights_sha256"], paths.sha256(weights))
        self.assertEqual(sorted(log["images"]), ["n_0.jpg", "n_1.jpg"])

        code, out, _ = self.train("prelabel", "m", "--source", "batch-02", "--run", self.run_id)
        self.assertIn("prelabeled 0 images", out)                     # 永不覆盖已有标注
        self.assertIn("skipped 3 images: already labeled", out)

    def test_prelabels_enter_the_dataset_only_once_checked_and_corrections_are_counted(self):
        self.set_data(sources=["batch-01", "batch-02"])
        self.assertEqual(self.train("prelabel", "m", "--source", "batch-02", "--run", self.run_id)[0], 0)
        names = lambda: {s["image"] for s in dataset.prepare(self.repo, self.root, self.spec()).manifest["samples"]
                         if s["source"] == "batch-02"}
        self.assertEqual(names(), set())
        # n_0：删掉龙门架A，补一个防撞桶，微调圆牌；n_1：原样确认。
        path = self.directory / "n_0.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["shapes"][0]["points"] = xanylabeling.rectangle_points([1346, 457, 1381, 492])
        document["shapes"][1] = xanylabeling.new_shape("防撞桶", "rectangle",
                                                       xanylabeling.rectangle_points([10, 10, 50, 50]))
        document["checked"] = True
        path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        sources.accept(self.root, "batch-02", ["n_1.jpg"])
        self.assertEqual(names(), {"n_0.jpg", "n_1.jpg"})
        code, out, err = self.train("prepare", "m")
        self.assertEqual(code, 0, err)
        self.assertIn(f"prelabel of batch-02 by run {self.run_id}", out)
        self.assertIn("2 of 2 images checked; 3 of 4 predicted boxes kept (75%), 1 removed, 1 added", out)

    def test_the_default_model_is_the_published_one(self):
        code, _, err = self.train("prelabel", "m", "--source", "batch-02")
        self.assertIn("no published model yet", err)
        self.release("20990101-000000-abcdef", "0" * 64)
        code, _, err = self.train("prelabel", "m", "--source", "batch-02")
        self.assertIn("not in this training root", err)
        self.release(self.run_id, "0" * 64)
        code, _, err = self.train("prelabel", "m", "--source", "batch-02")
        self.assertIn("differ from the published model's sha256", err)
        self.assertFalse((self.directory / "n_0.json").exists())
        best = self.root / "runs/m" / self.run_id / "train" / ultralytics.BEST
        self.release(self.run_id, paths.sha256(best))
        code, out, err = self.train("prelabel", "m", "--source", "batch-02")
        self.assertEqual(code, 0, err)
        self.assertIn(f"with release r1 (run {self.run_id})", out)
        log = json.loads((self.directory / paths.PRELABEL_RECORD).read_text(encoding="utf-8"))
        self.assertEqual(log["batches"][0]["release"], "r1")

    def test_annotations_saved_during_inference_are_kept(self):
        def save(path):
            if path.name == "n_1.jpg":
                annotation(path.with_suffix(".json"), NEGATIVE, checked=True)
        self.backend.during_predict = save
        code, out, err = self.train("prelabel", "m", "--source", "batch-02", "--run", self.run_id)
        self.assertEqual(code, 0, err)
        self.assertIn("skipped 1 images: labeled meanwhile", out)
        self.assertTrue(xanylabeling.read(self.directory / "n_1.json").checked)
        log = json.loads((self.directory / paths.PRELABEL_RECORD).read_text(encoding="utf-8"))
        self.assertEqual(sorted(log["images"]), ["n_0.jpg"])

    def test_the_second_stage_model_fills_its_attribute_on_the_new_boxes_in_the_source(self):
        code, _, err = self.train("init", "occ", "--task", "classify", "--class", "否", "--class", "是",
                                  "--parent", "m", "--parent-class", CLASSES[0], "--attribute", "遮挡")
        self.assertEqual(code, 0, err)
        path = spec.path(self.repo, "occ")
        path.write_text(path.read_text().replace("backend: ultralytics", "backend: fake"))
        self.assertEqual(self.train("update", "m", "source", "add", "batch-02")[0], 0)
        self.assertEqual(self.train("update", "occ", "source", "add", "batch-02")[0], 0)
        # occ 的一次完成的 run（假后端总是以 0.9 预测“否”）。
        run_dir = self.root / "runs/occ/r"
        (run_dir / "train" / ultralytics.BEST).parent.mkdir(parents=True)
        (run_dir / "train" / ultralytics.BEST).write_bytes(b"occ")
        (run_dir / "run.json").write_text(json.dumps({"status": "completed", "classes": ["否", "是"],
                                                      "backend": {"name": "fake"}, "task": "classify",
                                                      "options": {}}), encoding="utf-8")
        code, out, err = self.train("prelabel", "occ", "--source", "batch-02", "--run", "r")
        self.assertEqual(code, 0, err)
        self.assertIn("2 images of batch-02 have no annotation yet: prelabel or label the m boxes first", out)

        code, out, err = self.train("prelabel", "m", "--source", "batch-02", "--run", self.run_id)
        self.assertEqual(code, 0, err)
        self.assertIn("train prelabel occ --source batch-02", out)       # 检测模型只写框，提示下一步
        self.assertEqual(xanylabeling.read(self.directory / "n_0.json").shapes[0].attributes, {})
        code, out, err = self.train("prelabel", "occ", "--source", "batch-02", "--run", "r", "--conf", "0.95")
        self.assertIn("0 boxes filled, 2 left empty (below --conf 0.95)", out)
        self.assertNotIn("wrote", out)                                  # 都没把握：来源不变
        before = (self.directory / "n_1.json").read_bytes()

        original = self.backend.predict

        def predict(task, weights, images, *args, **kwargs):              # 推理期间人在工具中保存了 n_1
            yield from original(task, weights, images, *args, **kwargs)
            (self.directory / "n_1.json").write_text(before.decode().replace('"description": ""',
                                                                              '"description": "x"', 1))
        with mock.patch.object(self.backend, "predict", predict):
            code, out, err = self.train("prelabel", "occ", "--source", "batch-02", "--run", "r")
        self.assertEqual(code, 0, err)
        self.assertIn("prelabeled 遮挡 with run r: 1 boxes filled, 0 left empty", out)
        self.assertIn("wrote 1 unchecked images of batch-02", out)
        self.assertIn("skipped 1 images saved meanwhile (not written)", out)
        found = xanylabeling.read(self.directory / "n_0.json")
        self.assertEqual([(s.label, s.attributes) for s in found.shapes],
                         [(CLASSES[0], {"遮挡": "否"}), ("龙门架A", {})])   # 只填触发类别的框
        self.assertFalse(found.checked)
        self.assertEqual(xanylabeling.read(self.directory / "n_1.json").shapes[0].attributes, {})
        self.assertFalse((self.root / "reviews").exists())             # 未勾选的图片不需要复核集
        log = json.loads((self.directory / paths.PRELABEL_RECORD).read_text(encoding="utf-8"))
        self.assertEqual([(b["model"], b["images"]) for b in log["attribute_batches"]], [("occ", 1)])
        self.assertIn("遮挡", json.loads((self.directory / "m.attributes.json").read_text())[CLASSES[0]])

    def test_runs_that_cannot_prelabel(self):
        code, _, err = self.train("prelabel", "m", "--source", "batch-02", "--run", self.run_id, "--conf", "1.5")
        self.assertIn("--conf must be between 0 and 1", err)
        path = spec.path(self.repo, "m")
        original = path.read_text()
        path.write_text(original.replace("  - 防撞桶\n", ""))
        code, _, err = self.train("prelabel", "m", "--source", "batch-02", "--run", self.run_id)
        self.assertIn(f"run {self.run_id} cannot prelabel: it has classes that m/model.yaml does not (防撞桶)", err)
        # 规格新增了类别：训练于旧类别的模型仍可预标注旧类别，人只补新类别（§15.4）
        path.write_text(original.replace("  - 防撞桶\n", "  - 防撞桶\n  - 新类别\n"))
        code, out, err = self.train("prelabel", "m", "--source", "batch-02", "--run", self.run_id)
        self.assertEqual(code, 0, err)
        labels = [s.label for s in xanylabeling.read(self.directory / "n_0.json").shapes]
        self.assertEqual(labels, ["标志牌(圆牌)", "龙门架A"])


class ClassPrelabelTest(RunTestCase):
    """按类别预标注（docs/training.md §15.4）：新增 防撞墩 后，用认识它的 v0 只给复核名单中的图片追加候选框。"""
    def setUp(self):
        super().setUp()
        self.assertEqual(self.train("run", "m")[0], 0)
        self.run_id = self.only_run()
        self.assertEqual(self.train("update", "m", "add", "防撞墩")[0], 0)
        self.listed = sources.read_record(self.source())["reviews"][0]["files"]

    def v0(self, classes):
        """把 run 当作训练于这些类别的 v0（假后端预测类别 0 与 1）。"""
        record = self.record(self.run_id)
        record["classes"] = classes
        paths.write_json(self.root / "runs/m" / self.run_id / runs.RECORD, record)

    def prelabel(self):
        return self.train("prelabel", "m", "--source", "batch-01", "--class", "防撞墩", "--run", self.run_id)

    def labels(self, name):
        return [s.label for s in xanylabeling.read(self.source() / name).shapes]

    def test_candidates_are_added_to_the_unchecked_images_of_the_review_list(self):
        code, _, err = self.prelabel()
        self.assertIn(f"run {self.run_id} cannot prelabel: it does not know 防撞墩", err)
        self.v0(["防撞墩", "龙门架A"])  # 只需认识这个类别，类别列表不必与规格相同
        first = xanylabeling.annotation_path(self.source() / self.listed[0])
        self.backend.during_predict = lambda path: path.name == self.listed[0] and \
            xanylabeling.update(first, flags={"夜间": True})  # 推理期间人保存了第一张
        code, out, err = self.prelabel()
        self.assertEqual(code, 0, err)
        count = len(self.listed)
        self.assertIn(f"prelabeled {count - 1} images of batch-01 with run {self.run_id}: {count - 1} 防撞墩 boxes "
                      "added", out)
        self.assertIn("skipped 1 images: saved meanwhile", out)
        [(_, _, images, _, _, agnostic)] = [c for c in self.backend.calls if c[0] == "predict"]
        self.assertEqual(([p.name for p in images], agnostic), (self.listed, False))
        second = self.source() / self.listed[1].replace(".jpg", ".json")
        self.assertEqual(self.labels(second.name), ["标志牌(圆牌)", "防撞墩"])  # 已有的框不动，只追加
        self.assertFalse(xanylabeling.read(second).checked)
        self.assertEqual(self.labels(first.name), ["标志牌(圆牌)"])
        self.backend.during_predict = None
        code, out, _ = self.prelabel()  # 重复运行不叠加，跳过的那张这次补上
        self.assertIn(f"prelabeled 1 images of batch-01 with run {self.run_id}: 1 防撞墩 boxes added", out)
        self.assertIn(f"skipped {count - 1} images: no new candidates", out)
        xanylabeling.update(second, checked=True)
        code, out, err = self.train("prepare", "m")
        self.assertEqual(code, 0, err)
        self.assertIn(f"prelabel of batch-01 by run {self.run_id} for 防撞墩 at ", out)
        self.assertIn(f": 1 of {count - 1} images checked; 1 of 1 predicted boxes kept (100%), 0 removed, 0 added",
                      out)
        code, out, _ = self.prelabel()
        self.assertIn("skipped 1 images: already checked", out)

    def test_only_classes_with_a_review_list(self):
        self.v0(CLASSES)
        code, _, err = self.train("prelabel", "m", "--source", "batch-01", "--class", "龙门架A", "--run", self.run_id)
        self.assertIn("source batch-01 has no review list for 龙门架A", err)
        code, _, err = self.train("prelabel", "m", "--source", "batch-01", "--class", "护栏", "--run", self.run_id)
        self.assertIn("护栏 is not a class of m", err)


class ChangedClassesGateTest(RunTestCase):
    """类别改变之后的发布（docs/training.md §15.6）：在共有类别上比较，release.json 记录类别变化与按来源统计。
    假后端只报告类别 0 的每类指标，值按 run 区分。"""
    def setUp(self):
        super().setUp()
        self.assertEqual(self.train("run", "m")[0], 0)
        self.first = self.only_run()
        self.current = {"schema": 1, "model": "m", "release": "r1", "classes": CLASSES,
                        "run": {"id": self.first, "weights_sha256": self.record(self.first)["weights"]["best_sha256"]}}

    def retrain(self, *update):
        """train update，重新勾选被撤销的图片，prepare 并训练；返回 (新 run, 它在新数据集上的评估)。"""
        code, _, err = self.train("update", "m", *update)
        self.assertEqual(code, 0, err)
        for review in sources.read_record(self.source()).get("reviews") or []:
            for name in review["files"]:
                xanylabeling.update(self.source() / name.replace(".jpg", ".json"), checked=True)
        self.dataset_id = dataset.prepare(self.repo, self.root, self.spec()).dataset_id
        self.assertEqual(self.train("run", "m")[0], 0)
        second = max(p.name for p in (self.root / "runs/m").iterdir() if p.name != self.first)
        return second, publish._metrics(self.root, self.spec(), second, self.dataset_id, None)

    def gate(self, evaluation, accept=False):
        return publish.check_gate(self.repo, self.root, self.spec(), evaluation, self.current, accept)

    def test_a_new_class_is_compared_on_the_classes_both_models_know(self):
        patcher = mock.patch.object(detect, "macro_resolution", return_value=(0.0, None))  # 只检查比较本身
        patcher.start()
        self.addCleanup(patcher.stop)
        second, evaluation = self.retrain("add", "防撞墩")
        self.backend.map50_95 = {self.first: 0.6, second: 0.5}
        with self.assertRaisesRegex(TrainError, "map50_95 \\(mean over the 1 shared classes\\) 0.5000 is 0.1000 "
                                                "below the published release r1"):
            self.gate(evaluation)
        evaluated = [c for c in self.backend.calls if c[0] == "evaluate" and c[1].parents[2].name == self.first]
        self.assertIn(f"/eval/{self.dataset_id}-as-", str(evaluated[-1][2]))  # 旧模型在换算过类别号的视图上评估
        self.backend.map50_95 = {self.first: 0.6, second: 0.65}
        shutil.rmtree(self.root / "runs/m" / second / "eval")  # 去掉缓存的评估，按新的假指标重新评估
        evaluation = publish._metrics(self.root, self.spec(), second, self.dataset_id, None)
        regression = self.gate(evaluation)["regression"]
        self.assertEqual((regression["classes"], regression["published"], regression["passed"]),
                         (["标志牌(圆牌)"], 0.6, True))
        self.assertEqual(publish.class_changes(self.repo, self.spec(), self.current),
                         {"renamed": {}, "removed": [], "added": ["防撞墩"]})

    def test_renamed_classes_are_matched_by_their_class_id(self):
        second, evaluation = self.retrain("rename", "标志牌(圆牌)", "圆牌")
        regression = self.gate(evaluation)["regression"]
        self.assertEqual((regression["classes"], regression["renamed"]), (["圆牌"], {"标志牌(圆牌)": "圆牌"}))
        self.assertEqual(publish.class_changes(self.repo, self.spec(), self.current),
                         {"renamed": {"标志牌(圆牌)": "圆牌"}, "removed": [], "added": []})

    def test_the_class_a_new_class_was_split_from_is_not_compared(self):
        second, evaluation = self.retrain("add", "标志牌(方牌)", "--from", "标志牌(圆牌)")
        with self.assertRaisesRegex(TrainError, "cannot compare with the published release r1: no class it shares "
                                                "with model.yaml has test instances.*--accept-metrics"):
            self.gate(evaluation)
        self.assertTrue(self.gate(evaluation, accept=True)["accepted_without_comparison"])

    def test_training_data_is_counted_per_source(self):
        code, _, err = self.train("update", "m", "add", "防撞墩")
        self.assertEqual(code, 0, err)
        [review] = sources.read_record(self.source())["reviews"]
        for name in review["files"][1:]:  # 第一张还没复核
            xanylabeling.update(self.source() / name.replace(".jpg", ".json"), checked=True)
        dataset_id = dataset.prepare(self.repo, self.root, self.spec()).dataset_id
        count = len(review["files"])
        entry = publish.training_data(self.root, self.spec(), dataset_id)["batch-01"]
        self.assertEqual((entry["images"], entry["negatives"]), (count - 1, 0))
        self.assertEqual(entry["instances"], {"标志牌(圆牌)": count - 1, "龙门架A": 0, "防撞桶": 0, "防撞墩": 0})
        self.assertEqual(entry["skipped"], {"waiting for review of 防撞墩": 1})
        self.assertEqual([(r["class"], r["checked"], r["total"]) for r in entry["reviews"]],
                         [("防撞墩", count - 1, count)])


class ClassChangesTest(unittest.TestCase):
    """相对当前发布的类别变化：名称还在的按名称对应，同一类别号上一删一增是改名。"""
    def changes(self, old, new):
        return publish.class_changes(None, {"classes": new}, {"classes": old})

    def test_changes_are_read_from_names_and_class_ids(self):
        self.assertEqual(self.changes(["a", "b", "c"], ["a", "x", "c"]),
                         {"renamed": {"b": "x"}, "removed": [], "added": []})
        self.assertEqual(self.changes(["a", "b", "c"], ["b", "c", "d"]),   # retire a，add d：后面的类别前移
                         {"renamed": {}, "removed": ["a"], "added": ["d"]})
        self.assertEqual(self.changes(["a", "b", "c"], ["y", "c"]),        # retire b，再把 a 改名为 y
                         {"renamed": {"a": "y"}, "removed": ["b"], "added": []})
        self.assertEqual(self.changes(["a", "b"], ["b", "a"]), {"renamed": {}, "removed": [], "added": []})


class UltralyticsPredictTest(unittest.TestCase):
    """适配器把 agnostic 交给 Ultralytics 的 agnostic_nms（它默认按类别分别做 NMS）。Ultralytics 用替身。"""

    def test_agnostic_reaches_agnostic_nms_and_results_keep_image_order(self):
        calls = []

        class Boxes:
            def __init__(self, rows):
                self.xyxy = types.SimpleNamespace(tolist=lambda: [r[:4] for r in rows])
                self.cls = types.SimpleNamespace(tolist=lambda: [r[4] for r in rows])
                self.conf = types.SimpleNamespace(tolist=lambda: [r[5] for r in rows])

        class YOLO:
            def __init__(self, weights, task):
                calls.append(("load", weights, task))

            def predict(self, sources, **arguments):
                calls.append(("predict", sources, arguments))
                return [types.SimpleNamespace(boxes=Boxes([[1, 2, 3, 4, 2.0, 0.8]])),
                        types.SimpleNamespace(boxes=Boxes([]))]

        stub = types.SimpleNamespace(YOLO=YOLO, settings=types.SimpleNamespace(update=lambda _: None))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("sys.modules", {"ultralytics": stub}), \
                mock.patch.object(ultralytics, "use_cjk_font"):
            for agnostic in (True, False):
                results = list(ultralytics.predict("detect", Path(tmp) / "best.pt", [Path("/a.jpg"), Path("/b.jpg")],
                                                   {"imgsz": 640, "device": "0,1", "epochs": 3}, 0.25, Path(tmp),
                                                   agnostic=agnostic))
                self.assertEqual(results, [[{"class": 2, "box": [1.0, 2.0, 3.0, 4.0], "score": 0.8}], []])
                _, sources_, arguments = calls[-1]
                self.assertEqual(sources_, ["/a.jpg", "/b.jpg"])
                self.assertEqual(arguments, {"conf": 0.25, "stream": True, "verbose": False,
                                             "agnostic_nms": agnostic, "imgsz": 640, "device": "0"})


    def test_detection_images_go_to_ultralytics_in_chunks_of_one_batch(self):
        """Ultralytics 把路径列表全部读入、作为一个批次推理：数千张图片要分块，否则显存不足。"""
        chunks = []

        class YOLO:
            def __init__(self, weights, task):
                pass

            def predict(self, sources, **arguments):
                chunks.append(list(sources))
                return [types.SimpleNamespace(boxes=types.SimpleNamespace(
                    xyxy=types.SimpleNamespace(tolist=lambda: [[0, 0, 1, 1]]),
                    cls=types.SimpleNamespace(tolist=lambda: [0]),
                    conf=types.SimpleNamespace(tolist=lambda s=s: [float(s[1:-4])]))) for s in sources]

        stub = types.SimpleNamespace(YOLO=YOLO, settings=types.SimpleNamespace(update=lambda _: None))
        images = [Path(f"/{index}.jpg") for index in range(40)]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("sys.modules", {"ultralytics": stub}), \
                mock.patch.object(ultralytics, "use_cjk_font"):
            results = list(ultralytics.predict("detect", Path(tmp) / "best.pt", images, {}, 0.01, Path(tmp),
                                               agnostic=False))
        self.assertEqual([len(chunk) for chunk in chunks], [16, 16, 8])
        self.assertEqual([r[0]["score"] for r in results], [float(index) for index in range(40)])


class CorrectionsTest(unittest.TestCase):
    def test_boxes_are_matched_by_class_and_overlap(self):
        def shapes(*items):
            return [xanylabeling.new_shape(label, "rectangle", xanylabeling.rectangle_points(box))
                    for label, box in items]
        predicted = shapes(("a", [0, 0, 10, 10]), ("a", [20, 0, 30, 10]), ("b", [0, 20, 10, 30]))
        final = xanylabeling.Annotation(Path("x.json"), "x.jpg", 100, 100, True, {}, [
            xanylabeling.Shape("a", "rectangle", [(1, 1), (10, 10)]),          # 保留（微调）
            xanylabeling.Shape("c", "rectangle", [(0, 20), (10, 30)]),         # b 改成 c：删一个、加一个
            xanylabeling.Shape("a", "rectangle", [(60, 60), (70, 70)]),        # 补上的框
            xanylabeling.Shape("a", "polygon", [(0, 0), (5, 5), (0, 5)])])     # 其他形状不计
        self.assertEqual(dict(detect.corrections(predicted, final)), {"kept": 1, "removed": 2, "added": 2})


NVINFER = """[property]
onnx-file=artifacts/model.onnx
labelfile-path=artifacts/labels.txt
model-engine-file=/data/engines/m/model_b1_gpu0_fp16.engine  # 构建器写入的位置
batch-size=1
num-detected-classes=3
network-type=0
"""


class FakeOnnx:
    """onnxio 的替身：签名可改，推理 = 原生推理 + offset。"""
    def __init__(self, backend):
        self.backend = backend
        self.output = [1, 4, 6]
        self.offset = 0.0

    def signature(self, path):
        return {"inputs": [{"name": "input", "shape": [1, 3, 640, 640]}],
                "outputs": [{"name": "output", "shape": self.output}]}

    def run(self, path, batch):
        return self.backend.reference("detect", None, "xyxy-confidence-class_id", batch) + self.offset


@needs_numpy
class PublishTest(RunTestCase):
    def setUp(self):
        super().setUp()
        self.assertEqual(self.train("run", "m")[0], 0)
        self.run_id = self.only_run()
        self.model_dir = self.repo / "models/m"
        (self.model_dir / "nvinfer.txt").write_text(NVINFER, encoding="utf-8")
        self.onnx = FakeOnnx(self.backend)
        patcher = mock.patch.object(publish, "onnxio", self.onnx)
        patcher.start()
        self.addCleanup(patcher.stop)

    def snapshot(self):
        return {str(p.relative_to(self.model_dir)): p.read_bytes() for p in self.model_dir.rglob("*") if p.is_file()}

    def gate(self, text):
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("    min: {}", f"    min: {text}"))

    def second_run(self):
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("epochs: 200", "epochs: 201"))  # 另一份规格摘要
        self.assertEqual(self.train("run", "m")[0], 0)
        return max(p.name for p in (self.root / "runs/m").iterdir() if p.name != self.run_id)

    def test_first_publish_writes_a_checked_model_directory(self):
        code, _, err = self.train("publish", "m", self.run_id)
        self.assertIn("evaluate.gate.min is empty and there is no published model", err)
        self.assertFalse((self.model_dir / "release.json").exists())
        code, out, err = self.train("publish", "m", self.run_id, "--accept-metrics")
        self.assertEqual(code, 0, err)
        release = json.loads((self.model_dir / "release.json").read_text(encoding="utf-8"))
        self.assertRegex(release["release"], r"^\d{8}-\d{6}-[0-9a-f]{6}$")
        self.assertEqual((release["run"]["id"], release["evaluated_on"], release["metrics"]["map50_95"]),
                         (self.run_id, self.dataset_id, 0.5))
        self.assertTrue(release["gate"]["accepted_without_comparison"])
        self.assertTrue(release["consistency"]["passed"])
        self.assertEqual(release["consistency"]["class_mismatches"], 0)
        self.assertNotIn("class_changes", release)  # 首次发布没有可对照的类别
        self.assertEqual(release["training_data"]["batch-01"]["negatives"], 0)
        self.assertEqual(release["training_data"]["batch-01"]["skipped"], {})
        self.assertEqual((self.model_dir / "artifacts/labels.txt").read_text(encoding="utf-8"),
                         "".join(f"{c}\n" for c in CLASSES))
        best = self.root / "runs/m" / self.run_id / "train" / ultralytics.BEST
        self.assertEqual((self.model_dir / "artifacts/model.onnx").read_bytes(), b"onnx of " + best.read_bytes())
        engine = f"/data/engines/m/{release['release']}/model_b1_gpu0_fp16.engine"
        self.assertIn(f"model-engine-file={engine}  # 构建器写入的位置\n",
                      (self.model_dir / "nvinfer.txt").read_text(encoding="utf-8"))
        self.assertEqual(models.check_model(self.model_dir), [])     # 与打包时同一套校验
        [export] = [c for c in self.backend.calls if c[0] == "export"]
        self.assertEqual((export[2], export[3], export[4]["batch"]), ("xyxy-confidence-class_id", (640, 640), 1))
        record = json.loads((self.root / "runs/m" / self.run_id / "export/export.json").read_text())
        self.assertEqual(record["onnx"]["outputs"][0]["shape"], [1, 4, 6])
        self.assertIn(f"nvinfer.txt: model-engine-file /data/engines/m/model_b1_gpu0_fp16.engine -> {engine}", out)
        before = self.snapshot()
        code, _, err = self.train("publish", "m", self.run_id, "--accept-metrics")
        self.assertIn(f"identical to the published release {release['release']}", err)   # 不为同一模型换 engine 路径
        self.assertEqual(self.snapshot(), before)

    def test_publishing_after_a_rename_records_the_change(self):
        self.assertEqual(self.train("publish", "m", self.run_id, "--accept-metrics")[0], 0)
        self.assertEqual(self.train("update", "m", "rename", "标志牌(圆牌)", "圆牌")[0], 0)
        self.assertEqual(self.train("prepare", "m")[0], 0)
        self.assertEqual(self.train("run", "m")[0], 0)
        second = max(p.name for p in (self.root / "runs/m").iterdir() if p.name != self.run_id)
        code, out, err = self.train("publish", "m", second)
        self.assertEqual(code, 0, err)
        self.assertIn("compared on the shared classes: 圆牌", out)
        release = json.loads((self.model_dir / "release.json").read_text(encoding="utf-8"))
        self.assertEqual(release["class_changes"], {"renamed": {"标志牌(圆牌)": "圆牌"}, "removed": [], "added": []})
        self.assertEqual(release["gate"]["regression"]["classes"], ["圆牌"])
        self.assertEqual(models.check_model(self.model_dir), [])

    def test_the_minimum_gate_is_never_overridden(self):
        self.gate("{map50_95: 0.6}")
        before = self.snapshot()
        code, _, err = self.train("publish", "m", self.run_id, "--accept-metrics")
        self.assertIn("map50_95 0.5000 does not reach evaluate.gate.min 0.6", err)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(any(c[0] == "export" for c in self.backend.calls))  # 门槛在导出之前
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("min: {map50_95: 0.6}", "min: {map50_95: 0.5}"))
        code, out, err = self.train("publish", "m", self.run_id)              # 有下限即无需 --accept-metrics
        self.assertEqual(code, 0, err)
        self.assertIn("gate min: map50_95 0.5000 >= 0.5", out)

    def test_a_new_run_is_compared_with_the_published_one(self):
        # 这里检查比较本身：把一个测试实例造成的变化设为 0（实例数的影响见下一个测试）。
        patcher = mock.patch.object(detect, "macro_resolution", return_value=(0.0, None))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.assertEqual(self.train("publish", "m", self.run_id, "--accept-metrics")[0], 0)
        first = json.loads((self.model_dir / "release.json").read_text())["release"]
        second = self.second_run()
        self.backend.map50_95[second] = 0.48                                   # 下降 0.02 > max_drop 0.01
        shutil.rmtree(self.root / "runs/m" / second / "eval")                  # train run 时按 0.5 评估过
        before = self.snapshot()
        code, _, err = self.train("publish", "m", second, "--device", "1")
        self.assertIn(f"map50_95 0.4800 is 0.0200 below the published release {first}", err)
        self.assertEqual(self.snapshot(), before)
        self.backend.map50_95[second] = 0.495
        shutil.rmtree(self.root / "runs/m" / second / "eval")                  # 重新评估（已有结果会复用）
        code, out, err = self.train("publish", "m", second)
        self.assertEqual(code, 0, err)
        release = json.loads((self.model_dir / "release.json").read_text())
        regression = release["gate"]["regression"]
        self.assertEqual((regression["release"], regression["run"], regression["passed"]), (first, self.run_id, True))
        self.assertAlmostEqual(regression["drop"], 0.005)
        self.assertFalse(release["gate"]["accepted_without_comparison"])
        # 发布段被替换为新的发布，而不是再嵌套一层。
        self.assertIn(f"model-engine-file=/data/engines/m/{release['release']}/model_b1_gpu0_fp16.engine",
                      (self.model_dir / "nvinfer.txt").read_text())
        self.assertEqual(regression["published"], 0.5)                       # 当前发布在同一测试划分上的结果
        self.assertIn(("evaluate", self.root / "runs/m" / second / "train" / ultralytics.BEST,
                       self.root / "datasets/m" / self.dataset_id / "view/fake/data.yaml", "test", "1"),
                      self.backend.calls)                                      # --device 只用于门槛的评估

    def test_with_few_test_instances_one_instance_sets_the_allowed_drop(self):
        self.assertEqual(self.train("publish", "m", self.run_id, "--accept-metrics")[0], 0)
        second = self.second_run()
        self.backend.map50_95[second] = 0.48                    # 下降 0.02：大于 max_drop，却小于一个测试实例的影响
        shutil.rmtree(self.root / "runs/m" / second / "eval")
        code, out, err = self.train("publish", "m", second)
        self.assertEqual(code, 0, err)
        regression = json.loads((self.model_dir / "release.json").read_text())["gate"]["regression"]
        test = [s for s in json.loads((self.root / "datasets/m" / self.dataset_id / "manifest.json").read_text())[
            "samples"] if s["split"] == "test"]
        count = sum(len(s["objects"]) for s in test)
        self.assertEqual(regression["resolution"], {"one_instance": 1 / count, "class": CLASSES[0], "instances": count})
        self.assertEqual((regression["allowed"], regression["passed"]), (1 / count, True))
        self.assertIn(f"allowed {1 / count:.4f}: one test instance of {CLASSES[0]} ({count} in the test split) moves "
                      f"map50_95 by {1 / count:.4f}, more than max_drop 0.01; add test instances for a tighter gate",
                      out)
        self.assertIn("(drop 0.0200)", out)

    def test_a_published_model_that_cannot_be_reevaluated_needs_explicit_acceptance(self):
        self.assertEqual(self.train("publish", "m", self.run_id, "--accept-metrics")[0], 0)
        second = self.second_run()
        shutil.rmtree(self.root / "runs/m" / self.run_id)                      # 当前发布的权重不在这台训练机上
        self.gate("{map50: 0.5}")
        code, _, err = self.train("publish", "m", second)
        self.assertIn(f"its run '{self.run_id}' is not in this training root", err)
        self.assertIn("--accept-metrics", err)
        code, _, err = self.train("publish", "m", second, "--accept-metrics")
        self.assertEqual(code, 0, err)
        gate = json.loads((self.model_dir / "release.json").read_text())["gate"]
        self.assertTrue(gate["accepted_without_comparison"])
        self.assertEqual(gate["min"]["map50"]["passed"], True)

    def test_an_export_that_differs_from_native_inference_is_not_published(self):
        before = self.snapshot()
        self.onnx.offset = 0.01                                                # 置信度差 0.01 > 0.001
        code, _, err = self.train("publish", "m", self.run_id, "--accept-metrics")
        self.assertIn("does not reproduce the backend's own inference", err)
        self.assertEqual(self.snapshot(), before)
        record = json.loads((self.root / "runs/m" / self.run_id / "export/export.json").read_text())
        self.assertFalse(record["consistency"]["passed"])
        self.onnx.offset = 0.0
        self.onnx.output = [1, 4, 5]
        code, _, err = self.train("publish", "m", self.run_id, "--accept-metrics")
        self.assertIn("xyxy-confidence-class_id needs one output whose last dimension is 6", err)
        self.assertEqual(self.snapshot(), before)

    def test_contract_problems_are_found_before_anything_changes(self):
        nvinfer = self.model_dir / "nvinfer.txt"
        nvinfer.write_text(NVINFER.replace("/data/engines/m/model", "/data/engines/m/fp16/model"))
        code, _, err = self.train("publish", "m", self.run_id, "--accept-metrics")
        self.assertIn("cannot tell which directory of model-engine-file", err)
        self.assertFalse((self.root / "runs/m" / self.run_id / "export").exists())  # 预检在评估与导出之前
        nvinfer.write_text(NVINFER.replace("num-detected-classes=3", "num-detected-classes=4"))
        before = self.snapshot()
        code, _, err = self.train("publish", "m", self.run_id, "--accept-metrics")
        self.assertIn("fail the model check, nothing was changed", err)
        self.assertIn("num-detected-classes=4", err)
        self.assertEqual(self.snapshot(), before)


class PublishListTest(RunTestCase):
    def test_without_a_run_the_candidates_are_listed_and_nothing_is_published(self):
        code, out, _ = self.train("publish", "m")
        self.assertEqual(code, 0)
        self.assertIn("no completed runs of m", out)
        self.assertEqual(self.train("run", "m")[0], 0)
        full = self.only_run()
        self.backend.map50_95[full] = 0.61
        shutil.rmtree(self.root / "runs/m" / full / "eval")
        self.assertEqual(self.train("eval", "m", full)[0], 0)
        self.assertEqual(self.train("run", "m", "--option", "epochs=3")[0], 0)
        trial = next(p.name for p in (self.root / "runs/m").iterdir() if p.name != full)
        self.backend.fail = KeyboardInterrupt()
        self.train("run", "m", "--option", "epochs=4")
        stopped = next(p.name for p in (self.root / "runs/m").iterdir() if p.name not in (full, trial))
        (self.repo / "models/m/release.json").write_text(json.dumps({"release": "r1", "run": {"id": full}}))

        code, out, err = self.train("publish", "m")
        self.assertEqual(code, 0, err)
        lines = out.splitlines()
        self.assertIn(f"completed runs of m (the test split of dataset {self.dataset_id}); nothing was published:",
                      lines[0])
        [trial_line] = [line for line in lines if trial in line]
        [full_line] = [line for line in lines if full in line]
        self.assertRegex(trial_line, r"^   +\S+ +0\.5000 +0\.7000 .* --option epochs=3$")
        self.assertRegex(full_line, r"^  \* \S+ +0\.6100 .* -$")              # 当前发布的 run 带标记
        self.assertLess(lines.index(trial_line), lines.index(full_line))       # 最近完成的在前
        self.assertIn("* the run of the published release r1", out)
        self.assertIn(f"not publishable: {stopped} (interrupted)", out)
        self.assertIn("publish one with: train publish m <run>", out)
        self.assertFalse((self.root / "runs/m" / full / "export").exists())
        self.assertIn("name the run to publish", self.train("publish", "m", "--accept-metrics")[2])
        (self.repo / "models/m/release.json").write_text(json.dumps({"release": "r0", "run": {"id": "elsewhere"}}))
        self.assertNotIn("* the run of", self.train("publish", "m")[1])           # 发布的 run 不在列表中时不标注

        image(self.tmp / "more/x/x.jpg", "white")
        annotation(self.tmp / "more/x/x.json", LABELED, checked=True)
        self.import_(self.tmp / "more")
        newer = dataset.prepare(self.repo, self.root, self.spec()).dataset_id            # 新数据集上还没有评估
        out = self.train("publish", "m")[1]
        self.assertIn(f"dataset {newer}", out)
        self.assertIn("not evaluated on this dataset yet: train eval m <run>", out)

        # 改过 model.yaml 之后，旧 run 列出当时与现在不同的训练条件（run 当时的取值）与训练用的数据集。
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("    patience: 50", "    patience: 80\n    lr0: 0.002")
                        .replace("min: {}", "min: {map50: 0.1}"))              # evaluate 段不影响训练，不列出
        [trial_line] = [line for line in self.train("publish", "m")[1].splitlines() if trial in line]
        self.assertTrue(trial_line.endswith(f"--option epochs=3; model.yaml: train.options.lr0=(unset) "
                                            f"train.options.patience=50; dataset {self.dataset_id}"), trial_line)


@needs_numpy
class CompareTest(unittest.TestCase):
    def test_rows_are_compared_where_they_matter(self):
        native = numpy.array([[[10, 10, 20, 20, 0.9, 1], [0, 0, 5, 5, 0.1, 2], [0, 0, 1, 1, 0.01, 0]]],
                             dtype=numpy.float32)
        same = detect.compare("xyxy-confidence-class_id", native, native.copy())
        self.assertEqual((same["passed"], same["candidates"], same["confident"]), (True, 2, 1))
        exported = native.copy()
        exported[0, 2, :4] += 50                                              # 低于 compare_conf 的候选不比较
        exported[0, 1, 5] = 0                                                 # 低于 class_conf 的类别不比较
        self.assertTrue(detect.compare("xyxy-confidence-class_id", native, exported)["passed"])
        exported[0, 0, 5] = 2
        self.assertEqual(detect.compare("xyxy-confidence-class_id", native, exported)["class_mismatches"], 1)
        exported = native.copy()
        exported[0, 0, 0] += 0.6
        self.assertFalse(detect.compare("xyxy-confidence-class_id", native, exported)["passed"])
        exported = native.copy()
        exported[0, 1, 0] = numpy.nan
        self.assertFalse(detect.compare("xyxy-confidence-class_id", native, exported)["passed"])
        self.assertIn("shapes differ", detect.compare("xyxy-confidence-class_id", native, native[:, :2])["reason"])

    def test_letterbox_keeps_the_aspect_ratio(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = image(Path(temporary) / "a.jpg", "white", size=(200, 100))
            array = media.letterbox(path, 64, 64)
        self.assertEqual((array.shape, array.dtype), ((3, 64, 64), numpy.float32))
        self.assertAlmostEqual(float(array[0, 32, 32]), 1.0, places=2)       # 图像在中间
        self.assertAlmostEqual(float(array[0, 2, 32]), 114 / 255, places=2)   # 上下填充


class ExportSpecTest(TrainingTestCase):
    def test_export_settings_are_checked(self):
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("  batch: 1\n", "  batch: 0\n  half: true\n")
                        .replace("dynamic: false", "dynamic: no-thanks"))
        with self.assertRaisesRegex(TrainError, "export.batch must be an integer >= 1(.|\n)*export.dynamic must be "
                                                "true or false(.|\n)*unknown keys half"):
            self.spec()


def boxes(path: Path, items, checked=True, size=(640, 480)) -> Path:
    """写一份标注：items 是 (类别, [x1, y1, x2, y2], 属性) 的列表，形状格式取自真实样例；size 是图像的宽高。"""
    document = json.loads(LABELED.read_text(encoding="utf-8"))
    [template] = document["shapes"]
    shapes = []
    for label, (x1, y1, x2, y2), values in items:
        shapes.append({**template, "label": label, "attributes": values,
                       "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]})
    document.update({"imagePath": path.with_suffix(".jpg").name, "checked": checked, "shapes": shapes,
                     "imageWidth": size[0], "imageHeight": size[1]})
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def groups_in(split_name: str, count: int, source="batch-01") -> list[str]:
    """count 个按目录分组时落在 split_name 划分的采集组名（与 split.assign 的规则相同）。"""
    found, index = [], 0
    while len(found) < count:
        if split.assign(f"dir:{source}/g{index}", 42, 0.15, 0.15) == split_name:
            found.append(f"g{index}")
        index += 1
    return found


class SecondStageTestCase(TrainingTestCase):
    """父模型 m（检测，CLASSES）与二级模型 occ：作用于“标志牌(圆牌)”，类别是属性“遮挡”的值。"""
    PARENT_CLASS = CLASSES[0]

    def setUp(self):
        super().setUp()
        code, out, err = self.train("init", "occ", "--task", "classify", "--class", "否", "--class", "是",
                                    "--parent", "m", "--parent-class", self.PARENT_CLASS, "--attribute", "遮挡")
        self.assertEqual(code, 0, err)
        self.set_child(sources=["batch-01"], ignore_classes=["未知"])

    def set_child(self, **data):
        path = spec.path(self.repo, "occ")
        text = path.read_text(encoding="utf-8")
        for key, value in data.items():
            old = next(line for line in text.splitlines() if line.startswith(f"  {key}:"))
            text = text.replace(old, f"  {key}: {json.dumps(value, ensure_ascii=False)}")
        path.write_text(text, encoding="utf-8")

    def child(self):
        return spec.load(self.repo, "occ")

    def edit_child_of(self, model, old, new):
        path = spec.path(self.repo, model)
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new), encoding="utf-8")

    def edit_child(self, old, new):
        path = spec.path(self.repo, "occ")
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new), encoding="utf-8")

    def labeled_groups(self, per_split=(("train", 2), ("val", 1), ("test", 1))):
        """每个划分若干采集组，每组一张图：一个“遮挡=是”的大框与一个“遮挡=否”的框，导入来源。"""
        for split_name, count in per_split:
            for group in groups_in(split_name, count):
                shade = int(group[1:]) * 3 % 256    # 每张图不同：导入按内容去重
                image(self.raw / group / f"{group}.jpg", (shade, 80, 120), size=(640, 480))
                boxes(self.raw / group / f"{group}.json", [
                    (self.PARENT_CLASS, [10, 10, 110, 90], {"遮挡": "是"}),
                    (self.PARENT_CLASS, [200, 50, 260, 130], {"遮挡": "否"})])
        self.import_(self.raw)


class SecondStageSpecTest(SecondStageTestCase):
    def test_init_writes_a_valid_second_stage_spec(self):
        child = self.child()
        self.assertEqual((child["task"], child["classes"], child["cascade"], child["data"]["from_parent"]),
                         ("classify", ["否", "是"], {"parent": "m", "classes": [self.PARENT_CLASS]},
                          {"attribute": "遮挡", "min_size": 16}))
        self.assertEqual((child["output_layout"], child["input"]), ("softmax", {"width": 128, "height": 128}))
        self.assertEqual(models.check_spec("occ", child), [])

    def test_init_needs_the_parent_and_leaves_nothing_behind_on_errors(self):
        code, _, err = self.train("init", "x", "--task", "classify", "--class", "a")
        self.assertIn("give --parent <model>", err)
        code, _, err = self.train("init", "x", "--task", "classify", "--class", "a", "--parent", "m",
                                  "--parent-class", "没有", "--attribute", "遮挡")
        self.assertEqual(code, 1)
        self.assertIn("cascade.classes: m has no class 没有", err)
        self.assertFalse(spec.path(self.repo, "x").exists())
        code, _, err = self.train("init", "x", "--task", "detect", "--class", "a", "--parent", "m")
        self.assertIn("only for --task classify", err)

    def test_second_stage_fields_are_checked(self):
        cases = [("parent: m", "parent: nope", "cascade.parent: model nope does not exist"),
                 ("parent: m", "parent: occ", "cascade.parent must name another model"),
                 ("min_size: 16", "min_size: 16\n    padding: 0.1", "padding is not supported: the second-stage "
                                                                     "nvinfer crops the detected box itself"),
                 ("min_size: 16", "min_size: 0", "min_size must be an integer >= 1"),
                 ("attribute: 遮挡", "attribute: ''", "data.from_parent.attribute must name"),
                 ("width: 128", "width: 160", "input of a classify model must be square"),
                 ("  options:\n    epochs", "  class_weights: {是: 0}\n  options:\n    epochs",
                  "the weight of 是 must be a positive number"),
                 ("  options:\n    epochs", "  class_weights: {有: 2}\n  options:\n    epochs", "no class '有'"),
                 ("  options:\n    epochs", "  class_weights: even\n  options:\n    epochs",
                  "must be balanced or a mapping")]
        for old, new, message in cases:
            with self.subTest(new=new):
                self.edit_child(old, new)
                with self.assertRaisesRegex(TrainError, message):
                    self.child()
                self.edit_child(new, old)
        self.edit_child("  options:\n    epochs", "  class_weights: balanced\n  options:\n    epochs")
        self.assertEqual(self.child()["train"]["class_weights"], "balanced")
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace("  options:\n", "  class_weights: balanced\n  options:\n", 1))
        with self.assertRaisesRegex(TrainError, "only classify models take class weights"):
            self.spec()
        self.edit_child("cascade:\n", "cascade_off:\n")
        with self.assertRaisesRegex(TrainError, "cascade is required(.|\n)*whole-image classification is not "
                                                "supported yet"):
            self.child()

    def test_the_parent_must_detect(self):
        (self.repo / "models/occ2").mkdir()
        spec.path(self.repo, "occ2").write_text(spec.path(self.repo, "occ").read_text().replace(
            "id: occ", "id: occ2").replace("parent: m", "parent: occ"))
        with self.assertRaisesRegex(TrainError, "occ is a classify model; the parent must detect objects"):
            spec.load(self.repo, "occ2")

    def test_commands_that_treat_classes_as_labels_are_refused(self):
        code, _, err = self.train("update", "occ", "add", "部分", "--skip-source", "batch-01", "--reason", "x")
        self.assertIn("--skip-source is for detection models", err)
        code, _, err = self.train("prelabel", "occ", "--source", "batch-01", "--class", "是")
        self.assertIn("--class prelabels a new class of a detection model", err)


class SecondStageValuesTest(SecondStageTestCase):
    """train update <二级模型> add|rename|retire：类别是属性值，改写的是来源中框上的取值。"""
    def setUp(self):
        super().setUp()
        image(self.raw / "g/a.jpg", "red", size=(640, 480))
        boxes(self.raw / "g/a.json", [
            (self.PARENT_CLASS, [10, 10, 110, 90], {"遮挡": "是", "破损": "否"}),
            (self.PARENT_CLASS, [200, 50, 260, 130], {"遮挡": "否"}),
            ("龙门架A", [300, 50, 360, 130], {"遮挡": "是"})])
        self.import_(self.raw)

    def values(self):
        return [shape.attributes.get("遮挡") for shape in xanylabeling.read(self.source() / "a.json").shapes]

    def test_rename_rewrites_the_values(self):
        self.edit_child("  from_parent:", "  allow_unseen: [是]\n  from_parent:")
        code, out, err = self.train("update", "occ", "rename", "是", "遮挡了")
        self.assertEqual(code, 0, err)
        self.assertIn("1 boxes with 遮挡=是 rewritten", out)
        self.assertEqual(self.values(), ["遮挡了", "否", "是"])   # 只改触发类别的框：其他类别上的同名属性不相干
        self.assertEqual(self.child()["classes"], ["否", "遮挡了"])
        self.assertEqual(self.child()["data"]["allow_unseen"], ["遮挡了"])
        self.assertTrue(xanylabeling.read(self.source() / "a.json").checked)
        document = json.loads((self.source() / "m.attributes.json").read_text(encoding="utf-8"))
        self.assertEqual(document[self.PARENT_CLASS]["遮挡"], ["否", "遮挡了", "未知"])
        self.assertIn("already has 未知", self.train("update", "occ", "rename", "否", "未知")[2])

    def test_add_with_from_empties_those_values_for_review(self):
        code, out, err = self.train("update", "occ", "add", "部分", "--from", "是")
        self.assertEqual(code, 0, err)
        self.assertIn("1 boxes with 遮挡=是 lost the value", out)
        self.assertEqual(self.values(), [None, "否", "是"])          # 只改触发类别的框
        self.assertTrue(xanylabeling.read(self.source() / "a.json").checked)   # 父模型照常使用这张图
        self.assertEqual(self.child()["classes"], ["否", "是", "部分"])
        code, out, err = self.train("update", "occ", "add", "未知")   # 从 ignore_classes 移入类别
        self.assertEqual(code, 0, err)
        self.assertEqual((self.child()["classes"][-1], self.child()["data"]["ignore_classes"]), ("未知", []))

    def test_retire_ignores_the_value_or_merges_it(self):
        self.assertIn("a classifier needs two", self.train("update", "occ", "retire", "是")[2])
        self.assertEqual(self.train("update", "occ", "add", "部分")[0], 0)
        code, out, err = self.train("update", "occ", "retire", "部分")
        self.assertEqual(code, 0, err)
        self.assertEqual((self.child()["classes"], self.child()["data"]["ignore_classes"]), (["否", "是"], ["未知", "部分"]))
        self.assertEqual(self.train("update", "occ", "add", "全部")[0], 0)
        code, out, err = self.train("update", "occ", "retire", "是", "--into", "全部")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.values(), ["全部", "否", "是"])
        self.assertEqual(self.child()["classes"], ["否", "全部"])

    def test_another_model_reading_the_same_attribute_is_refused(self):
        (self.repo / "models/occ2").mkdir()
        spec.path(self.repo, "occ2").write_text(spec.path(self.repo, "occ").read_text(encoding="utf-8").replace(
            "id: occ", "id: occ2"), encoding="utf-8")
        code, _, err = self.train("update", "occ", "rename", "是", "遮挡了")
        self.assertIn("occ2 also read attribute 遮挡 on the same parent classes in the sources of occ", err)
        self.assertEqual(self.values(), ["是", "否", "是"])
        # 另一个父类别上的同名属性是另一个属性：不冲突。
        self.edit_child_of("occ2", f"    - {self.PARENT_CLASS}\n", "    - 龙门架A\n")
        code, _, err = self.train("update", "occ", "rename", "是", "遮挡了")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.values(), ["遮挡了", "否", "是"])


class SecondStagePrepareTest(SecondStageTestCase):
    def test_samples_are_parent_boxes_classified_by_the_attribute(self):
        [group] = groups_in("train", 1)
        image(self.raw / group / "a.jpg", "red", size=(640, 480))
        boxes(self.raw / group / "a.json", [
            (self.PARENT_CLASS, [10, 10, 110, 90], {"遮挡": "是"}),
            (self.PARENT_CLASS, [200, 50, 260, 130], {"遮挡": "否", "破损": "是"}),
            (self.PARENT_CLASS, [300, 50, 360, 130], {"遮挡": "未知"}),          # data.ignore_classes
            (self.PARENT_CLASS, [400, 50, 460, 130], {}),                         # 没有这个属性
            (self.PARENT_CLASS, [500, 50, 510, 60], {"遮挡": "是"}),             # 小于 min_size
            ("龙门架A", [0, 200, 300, 300], {"遮挡": "是"}),                      # 不是触发的父类别
        ])
        self.import_(self.raw)
        result = dataset.prepare(self.repo, self.root, self.child())
        [sample] = result.manifest["samples"]
        self.assertEqual([(o["class"], o["box"], o["parent"]) for o in sample["objects"]],
                         [(1, [10, 10, 110, 90], self.PARENT_CLASS), (0, [200, 50, 260, 130], self.PARENT_CLASS)])
        self.assertEqual(result.ignored_shapes, {"boxes with 遮挡=未知 (data.ignore_classes)": 1,
                                                 "boxes without attribute 遮挡": 1,
                                                 "boxes smaller than 16 px (data.from_parent.min_size)": 1})
        self.assertEqual((result.manifest["input"], result.manifest["from_parent"]),
                         ({"width": 128, "height": 128}, {"attribute": "遮挡", "min_size": 16}))
        lines = dataset.report(result, self.child())
        self.assertIn("  ignored 1 boxes without attribute 遮挡", lines)
        # 父模型的数据集清单没有额外字段：已有检测数据集的标识不变。
        self.assertNotIn("input", dataset.prepare(self.repo, self.root, self.spec()).manifest)

    def test_values_that_are_neither_classes_nor_ignored_are_errors(self):
        [group] = groups_in("train", 1)
        image(self.raw / group / "a.jpg", "red", size=(640, 480))
        boxes(self.raw / group / "a.json", [(self.PARENT_CLASS, [10, 10, 110, 90], {"遮挡": "也许"})])
        self.import_(self.raw)
        with self.assertRaisesRegex(TrainError, "遮挡='也许' is neither a class nor in data.ignore_classes"):
            dataset.prepare(self.repo, self.root, self.child())

    def test_the_view_holds_stretched_crops_in_class_number_folders(self):
        from PIL import Image
        self.labeled_groups()
        result = dataset.prepare(self.repo, self.root, self.child())
        view = result.directory / paths.VIEW / "ultralytics"
        self.assertEqual(ultralytics.data_path("classify", view), view)
        for split_name in split.SPLITS:  # 每个划分都有全部类别目录，类别号不会错位
            self.assertEqual(sorted(p.name for p in (view / split_name).iterdir()), ["000", "001"])
        crops = sorted((view / "train/001").iterdir())
        self.assertEqual(len(crops), 2)
        with Image.open(crops[0]) as crop:
            self.assertEqual(crop.size, (128, 128))   # 100x80 的框拉伸到网络输入，不保持宽高比
        self.assertEqual(len(list((view / "test/000").iterdir())), 1)

    def test_every_class_needs_training_samples(self):
        self.labeled_groups(per_split=(("val", 1),))
        with self.assertRaisesRegex(TrainError, "the train split has no samples of 否, 是"):
            dataset.prepare(self.repo, self.root, self.child())

    def test_allow_unseen_keeps_the_empty_class_directory_and_its_number(self):
        self.labeled_groups()
        for group in groups_in("train", 2):
            boxes(self.source() / f"{group}.json", [(self.PARENT_CLASS, [10, 10, 110, 90], {"遮挡": "是"})])
        self.edit_child("  from_parent:", "  allow_unseen: [其它]\n  from_parent:")
        with self.assertRaisesRegex(TrainError, "data.allow_unseen: no class '其它'"):
            self.child()
        self.edit_child("allow_unseen: [其它]", "allow_unseen: [否]")
        code, out, err = self.train("prepare", "occ")
        self.assertEqual(code, 0, err)
        self.assertIn("  遮挡=否: no train samples (allow_unseen); the model will not learn it", out.splitlines())
        result = dataset.prepare(self.repo, self.root, self.child())
        self.assertEqual(result.manifest["allow_unseen"], ["否"])
        view = result.directory / paths.VIEW / "ultralytics"
        self.assertEqual(list((view / "train/000").iterdir()), [])
        self.assertEqual([n for _, n in ultralytics.crops(view, "train")], [1, 1])
        test = [s for s in result.manifest["samples"] if s["split"] == "test"]
        slice_view = self.tmp / "slice"
        ultralytics.write_view("classify", {**classify.manifest_fields(self.child()), "classes": ["否", "是"],
                                            "samples": test}, self.root, slice_view, slice_view)
        self.assertEqual([n for _, n in ultralytics.crops(slice_view, "test")], [0, 1])
        self.assertTrue((slice_view / "train").samefile(slice_view / "test"))

    def test_the_sources_must_label_the_parent_classes(self):
        self.labeled_groups()
        self.edit_child(f"    - {self.PARENT_CLASS}\n", "    - 龙门架A\n")
        source_labels = sources.model_sources(self.root, self.child())
        self.assertEqual(sources.missing_classes(self.child(), source_labels), [])
        record = sources.read_record(self.source())
        record["classes"] = ["防撞桶"]
        paths.write_json(self.source() / paths.SOURCE_RECORD, record)
        [problem] = sources.missing_classes(self.child(), sources.model_sources(self.root, self.child()))
        self.assertIn("has no class 龙门架A (cascade.classes of occ)", problem)

    def test_renaming_a_parent_class_rewrites_the_second_stage_model(self):
        self.labeled_groups()
        dataset.prepare(self.repo, self.root, self.spec())
        dataset.prepare(self.repo, self.root, self.child())
        path = spec.path(self.repo, "occ")
        before = path.read_text(encoding="utf-8")
        result = update.rename(self.repo, self.root, self.spec(), self.PARENT_CLASS, "圆牌")
        self.assertTrue(any("second-stage model occ: cascade.classes 标志牌(圆牌) -> 圆牌" in line
                            for line in result.lines), result.lines)
        self.assertEqual(self.child()["cascade"]["classes"], ["圆牌"])
        # 只改了那一项：注释与其他字段原样保留。
        self.assertEqual([l for l in before.splitlines() if "标志牌(圆牌)" not in l],
                         [l for l in path.read_text(encoding="utf-8").splitlines() if "圆牌" not in l])

    def test_retiring_a_parent_class_waits_for_the_second_stage_model_and_merging_rewrites_it(self):
        self.labeled_groups()
        dataset.prepare(self.repo, self.root, self.spec())
        before = spec.path(self.repo, "m").read_text(encoding="utf-8")
        with self.assertRaisesRegex(TrainError, "second-stage model occ triggers on 标志牌\\(圆牌\\): remove"):
            update.retire(self.repo, self.root, self.spec(), self.PARENT_CLASS)
        self.assertEqual(spec.path(self.repo, "m").read_text(encoding="utf-8"), before)   # 什么也没改
        result = update.retire(self.repo, self.root, self.spec(), self.PARENT_CLASS, into=CLASSES[1])
        self.assertTrue(any(f"cascade.classes 标志牌(圆牌) -> {CLASSES[1]}" in line for line in result.lines),
                        result.lines)
        self.assertEqual(self.child()["cascade"]["classes"], [CLASSES[1]])

    def test_cascade_classes_in_flow_style_are_rewritten_and_merged_names_kept_once(self):
        path = spec.path(self.repo, "occ")
        text = path.read_text(encoding="utf-8")
        start = text.index("cascade:")
        end = text.index("\n\n", start)
        path.write_text(text[:start] + f"cascade: {{parent: m, classes: [{CLASSES[0]}, {CLASSES[1]}]}}" + text[end:],
                        encoding="utf-8")
        self.assertEqual(spec.write_cascade_classes(self.repo, "occ", {CLASSES[0]: CLASSES[1]}), [CLASSES[1]])
        self.assertEqual(self.child()["cascade"], {"parent": "m", "classes": [CLASSES[1]]})


class LabelingFilesTest(SecondStageTestCase):
    def setUp(self):
        super().setUp()
        [group] = groups_in("train", 1)
        image(self.raw / group / "a.jpg", "red", size=(640, 480))
        boxes(self.raw / group / "a.json", [
            (self.PARENT_CLASS, [10, 10, 110, 90], {"遮挡": "是", "破损": "否"}),
            ("防撞桶", [200, 50, 260, 130], {"破损": "是", "数量": "一个"}),
            ("龙门架A", [300, 50, 360, 130], {"遮挡": "也许"}),
            (self.PARENT_CLASS, [400, 50, 460, 130], {"遮挡": "也许"}),
        ], checked=False)  # 未检查的标注中的属性同样保留：它们也会在工具中被编辑
        self.import_(self.raw)

    def attributes(self, model="m"):
        return json.loads((self.source() / f"{model}.attributes.json").read_text(encoding="utf-8"))

    def test_one_pair_per_detection_model_joins_its_second_stage_attributes(self):
        code, out, err = self.train("prepare", "occ")   # 标注都没有勾选：prepare 失败
        self.assertEqual((code, "no checked images in batch-01" in err), (1, True))
        self.assertIn("warning: 1 boxes of batch-01 have 遮挡=也许, which occ does not accept", out)
        # 失败之前已经写好文件：改正标注所需的取值已经在里面。二级模型没有自己的文件。
        self.assertEqual(sorted(p.name for p in labeling.files(self.source())), ["m.attributes.json", "m.classes.txt"])
        self.assertEqual(read_lines(self.source() / "m.classes.txt"), CLASSES)
        document = self.attributes()
        # 二级模型声明的属性在触发类别上，取值为 classes + ignore_classes，再并上这个类别的框上出现过的；
        # 属性按（类别, 属性）区分：其他类别上的同名属性（龙门架A 的遮挡、防撞桶的破损）各有各的取值。
        self.assertEqual(document[self.PARENT_CLASS], {"破损": ["否"], "遮挡": ["否", "是", "未知", "也许"]})
        self.assertEqual(document["防撞桶"], {"数量": ["一个"], "破损": ["是"]})
        self.assertEqual(document["龙门架A"], {"遮挡": ["也许"]})
        self.assertEqual(list(document)[:3], [self.PARENT_CLASS, "龙门架A", "防撞桶"])   # 模型类别的顺序
        self.assertEqual(document["__widget_types__"]["防撞桶"], {"数量": "radiobutton", "破损": "radiobutton"})
        self.assertIn(f"labeling batch-01 for m: {self.source() / 'm.classes.txt'} and m.attributes.json", out)

    def test_the_parent_has_files_for_the_sources_of_its_second_stage_models(self):
        self.set_data(sources=["other"])          # 父模型不在这个来源上训练，二级模型在
        labeling.refresh(self.repo, self.root, ["batch-01"])
        self.assertEqual(self.attributes()[self.PARENT_CLASS]["遮挡"], ["否", "是", "未知", "也许"])
        self.set_child(sources=["other"])          # 都不再使用这个来源：文件删除
        lines = labeling.refresh(self.repo, self.root, ["batch-01"])
        self.assertEqual(labeling.files(self.source()), [])
        self.assertIn("  note: no model uses source batch-01 yet: train update <model> source add batch-01", lines)

    def test_import_and_update_regenerate_the_files(self):
        image(self.raw / "more/b.jpg", "blue", size=(640, 480))
        code, out, err = self.train("import", "batch-01", str(self.raw / "more"))
        self.assertEqual(code, 0, err)
        self.assertTrue((self.source() / "m.attributes.json").is_file())
        # 父类别改名同时改写二级模型的 cascade.classes：文件中新名称的类别带着它的属性。
        code, out, err = self.train("update", "m", "rename", self.PARENT_CLASS, "圆牌")
        self.assertEqual(code, 0, err)
        self.assertEqual(read_lines(self.source() / "m.classes.txt")[0], "圆牌")
        self.assertEqual(self.attributes()["圆牌"], {"破损": ["否"], "遮挡": ["否", "是", "未知", "也许"]})
        # 二级模型的规格暂时不成立时：import 照常完成，文件暂不计入它并说明原因。
        self.edit_child("  - 圆牌\n", "  - 不存在\n")
        image(self.raw / "more2/c.jpg", "green", size=(640, 480))
        code, out, err = self.train("import", "batch-01", str(self.raw / "more2"))
        self.assertEqual(code, 0, err)
        self.assertIn("note: occ is left out of the labeling files of batch-01 until its model.yaml is valid again",
                      out)
        self.assertEqual(self.attributes()["圆牌"], {"破损": ["否"], "遮挡": ["也许", "是"]})  # 只剩标注中已有的

    def test_many_values_use_a_combobox(self):
        boxes(self.source() / "a.json", [("防撞桶", [1, 1, 50, 50], {"编号": str(n)}) for n in range(7)])
        [pair] = labeling.generate(self.repo, self.root, "batch-01").pairs
        self.assertEqual(pair.document["__widget_types__"]["防撞桶"]["编号"], "combobox")

    def test_models_must_agree_on_the_values_of_an_attribute(self):
        (self.repo / "models/occ2").mkdir()
        spec.path(self.repo, "occ2").write_text(spec.path(self.repo, "occ").read_text(encoding="utf-8").replace(
            "id: occ", "id: occ2").replace("ignore_classes: [\"未知\"]", "ignore_classes: []"), encoding="utf-8")
        with self.assertRaisesRegex(TrainError, "models occ and occ2 give different values for attribute 遮挡"):
            labeling.generate(self.repo, self.root, "batch-01")


class SourceUpdateTest(SecondStageTestCase):
    """train import <来源> 与 train update <模型> source add|remove（docs/training.md §5.1、§15.3）。"""
    def setUp(self):
        super().setUp()
        image(self.raw / "g/n_0.jpg", "red", size=(640, 480))
        image(self.raw / "g/n_1.jpg", "blue", size=(640, 480))
        boxes(self.raw / "g/n_1.json", [(self.PARENT_CLASS, [10, 10, 110, 90], {})])   # 随导入带来的已勾选标注

    def test_import_then_add_the_source_to_the_parent_and_the_second_stage_model(self):
        code, out, err = self.train("import", "new", str(self.raw))
        self.assertEqual(code, 0, err)
        self.assertEqual(sources.read_record(self.source("new"))["classes"], [])   # 导入不涉及模型
        self.assertIn("note: no model uses source new yet: train update <model> source add new", out)
        code, _, err = self.train("update", "occ", "source", "add", "new")
        self.assertEqual(code, 1)
        self.assertIn("source new is not labeled for 标志牌(圆牌) (cascade.classes of occ): add it to the parent first: "
                      "train update m source add new", err)

        text = spec.path(self.repo, "m").read_text(encoding="utf-8")
        code, out, err = self.train("update", "m", "source", "add", "new")
        self.assertEqual(code, 0, err)
        self.assertIn("added source new to m (data.sources: batch-01, new)", out)
        self.assertIn("source new: labeled for the 3 classes of m from now on", out)
        self.assertIn("note: 1 checked annotations came with the import", out)
        self.assertEqual(sources.read_record(self.source("new"))["classes"], CLASSES)
        self.assertEqual(self.spec()["data"]["sources"], ["batch-01", "new"])
        # 只改了 data.sources 那一行
        changed = [(a, b) for a, b in zip(text.splitlines(), spec.path(self.repo, "m").read_text().splitlines())
                   if a != b]
        self.assertEqual(changed, [('  sources: ["batch-01"]', "  sources: [batch-01, new]")])
        self.assertEqual(read_lines(self.source("new") / "m.classes.txt"), CLASSES)
        # 没有属性的类别也有空项（X-AnyLabeling 4.0.6 要求列出全部类别）
        document = json.loads((self.source("new") / "m.attributes.json").read_text(encoding="utf-8"))
        self.assertEqual({k: v for k, v in document.items() if k != "__widget_types__"}, {c: {} for c in CLASSES})
        self.assertEqual(document["__widget_types__"], {c: {} for c in CLASSES})

        code, out, err = self.train("update", "occ", "source", "add", "new")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.child()["data"]["sources"], ["batch-01", "new"])
        document = json.loads((self.source("new") / "m.attributes.json").read_text(encoding="utf-8"))
        self.assertEqual(document[self.PARENT_CLASS], {"遮挡": ["否", "是", "未知"]})   # 标注前就有全部取值
        self.assertIn("already a source of occ", self.train("update", "occ", "source", "add", "new")[2])

        code, out, err = self.train("update", "m", "source", "remove", "new")
        self.assertEqual(code, 0, err)
        self.assertEqual(sources.read_record(self.source("new"))["classes"], CLASSES)   # 来源不变
        self.assertTrue((self.source("new") / "m.classes.txt").is_file())   # occ 还在用：父模型的文件保留
        self.assertEqual(self.train("update", "occ", "source", "remove", "new")[0], 0)
        self.assertEqual(labeling.files(self.source("new")), [])

    def test_a_source_labeled_for_other_classes_gets_the_missing_ones_reviewed(self):
        self.import_(self.raw, source="other")     # 来源已为 CLASSES 标注
        record = sources.read_record(self.source("other"))
        record["classes"] = CLASSES[:2]
        paths.write_json(self.source("other") / paths.SOURCE_RECORD, record)
        result = update.add_source(self.repo, self.root, self.spec(), "other")
        self.assertIn("  source other: added 防撞桶; 1 checked images unchecked for review", result.lines)
        self.assertFalse(xanylabeling.read(self.source("other") / "n_1.json").checked)
        [review] = sources.read_record(self.source("other"))["reviews"]
        self.assertEqual((review["class"], review["files"], review["revoked"]), ("防撞桶", ["n_1.jpg"], True))
        self.assertEqual(sources.read_record(self.source("other"))["classes"], CLASSES)

    def test_with_a_reason_nothing_is_unchecked(self):
        self.import_(self.raw, source="other")
        record = sources.read_record(self.source("other"))
        record["classes"] = CLASSES[:2]
        paths.write_json(self.source("other") / paths.SOURCE_RECORD, record)
        code, out, err = self.train("update", "m", "source", "add", "other", "--reason", "no barrels on this road")
        self.assertEqual(code, 0, err)
        self.assertIn("added 防撞桶; nothing unchecked", out)
        self.assertTrue(xanylabeling.read(self.source("other") / "n_1.json").checked)
        [review] = sources.read_record(self.source("other"))["reviews"]
        self.assertEqual((review["skipped"], review["files"]), ("no barrels on this road", []))
        self.assertIn("usage", self.train("update", "m", "source", "remove", "other", "--reason", "x")[2])
        self.assertIn("usage", self.train("update", "m", "source", "drop", "other")[2])

    def test_block_style_sources_are_rewritten_on_one_line(self):
        path = spec.path(self.repo, "m")
        path.write_text(path.read_text().replace('  sources: ["batch-01"]', "  sources:  # 来源\n    - batch-01\n"
                                                 "    - batch-02"), encoding="utf-8")
        spec.write_sources(self.repo, "m", ["batch-02"])
        self.assertIn("  sources: [batch-02]  # 来源\n  ignore_classes", path.read_text())
        self.assertEqual(self.spec()["data"]["sources"], ["batch-02"])


class ClassifyTaskTest(unittest.TestCase):
    def test_metrics_from_the_confusion_matrix(self):
        result = classify.metrics([[90, 5], [3, 2]])
        self.assertAlmostEqual(result["metrics"]["accuracy"], 0.92)
        self.assertAlmostEqual(result["metrics"]["recall"], (90 / 95 + 2 / 5) / 2)
        self.assertAlmostEqual(result["metrics"]["precision"], (90 / 93 + 2 / 7) / 2)
        self.assertEqual(result["classes"][1], {"accuracy": None, "recall": 2 / 5, "precision": 2 / 7})
        # 测试划分中没有样本的类别不列出，也不进入宏平均。
        self.assertEqual(sorted(classify.metrics([[4, 0], [0, 0]])["classes"]), [0])
        self.assertEqual(classify.metrics([[4, 0], [0, 0]])["metrics"]["recall"], 1.0)

    def test_the_threshold_sweep_counts_crops_below_it_as_unlabeled(self):
        outcomes = [(0, [0.9, 0.1]), (0, [0.6, 0.4]), (1, [0.3, 0.7]), (1, [0.55, 0.45])]
        rows = classify.thresholds(outcomes, ["否", "是"])
        self.assertEqual([row["threshold"] for row in rows], [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
        first = rows[0]                                       # 二分类时 0.5 以下与不设阈值等效
        self.assertEqual(first["labeled"], 1.0)
        self.assertEqual(first["classes"], {"否": {"recall": 1.0, "precision": 2 / 3},
                                            "是": {"recall": 0.5, "precision": 1.0}})
        self.assertAlmostEqual(first["recall"], 0.75)
        self.assertAlmostEqual(first["precision"], (2 / 3 + 1) / 2)
        row = classify.threshold_row(rows, 0.65)              # 0.6 与 0.55 的裁剪没有结果：未召回，不计 precision
        self.assertEqual((row["labeled"], row["recall"], row["precision"]), (0.5, 0.5, 1.0))
        last = rows[-1]
        self.assertEqual((last["labeled"], last["recall"], last["precision"]), (0.0, 0.0, None))
        self.assertEqual(classify.thresholds([(0, [0.5, 0.3, 0.2])], ["a", "b", "c"])[0]["threshold"], 0.35)
        lines = classify.threshold_lines(rows)
        self.assertTrue(lines[1].endswith("否 r/p     是 r/p   "), lines[1])
        self.assertTrue(lines[5].endswith("0.65   50.0%   0.5000     1.0000  0.50/1.00  0.50/1.00"), lines[4])
        self.assertTrue(lines[-1].endswith("0.95    0.0%   0.0000          -  0.00/-  0.00/-"), lines[-1])

    def test_one_test_instance_sets_the_resolution_of_a_metric(self):
        counts = {"否": 802, "是": 22, "从未出现": 0}
        self.assertEqual(classify.resolution("recall", counts), (1 / (2 * 22), "是"))   # 宏平均：稀有类别决定
        self.assertEqual(classify.resolution("accuracy", counts), (1 / 824, None))      # 按全部裁剪计
        self.assertEqual(detect.resolution("map50_95", {"a": 3, "b": 40}), (1 / 6, "a"))
        self.assertEqual(detect.resolution("map50_95", {}), (0.0, None))

    def test_labels_are_one_semicolon_separated_line(self):
        self.assertEqual(classify.labels_text(["否", "是"]), "否;是\n")

    @needs_numpy
    def test_softmax_outputs_are_compared(self):
        native = numpy.array([[0.9, 0.1], [0.5002, 0.4998], [0.2, 0.8]], dtype=numpy.float32)
        self.assertTrue(classify.compare("softmax", native, native.copy())["passed"])
        near_tie = native.copy()
        near_tie[1] = [0.4999, 0.5001]  # 几乎相等的两类可以在导出后交换名次
        result = classify.compare("softmax", native, near_tie)
        self.assertEqual((result["passed"], result["class_mismatches"]), (True, 0))
        flipped = native.copy()
        flipped[0] = [0.1, 0.9]
        result = classify.compare("softmax", native, flipped)
        self.assertEqual((result["passed"], result["class_mismatches"]), (False, 1))
        self.assertIn("output shapes differ", classify.compare("softmax", native, native[:, :1])["reason"])


CLASSIFIER_NVINFER = """[property]
onnx-file=artifacts/model.onnx
labelfile-path=artifacts/labels.txt
model-engine-file=/data/engines/occ/model_b1_gpu0_fp16.engine
batch-size=1
network-type=1
process-mode=2
gie-unique-id=2
operate-on-gie-id=1
operate-on-class-ids=0
classifier-threshold=0.6
"""


@needs_numpy
class SecondStagePublishTest(SecondStageTestCase):
    """假后端训练并发布二级模型；父模型 m 以最小的已发布目录代替（只供级联校验读取类别与 gie-unique-id）。"""
    def setUp(self):
        super().setUp()
        self.backend = FakeBackend()
        backends.BACKENDS["fake"] = self.backend
        self.addCleanup(backends.BACKENDS.pop, "fake")
        self.edit_child("backend: ultralytics", "backend: fake")
        self.labeled_groups()
        parent = self.repo / "models/m"
        (parent / "release.json").write_text(json.dumps({"classes": CLASSES}))
        (parent / "nvinfer.txt").write_text("[property]\ngie-unique-id=1\n")
        self.model_dir = self.repo / "models/occ"
        (self.model_dir / "nvinfer.txt").write_text(CLASSIFIER_NVINFER, encoding="utf-8")
        self.onnx = FakeOnnx(self.backend)
        self.onnx.signature = lambda path: {"inputs": [{"name": "input", "shape": [1, 3, 128, 128]}],
                                            "outputs": [{"name": "output", "shape": [1, 2]}]}
        self.onnx.run = lambda path, batch: self.backend.reference("classify", None, "softmax", batch)
        patcher = mock.patch.object(publish, "onnxio", self.onnx)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_second_stage_model_is_trained_evaluated_and_published(self):
        code, out, err = self.train("prepare", "occ")
        self.assertEqual(code, 0, err)
        code, out, err = self.train("run", "occ")
        self.assertEqual(code, 0, err)
        self.assertIn("accuracy 0.7857  recall 0.7750  precision 0.7444", out)
        self.assertIn("classifier-threshold sweep", out)
        [run] = [p.name for p in (self.root / "runs/occ").iterdir()]
        [dataset_id] = [p.name for p in (self.root / "runs/occ" / run / "eval").iterdir()]
        metrics = json.loads((self.root / "runs/occ" / run / "eval" / dataset_id / "metrics.json").read_text())
        # 假后端总是以 0.9 预测“否”：低于 0.9 的阈值都给出类别；与 nvinfer 相同，等于阈值时不给（0.9 与 0.95）。
        self.assertEqual([row["labeled"] for row in metrics["thresholds"]], [1.0] * 8 + [0.0] * 2)
        [train_call] = [c for c in self.backend.calls if c[0] == "train"]
        self.assertEqual(train_call[2]["imgsz"], 128)
        [evaluate_call] = [c for c in self.backend.calls if c[0] == "evaluate"]
        self.assertTrue(evaluate_call[2].is_dir())      # 分类的 data 是视图目录
        code, out, err = self.train("publish", "occ", run, "--accept-metrics")
        self.assertEqual(code, 0, err)
        release = json.loads((self.model_dir / "release.json").read_text(encoding="utf-8"))
        self.assertEqual((release["output_layout"], release["metrics"]["recall"]), ("softmax", 0.775))
        self.assertTrue(release["consistency"]["passed"])
        self.assertEqual(release["consistency"]["crops"], 2)   # 测试划分中一张图的两个裁剪
        self.assertEqual(release["training_data"]["batch-01"]["instances"], {"否": 4, "是": 4})
        self.assertEqual(release["thresholds"], metrics["thresholds"])
        self.assertIn("nvinfer.txt: classifier-threshold=0.6 labels 100.0% of the test crops; recall/precision 否 "
                      "1.00/0.50, 是 0.00/-", out)
        self.assertEqual((self.model_dir / "artifacts/labels.txt").read_text(encoding="utf-8"), "否;是\n")
        self.assertIn("2 crops compared", out)
        [export] = [c for c in self.backend.calls if c[0] == "export"]
        self.assertEqual((export[2], export[3]), ("softmax", (128, 128)))
        self.assertEqual(models.check_model(self.model_dir), [])

    def test_class_weights_reach_the_loss_and_are_recorded(self):
        self.edit_child("  options:\n    epochs", "  class_weights: {是: 3}\n  options:\n    epochs")
        self.assertEqual(self.train("prepare", "occ")[0], 0)
        code, out, err = self.train("run", "occ")
        self.assertEqual(code, 0, err)
        self.assertIn("class weights: 否 1, 是 3", out)
        self.assertEqual(self.backend.class_weights, [1.0, 3.0])
        [run] = [p.name for p in (self.root / "runs/occ").iterdir()]
        self.assertEqual(runs.load(self.root, "occ", run)[1]["class_weights"], [1.0, 3.0])
        # balanced：总数 / (类别数 × 该类在训练划分的样本数)。
        manifest = {"samples": [{"split": "train", "objects": [{"class": 0}] * 6 + [{"class": 1}] * 2},
                                {"split": "val", "objects": [{"class": 1}] * 10}]}
        child = {**self.child(), "train": {**self.child()["train"], "class_weights": "balanced"}}
        self.assertEqual(runs._class_weights(child, classify, manifest), [8 / 12, 8 / 4])

    def test_misclassified_crops_are_listed_with_their_source_box(self):
        self.assertEqual(self.train("prepare", "occ")[0], 0)
        self.assertEqual(self.train("run", "occ")[0], 0)
        [run] = [p.name for p in (self.root / "runs/occ").iterdir()]
        code, out, err = self.train("eval", "occ", run, "--errors", "--split", "train")
        self.assertEqual(code, 0, err)
        self.assertIn("2 of 4 crops in the train split are misclassified", out)
        self.assertIn("[10, 10, 110, 90] 标志牌(圆牌)  labeled 是, model says 否 (0.90)  train", out)
        [dataset_id] = [p.name for p in (self.root / "runs/occ" / run / "eval").iterdir()]
        document = json.loads((self.root / "runs/occ" / run / "eval" / dataset_id / "errors-train.json").read_text())
        self.assertEqual({(e["kind"], e["labeled"]["value"], e["predicted"][0]["value"], e["source"])
                          for e in document["errors"]}, {("class", "是", "否", "batch-01")})
        self.assertIn("--split and --conf go with --errors", self.train("eval", "occ", run, "--split", "val")[2])

    def review_of_train_errors(self):
        self.assertEqual(self.train("prepare", "occ")[0], 0)
        self.assertEqual(self.train("run", "occ")[0], 0)
        [run] = [p.name for p in (self.root / "runs/occ").iterdir()]
        code, out, err = self.train("eval", "occ", run, "--errors", "--split", "train", "--split", "val")
        self.assertEqual(code, 0, err)
        name = f"occ-{run}-train-val"
        self.assertIn(f"train review apply {name}", out)
        return name, self.root / "reviews" / name

    def item_of(self, folder, group):
        record = json.loads((folder / "review.json").read_text(encoding="utf-8"))
        return next(item for item in record["items"] if item["image"] == f"{group}.jpg")

    def test_a_review_of_misclassified_crops_writes_the_decisions_back(self):
        name, folder = self.review_of_train_errors()
        [group, *_] = groups_in("train", 2)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["decisions.json", "review.json"])
        item = self.item_of(folder, group)
        self.assertEqual((item["kind"], item["labeled"]["label"], item["labeled"]["value"], item["labeled"]["shape"],
                          item["predicted"]), ("class", self.PARENT_CLASS, "是", 0, [{"value": "否", "score": 0.9}]))
        self.assertIn(f"{name}: 3 items, 0 decided, 0 applied", self.train("review")[1])
        review_items.decide(folder, item["id"], {"action": "accept"}, CLASSES)
        self.assertIn(f"warning: review {name} has 1 decisions that are not applied", self.train("prepare", "occ")[1])
        code, out, err = self.train("review", "apply", name)
        self.assertEqual(code, 0, err)
        self.assertIn(f"review {name}: applied 1 decisions, wrote 1 annotations back; 3 items, 1 decided, 1 applied",
                      out)
        self.assertIn("class     label kept 0, label changed 1 (100% of the decided ones were labeling errors)", out)
        written = json.loads((self.source() / f"{group}.json").read_text(encoding="utf-8"))
        self.assertEqual((written["imagePath"], written["shapes"][0]["attributes"]["遮挡"]), (f"{group}.jpg", "否"))
        self.assertIn("applied 0 decisions", self.train("review", "apply", name)[1])
        self.assertNotIn("warning: review", self.train("prepare", "occ")[1])

    def test_an_annotation_changed_in_its_source_meanwhile_is_not_overwritten(self):
        name, folder = self.review_of_train_errors()
        [group, *_] = groups_in("train", 2)
        review_items.decide(folder, self.item_of(folder, group)["id"], {"action": "accept"}, CLASSES)
        source = self.source() / f"{group}.json"
        source.write_text(source.read_text(encoding="utf-8").replace('"是"', '"未知"'), encoding="utf-8")
        before = source.read_bytes()
        code, out, _ = self.train("review", "apply", name)
        self.assertEqual(code, 1)
        self.assertIn(f"conflict: batch-01/{group}.jpg changed in its source since the review was made", out)
        self.assertEqual(source.read_bytes(), before)
        # 未写回的决定还在：重新建立同名复核集被拒绝，不会丢掉它们。
        [run] = [p.name for p in (self.root / "runs/occ").iterdir()]
        code, _, err = self.train("eval", "occ", run, "--errors", "--split", "train", "--split", "val")
        self.assertIn(f"review {name} has 1 decisions that are not applied yet", err)

    def test_prelabel_fills_the_attribute_in_a_review_and_apply_writes_it_back(self):
        [group] = groups_in("train", 1)
        extra = self.tmp / "extra" / "extra"
        image(extra / "extra.jpg", (1, 2, 3), size=(640, 480))
        boxes(extra / "extra.json", [
            (self.PARENT_CLASS, [300, 300, 400, 400], {}),                 # 没有取值：模型提议
            (self.PARENT_CLASS, [10, 10, 20, 20], {}),                     # 小于 min_size：不提议
            (self.PARENT_CLASS, [100, 300, 200, 400], {"遮挡": "未知"}),   # 人给的取值（含“未知”）不动
            (CLASSES[1], [450, 300, 500, 400], {})])                        # 不是父类别
        self.import_(self.tmp / "extra")
        unchecked = self.tmp / "unchecked" / "u"
        image(unchecked / "u.jpg", (4, 5, 6), size=(640, 480))
        boxes(unchecked / "u.json", [(self.PARENT_CLASS, [300, 300, 400, 400], {})], checked=False)
        self.import_(self.tmp / "unchecked")
        source_json = self.source() / "extra.json"
        before = source_json.read_bytes()
        self.assertEqual(self.train("prepare", "occ")[0], 0)
        self.assertEqual(self.train("run", "occ")[0], 0)
        [run] = [p.name for p in (self.root / "runs/occ").iterdir()]
        name, folder = "occ-prelabel-batch-01", self.root / "reviews/occ-prelabel-batch-01"

        code, out, err = self.train("prelabel", "occ", "--source", "batch-01", "--run", run, "--conf", "0.95")
        self.assertEqual(code, 0, err)
        self.assertIn("0 boxes filled, 2 left empty (below --conf 0.95)", out)   # 已勾选的 extra 与未勾选的 u
        [unsure] = json.loads((folder / "review.json").read_text(encoding="utf-8"))["items"]
        self.assertEqual((unsure["kind"], unsure["predicted"], unsure["labeled"]["value"]), ("proposal", [], None))
        shutil.rmtree(folder)

        code, out, err = self.train("prelabel", "occ", "--source", "batch-01", "--run", run)
        self.assertEqual(code, 0, err)
        self.assertIn(f"prelabeled 遮挡 with run {run}: 2 boxes filled, 0 left empty", out)
        self.assertIn("skipped 1 boxes smaller than 16 px", out)
        self.assertEqual(source_json.read_bytes(), before)                        # 已勾选的图片：来源不变
        self.assertIn("wrote 1 unchecked images of batch-01", out)                # 未勾选的 u 直接写入
        self.assertEqual(xanylabeling.read(self.source() / "u.json").shapes[0].attributes, {"遮挡": "否"})
        self.assertIn(f"review {name}: 1 boxes of checked images", out)
        self.assertIn(f"train review serve {name}", out)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["decisions.json", "review.json"])
        [item] = json.loads((folder / "review.json").read_text(encoding="utf-8"))["items"]
        self.assertEqual((item["kind"], item["labeled"]["box"], item["labeled"]["shape"], item["predicted"]),
                         ("proposal", [300, 300, 400, 400], 0, [{"value": "否", "score": 0.9}]))
        # 提议不会自动写回：没有决定时 apply 不做任何事。
        self.assertIn("applied 0 decisions", self.train("review", "apply", name)[1])
        self.assertEqual(source_json.read_bytes(), before)
        review_items.decide(folder, item["id"], {"action": "accept"}, CLASSES)
        # 有未写回的决定：prepare 提醒，同名复核集不会被重新预标注替换。
        self.assertIn(f"warning: review {name} has 1 decisions that are not applied", self.train("prepare", "occ")[1])
        self.assertIn("not applied yet", self.train("prelabel", "occ", "--source", "batch-01", "--run", run)[2])
        code, out, err = self.train("review", "apply", name)
        self.assertEqual(code, 0, err)
        self.assertIn("applied 1 decisions, wrote 1 annotations back", out)
        self.assertIn("proposal  filled 1, left empty 0", out)
        written = json.loads(source_json.read_text(encoding="utf-8"))
        self.assertEqual((written["imagePath"], written["shapes"][0]["attributes"]["遮挡"]), ("extra.jpg", "否"))
        self.assertEqual([s["attributes"].get("遮挡") for s in written["shapes"]], ["否", None, "未知", None])
        shutil.rmtree(folder)
        code, out, _ = self.train("prelabel", "occ", "--source", "batch-01", "--run", run)
        self.assertIn("no boxes without 遮挡: nothing to prelabel", out)
        self.assertIn("is not a source of occ", self.train("prelabel", "occ", "--source", "nope", "--run", run)[2])

    def test_a_config_that_acts_on_other_parent_classes_is_not_published(self):
        (self.model_dir / "nvinfer.txt").write_text(
            CLASSIFIER_NVINFER.replace("operate-on-class-ids=0", "operate-on-class-ids=2"), encoding="utf-8")
        self.assertEqual(self.train("prepare", "occ")[0], 0)
        self.assertEqual(self.train("run", "occ")[0], 0)
        [run] = [p.name for p in (self.root / "runs/occ").iterdir()]
        code, _, err = self.train("publish", "occ", run, "--accept-metrics")
        self.assertEqual(code, 1)
        self.assertIn("operate-on-class-ids=2 but cascade.classes are classes 0 of the published m", err)
        self.assertFalse((self.model_dir / "release.json").exists())


class RepositoryModelTest(unittest.TestCase):
    def test_repository_models_are_valid_training_specs(self):
        # 构建镜像的上下文不含 models/：这里在开发机上覆盖仓库中的真实规格。
        for directory in models.model_dirs(ROOT):
            spec.load(ROOT, directory.name)


class SuggestionReviewTest(TrainingTestCase):
    """外部复核者的修改建议（§16.7）：建议文件 → 按项决定的复核集 → 查看器中的决定 → 写回来源。"""

    def setUp(self):
        super().setUp()
        for name, color in (("a", "white"), ("b", "gray"), ("c", "black")):   # 相同的图像导入时去重
            image(self.raw / f"{name}.jpg", color)
            annotation(self.raw / f"{name}.json", LABELED, checked=True)
        self.import_(self.raw)
        self.file = self.tmp / "suggestions.jsonl"

    def write(self, *lines):
        self.file.write_text("\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n",
                             encoding="utf-8")

    def shapes(self, name):
        return json.loads((self.source() / f"{name}.json").read_text(encoding="utf-8"))["shapes"]

    def create(self, *extra):
        return self.train("review", "create", "s", "--from", str(self.file), "--model", "m", "--source", "batch-01",
                          *extra)

    def test_suggestions_become_items_that_are_written_back_when_decided(self):
        sign = "标志牌(圆牌)"
        self.write({"file": "a.json", "shape": 0, "kind": "class", "label": sign, "to_label": "龙门架A",
                    "confidence": "high", "note": "其实是门架"},
                   {"file": "a.json", "shape": 0, "kind": "box", "label": sign, "box": [1340, 450, 1385, 495]},
                   {"file": "a.json", "shape": None, "kind": "missing", "label": "防撞桶", "box": [10, 10, 60, 60],
                    "group": "g", "attributes": {"数量": "一个"}},
                   {"image": "b.jpg", "shape": 0, "kind": "delete", "label": sign, "note": "背面"},
                   {"file": "c.json", "shape": 0, "kind": "class", "label": "防撞桶", "to_label": "龙门架A"},
                   {"file": "c.json", "shape": 3, "kind": "delete", "label": sign},
                   {"file": "nope.json", "shape": 0, "kind": "delete", "label": sign})
        code, out, err = self.create("--by", "codex")
        self.assertEqual(code, 0, err)
        self.assertIn("review s: 3 suggested changes", out)
        self.assertIn("(3 suggestions skipped)", out)
        self.assertIn("line 5: shape 0 of batch-01/c.jpg is 标志牌(圆牌), not '防撞桶'", out)
        self.assertIn("line 6: batch-01/c.jpg has no shape 3", out)
        self.assertIn("line 7: no image 'nope.json'", out)
        folder = self.root / "reviews/s"
        record = json.loads((folder / "review.json").read_text(encoding="utf-8"))
        self.assertEqual(record["by"], "codex")
        items = record["items"]
        # 同一个形状的改类与改框合为一项；同一张图片的项相邻
        self.assertEqual([(i["image"], i["kind"], i["split"]) for i in items],
                         [("a.jpg", "suggest-box", "-"), ("a.jpg", "suggest-add", "-"), ("b.jpg", "suggest-delete", "-")])
        self.assertEqual(items[0]["predicted"][0]["label"], "龙门架A")
        self.assertEqual((items[0]["note"], items[0]["confidence"], items[0]["score"]), ("其实是门架", "high", 1.0))
        self.assertEqual((items[1]["group"], items[1]["confidence"]), ("g", "medium"))
        self.assertIn("s: 3 items, 0 decided", self.train("review")[1])
        state = review_viewer.Viewer(self.repo, self.root, "s", blind=True).state()   # 建议不属于测试划分，不盲审
        self.assertEqual((state["by"], [i["kind"] for i in state["items"]][-1]), ("codex", "suggest-delete"))

        review_items.decide(folder, items[0]["id"], {"action": "accept"}, CLASSES)
        review_items.decide(folder, items[1]["id"], {"action": "accept"}, CLASSES)
        review_items.decide(folder, items[2]["id"], {"action": "delete"}, CLASSES)
        code, out, err = self.train("review", "apply", "s")
        self.assertEqual(code, 0, err)
        self.assertIn("suggest-box label kept 0, label changed 1", out)
        moved, added = self.shapes("a")
        self.assertEqual((moved["label"], moved["points"]), ("龙门架A", [[1340, 450], [1385, 450], [1385, 495], [1340, 495]]))
        self.assertEqual(moved["attributes"], {"遮挡": "否", "脏污": "否", "破损": "否", "歪斜": "否"})
        self.assertEqual((added["label"], added["attributes"]), ("防撞桶", {"数量": "一个"}))
        self.assertNotIn("score", added)            # 建议的把握档位不是模型置信度，不写进标注
        self.assertEqual(self.shapes("b"), [])
        self.assertEqual(self.shapes("c")[0]["label"], "标志牌(圆牌)")
        self.assertTrue(xanylabeling.read(self.source() / "a.json").checked)

    def test_attribute_suggestions_fill_a_value_next_to_a_class_change(self):
        sign = "标志牌(圆牌)"
        (self.source() / "m.attributes.json").write_text(json.dumps(
            {sign: {"遮挡": ["否", "是", "未知"]}, "龙门架A": {}}, ensure_ascii=False), encoding="utf-8")
        self.write({"file": "a.json", "shape": 0, "kind": "attribute", "label": sign, "attribute": "遮挡", "to": "是"},
                   {"file": "a.json", "shape": 0, "kind": "class", "label": sign, "to_label": "龙门架A"},
                   {"file": "b.json", "shape": 0, "kind": "attribute", "label": sign, "attribute": "遮挡", "to": "否"})
        code, out, err = self.create()
        self.assertEqual(code, 0, err)
        self.assertIn("line 3: changes nothing", out)                      # b 的遮挡已经是否
        folder = self.root / "reviews/s"
        items = json.loads((folder / "review.json").read_text(encoding="utf-8"))["items"]
        self.assertEqual([(i["kind"], i.get("attribute")) for i in items],        # 按建议文件中的顺序
                         [("suggest-attribute", "遮挡"), ("suggest-class", None)])
        self.assertEqual((items[0]["labeled"]["value"], items[0]["predicted"][0]["value"]), ("否", "是"))
        for item in items:
            review_items.decide(folder, item["id"], {"action": "accept"}, CLASSES)
        self.assertEqual(self.train("review", "apply", "s")[0], 0)
        [shape] = self.shapes("a")
        self.assertEqual((shape["label"], shape["attributes"]["遮挡"]), ("龙门架A", "是"))

        self.write({"file": "c.json", "shape": 0, "kind": "attribute", "label": sign, "attribute": "遮挡", "to": "大概"})
        self.assertIn("遮挡 of 标志牌(圆牌) has no value '大概' in m.attributes.json", self.create()[2])
        self.write({"file": "c.json", "shape": 0, "kind": "attribute", "label": sign, "attribute": "颜色", "to": "红"})
        self.assertIn("标志牌(圆牌) has no attribute '颜色'", self.create()[2])
        self.write({"file": "c.json", "shape": 0, "kind": "attribute", "label": sign, "attribute": "遮挡"})
        self.assertIn("an attribute suggestion needs attribute and to", self.create()[2])

    def test_a_changed_box_loses_the_prelabel_score(self):
        sign = "标志牌(圆牌)"
        for name in ("a", "b"):
            path = self.source() / f"{name}.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            document["shapes"][0] = {"label": sign, "score": 0.77, **document["shapes"][0]}
            path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        self.write({"file": "a.json", "shape": 0, "kind": "class", "label": sign, "to_label": "龙门架A"},
                   {"file": "b.json", "shape": 0, "kind": "attribute", "label": sign, "attribute": "遮挡", "to": "是"})
        self.assertEqual(self.create()[0], 0)
        folder = self.root / "reviews/s"
        for item in json.loads((folder / "review.json").read_text(encoding="utf-8"))["items"]:
            review_items.decide(folder, item["id"], {"action": "accept"}, CLASSES)
        self.assertEqual(self.train("review", "apply", "s")[0], 0)
        self.assertNotIn("score", self.shapes("a")[0])                 # 类别改了：模型的置信度不再适用
        self.assertEqual(self.shapes("b")[0]["score"], 0.77)          # 只改属性：框与类别没变

    def test_the_viewer_shows_the_neighboring_frames_and_writes_drawn_boxes(self):
        sign = "标志牌(圆牌)"
        self.write({"file": "b.json", "shape": 0, "kind": "class", "label": sign, "to_label": "龙门架A"})
        self.assertEqual(self.create()[0], 0)
        viewer = review_viewer.Viewer(self.repo, self.root, "s", blind=False)
        # 前后帧来自同一采集组（按文件名排序），不限于复核集中的图片
        around = viewer.neighbors(0)
        self.assertEqual((around["previous"]["image"], around["next"]["image"]), ("a.jpg", "c.jpg"))
        self.assertEqual((around["previous"]["review_index"], around["previous"]["shapes"][0]["label"]), (None, sign))
        self.assertEqual(viewer.neighbor_path(0, "next"), self.source() / "c.jpg")
        with self.assertRaises(LookupError):
            viewer.neighbor_path(0, "sideways")

        key = "batch-01/b.jpg"
        added = viewer.add({"image": key, "shape": {"label": "防撞桶", "box": [10, 10, 60, 70], "attributes": {}}})["added"]
        self.assertEqual(list(added), ["n0001"])
        viewer.add({"image": key, "shape": {"label": "防撞桶", "box": [100, 10, 160, 70]}})
        viewer.add({"remove": "n0002"})
        with self.assertRaisesRegex(TrainError, "unknown class"):
            viewer.add({"image": key, "shape": {"label": "新类别", "box": [1, 1, 9, 9]}})
        self.assertIn("1 boxes drawn (1 not applied)", self.train("review")[1])
        self.assertIn("has 1 decisions that are not applied", self.train("prepare", "m")[1])
        # 没有任何决定时，画的框也写回（同样核对来源没有在别处改过）
        code, out, err = self.train("review", "apply", "s")
        self.assertEqual(code, 0, err)
        self.assertIn("drawn     1 new boxes added", out)
        self.assertEqual([(s["label"], s["points"][0]) for s in self.shapes("b")],
                         [(sign, self.shapes("a")[0]["points"][0]), ("防撞桶", [10, 10])])
        with self.assertRaisesRegex(TrainError, "applied already"):
            viewer.add({"remove": "n0001"})
        self.assertIn("wrote 0 annotations back", self.train("review", "apply", "s")[1])   # 再次 apply 不重复写入
        self.assertEqual(len(self.shapes("b")), 2)

    def test_the_viewer_serves_the_neighboring_frames_and_takes_drawn_boxes_over_http(self):
        import threading
        import urllib.error
        import urllib.request
        self.write({"file": "b.json", "shape": 0, "kind": "delete", "label": "标志牌(圆牌)"})
        self.assertEqual(self.create()[0], 0)
        server, viewer = review_viewer.make_server(self.repo, self.root, "s", 0, host="127.0.0.1")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            around = json.loads(urllib.request.urlopen(f"{base}/api/neighbors/0").read())
            self.assertEqual((around["previous"]["image"], around["next"]["image"]), ("a.jpg", "c.jpg"))
            self.assertEqual(urllib.request.urlopen(f"{base}/api/frame/0/next").read(),
                             (self.source() / "c.jpg").read_bytes())
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(f"{base}/api/frame/0/sideways")
            self.assertEqual(caught.exception.code, 404)
            body = json.dumps({"image": "batch-01/b.jpg", "shape": {"label": "防撞桶", "box": [5, 5, 50, 50]}}).encode()
            request = urllib.request.Request(f"{base}/api/added", data=body, headers={"Content-Type": "application/json"})
            self.assertEqual(list(json.loads(urllib.request.urlopen(request).read())["added"]), ["n0001"])
            self.assertIn("n0001", json.loads(urllib.request.urlopen(f"{base}/api/review").read())["added"])
        finally:
            server.shutdown()
            server.server_close()
            viewer.lock_file.close()

    def test_contradicting_or_empty_suggestions_are_skipped(self):
        sign = "标志牌(圆牌)"
        self.write({"file": "a.json", "shape": 0, "kind": "delete", "label": sign},
                   {"file": "a.json", "shape": 0, "kind": "class", "label": sign, "to_label": "龙门架A"},
                   {"file": "b.json", "shape": 0, "kind": "class", "label": sign, "to_label": sign})
        code, out, err = self.create()
        self.assertEqual(code, 1)
        self.assertEqual(out.count("changes nothing or contradicts"), 3)
        self.assertIn("no suggestion applies", err)
        self.assertFalse((self.root / "reviews/s").exists())

    def test_bad_suggestion_files_are_rejected(self):
        self.write({"file": "a.json", "shape": 0, "kind": "rename", "label": "标志牌(圆牌)"})
        self.assertIn("line 1: kind must be one of class, box, missing, delete", self.create()[2])
        self.write({"file": "a.json", "kind": "missing", "label": "新类别", "box": [1, 1, 9, 9]})
        self.assertIn("label '新类别' is not a class of m", self.create()[2])
        self.write({"file": "a.json", "kind": "missing", "label": "防撞桶", "box": [1, 1, 1, 9]})
        self.assertIn("is smaller than one pixel", self.create()[2])
        self.file.write_text("{not json\n", encoding="utf-8")
        self.assertIn("line 1: not JSON", self.create()[2])
        self.assertIn("usage: train review create", self.train("review", "create", "s", "--from", str(self.file))[2])
        self.assertIn("go with train review create", self.train("review", "--model", "m")[2])


class NormalizeTest(TrainingTestCase):
    def test_annotations_are_rewritten_in_the_406_layout_keeping_the_score(self):
        image(self.raw / "old.jpg", "white")
        image(self.raw / "new.jpg", "gray")
        annotation(self.raw / "new.json", LABELED, checked=True)
        document = json.loads(LABELED.read_text(encoding="utf-8"))
        shape = document["shapes"][0]
        x1, y1 = shape["points"][0]
        x2, y2 = shape["points"][2]
        old_shape = {"label": shape["label"], "score": 0.88, "attribute_scores": {"遮挡": 0.9},
                     "points": [[x2, y2], [x1, y1]], "group_id": None, "description": "cut", "difficult": False,
                     "shape_type": "rectangle", "flags": {}, "attributes": shape["attributes"]}
        annotation(self.raw / "old.json", LABELED, checked=True, version="2.5.4", shapes=[old_shape],
                   preannotation={"reviewed": False}, imageData="AAAA")
        self.import_(self.raw)
        before = xanylabeling.read(self.source() / "old.json")
        # 改写会改变读到的内容时，dry-run 与实际改写一样报错，统计不会多算
        original = xanylabeling.normalized
        with mock.patch.object(xanylabeling, "normalized", lambda d: {**original(d), "shapes": []}):
            self.assertIn("normalizing would change the annotation", self.train("normalize", "batch-01",
                                                                                "--dry-run")[2])
        code, out, err = self.train("normalize", "batch-01", "--dry-run")
        self.assertEqual(code, 0, err)
        self.assertIn("would rewrite 1 annotations of batch-01 in the X-AnyLabeling 4.0.6 layout; 1 were already", out)
        self.assertIn("preannotation", (self.source() / "old.json").read_text(encoding="utf-8"))
        code, out, err = self.train("normalize", "batch-01")
        self.assertEqual(code, 0, err)
        self.assertIn("rewrote 1 annotations", out)
        written = json.loads((self.source() / "old.json").read_text(encoding="utf-8"))
        self.assertEqual(list(written), ["version", "flags", "checked", "shapes", "imagePath", "imageData",
                                         "imageHeight", "imageWidth", "description"])
        self.assertEqual((written["version"], written["imageData"], written["checked"]), ("4.0.6", None, True))
        [shape_written] = written["shapes"]
        self.assertEqual(list(shape_written), ["label", "score", "points", "group_id", "description", "difficult",
                                               "shape_type", "flags", "attributes", "kie_linking"])
        self.assertEqual((shape_written["score"], shape_written["description"]), (0.88, "cut"))
        self.assertEqual(shape_written["points"], [[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        after = xanylabeling.read(self.source() / "old.json")
        self.assertEqual((after.checked, after.shapes[0].attributes, after.image), (before.checked, before.shapes[0].attributes, before.image))
        self.assertIn("rewrote 0 annotations", self.train("normalize", "batch-01")[1])


if __name__ == "__main__":
    unittest.main()

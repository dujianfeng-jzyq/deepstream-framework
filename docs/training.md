# 模型训练与发布

本文说明从数据到现场运行的模型生命周期：导入图片或视频 → 标注 → 准备数据集 → 训练与评估 → 导出与发布 → 打包安装 → 在服务器或 Jetson 上运行。

已经实现：模型目录格式与打包前的模型校验（§3、§10），训练镜像与 `train init`、`train import`、`train regroup`、`train update`、`train accept`、`train prepare`（§5、§6、§15），`train run`、`train eval`（§7）与错误复核（`--errors`、`train review`，§16），`train prelabel`（§5.4），`train publish`（§8），一级检测与二级分类（§12，含多头二级分类 §12.1）均可。其余按 §14 的顺序实现；整图分类与分割按 §11 留出扩展点。

## 1. 原则

| 原则 | 含义 |
|---|---|
| 规格与事实分开 | `model.yaml` 是人写的规格；`release.json` 是工具写的发布事实，不手改 |
| 内容决定标识 | 数据集与发布产物用内容摘要标识；同样的输入得到同样的标识，任何改动都得到新标识 |
| 只有发布的东西进仓库 | 原始数据、标注、数据集、训练过程与权重留在训练根目录；仓库只有规格、发布记录与部署所需的产物 |
| 人只在两处做判断 | 标注（在 X-AnyLabeling 中画框、修正预标注，在复核查看器中改正与模型不一致的框，§16）与发布（审阅指标后提交）；其余步骤可重复执行，结果确定 |
| 只收人确认过的标注 | 只有在 X-AnyLabeling 中标为已检查（`checked: true`）的图片进入数据集；预标注与半成品都不进入 |
| 测试集只增不换 | 新数据加入时，已有样本的划分不变：新旧模型总能在同一批没训练过的样本上比较 |
| 契约在打包前检查 | 类别、输入尺寸、输出布局、标签、级联关系与 nvinfer 配置不一致时不产出发布包，而不是到现场才发现 |
| 训练不进运行环境 | 训练镜像（PyTorch、训练框架）独立于 base/apps，不进入发布包 |
| 任务与后端可替换 | 检测、分类、分割是任务适配器，Ultralytics 等是后端适配器；规格中的 `options` 原样透传给后端 |

## 2. 典型流程

命令在训练机上通过 `scripts/train.sh <命令>` 运行（训练镜像中执行，见 §9）。来源只是素材（图像与标注），一个来源
用于哪些模型、为哪些类别标注，都由模型上的命令决定：

| 步骤 | 命令 | 作用 |
|---|---|---|
| 1 | `train init <模型> --task …` | 生成 `model.yaml`：任务、后端、类别等（二级模型另给父模型、父类别与属性，多头二级模型给每个头的属性与取值） |
| 2 | `train import <来源> <路径…>` | 图片去重、视频抽帧，随同名标注写入 `sources/<来源>/`；不涉及模型 |
| 3 | `train update <模型> source add\|remove <来源>`，`add\|rename\|retire …` | 改模型的来源与类别（二级模型的类别是属性值），连同来源中的标注；重新生成标注工具文件 `<模型>.classes.txt`、`<模型>.attributes.json` |
| 4 | `train prelabel <模型> --source <来源>`（可选） | 用已有模型（发布的或某次 run）给未标注的图片写未勾选的标注；二级模型在父模型之后运行，在这些框上填它的属性 |
| 5 | X-AnyLabeling | 标注或修正预标注（框与属性），标完一张勾选一张 |
| 6 | `train run <模型>` | 先准备数据集（只收已勾选的图片），再训练，测试集上评估 |
| 7 | `train publish <模型> <run>` | 门槛 → 导出 → 验证 → 写入 `models/<模型>/` |

有新数据时做 2–7（向模型已有的来源继续导入时没有 3）；修改类别或属性时做 3–7。`train prepare <模型>` 单独准备数据集、不训练：不需要 GPU，用来在长时间训练之前看清哪些图片会进入、改正标注问题。二级模型在父模型之后训练与发布。
`train accept`（批量勾选旧标注）、`train regroup`（把同一地点的多次采集并为一个采集组，§5.1）、`train normalize`（把来源的标注改写成规范格式，§5.2）、`train eval --errors` 与 `train review`（找出模型与标注不一致的框，或者导入外部复核者的修改建议，在查看器中逐项改正，§16）是辅助命令。

**从零开始训练第一版：**

```text
train init road-assets --task detect          生成 models/road-assets/model.yaml，填写类别
train import batch-01 ~/raw/2026-11/          图片去重、视频抽帧，写入 sources/batch-01/
train update road-assets source add batch-01  来源从此为 road-assets 的类别标注，生成 road-assets.classes.txt
（在 X-AnyLabeling 中打开 sources/batch-01/ 手工标注，可用工具内置的通用模型辅助，标完一张勾选一张）
train run road-assets                         只收已检查的图片生成数据集，训练 v0，测试集上评估
train import batch-02 … && train update road-assets source add batch-02
train prelabel road-assets --source batch-02 --run <v0 的 run>
                                              用尚未发布的 v0 预标注下一批，人只需修正并勾选
（修正 batch-02 → run，迭代到指标满意）
train publish road-assets <run>               门槛 → 导出 → 验证 → 写入 models/road-assets/
git commit && scripts/build-release.sh        提交、打包（模型校验），现场 ./install.sh
```

**已有发布的检测模型与二级模型，加一批新数据更新两者：**

```text
train import batch-07 <新图片或视频>
train update road-assets source add batch-07
train update sign-status source add batch-07      二级模型也在这批素材上训练：属性文件中有它的属性
train prelabel road-assets --source batch-07   默认用当前发布的模型，写出未勾选的框
train prelabel sign-status --source batch-07
                                              在这些框上填缺失的属性（也可以用 --run 指定未发布的 run）
（在 X-AnyLabeling 中载入 road-assets.classes.txt 与 road-assets.attributes.json，一次修正框与属性并勾选）
train run road-assets
train publish road-assets <run>                与当前模型在同一测试集上比较，退化则拒绝
train run sign-status && train publish sign-status <run>
```

## 3. 模型目录（仓库内）

```text
models/<id>/
  model.yaml          规格：任务、类别、输入尺寸、输出布局、级联关系、数据、训练配方、发布门槛、导出参数
  release.json        发布事实：产物 sha256、导出的 ONNX 签名、来源 run 与数据集、指标（发布工具写入）
  artifacts/          已发布的产物：model.onnx、labels.txt（只能是 release.json 列出的文件）
  nvinfer.txt         nvinfer 配置：人工维护的运行参数，引用 artifacts/ 中的产物
  nvinfer.trtexec     可选：engine 构建的额外 trtexec 参数（见 deployment.md §4）
```

- `task` 是 `detect`、`classify` 或 `segment`（§11），决定标注怎样解读、数据集与指标是什么、nvinfer 配置应是哪种网络。
- `classes` 顺序即类别号。发布之后调换或删减类别会改变已部署业务与下游二级模型对类别号的解读，所以规格与发布记录不一致时校验失败：要么重新训练发布，要么恢复原值。修改类别用 `train update`，见 §15。多头二级模型没有 `classes`，改为 `heads`（每个头一个属性及其取值，§12.1），同样按发布记录校验。
- `input` 与 `output_layout` 是部署契约。`output_layout` 由解析插件定义，例如 `plugins/yolo-parser` 接受 `xyxy-confidence-class_id`（唯一输出层 `[batch, 候选数, 6]`）。
- `cascade`（可选）声明这是二级模型及它作用于一级模型的哪些类别（§12）。
- 应用配置引用 `${CONTAINER_MODELS_PATH}/<id>/nvinfer.txt`；engine 由 `model-engine-builder` 按 `model-engine-file` 在目标机构建，产物更新后指纹变化，自动重建。`model-engine-file` 必须在 `/data/engines/<id>/` 下：模型目录对所有容器只读，数据目录跨发布与清洁安装保留。
- 一个模型目录可以有多份 nvinfer 配置（例如不同精度），每份都按同样规则检查。

ONNX 用 Git LFS 存放（`.gitattributes` 中的 `models/*/artifacts/*.onnx`）：模型频繁重新发布时，仓库历史不随每个版本增大。`labels.txt` 等文本产物照常进入 git，类别变化在评审中直接可见。克隆、训练、打包的机器都需要 git-lfs（`git lfs install`）；没有它时检出的 ONNX 是指针文件，打包前的模型校验报告产物与 sha256 不符而拒绝打包，不会把指针发出去。启用之前提交的 ONNX 仍在普通历史中，没有改写。

## 4. 训练根目录（仓库外）

```text
<TRAIN_ROOT>/                         默认 ~/projects/<项目名>/training，可用 TRAIN_ROOT 指定（建议放在大容量盘）
  sources/<来源>/                     一批导入的素材，X-AnyLabeling 直接打开这个目录
    *.jpg + *.json                    图像与同名的 X-AnyLabeling 标注（工具默认把标注存在图像旁边）
    source.json                       导入记录：每张图来自哪个文件/视频的哪个时刻、所属采集组、sha256；类别与复核名单（§15）
    <模型>.classes.txt                给 X-AnyLabeling 的预设类别：每个检测模型一份（§5.2）
    <模型>.attributes.json            给 X-AnyLabeling 的形状属性文件：检测模型与它的二级模型的属性（§5.2）
    prelabel.json                     预标注记录：哪些标注文件由哪个模型写入（追溯与统计人工修正量，不决定收录）
  datasets/<id>/<数据集标识>/          准备好的数据集，不可变
    manifest.json                     每个样本的图像 sha256、解读后的标注、所属划分；数据集标识 = 它的摘要
    view/<后端>/                       后端需要的视图（硬链接到 sources，不复制图像）
  runs/<id>/<run>/                    一次训练；完成后 train/ 不再改变
    run.json                          规格摘要、数据集标识、源码版本、后端与版本、起点权重、生效参数、命令、状态
    model.yaml                        训练时规格的副本
    train/                            后端的输出：检查点（weights/best.pt、last.pt，train.checkpoint 选定 run 用哪一个）、曲线与日志
    eval/<数据集标识>/                 该数据集测试划分上的 metrics.json 与后端的图表
    export/                           导出的 ONNX、labels.txt、签名与一致性检查结果
  reviews/<名称>/                     复核集：错误复核与预标注提议的逐项决定，apply 写回来源（§16）
  pretrained/                         下载的预训练权重（后端的其他下载物也在这里），下载一次，所有模型复用
```

来源可以分多次导入；来源可以被多个模型的 `data.sources` 引用（例如一级检测与基于它的二级分类共用同一批标注），用 `train update <模型> source add|remove` 增减。

## 5. 素材进入与标注

### 5.1 导入：`train import <来源> <路径…>`

- **图片**：复制（同一文件系统时硬链接）到 `sources/<来源>/`；按 sha256 去掉完全相同的图片，与已有来源重复的图片报告并跳过，避免同一张图同时出现在训练与测试中。
- **视频**：按 `--every`（默认 1 秒）抽帧；用 64 位差值哈希去掉与上一张保留帧几乎相同的帧（`--dedupe`，默认相差不超过 4 位即视为相同，`-1` 保留全部帧），静止画面不会产生几百张一样的图；`--max-frames` 限制每个视频的帧数。帧命名为 `<视频名>_<毫秒>.jpg`。
- **采集组**：同一视频的帧属于同一组；图片默认以所在子目录为组（`--group-by filename_prefix` 改用文件名前缀，适合按序号命名的连拍）。组决定划分（§6），近似帧不会被拆到训练与测试两边。
- **改组：`train regroup <来源> --map <文件> [--dry-run]`**。导入时只知道视频、目录或文件名前缀；同一地点的多次采集（例如同一路线跑了两圈、往返两个方向都看得到的设施）只有导入之后对齐才知道。它们必须进入同一个划分，否则同一个实物一边训练一边测试，测试指标偏高。映射文件是 JSON 对象 `{图像名: 组名}`，列出的图像的组改为 `map:<组名>`，没有列出的不变；第一次改写时导入的组保留在 `import_group`，每次改写（时间、映射文件与摘要、改变的图像数）记入 `source.json` 的 `regroups`。改组会改变已有样本的划分，与“测试集只增不换”相反，所以是显式的一步：命令对使用这个来源的每个模型报告有多少图像（其中已勾选的）从哪个划分换到哪个划分，`--dry-run` 只报告不写入。应在建立对比基线之前完成；之后改组意味着新旧 run 要在新的数据集上重新评估（`train eval`）。映射由项目按自己的对齐方法生成，框架不关心组名的含义。
- **标注**：图像旁的同名 JSON 随图像导入，`imagePath` 改为来源中的文件名，其余（包括 `checked`）原样保留。
- 写出 `source.json`。导入不改动原始文件，`source.json` 记录来源路径，便于追溯。
- **导入不涉及模型。** 新来源的类别（`source.json` 的 `classes`：来源为哪些类别标注过）为空，`train update <模型> source add <来源>` 把它加入模型的 `data.sources`，同时记下模型的类别、生成标注工具文件（§15.3）。向已有来源继续导入时来源的类别不变，已经使用它的模型的标注工具文件随之刷新。

### 5.2 标注：X-AnyLabeling

在 X-AnyLabeling 中打开 `sources/<来源>/`，先导入 `<模型>.classes.txt` 作为预设类别（模型的类别，后接涂灰的标签 `data.mask.classes`，§6.1）；要标形状属性（二级模型的标签，§12）时载入 `<模型>.attributes.json`：Image Classifier（Ctrl+3）的 MultiTask 中对象选择框旁的上传按钮。两个文件按**检测模型**生成，每个检测模型一对：`data.sources` 中有这个来源的检测模型，以及 `data.sources` 中有它的二级模型的父模型。二级模型没有自己的文件：它的类别是父模型框上的属性值，它声明的属性合在父模型的属性文件中。X-AnyLabeling 同一时间只载入一个属性文件，文件中没有的属性在工具中看不到、可能在保存时被覆盖，所以不按二级模型分文件：载入父模型的一对文件，一次看全全部属性。文件由工具生成、不手写，也没有单独的命令：`train update`、`train import`、`train prelabel` 与 `train prepare`（在读取标注之前，所以 prepare 因标注问题失败时它已是最新）顺带重新生成，输出中给出位置；不再有模型使用的文件随之删除。属性文件的内容：二级模型声明的属性（`data.from_parent.attribute`，多头模型的每个头）出现在它的 `cascade.classes` 上，取值为这个属性的取值加忽略值，只计入 `data.sources` 中有这个来源的二级模型——所以把来源加入二级模型之后，标注之前就有全部取值；标注中已有的、父模型类别框上的属性全部保留；属性按（类别, 属性）区分：不同类别上的同名属性（例如防撞桶与防撞垫上都有的“破损”）各有各的取值，同一类别上的同名属性是同一个属性，在它上面声明这个属性的模型必须给出相同的取值，再并上这个类别的框上出现过的取值，模型没有声明的取值按字符排序，重新生成时顺序不变；模型的每个类别都有一项，没有属性的类别是空项（X-AnyLabeling 4.0.6 要求属性文件列出全部类别）。标注中有模型不接受的取值时给出警告（`prepare` 会拒绝它们）。暂时不成立的规格（例如父类别改名后 `cascade.classes` 还没改写）不使命令失败，只是这次不计入它，并说明原因。标注保存为图像旁的同名 JSON（LabelMe 兼容格式），以 4.0.6 实际保存的文件为准（样例见 `framework/tests/python/data/x-anylabeling-4.0.6/`）：

- 顶层：`imagePath`、`imageWidth`、`imageHeight`、`shapes`、图像级 `flags`、`checked`（工具中的“已检查”状态）；`imageData` 为空（图像不嵌入 JSON，非空时忽略）。
- 每个形状：`label`、`points`、`shape_type`、`difficult`、`attributes`（形状属性，例如 `{"遮挡": "否", "破损": "否"}`），以及读取时忽略的 `group_id`、`description`、`flags`、`kie_linking`。

各任务读取的内容：

| 任务 | 读取 | 说明 |
|---|---|---|
| 检测 | `shape_type: rectangle` | 取 `points` 的外接矩形（4.0.6 写四个角点，也兼容两点写法）；`rotation`（旋转框）留给 OBB 任务 |
| 分割 | `shape_type: polygon` | 实例多边形；SAM 辅助画出的轮廓也是多边形 |
| 分类（整图） | `flags` 中被勾选的类别 | 每张图恰好一个类别 |
| 二级分类 | 一级类别框的 `attributes` 中的指定属性 | 一次标注同时得到一级框与二级标签（§12） |

- **只收 `checked: true` 的图片。** 工具里的“检查通过”是人对这张图的唯一确认：标完一张勾选一张。没有勾选的图片（还没标完、被打断、预标注还没修正）一律不进入，`prepare` 按来源报告未检查的数量，忘了勾选的图片不会悄悄缺席。
- X-AnyLabeling 4.3 起 `checked` 有三种状态：`true`（检查通过，Check Passed）、`false` 或没有（未检查）、`"failed"`（检查不通过，Check Failed，`Ctrl+Alt+J`）。检查不通过的图片不进入数据集，`prepare` 按“check failed”单独计数；修正后在工具中改为通过。`train accept` 不推翻它：点名时拒绝，`--all` 时跳过并报告数量。新增类别时它与检查通过的图片一起记入复核名单，但状态不变（§15.2）。
- 已检查且没有形状的图片是**负样本**（确认画面中没有目标），进入数据集；未检查的空标注可能只是漏标，不能当作背景。没有 JSON 的图片是**未标注**。
- 已检查的图片后来被修改并保存时，`checked: true` 保留（4.0.6 已核实）：视为修改的人确认了修改后的结果，照常收入。所以改动已检查的图片要像新标注一样认真，改到一半就保存的结果也会进入数据集。
- 需要批量确认时（主要是勾选约定之前的旧标注）用 `train accept <来源> [文件…]`：它把指定文件的 `checked` 改为 `true`，并在 `source.json` 中记录哪些文件是批量确认的及时间；这是显式的一步，确认的责任在执行它的人。新增类别后等待复核的图片（§15.2）要另给 `--reason`。
- 来源中有、模型不用的类别（其他模型的类别）在读取时忽略。标签既不在模型的类别中、也不在来源的类别、`data.ignore_classes` 与 `data.mask.classes`（§6.1）中时 `prepare` 报错，并列出文件名，拼写错误不会悄悄变成新类别。
- 任务不使用的形状（例如检测任务中的多边形）报告为警告并忽略，不报错：同一来源可能同时服务于检测与分割。
- 形状属性随样本记入 manifest：它是二级模型的标签来源（§12），也可以定义评估分片（例如只看“遮挡=是”的目标，§7）。
- `difficult` 记入 manifest；训练照常使用，评估时可以按它分片。

读取器的测试使用真实保存的样例文件；升级 X-AnyLabeling 版本时补充该版本的样例。

**规范格式：`train normalize <来源> [--dry-run]`。** 来源中的标注可能来自不同版本的 X-AnyLabeling 或其他工具（2.5.4 只写矩形的两个点，4.3 多出顶层字段，预标注脚本写入自己的记录与属性置信度）。这个命令把来源的全部标注改写成 4.0.6 的字段与顺序：顶层 `version`、`flags`、`checked`、`shapes`、`imagePath`、`imageData`（清空）、`imageHeight`、`imageWidth`、`description`；形状 `label`、`score`、`points`、`group_id`、`description`、`difficult`、`shape_type`、`flags`、`attributes`、`kie_linking`，矩形的点改为四个角点。其他字段去掉，缺的补默认值；`score`（预标注模型给这个框的置信度）有就保留，用来知道框是怎么来的。只改写法：改写前后读到的类别、框、属性、`difficult` 与勾选状态必须相同，否则这个文件不写并报错；`--dry-run` 同样做这项核对，统计与实际改写一致。已经规范的文件不动（不改修改时间）。

### 5.3 第一版模型：还没有任何发布

没有可用于预标注的自有模型时：

1. 先手工标注一小批，覆盖各类别与主要场景（经验上每类至少几十个实例）。X-AnyLabeling 内置的通用模型可以在工具里直接辅助：按类别名做文字提示的开放词汇检测（如 YOLO-World、Grounding DINO），用 SAM 点选生成框或多边形。它们在工具内运行，不经过本框架。
2. `train run` 不要求模型已经发布：训练出 v0 后，用 `train prelabel --run <run>` 预标注下一批，修正、再训练。这样每一轮人只修正而不重画，直到指标满意才发布。
3. 首次 `publish` 没有可对照的旧模型：只检查 `evaluate.gate.min`。`min` 为空时 `publish` 要求显式的 `--accept-metrics`，避免第一版在没有任何门槛的情况下发布。

`train init <id> --task <任务>` 生成该任务的 `model.yaml` 骨架（含后端默认的训练配方），填好类别后即可导入素材。

### 5.4 预标注：`train prelabel <id> --source <来源> [--run <run>]`

- 默认用 `release.json` 中的当前模型：按记录的 run 在训练根目录中找到权重，并核对 sha256（权重不在这台训练机上时报错，改用 `--run`）。`--run` 改用某次完成的训练（包括未发布的）。所用模型的类别都要在当前规格中（按名称），写出它认识的类别：新增类别之后，当前发布的模型仍可预标注旧类别。在训练镜像中用后端原生推理，置信度阈值 `--conf`（默认 0.25），输入尺寸沿用该 run 的参数，设备按 `--device`、`TRAIN_DEVICE`、run 的设备依次取第一个（§7）。NMS 不区分类别：一个目标只写一个框，相邻候选判成不同类别时只保留得分最高的那个。
- 只给**还没有 JSON** 的图片写标注，永不覆盖已有标注：推理期间人在工具中保存了某张图时，跳过这张。写入的 JSON 与 X-AnyLabeling 4.0.6 保存的字段与键顺序相同，打开即可修正；预测为空的图片也写出空标注，表示模型认为画面中没有目标。每个框的 `score` 是模型给它的置信度，X-AnyLabeling 中显示，帮助判断是否采信：`normalize`、复核目录的副本与写回都保留它；复核集中采用模型的候选框（多检、漏检、改类改框）时写入那个候选的置信度，人画的框与外部复核者建议的框（§16.7）没有 `score`；写回时类别或框被人或建议改动过的框去掉原来的 `score`（那是模型对原来的类别与框的置信度），只改属性、标记难例时保留。
- 写入的标注一律 `checked: false`：人在工具中修正（预测正确时直接）勾选后才进入数据集，与人工标注同一条规则（§5.2），不需要另外的确认机制。
- 写入的文件与所用模型（发布或 run、权重 sha256、阈值）记入 `prelabel.json`，用于追溯；它不影响收录。中断后再次运行只处理剩下没有 JSON 的图片。
- `train prepare` 对引用的来源报告每批预标注的修正量：已检查的图片中，预测框保留（同类别且 IoU ≥ 0.5，允许微调位置）、删除（或改了类别）与人补充的框各有多少，衡量模型在新数据上的表现。
- **二级模型**（`cascade`）的标签是父类别框上的属性，它的预标注只填框上**没有取值**（缺少或为空）的属性（多头模型逐个头：框上缺哪些头的属性就填哪些，所用模型不认识的头不填；已勾选图片上每个（框, 头）是一项提议）：父类别框不小于 `data.from_parent.min_size` 的，按部署方式裁剪推理，最高类别的概率不低于 `--conf` 时填上，否则留空由人填；框与人给过的取值（包括 `data.ignore_classes` 中的“未知”）不动。每个模型的预标注只做自己的事：检测模型写框，二级模型填属性，各自可以用 `--run` 选择版本、重新运行。按图片是否勾选分两种写法：
  - **未勾选的图片直接写入来源。** 还没有人确认，与检测模型的预标注同一条规则。新素材的流程是先 `train prelabel <父模型>` 写出框，再 `train prelabel <二级模型>` 填属性，然后在 X-AnyLabeling 中一遍核对框与属性；父模型的预标注在输出中提示这一步。还没有标注的图片不处理（先预标注或标注父模型的框）。选中时记下标注的 sha256，写入前比对，人在工具中保存过的图片跳过；写入的图片数与所用模型记入 `prelabel.json` 的 `attribute_batches`。
  - **已勾选的图片不写来源，建立复核集** `reviews/<id>-prelabel-<来源>/`（§16.5）：例如二级模型新加入一个早已标注的来源，或 `train update <二级模型> add --from` 清空了一些取值（§15.3）。每个提议是一项：在查看器中对照框与提议的取值逐项采用、修改或保留为空，然后 `train review apply <名称>`，只写回有决定的项。写回之前 `train prepare` 提醒有未应用的决定，同名复核集有未写回的决定时不会被重新预标注替换。
  - `--conf` 的默认值 0.25 低于二分类最高类别的下限 0.5，即全部填上；提高它（例如 0.8）让没把握的框留空。`--class` 不适用于二级模型。

## 6. 准备数据集：`train prepare <id>`

1. 检查类别依赖（§15.1）：模型的类别必须都在每个来源的类别中。`train run` 训练之前就做这一步。
2. 读取 `model.yaml` 的 `data.sources`，按任务解读每个来源中已检查的标注（§5.2），检查框是否越界、多边形是否有效、图像能否解码。
3. **划分按采集组的哈希决定**：组标识与 `data.split.seed` 的摘要落在哪个区间，就进入训练、验证或测试，与其他样本无关。加入新来源时，已有的组划分不变（`train regroup` 显式改组时例外，§5.1）；测试集只会增加新的组，旧模型从未训练过的测试样本一直留在测试集中，`publish` 的退化比较才有意义。代价是各类别在划分间的比例只能近似，`prepare` 报告每个划分的各类别实例数，测试集中缺少的类别给出警告（它的指标无法评估）。
4. 写出 `manifest.json` 与后端视图，以 manifest 的摘要作为数据集标识。素材、标注与划分参数都不变时标识不变，直接复用已有数据集。
5. 报告：收入与跳过的样本（未标注、未检查、未知类别），不收入的框按原因（含涂灰的框，§6.1），各划分的样本、组与实例数。

### 6.1 涂灰：`data.mask`（检测）

不标的目标会被当成背景：`data.ignore_classes` 的框（例如“待定”）只是被丢掉，模型从这块画面学到“这里没有东西”。
画面中确实有目标、只是不该学或学不到时（太小、被画面边缘截去大半、看不清是不是关注类别），这是错误的负样本。
`data.mask` 列出这类框，`prepare` 把它们在视图中涂成 letterbox 的填充色（114 灰），既不当目标也不当背景：

```yaml
data:
  ignore_classes: []
  mask:
    classes: [忽略, 待定]   # 这些标签的框涂灰；不能是模型的类别，也不能同时在 ignore_classes 中
    min_size: 32           # 模型类别的框短边小于它（来源图像的像素）时同样涂灰，不收入
    edge: 3                # 模型类别的框离图像边缘不超过它（像素）时涂灰：被画面截断的目标
```

- 各项都可省略。`min_size` 按来源图像的像素计算，与网络输入尺寸无关：输入 640、来源 1920 宽时 32px 的框在网络中约 11px。
- `edge` 针对被画面边缘截断的目标：只看到一部分，类别常常认不准，截去多少也难以判断；业务通常也不用贴边的检测结果
  （例如只从离边缘有一定距离的帧中选上报帧）。涂灰后标注者照常标可见部分，不必判断截了多少。只涂贴着边缘的框：
  离边缘有一段距离的框是完整的目标，照常作为正样本。
  按尺寸涂灰时标注保持原样（仍是原类别），改门槛不需要改标注。
- 涂灰的框记入 manifest 样本的 `masked`（像素坐标），所以改变涂灰的范围会得到新的数据集标识；没有涂灰框的样本不写这一项，
  不用 `data.mask` 或没有可涂的框时数据集标识不变。
- 有涂灰框的图像在视图中写一份副本（不再是硬链接）：JPEG 沿用来源的量化表与色度抽样重新编码，其余格式原样保存，
  EXIF（含方向）与 ICC 随之写入，后端按 EXIF 旋转时副本与硬链接的原图一致。
  涂灰不覆盖收入的目标框：两者重叠时目标框内保持原样。训练、验证与测试评估都看不到这些区域；
  错误复核（§16.1）推理的是来源原图，落在涂灰框上的预测不算多检。
- `data.mask.classes` 的标签写进了共用来源的标注：共用这个来源的其他模型（另一个检测模型、二级模型）读取时忽略它们，
  不当作未知类别；涂灰只按各模型自己的 `data.mask` 进行。
- 涂灰只在训练数据中：现场的画面照常推理，太小或截断的目标被检出与否都由业务规则处理。
  涂灰块本身不会出现在现场画面中，模型从它学不到会影响现场的东西；涂灰面积大的图片会减少有效的背景。
- 只有检测支持：二级分类的样本是框的裁剪，没有背景（写了是规格错误）。`train update <id> add` 不接受 `data.mask.classes` 中的名字。

## 7. 训练与评估

`train run <id> [--dataset <标识>] [--option 键=值 …]`：

- 先做 `train prepare`（§6）并打印它的报告，准备失败时不训练。数据集按内容命名，标注没变时复用同一个，所以每次训练前准备只花读取标注的时间；勾选了新图片之后也不会忘了重新准备、悄悄用旧的数据集训练。`--dataset` 指定一个已准备的数据集，不再准备（例如在旧数据集上对比参数）。

- 在训练镜像中调用 `train.backend` 指定的后端，`train.options` 原样透传；没有给出 `imgsz` 时按 `input` 的尺寸训练。数据集、输出位置与续训由工具决定，写在 `options` 中（`data`、`project`、`name`、`resume` 等）是规格错误。
- `train.weights` 是起点：预训练权重的文件名（在 `pretrained/` 中查找，没有时由后端下载），`run:<run>`（某次完成的 run 的权重，在已有模型上用新数据继续训练），或绝对路径。起点的 sha256 记入 `run.json`。
- `train.checkpoint` 选择训练后作为 run 权重的检查点：`best`（默认，验证划分上 fitness 最高的一轮）或 `last`（最后一轮）。评估、`eval --errors`、预标注、发布与 `run:<run>` 起点都用选定的检查点，它的 sha256 记入 `run.json` 的 `weights.best_sha256`（字段名沿用），`weights.checkpoint` 记录选择；没有这一项的旧 run 是 `best`。检测的 fitness 是全部类别的平均 mAP，样本很少的类别在轮次间波动大，会让 `best` 选中偏早、主要类别还没收敛的一轮（学习率仍高、mosaic 未关闭）；这时用 `last` 并让训练训满 `epochs`：Ultralytics 后端把 `patience` 设为 0，torchvision 后端的 `patience` 至少为 1，设成不小于 `epochs`。
- `--option` 只覆盖这一次 run 的参数，例如试跑 `--option epochs=3`、选卡 `--option device=1`（多卡 `device=0,1`）；覆盖值单独记入 `run.json`，长期有效的参数写进 `model.yaml`。
- 类别不均衡（分类）：`train.class_weights`（多头模型写在每个头上：`heads[].class_weights`）给交叉熵损失按类别加权，少数类的错分代价更高。取 `balanced` 时，有训练样本的类别按 `总数 / (有样本的类别数 × 该类样本数)` 加权，零样本类别权重取 1。也可写成 `{类别: 权重}`（没写的类别为 1）。生效的权重按类别号记入 `run.json` 的 `class_weights`，训练开始时打印。加权提高少数类的 recall、通常降低它的 precision；最佳检查点按宏平均 recall 选择。检测模型不接受这一项。不做过采样：训练时的随机增强下，加权与重复样本的效果相当，而加权不改变数据集与视图。
- 设备属于训练机而不是模型或 run：`model.yaml` 不写 `device`，在训练机上设置环境变量 `TRAIN_DEVICE`（例如 `export TRAIN_DEVICE=1`，多卡 `0,1`，由 `scripts/train.sh` 传入容器）。训练时 `--option device=…`、`model.yaml`、`TRAIN_DEVICE` 依次取第一个，生效的值记入 `run.json`；`--resume` 沿用 run 原来的设备。评估、`--errors`、预标注与发布门槛的评估按 `--device`、`TRAIN_DEVICE`、run 训练时的设备依次取第一个（多卡取第一张）：训练时用的卡之后可能被别的任务占用，不必每条命令都写 `--device`。
- run 标识为 `<UTC 时间>-<短摘要>`（摘要来自规格、数据集与覆盖参数）；`run.json` 记录 `model.yaml` 的摘要与副本、数据集标识、类别、源码版本（与打包相同的 `-dirty` 规则）、后端与依赖版本、生效参数、命令与状态（`running`、`completed`、`failed`、`interrupted`）。
- `--dataset` 指定的数据集必须按当前规格的类别准备。验证划分为空时拒绝训练。
- 中断（Ctrl-C）或失败的 run 保留记录与最近检查点，`train run <id> --resume <run>` 沿用原来的数据集与参数继续。
- 训练结束后在测试划分上评估（测试划分为空时只给出警告），写入 `eval/<数据集标识>/metrics.json`：指标由任务决定（检测：`map50_95`、`map50`、`precision`、`recall` 及每类的同名指标与测试实例数；分类：top-1、每类精确率与召回率；分割：框与掩码的 mAP）。测试划分中没有实例的类别不给指标，单独列出。`evaluate.gate` 只能引用任务定义的指标名，写错时在训练前报告。

`train eval <id> <run> [--dataset <标识>] [--device <设备>]` 单独重新评估，例如数据集更新后在新的测试划分上比较新旧 run；每个数据集的结果分别保存，摘要记入 `run.json` 的 `evaluations`。

`train eval <id> <run> --errors [--split test|val|train …]`（检测与二级分类）列出这些划分中模型与标注不一致的框，按模型的反对程度排序，并建立复核集：人在查看器中逐项对照标注与预测，保留、采用预测或修改（含框的几何），`train review apply <名称>` 写回来源。见 §16。

分片评估：`evaluate.slices: [source]` 时，测试划分有两个以上来源就逐个来源另做一次评估（每个来源写一份只含它的测试图片的视图，评估后删除），结果记入 `metrics.json` 的 `slices` 并按来源打印总体指标：新的一批素材作为新来源导入后，可以单独看模型在它上面的表现。分片不参与门槛。按形状属性（例如“遮挡=是”的目标）或按 `difficult` 的分片尚未实现：它们是目标级的子集，需要在评估时忽略其余目标。

## 8. 导出与发布：`train publish <id> <run> [--dataset <标识>] [--accept-metrics] [--device <设备>]`

不给 `<run>` 时只列出可以发布的 run，不发布任何东西：完成的 run 按完成时间从新到旧，带各自在数据集（默认最近一次准备的，`prepare` 或 `run`）测试划分上的指标与训练条件中和现在不同的部分（`--option` 覆盖参数；run 保存的 `model.yaml` 副本中 `input`、`train` 段与现在不同的键，给出 run 当时的取值；训练用的数据集不是所列数据集时给出它的标识），并标出当前发布所用的 run；还没有在该数据集上评估的 run 指标为 `-`（`train eval` 补上），中断或失败的 run 单独列出。不默认发布最近的 run：最近的往往是 `--option epochs=3` 之类的试跑，而首次发布时门槛可能只有 `--accept-metrics`，选哪个 run 是人的判断。

顺序不可调换：

1. **门槛**（在数据集的测试划分上，默认最近一次准备的，`prepare` 或 `run`）：`evaluate.gate.min` 中的每项指标达到下限（按任务定义的比较方向）；`regression` 把 `release.json` 中的当前模型在同一测试划分上评估，新模型的指定指标下降不超过 `max_drop`。run 在该数据集上已有评估结果时直接使用（权重与数据集都不可变），`--device` 只用于需要新做的评估。
   - 没有当前模型（首次发布，§5.3）时跳过退化比较；此时 `min` 为空就没有任何门槛，要求显式的 `--accept-metrics`。
   - **多头模型**（§12.1）：不带前缀的指标（`recall`）对每个头分别检查，`<属性>.<指标>`（例如 `遮挡.recall`）只检查这个头；测试划分中没有某个头的取值时，它的下限不通过，退化比较跳过它。退化比较要求当前发布的头与规格相同（属性、取值与顺序），不同时与“当前模型无法重新评估”一样要求 `--accept-metrics`。
   - **测试实例少时按一个实例的影响放宽。** 一个测试实例能使指标变化多少由任务给出：各类平均的指标（检测的全部指标、二级分类的 `recall` 与 `precision`）是 1/(有测试实例的类别数 × 最稀有类别的实例数)，二级分类的 `accuracy` 是 1/裁剪总数。小于它的下降不是退化的证据（只是这一个实例），门槛允许 max(`max_drop`, 它)，在输出与 `release.json` 的 `resolution`、`allowed` 中写明是哪个类别、多少实例。例如测试划分中“遮挡=是”只有 22 个时，一个裁剪使宏平均 recall 变化 0.0227，0.01 的 `max_drop` 无从判断；要更严的门槛，就给测试划分增加这个类别的实例。
   - 当前模型无法重新评估（它的 run 不在这台训练机上、权重的 sha256 不符、类别已改变）时同样要求 `--accept-metrics`，而不是悄悄跳过比较。
   - `--accept-metrics` 只放行“没有可对照的东西”，未达到下限或退化超限时总是拒绝。门槛的结果（含是否靠 `--accept-metrics` 放行）写进 `release.json`。
2. **导出**：后端按 `export`（`format: onnx`、`opset`、`batch`、`dynamic`、`simplify`，`model.yaml` 加载时校验）以 `input` 的尺寸在 CPU 上导出 ONNX，并在输出端追加到 `output_layout` 的转换；输入与输出名固定为 `input`、`output`；去掉导出时间与含本机路径的描述，同一份权重总是导出同一个文件。导出的 ONNX 与当前发布相同时拒绝发布：新的发布标识只会让目标机为同一个模型重建 engine。生成任务要求格式的 `labels.txt`。导出物在 `runs/<id>/<run>/export/`，每次发布重新生成。
   - Ultralytics 检测头的原始输出是 `[batch, 4 + 类别数, 候选数]`（中心点、宽高与各类别分数）；追加的节点转置为每行一个候选，换算为左上右下，取最高分数与其类别号，得到 `xyxy-confidence-class_id` 的 `[batch, 候选数, 6]`。原生推理用同一组运算得到同一布局，两边可以逐行比较。
3. **验证**：读取 ONNX 签名，按打包时同一套规则对照 `input` 与 `output_layout`；在 CPU 上用 onnxruntime 与后端原生推理（PyTorch）对同一批测试样本（按 sha256 取前 16 张，letterbox 到输入尺寸）的输出逐行比较：置信度不低于 0.05 的候选，框坐标差不超过 0.5 像素、置信度差不超过 0.001，置信度不低于 0.25 的候选类别号相同，输出全部有限。阈值与结果写进 `export/export.json` 与 `release.json`，不一致即失败。比较的是导出本身；现场的 TensorRT engine（FP16）与预处理只能在目标机验证。
4. **写入**：发布标识为 `<UTC 时间>-<ONNX 摘要>`。先在暂存目录组装完整的新模型目录：`artifacts/` 只含本次的 `model.onnx` 与 `labels.txt`；`release.json` 记录发布标识、run（数据集、源码版本、后端版本、权重 sha256）、训练所用数据集的按来源统计（见下）、评估所用数据集、总体与每类指标、门槛结果、部署阈值的扫描（分类，§12）、ONNX 签名、一致性结果与产物 sha256；各 nvinfer 配置的 `model-engine-file` 改为 `/data/engines/<id>/<发布>/<文件>`（还没有发布段时插入一段，已有的替换当前发布那一段，看不出哪一段是发布标识时报错）。组装结果通过打包时的模型校验（§10）后，才把变化的文件逐个原子替换进 `models/<id>/`，`release.json` 最后写入；校验失败时模型目录不变。新旧 engine 路径不同，目标机上新旧 engine 并存，回滚不需要重建。
5. 提交由人完成：审阅 `release.json` 中的指标与差异后提交。

按来源统计（`training_data`）：每个来源收入的图片数与其中的负样本数、每类实例数从 run 所用数据集的 manifest 计算，结果确定；按原因分开的跳过数（未标注、未检查、待复核 <类别>，§15.2）与尚未完成的复核名单（类别、时间、已重新勾选数/总数，文件列表在 `source.json`）是发布时来源的状态，说明这次发布时还有哪些素材没有进入。跳过数不进 manifest：否则勾选一张未检查的图片就会得到新的数据集标识，发布前要重新评估。它随模型目录发布，两次发布之间的数据变化（例如新增一个来源、某个类别的实例从 0 增加到上千）在审阅 `release.json` 的差异时直接可见。

nvinfer 配置是人工维护的运行参数，引用 `artifacts/model.onnx` 与 `artifacts/labels.txt`。首次发布前可以先写好（暂存目录中的校验连同新的 `release.json` 一起检查它）；还没有配置时发布照常进行并提示补写。之后发布只改动其中的 engine 路径。engine 路径的预检在评估与导出之前，路径写得无法识别时不会白等。

`release.json` 不保存权重本身，只记录权重的 sha256 与 run 标识：权重留在训练根目录，用于续训、预标注、退化比较与复现。删除一个已发布的 run 之后，下一次发布无法与它比较，只能 `--accept-metrics`。

## 9. 训练机与镜像

- 训练镜像（`framework/docker/train.Dockerfile`）基于 PyTorch 官方 CUDA 镜像加训练后端与 onnx/onnxruntime，版本固定，只在 x86 GPU 训练机运行。镜像只提供运行环境，训练工具（`framework/training/`）不复制进镜像：依赖（含间接依赖）全部固定在 `framework/docker/train-requirements.txt`；`scripts/train.sh` 以 Dockerfile 与依赖文件的摘要作为 tag，缺少时自动构建；以当前用户运行，挂载仓库（可写）、训练根目录（可写）与当前目录（只读），参数中含 `/` 的已有路径按真实路径只读挂载。
- Ultralytics 以 AGPL-3.0 发布：它只存在于训练镜像中，不进入 base、apps 或发布包；导出的 ONNX 是否受其许可约束，商用前需要单独确认。
- 不依赖 GPU 的部分（标注读取、去重、划分、manifest、规格与发布记录）是纯 Python，在 builder 的 CTest 中测试；训练、导出与一致性验证只在训练机上验证。

## 10. 打包与安装

- `scripts/build-release.sh` 在渲染之后、检查镜像之前执行模型校验（也可单独运行 `framework/deploy/dsf-deploy.py check-models`）。已实现的检查：规格完整；规格的类别、输入、输出布局与发布记录一致；产物与 sha256 一致且没有未发布的文件；`labels.txt` 与类别一致；导出签名符合输入尺寸与已知输出布局；nvinfer 配置引用的 ONNX 与标签是已发布产物，`model-engine-file` 在 `/data/engines/<id>/` 下，`num-detected-classes` 等于类别数，固定 batch 导出时 `batch-size` 与之相等。
- 服务的类别依赖（§15.1）：`services/<服务>/models.lock.json` 记录的各模型类别必须与模型的 `release.json` 相同，不同时打印差异（`dsf-deploy.py lock-models <服务> [<模型>…]` 看过差异后重写；服务不再使用某个模型、或模型已退役删除时用 `--remove <模型>` 删去它的记录，全部删去时记录文件随之删除）；没有这个文件的服务不检查。发布包不带 `services/`，这项只在开发机打包时检查。
- 二级模型（§12）另外检查：`softmax` 输出为 `[batch, 类别数]`；`labels.txt` 为一行、以 `;` 分隔；多头模型（§12.1）输出层的个数等于头数、依次为 `[batch, 该头取值数]`，`labels.txt` 每个头一行，发布记录的 `heads` 与规格相同，nvinfer 配置不写 `num-detected-classes`；nvinfer 配置的 `network-type=1`、`process-mode=2`，`operate-on-gie-id` 与 `operate-on-class-ids` 与一级模型的配置和发布对得上。
- 模型随发布包进入安装目录的 `models/`；`model-engine-builder` 在目标 GPU 上构建 engine，Jetson 与服务器各自构建，engine 不进包。

## 11. 任务扩展

任务适配器决定一个任务从标注到部署的每一步；新增任务只加适配器与对应的解析插件，不改流程：

| 任务 | 标注 | 后端视图（Ultralytics） | 指标 | nvinfer | 输出与解析 | 状态 |
|---|---|---|---|---|---|---|
| detect | 矩形框 | YOLO 检测格式 | mAP | `network-type=0` | `xyxy-confidence-class_id`，`plugins/yolo-parser` | 首先实现 |
| classify | 父类别框上的属性（二级，§12）；多头时每个头一个属性（§12.1） | 按类别分目录的裁剪；多头（torchvision 后端）为裁剪加各头取值的 `labels.json` | accuracy、宏平均与每类 P/R（多头按头） | `network-type=1` | `softmax`（导出时追加），每个头一个输出层，nvinfer 内置分类解析；`labels.txt` 每个输出层一行、以 `;` 分隔 | 二级与多头二级已实现；整图分类预留 |
| segment | 多边形 | YOLO 分割格式 | 框与掩码 mAP | `network-type=3` | 实例掩码，需要配套解析插件 | 预留 |
| obb、pose 等 | 旋转框、关键点 | 后端对应格式 | 后端对应指标 | 视解析插件 | 视解析插件 | 不在计划内 |

适配器接口（`framework/training` 中，任务与后端各一组）：

- 任务：从一份标注解读出样本（并报告不认识的形状与类别）；写出后端视图；指标的名称与比较方向；导出时追加的输出转换；`labels.txt` 的格式；发布时与打包时的契约检查。
- 后端：训练、评估、原生推理（预标注与一致性验证用）、导出 ONNX；声明支持的任务。

还没有实现的任务在 `train init` 与 `model.yaml` 校验时明确报告“任务尚未支持”，而不是走到训练才失败。

## 12. 一级与二级模型

二级模型作用于一级模型检测到的目标（例如在“标志牌”框内再分类是否遮挡），在 `model.yaml` 中声明（`train init <id> --task classify --class <值>… --parent <父模型> --parent-class <父类别>… --attribute <属性>` 生成骨架）：

```yaml
task: classify
classes: [否, 是]                         # 属性的取值，顺序即类别号
cascade:
  parent: road-assets                   # 一级（检测）模型的 id
  classes: [标志牌(绿底矩形), 标志牌(圆牌)]  # 父模型中触发本模型的类别，按名称写
input: {width: 128, height: 128}        # 正方形
output_layout: softmax
data:
  sources: [road-assets]                # 通常与父模型相同
  ignore_classes: [未知]                 # 不收入的属性值
  from_parent:
    attribute: 遮挡                      # 训练样本 = 父类别框的裁剪，类别 = 框上该属性的值
    min_size: 16                        # 短边小于它的框不收入（现场同样太小，无法可靠分类）
```

- **数据**：二级模型复用父模型的来源，用 `train update <二级模型> source add <来源>` 加入（来源必须已为它的 `cascade.classes` 标注，即先加入父模型）；它的属性随之出现在父模型的属性文件中（§5.2）。X-AnyLabeling 的形状属性让一次标注同时得到一级框与二级标签；`prepare` 从父类别框裁剪出样本，划分沿用这些框所在图片的采集组，两级模型的测试集来自同一批图片。没有该属性的框、属性值在 `ignore_classes` 中的框、小于 `min_size` 的框不收入，在报告中按原因计数；其他属性值是错误。父模型涂灰（`data.mask.classes`）与丢弃（`data.ignore_classes`）的标签（例如“忽略”“待定”）不是父类别，裁剪不会来自它们，读取时忽略。类别依赖（§15.1）检查的是来源中有 `cascade.classes`。训练划分中缺少某个类别时默认报错。单属性模型可在 `data.allow_unseen` 中列出允许缺少的取值（默认 `[]`），用法与 §12.1 的头字段相同。
- **裁剪与现场一致**：二级 nvinfer（`process-mode=2`）把检测框原样缩放到网络输入，不保持宽高比、不外扩。训练样本按同样的方式生成（拉伸到 `input`，写成 PNG），所以不提供外扩（`padding`）；nvinfer 配置用 `maintain-aspect-ratio=0`，`input-object-min-width/height` 与 `min_size` 一致。后端评估时的“缩放 + 中心裁剪”对正方形样本不起作用。
- **评估**：在真实框的裁剪上评估二级模型本身。类别常常极不均衡（“遮挡=是”只占百分之几），全猜多数类也有很高的 accuracy，所以指标是 accuracy、各类 recall 的平均（`recall`）与各类 precision 的平均（`precision`），每类给出 recall 与 precision，骨架的退化门槛比较 `recall`。训练时也按验证划分上的 `recall` 选择 `best.pt` 并判断早停（Ultralytics 默认按 top-1/top-5 的平均，二分类时就是 accuracy，会保留少数类召回差的检查点、过早停止），`results.csv` 中为 `metrics/recall_mean`。端到端评估（一级检测框 → 二级分类）以后按需要增加。
- **阈值**：nvinfer 只在最高类别的 softmax 概率严格大于 `classifier-threshold` 时给目标分类结果（`parseAttributesFromSoftmaxLayers`），否则目标没有结果，而后端的评估只看最高类别。所以评估另在测试划分的每个裁剪上做原生推理，从 1/类别数（二分类为 0.5）到 0.95 每隔 0.05 扫描阈值：每行给出得到类别的裁剪比例（labeled）、宏平均 recall 与 precision、每类 recall/precision（没有得到类别的裁剪对 recall 算未召回，不计入 precision；该类一个也没有得到时 precision 为 `-`）。扫描写入 `metrics.json` 的 `thresholds` 并打印；与 nvinfer 相同，概率严格大于阈值才得到类别，所以最低一行（1/类别数）只比不设阈值少了恰好等于它的裁剪，和总体指标几乎一致。发布把扫描记入 `release.json`，并对每个 nvinfer 配置报告其 `classifier-threshold` 那一行（不在扫描的步长上时提示查看 `release.json`）。阈值由人按这张表在 nvinfer 配置中调整：提高阈值换来少数类更高的 precision、更低的 recall 与更多没有结果的目标。早于扫描的评估结果在发布时重新评估一次。
- **导出**：Ultralytics 的分类头输出 logits（softmax 只在它的 Python 预测器中做），而 nvinfer 内置的分类解析把输出当作概率与 `classifier-threshold` 比较，所以导出时追加 Softmax，输出为 `[batch, 类别数]`。一致性验证在测试划分的裁剪上比较概率。
- **部署契约**：二级模型的 nvinfer 配置使用 `network-type=1`、`process-mode=2`，`operate-on-gie-id` 等于父模型配置的 `gie-unique-id`，`operate-on-class-ids` 由 `cascade.classes` 按父模型发布的 `classes` 换算出类别号。打包与发布时校验：父模型重新发布并改变了类别号时，二级模型的配置在打包前失败，而不是在现场作用于错误的类别。
- 应用配置的 `inference` 链按顺序串接一级与二级模型（已支持），二级结果在检测消息对象的 `classes[]` 中。
- **预标注**：`train prelabel <二级模型>` 填框上缺少的属性取值：未勾选的图片（通常是父模型刚预标注的）直接写入，人一次核对框与属性；已勾选的图片建立复核集，人核对后写回（§5.4）。
- **父类别改名与合并**：`train update <父模型> rename` 与 `retire --into` 同时改写触发它的二级模型的 `cascade.classes`（只改那一项，注释与其他字段不变）；只 `retire` 时拒绝，先由人调整二级模型。父模型重新发布后类别号可能变化，二级模型 nvinfer 配置中的 `operate-on-class-ids` 由人对照，打包时的级联校验发现不符。
- **修改二级模型的类别**：`train update <二级模型> add|rename|retire` 改的是属性值，改写来源中框上的取值，来源的类别不变（§15.3）。
- **尚未实现**：整图分类。

### 12.1 多头二级分类

一个二级模型可以声明多个属性，每个属性是一个**头**：一次推理同时给出遮挡、脏污、破损、歪斜等属性，而不是每个属性一个模型；某个属性为“未知”的框只屏蔽这个头，仍然训练其他头。`train init <id> --task classify --parent <父模型> --parent-class <父类别>… --head <属性>=<取值>,<取值>… [--head …] [--ignore-class 未知]` 生成骨架：

```yaml
task: classify
cascade:
  parent: road-assets
  classes: [防撞桶]                  # 一个资产族的父类别：每个头都适用于它们
heads:                              # 顺序即导出的输出层与 labels.txt 的行序
  - attribute: 破损
    classes: [否, 是]               # 顺序即取值号
    ignore_classes: [未知]          # 只屏蔽这个头
    class_weights: balanced         # 可选，同 train.class_weights
  - attribute: 数量
    classes: [一个, 两个, 三个, 其它]
    ignore_classes: [未知]
    allow_unseen: [两个, 其它]      # 训练划分可以缺少这些取值
input: {width: 128, height: 128}
output_layout: softmax              # 每个头一个 softmax 输出层
data:
  sources: [road-assets]
  from_parent: {min_size: 16}       # 没有 attribute
train:
  backend: torchvision
  weights: resnet18-f37072fd.pth
evaluate:
  gate:
    min: {破损.recall: 0.6}          # <属性>.<指标> 只检查这个头
    regression: {metric: recall, max_drop: 0.01}   # 不带前缀：每个头分别检查
```

- **写法**：有 `heads` 时不写顶层 `classes`、`data.from_parent.attribute`、`data.ignore_classes`、`data.allow_unseen` 与 `train.class_weights`（写了是规格错误）。属性名不能含 `.` 与 `=`（它们分隔头的指标名与展开的类别名）。增删、调换头或改取值顺序是不兼容的变更，要重新训练发布（打包校验对照发布记录的 `heads`）。
- **一个模型对应一个资产族**：nvinfer 内置的分类解析对每个目标输出**全部**输出层，所以一个模型的每个头都应适用于它的全部 `cascade.classes`。把几个族的头放进一个模型，标志牌目标也会得到“数量”的结果，只能用自定义解析插件或让每个消费者过滤；按族分开时每个族一个小 engine，每个目标只经过本族的 engine，总计算量相当。代价是族之间不共享骨干（样本很少的族只靠预训练权重与本族数据）。
- **样本与屏蔽**：样本仍是父类别框的裁剪（拉伸到 `input`、不外扩）。每个头取框上它的属性：取值缺失或在这个头的 `ignore_classes` 中时这个头被屏蔽（取值号记为空），其他头照常训练；全部头都被屏蔽的框不收入；取值既不是这个头的取值也不在忽略值中是错误。manifest 的对象是 `{values, box, parent, difficult}`，清单另记各头的属性、取值与忽略值（类别权重不进入数据集）。单属性和多头都只在 `allow_unseen` 非空时把它写入清单，沿用默认值的规格可以复用已有数据集。
- 每个头可用 **`allow_unseen`** 列出样本极少、暂时不追求召回、以避免误报为目标的取值。列表默认 `[]`，每项必须属于该头的 `classes`，各项互异，且不能出现在 `ignore_classes` 中。标为忽略值的框跳过该头的训练；列入 `allow_unseen` 的取值保留输出，有样本时照常训练，缺少训练样本时逐值告警。实际误报仍需用混淆矩阵和回放核对。
- **展开的类别名**：多头模型的“类别”是按头展开的“属性=取值”（例如 `破损=是`）：`prepare` 的报告按它给出每个划分的计数（每个头只计有取值的裁剪），屏蔽按头与原因计数，测试划分缺少的取值给出警告，训练划分缺少且未列入该头 `allow_unseen` 的取值报错；数据集、run 与发布记录用它判断类别是否相同；服务的 `models.lock.json` 也按它锁定（§15.1）。
- **后端**：`torchvision`，ImageNet 预训练骨干（`resnet18/34/50`、`mobilenet_v3_large/small`、`efficientnet_b0`、`convnext_tiny`、`regnet_y_800mf`）加 dropout 与每个头一个线性层。Ultralytics 的分类是单标签（按类别分目录的数据集、一个分类头、一个 softmax），多头需要的数据集、头、损失、验证与导出都要替换，等于重写且依赖它的内部结构，所以不在它上面扩展。`train.weights` 是 `pretrained/` 中 torchvision 的权重文件名（文件名含 torch.hub 校验的哈希前缀），不在时从 torchvision 的固定地址下载并校验；也可以是 `run:<run>`（骨干与属性、取值都相同的头继承）。`train.options` 只接受后端认识的参数：`epochs`、`batch`、`patience`、`lr`、`weight_decay`、`dropout`、`workers`、`seed`、`amp`、增强 `scale`（随机裁取的最小面积）、`fliplr`、`jitter`，以及 `device`；`imgsz` 只能等于 `input`。ImageNet 的均值方差归一化在模型内，nvinfer 配置仍是 `net-scale-factor=1/255`。
- **训练**：每个头的交叉熵只算这个头有取值的样本、按头的类别权重加权，对一批中有样本的头取平均；AdamW 与余弦学习率；按验证划分上各头宏平均 recall 的平均选择 `best.pt` 并判断早停，`results.csv` 记录每个头的 recall；`last.pt` 含优化器与进度，`--resume` 从它继续。多卡时只用第一张（模型小，不做数据并行）。
- **评估**：每个头给出 accuracy、宏平均 recall/precision 与每个取值的 P/R，总体指标命名为 `<属性>.<指标>`；阈值扫描每个头一份（`thresholds` 为 `{属性: 扫描}`）。`train eval --errors` 每个（裁剪, 头）的错分是一项，带 `attribute`，复核写回这个属性；`train publish` 不给 run 时列出每个头的 recall。
- **导出与部署**：ONNX 输入 `input`，输出 `output_0 … output_{N-1}`，每个是 `[batch, 该头取值数]` 的 softmax，顺序即头的顺序；`labels.txt` 每个头一行。一致性验证逐个输出层比较。nvinfer 配置与单属性二级模型相同（`network-type=1`、`process-mode=2`、级联键），内置分类解析逐个输出层取最高概率，输出层序号即 `NvDsLabelInfo.label_id`，在检测消息 `classes[]` 中是 `attribute_id`（[framework.md](framework.md) §7）；消费者用 `component_id` 与 `attribute_id` 对照模型 `release.json` 的 `heads` 得到属性名。输出层的顺序取自 TensorRT engine 的 IO 顺序，也就是 ONNX 输出的顺序（DeepStream 7.1 / TensorRT 10 在 x86 上用 trtexec 核对过；Jetson 上要在目标机核对）。
- **按头的阈值**：`classifier-threshold` 只有一个，对每个输出层分别生效：一个头的最高概率没有大于它，只是这个头没有结果，其他头照常输出。所以全局阈值设得低一些（取值多的头最高概率本来就低，例如 4 个取值的头取 0.25 以下才总有结果），按头的取舍由使用结果的服务按 `confidence` 决定，依据是 `release.json` 中每个头的阈值扫描；不把阈值折进导出的模型（调一次阈值就要换 ONNX、重建 engine，概率也不再是模型的输出）。发布对每个 nvinfer 配置报告阈值在每个头上的那一行。
- **修改取值**：`train update <id> add|rename|retire <取值> --head <属性>` 改这个头的取值，改写来源中 `cascade.classes` 框上的属性（§15.3）。

## 13. 只更新模型

模型比程序更新得频繁。`scripts/build-model-package.sh <id>` 打出只含 `models/<id>/` 的模型包，目标机在其中运行 `./install.sh`：预检之后在旧服务继续运行时构建 engine（engine 路径带发布标识，§8），再切换模型目录并只重启引用模型的服务，停机时间从 TensorRT 构建的数分钟缩短到重启的数秒；上一份模型目录保留，`./install.sh --rollback` 切回并重启。不再被当前与上一份模型引用的 engine 由构建工具清理。细节见 [deployment.md](deployment.md) §7。

INT8：`prepare` 可从训练划分抽取校准图像，发布时生成校准缓存并作为产物发布（`int8-calib-file` 已计入 engine 指纹）。

数据闭环：现场应用已经发布检测结果并录像，可以增加一个服务按规则（低置信度、类别混淆、人工标记）抽取帧与预测结果，作为预标注导入新的来源，回到 §5.4。

## 14. 实现顺序

| 阶段 | 内容 | 状态 |
|---|---|---|
| 1 | 模型目录格式、`release.json`、打包前的模型校验 | 已实现 |
| 2 | 训练镜像、`scripts/train.sh`；`train init`、`train import`（图片去重、视频抽帧）；X-AnyLabeling 读取与 `train accept`；`train prepare`（检测） | 已实现 |
| 3 | `train run` / `train eval`（Ultralytics，检测）、按来源的分片评估；按形状属性或 `difficult` 的分片除外 | 已实现 |
| 4 | `train prelabel` | 已实现 |
| 5 | `train publish`（检测：门槛、导出、一致性验证、按发布命名 engine） | 已实现 |
| 6 | 模型包与停服前构建 engine | 已实现 |
| 7 | 二级分类模型及其打包校验、预标注、父类别改名时改写 `cascade.classes`（§12） | 已实现 |
| 7b | 整图分类、分割任务 | 预留 |
| 8 | INT8 校准、数据闭环 | 预留 |
| 9 | 修改已有模型的类别：类别依赖、`train update`、按类别预标注（§15） | 已实现 |
| 10 | 错误复核：检测的 `--errors`、按项决定的复核集与查看器、预标注提议改用查看器（§16） | 已实现 |
| 11 | 多头二级分类：`heads`、torchvision 后端、按头的指标与门槛、多输出层导出与打包校验（§12.1） | 已实现 |

## 15. 修改类别

模型的类别会变：现场要求新增一种目标，两类分不清要合并，一类要细分，名称要改。没有 `train update` 时只能手改 `model.yaml`，有两个问题：

- **新类别在旧标注里是背景。** 改之前已检查的图片里没有新类别的框，`prepare` 照常收入，训练与测试都把画面中的新类别目标当作背景：模型学着不去检测它，测试集也奖励这种行为。
- **改动的影响看不见。** 类别名写在每份标注、每个来源的类别列表里，类别号被二级模型与下游服务使用；改了一处，其余的是否跟着改、是否还匹配，没有任何检查。

设计用两件事解决：来源记录为哪些类别标注过、类别只经 `train update` 修改，让影响在修改时推导出来并处理；撤销 `checked` 让需要重新看的图片回到“未确认”，沿用“只收人确认过的标注”这条已有规则。

### 15.1 类别依赖

来源、模型、服务三者的依赖是 **来源 → 模型 → 服务**。

**来源 → 模型。** `source.json` 的 `classes` 记录来源为哪些类别标注过：图上没有某个类别的框，只有在有人找过这个类别时才说明“这张图里没有”。导入不涉及模型，新来源的类别为空；`train update <模型> source add` 记下模型的类别，之后只有 `train update` 改写来源的类别。
- **模型的类别是来源类别的子集。** 模型的每个类别必须在它依赖的每个来源的类别中，否则这些来源的图片无法为它作证（缺的类别在图上是背景），`prepare` 拒绝。来源中有、模型不用的类别（其他模型的类别）在读取时忽略；两者都没有的标签照常报错，拼写错误不会悄悄变成新类别。手改 `model.yaml` 新增或改名类别时因此无法 `prepare`，必须经 `train update`；手工删除一个类别等同于 `retire`（§15.3）。
- **不另设锁文件。** 来源的类别只经 `train update` 改变，它知道共用这些来源的全部模型，影响在修改时处理（§15.3）：改名一起改、冲突的合并拒绝、其他模型的数据变化在输出中说明。另一个模型给共用来源新增的类别对本模型只是读取时忽略的类别，不需要确认。
- **二级模型** 的 `cascade.classes` 按名称引用父类别（§12），打包时按父模型的类别换算编号；父模型改名或删除了被引用的类别时打包失败。

**模型 → 服务。** 服务记录确认时模型的类别列表（`services/<服务>/models.lock.json`，有序，顺序即类别号），与 `release.json` 的类别不同时打包校验失败，人看过差异后用 `framework/deploy/dsf-deploy.py lock-models <服务> [<模型>…]` 重新确认。不另设版本号：服务关心的就是类别名与顺序本身，只要列表没变（包括改了又改回），服务什么都不用做。多头二级模型（§12.1）的列表按头展开为“属性=取值”，顺序即输出层与取值号：增删、调换头或取值都在差异中可见。
- **谁解释类别，谁锁定。** 依赖是语义上的，不看服务在哪里加载模型：后处理、告警、按类别过滤或按类别号写规则的服务，即使只从消息中拿到检测结果，也锁定它依赖的模型；新增类别时打包失败，提醒它补上对新类别的处理。只加载模型推理、把类别原样透传的服务不锁定：它与模型的兼容由模型校验保证（`labels.txt`、`num-detected-classes`，§10），锁定它只会让确认落在不需要看差异的地方。
- **报差异，不只报不一致。** 按名称与位置打印差异（新增、删除、第 n 类由 A 改为 B），人据此判断服务是否需要修改。锁文件由工具写入，不手改；没有 `models.lock.json` 的服务不检查。

### 15.2 撤销与复核名单

新增类别时，来源中已检查的图片需要有人为新类别重新看一遍。工具把它们改为 `checked: false`，它们按“未检查”的规则退出数据集，人在 X-AnyLabeling 中补上新类别的框并重新勾选后回来。

- **先记录，再撤销。** `source.json` 的 `reviews` 先记下这次撤销：新类别、`--from` 的类别、时间、被撤销的文件，与来源的新类别在同一次写入中生效；然后才改标注文件，全部改完才把这份名单标为 `revoked: true`。撤销之后“以前检查过、只差新类别”与“从没标过”的图片从标注上分不出来，这份名单是按类别预标注（§15.4）与进度统计的依据。中断后重新执行同一命令，按未完成的名单继续。
- **报告进度。** `prepare` 把名单中仍未勾选的图片按“待复核 <类别>”计入跳过原因，与“未检查”分开，按来源列出；`train update <id>`（不带操作）列出每个来源每次复核的进度。
- **不能批量跳过。** `train accept` 拒绝名单中仍未勾选的文件，除非给出 `--reason`，理由与时间记入名单。
- 收录规则不变：名单只用于报告与预标注，进不进数据集仍然只看 `checked`。

### 15.3 操作：`train update <id> <操作>`

每次运行先完成全部检查（冲突、可写），再写入（`add` 的顺序见 §15.2）：标注文件 → 来源记录 → 其他模型的 `model.yaml` → 本模型的 `model.yaml`。标注先改：中断时来源记录还是旧名称，`prepare` 遇到新名称报未知类别，不会在不一致的状态下训练；重新执行同一命令即可完成，已改过的文件跳过。`model.yaml` 只改写类别列表中受影响的行，注释与其他内容不变。打印每个来源与模型的类别变化、撤销的图片数、自动修复的内容、其他模型的数据变化与需要人处理的依赖。改写来源期间不要在 X-AnyLabeling 中保存这个来源的图片。完成后重新生成相关来源（本模型、父模型与二级模型的来源）中的标注工具文件（§5.2），在工具中重新打开目录并重新载入它们。

| 操作 | 本模型 | 来源 | 其他模型与服务 |
|---|---|---|---|
| `source add <来源>` | `data.sources` 追加来源（只改那一行，写成流式列表） | 还没有类别的来源（刚导入）记下本模型的类别，随导入带来的已勾选标注视为按这些类别标注过（输出中给出数量）；已为其他类别标注过的来源追加缺少的类别，撤销已检查的图片并按类别记入名单（§15.2），给出 `--reason` 时只追加、不撤销。二级模型不改变来源的类别：来源必须已为它的 `cascade.classes` 标注 | 依赖这个来源的其他模型：多出的类别读取时忽略；撤销的图片同样退出它们的数据集，输出中说明 |
| `source remove <来源>` | `data.sources` 删除来源 | 不变（素材、标注与类别都保留，以后可以再加回） | — |
| `add <名称>` | 追加在 `classes` 末尾 | 已有这个类别的来源不变（之前已为它标注过）；其余来源追加类别，撤销已检查的图片并记入名单（§15.2） | 依赖这些来源的其他模型：撤销的图片同样退出它们的数据集，输出中说明；本模型的服务需要确认 |
| `add <名称> --from <类别A>` | 同上 | 同上，但只撤销含 A 框的图片：新类别的目标以前被标成 A（细分 A） | 同上 |
| `add … --skip-source <来源> --reason <文本>` | — | 该来源追加类别但不撤销，理由记入名单：确定这批素材不含新类别 | — |
| `rename <旧> <新>` | 原位改名 | 改写标注中的名称（`checked` 不变），来源类别改名 | **自动修复**：依赖这些来源且含旧名称的模型同样改名；不含的模型类别不受影响；以本模型为父的二级模型改写 `cascade.classes`；所有改了名的模型的服务需要确认 |
| `retire <名称>` | 从 `classes` 删除；后面的类别号前移 | 不变：其他模型可能还在用这个类别，本模型读取时忽略它 | 二级模型引用了它时**拒绝**，提示先调整二级模型；服务需要确认 |
| `retire <A> --into <B>` | 删除 A（合并进 B） | 改写标注中的 A 为 B（`checked` 不变），来源类别删除 A | 依赖这些来源的其他模型仍把 A 当作独立类别时**拒绝**，提示对那个模型先做同样的合并，或改为只 `retire`；有 B 没有 A 的模型，它的 B 从此包含原来的 A 框（同名类别含义相同，合并就是说 A 是 B），输出中说明；二级模型的 `cascade.classes` 中的 A 改为 B（已有 B 时只留一个） |
| 二级模型 `add <值> [--from <值A>]` | 追加在 `classes` 末尾；值在 `ignore_classes` 中时移出（那些框从此收入）。多头模型加 `--head <属性>`，改这个头 | `--from`：触发类别框上的 A 被删去，这些框成为没有取值、不进入它的数据集；`train prelabel <二级模型>` 用当前模型提议取值，人在复核集中把该改的改成新值（§5.4）。图片的 `checked` 不变，父模型照常使用它们 | 服务需要确认 |
| 二级模型 `rename <旧> <新>` | 原位改名 | 改写 `cascade.classes` 框上的属性取值（其他类别上的同名属性是另一个属性，不动） | 另一个二级模型在共有的来源中、在重叠的父类别上也读这个属性时**拒绝**（两边的取值要一起改）；服务需要确认 |
| 二级模型 `retire <值> [--into <值B>]` | 删除，后面的类别号前移（至少留两个类别） | 只 `retire`：取值留在标注中，值记入忽略值（多头模型是这个头的 `ignore_classes`）；`--into`：`cascade.classes` 框上的取值改为 B | 同上 |
| （不带操作） | 列出类别、各来源的图片数与复核进度，以及模型的类别不在来源中的问题 | — | — |

- 删除会改变后面每个类别的编号。这是安全的：二级模型的 `operate-on-class-ids` 在打包时按名称换算（§12），类别列表变了，服务必须重新确认。前提是下游按名称（检测消息的 `label`）而不是按编号识别类别；确认时检查这一点。
- 不支持调换顺序；确实需要时手改 `model.yaml` 并按不兼容的变更处理。
- 新名称不能与任何相关来源中已有的类别重名。

### 15.4 按类别预标注：`train prelabel <id> --source <来源> --class <类别> [--run <run>]`

- 只处理该来源名单中为这个类别撤销、仍未勾选的图片：在已有标注上追加这个类别的候选框，已有的框一律不动，图片保持 `checked: false`。与已有同类别框 IoU ≥ 0.5 的候选不写，重复运行不会叠加。
- 这是 §5.4“永不覆盖已有标注”的唯一例外，范围限于名单中未勾选的文件。读取与写回之间比对文件的 sha256，人在工具中保存过的图片跳过。
- 所用模型只需认识这个类别（按名称），类别列表不必与规格相同；通常是用重新勾选的图片训练出的 v0（§15.5）。
- 不带 `--class` 时的类别检查同时放宽为：模型的类别都在规格中（按名称），写出它认识的类别。新增类别之后，当前发布的模型仍可为新素材预标注旧类别，人只补新类别。
- 按类别 NMS（不让别的类别的高分框压掉新类别的候选）。写入的文件与所用模型记入 `prelabel.json` 的 `class_images`，`prepare` 照常统计保留、删除与补充的框数（§5.4），只比较这个类别的框。

### 15.5 新增类别的流程

```text
train update road-assets add 防撞墩           来源与模型追加类别，撤销已检查的图片
（在已有来源中挑几十张含防撞墩的图，补框后勾选；可用 X-AnyLabeling 内置的开放词汇模型辅助寻找）
train run road-assets                         v0：只有重新勾选的图片进入数据集
train prelabel road-assets --source batch-01 --class 防撞墩 --run <v0>
（复核、勾选；数据多了可以再训练一版，用更好的模型预标注剩下的来源）
……每个来源的名单都处理完
train run road-assets && train publish road-assets <run>
（服务确认新类别：dsf-deploy.py lock-models <服务>）
```

- v0 只用来给新类别出候选框。训练数据很少，起点权重用当前发布的 run（`train.weights: run:<run>`）：类别数变化时 Ultralytics 只加载形状相同的层，检测头重新初始化，其余特征继承。
- 重新勾选的图片包含全部类别，v0 是普通的完整训练，不需要特殊的数据处理。
- 名单还没处理完时也可以 `publish`：未勾选的图片不在数据集中，不会把新类别当作背景，门槛照常检查。`publish` 列出未完成的复核，并随按来源统计写入 `release.json`（§8）。

### 15.6 评估与发布

- **退化比较在共有类别上做。** 按名称把当前发布的类别对应到新类别；同一类别号上一删一增是改名（`rename` 原位改名，`retire` 让后面的类别前移，`add` 追加在最后，与 `models.lock.json` 的差异说法相同）。唯一分不清的是删去最后一个类别、再在这个位置追加新类别，`add` 此时提示发布会把两者当作改名比较。当前模型在新数据集的测试划分上评估时，对象换成它的类别号、它不认识的类别去掉；比较的是两个模型在共有类别上每类指标的平均（只算测试划分中有实例的类别），结果写入门槛的 `classes`、`excluded` 与 `renamed`；`--from A` 的 A 不计入（旧模型会把新类别的目标报成 A，比较对它不公平）。
- `release.json` 记录相对上一个发布的类别变化（`class_changes`：改名、删除、新增），以及按来源的标注统计与未完成的复核（`training_data`，§8），审阅差异时直接可见。
- 打包校验在现有检查（§10）之外增加：服务的 `models.lock.json` 与模型发布的类别一致，不一致时打印差异。
- 模型包仍然拒绝类别变化（[deployment.md](deployment.md) §7），需要完整发布包：服务的依赖确认随完整发布包一起交付。

### 15.7 实现顺序

1. 来源的类别与 `prepare` 的依赖检查；读取时忽略来源中本模型不用的类别。**已实现**
2. `rename`、`retire`（含 `--into`）及其自动修复与冲突检查，包括二级模型的 `cascade.classes`。**已实现**；类别号的变化由打包时的级联校验发现（§12）。
3. `add`：撤销与复核名单、`--from`、`--skip-source`；`prepare` 的复核进度；`accept` 的限制。**已实现**
4. `prelabel --class` 与放宽的类别检查。**已实现**
5. `lock-models` 与服务的打包校验；共有类别上的退化比较；`release.json` 中的类别变化。**已实现**
6. `source add|remove`（导入不再涉及模型）、按检测模型生成的标注工具文件、二级模型的预标注直接填未勾选图片的属性、二级模型的 `add`、`rename`、`retire`（改属性值）。**已实现**

除训练与预标注推理外都是纯 Python，可以在 builder 中测试。

### 15.8 待决定

- **服务是否必须有 `models.lock.json`。** 先作为可选：有了才检查。解释类别的服务都应该锁定（§15.1），只透传类别的服务不需要，所以不能简单地改为“引用模型的服务必须锁定”。
- **只比较名称的锁。** 按名称识别类别的服务不关心顺序，`retire` 使后面的类别号前移时它们也要确认一次，通常不需要修改。可以给锁增加只比较名称的模式；`retire` 不常发生，先统一比较有序列表，对按类别号识别的服务更安全。
- **`retire` 是否提供 `--purge`** 删除来源中这个类别的框。没有其他模型使用时可以清理来源；先不提供，来源中多余的类别在读取时忽略，不影响训练。
- **模型包能否承载类别变化。** 目标机上已安装服务的锁文件与新模型的类别一致时，理论上可以只更新模型；等出现频繁的类别调整时再放宽。

## 16. 错误复核

模型与标注不一致的地方，或者是模型错了，或者是标注错了。`train eval --errors` 把不一致逐项列出，人在复核工具中逐项判断、修改，`train review apply` 再写回来源。错误复核与预标注提议（§5.4）使用同一种复核集与同一个查看器。复核的对象是**一个框**，而不是一张图片。

### 16.1 错误：`train eval <id> <run> --errors [--split test|val|train …] [--conf <阈值>] [--device <设备>]`

`--split` 可以重复，默认 `test`。在训练镜像中用后端原生推理（设备的选取与评估相同，§7），按任务把预测与标注配对，没有配上的就是一项错误：

- **二级分类**：父类别框的裁剪（与数据集相同的裁剪规则，§12）上最高类别与标注的取值不同，为一项**错分**（`class`），记录标注的取值、预测的取值与置信度。多头模型每个有取值的头分别比较，每项带 `attribute`（§12.1）。
- **检测**：预测按类别分别做 NMS，与评估和现场相同（nvinfer 的 `cluster-mode=2` 按类别聚类；导出的每个候选只带最高类别，但相邻的候选可以在同一个目标上胜出不同类别，现场就成了两个目标）。所以不能用类别无关的 NMS（预标注那样只留一个框）：它会藏起这种重复。在每张图片上：
  1. **候选组**：置信度不低于 `--conf`（默认 0.25，与预标注相同）的预测按置信度从高到低，与某组最高的框 IoU ≥ 0.5 的并入该组，代表模型在同一个目标上给出的几个类别；组内每个类别只保留置信度最高的一个（后端按类别 NMS 的阈值高于 0.5，同一类别仍可能留下重叠的框），按置信度排列，组的框取最高一个的框。只有一个类别的组就是一个预测。
  2. **配对**：组按最高置信度从高到低，配给与组内任一框 IoU 最大、还没有配对且 IoU ≥ 0.5 的标注框：
     - 组内只有标注的类别：正确，不列出。
     - 组内有标注的类别，也有其他类别：一项**重复**（`duplicate`）：现场会在这个目标上多报其他类别，评估中计为它们的误检；分数取其他类别中最高的置信度（标注的类别排在第二也是这一项，不判为错类）。
     - 组内没有标注的类别：一项**错类**（`class`），分数取组的最高置信度。
  3. 剩下的组与剩下的标注框之间，IoU ≥ 0.3 或者**相关**的再配成一项**框不准**（`loose`，类别可能也不同）。两个框相关：IoU ≥ 0.5，或者一个至少 80% 的面积落在另一个里、并占到另一个的 30% 以上（例如只框了组合中的主牌，或者多框了附牌；30% 的下限防止大框里另一块没标的小牌被当成同一个目标）。
  4. 仍然剩下的组，与已经配上（正确、重复、错类或框不准）的标注框相关的，并到那个标注框的项里：模型在同一个目标上给了几个框（任何类别、不同框法），原来配上且全对的成为一项**重复**，分数取多给的框的最高置信度。按类别 NMS 留不下同一类别 IoU ≥ 0.7 的框，但同一块牌子既框主牌、又框整组时 IoU 常常不到 0.5，现场会报成两个目标。
  5. 再剩下的组为**多检**（`extra`）：常常是标注漏了框。仍然剩下的标注框为**漏检**（`missed`），附带与它同类别、IoU ≥ 0.5 的最高低分候选（低于 `--conf`、不低于 0.01；高于 `--conf` 的预测都已在某个组中配给了别的框，例如同一目标上重复的标注框，不能说明模型看到了这一个；没有则为空），区分“模型完全没看到”和“看到了但分数不够”。
  - 每项列出整个候选组（各类别的框与置信度），而不只是最高的一个：模型在两个类别之间犹豫，本身就是要人判断的信息。与 `data.ignore_classes` 中的框（例如“待定”）或涂灰的框（§6.1）相关（见下面第 3 步）、或者一半以上面积落在这些框里的预测不列出（小框错开几个像素 IoU 就不到 0.5；贴边的框常被预测多框一截背景），除非它与某个标注框的 IoU 达到 0.5 且不低于与这些框的 IoU（标注目标紧挨或落在忽略框里时，那是这个目标上的预测，排除它会误报漏检）；短边小于 `data.mask.min_size` 的预测不列为多检（这么小的目标不必标），但仍参与配对；模型不用的类别的框不参与配对。负样本图片上的预测全部是多检。
- **排序**：每项的分数是模型的反对程度：多检、框不准取组的最高置信度，错类、重复如上（并进来的框也算），漏检取 1 − 最高候选分数，从高到低排列。分数越高，越可能是标注错了。
- **输出**：完整列表写入 `eval/<数据集标识>/errors-<划分>.json`，按划分、类型与类别打印数量和前几项；同时建立复核集 `reviews/<id>-<run>-<划分…>/`（§16.2）。同名复核集还有未应用的决定时拒绝替换。标注框在来源中已经找不到的项（准备数据集之后标注被改过）不收入并报告数量：重新准备、评估之后再复核它们。

**选择划分。** 训练划分最适合找出标错的样本：模型已经拟合了它，仍然强烈不一致的地方值得怀疑；它上面的指标偏乐观，只能用来找问题。测试划分的错误要按图片本身判断，不要因为模型不同意就改标注，否则测试指标虚高、发布门槛失去意义；需要时查看器可以对测试划分盲审（`--blind`，§16.3）。

### 16.2 复核集

```text
reviews/<名称>/
  review.json      复核项与创建时的状态：模型、run、数据集，每项的来源、图片、划分、类型、标注的形状、
                   预测的形状与分数，以及创建时来源标注的 sha256；创建后不再改变
  decisions.json   查看器写入的决定与画的新框（added），每次改动后原子替换；apply 的结果也记在这里
```

复核项：`{id, source, image, split, kind, score, labeled, predicted}`。`labeled` 是标注中的形状（类别、框、属性，以及它在 `shapes` 中的位置），多检时为空；`predicted` 是候选组：一个或多个模型的形状（类别或属性取值、框、置信度），按置信度排列，漏检时为空；二级分类与提议只有一个候选。类型有 `class`、`duplicate`、`loose`、`extra`、`missed`，预标注提议的 `proposal`（§16.5），以及修改建议的 `suggest-class`、`suggest-box`、`suggest-add`、`suggest-delete`、`suggest-attribute`（§16.7）。图片与标注都直接从来源读取，复核集不复制图像。

决定：先用键或鼠标在当前项上操作（暂存，画面上标“未提交”），`Enter` 提交并进入下一项，`Esc` 放弃；什么都没暂存时 `Enter` 就是保留标注（已有决定的项只前进，不覆盖）。有未提交的改动时不能离开这一项。

| 决定 | 键 | 写回时 |
|---|---|---|
| 保留标注（`keep`） | 什么都不改直接 `Enter`；`X`（或 `0`）不经暂存直接提交 | 不改标注：模型错了。多检时表示画面中没有这个目标 |
| 采用预测（`accept`） | `A`（`1`、`2`… 选第几个候选）把预测的形状放进修改，可以接着改，`Enter` 提交：没有改动记为采用，改过记为修改 | 标注换成所选候选的形状：错类、重复、框不准换类别与框，多检时增加这个框，二级分类与提议填上预测的取值；漏检没有这一项。重复时“保留标注”就是认定其他类别是模型的错 |
| 删除（`delete`） | `D` 或 `Delete`，再 `Enter` | 删除标注的框 |
| 修改（`edit`） | 拖动、改类别与属性或 `E`，再 `Enter` | 写入人修改后的形状（框、类别、属性，§16.3） |
| 难例（`hard`） | `H` | 结果形状（保留或修改后的）标为 `difficult: true`：确实无法判断的目标照常训练，评估可以按它分片（§5.2） |
| 转交（`defer`） | `O` | 不写回；apply 后汇集到 X-AnyLabeling 复核目录（§16.4） |
| 跳过 | `S` | 没有决定，不写回 |
| 撤销 | `U` 或 `Ctrl+Z` 撤销上一次提交；`C` 清除当前项的决定 | 回到之前的决定或没有决定；已写回的项不能再改 |

`train review apply <名称>`：

- 只写回有决定的项，未决定的项不动，可以随时继续复核、再次 apply；已写回的项不再重复写回。
- 按图片写回：一张图片的全部决定一起应用。来源标注的 sha256 与创建时相同才写回；不同时（之后在工具中改过、被另一个复核集写过）这张图片的全部项报告冲突，两边都不动，需要时重新生成复核集。
- 被修改的形状按创建时记录的位置与内容找到；写回保留文件中的其他形状与字段，`checked` 状态不变：复核的人确认了这次修改。
- 报告并记入 `decisions.json`：按类型、类别与划分，保留标注与改动标注的数量。改动的比例是标注噪声的估计，比例高的类别或来源值得整体再查一遍。
- 写回之前 `train prepare` 提醒涉及的来源中有未应用的决定；`train review` 列出全部复核集及进度（已决定/总数、已写回、冲突）。

### 16.3 查看器：`train review serve <名称> [--port <端口>]`

用 Python 标准库的 HTTP 服务提供一个本地网页（页面与脚本随训练工具提供，不加载外部资源，训练机可以离线），只在宿主的 `127.0.0.1` 上可以访问：直接运行时只监听 `127.0.0.1`；在 `scripts/train.sh` 的容器中监听全部地址（`DSF_REVIEW_HOST`），端口只映射到宿主的 `127.0.0.1`。远程训练机用 `ssh -L` 转发。同一复核集同时只允许一个查看器（锁文件），每次决定立即写入 `decisions.json`，关闭页面不丢失。

- **一次显示一项**：画布放大到标注框与预测框的并集周围（外扩到框大小的三倍，至少 256 像素），旁边是整帧缩略图并标出位置，`F` 切换整帧。标注框用实线，预测框用虚线、两种颜色，各自标出类别、属性与置信度；候选组的每个类别都画出并按置信度编号，与采用的键对应；图片中的其他形状淡色显示，避免把旁边已有的框当作漏标。侧栏显示类型、划分、分数与来源图片名。
- **编辑几何**：拖动角点与边改变框的大小，拖动框内部移动；`A` 用预测的形状进入修改。类别从模型与来源的类别中选择，属性按来源的属性文件（§5.2）列出这个类别的属性与取值，并显示框的左上角坐标与尺寸（标注规范常按尺寸规定属性要不要判）；新增的框（采用多检）也在这里补上属性，二级模型才能收入它。修改后按 `Enter` 提交为 `edit` 决定（与预测相同时为 `accept`），`Esc` 放弃。
- **按键**：先操作再提交：`A` 采用预测、`D` 删除标注框、`H` 难例、拖动修改，`Enter` 提交并前进，`Esc` 放弃；`X` 标注没问题（直接提交）、`U`/`Ctrl+Z` 撤销上一次提交。`X` 不删除框，删除要单独按 `D` 再 `Enter`，避免误删。界面用中文。
- **前后帧**：画面下方并排显示同一来源、同一采集组中按文件名排序的前一帧与后一帧（视频抽帧按时间命名，就是时间上相邻的帧），区域与主画面相同，画出它们的标注框；不限于复核集中的图片，只看不改。用来判断同一目标在相邻帧中的类别、框法是否一致。点击一帧跳到那张图片的项（它在复核集中、符合当前筛选时），`P` 显示或隐藏。
- **整组采纳**：`Shift+A` 对当前项所在的组（同一张图片、同一 `group`，§16.7）一起决定：有候选的采用，删框建议删除，拆框的改框与加框不会只做一半；`U` 把这一组一起撤销。没有分组的项与 `A` 相同。
- **画新框**：`B` 后在画面上拖出一个框，在侧栏选类别与属性，`Enter` 加上（不离开当前项），`Esc` 放弃。用来补上建议与模型都没有提到的漏标。新框不属于任何项，记在 `decisions.json` 的 `added` 中，侧栏列出当前图片画的新框，写回之前可以删去（`U` 撤销最近画的一个）。`apply` 写回这张图片时一起加入，同样核对来源标注没有在别处改过；没有任何决定、只画了新框的图片也写回。
- **导航**：`←`/`→` 上一项、下一项（决定后自动前进），`U`/`Ctrl+Z` 撤销上一次决定；按类型、类别（可以勾选多个；类别名“前缀(…)”有几个共用前缀时给出这一组的快捷按钮）、划分与“未决定”筛选，筛选与当前项刷新后保留；显示进度。
- **测试划分盲审**（`--blind`，默认关闭）：测试划分的项先不显示模型的类别与置信度（多检只显示框的位置，`A` 用这个框进入修改、由人选类别），人先做出决定，之后再显示预测，可以修改；第一次的决定与是否盲审一起记入 `decisions.json`。只有一个人审核、需要尽快补标时它只增加操作，所以默认关闭；担心看了模型的答案影响判断时再打开。

### 16.4 转交 X-AnyLabeling

查看器只处理一个框；需要整张图片重新标注时（例如一片区域的框都要重画、要画多边形）用“转交”。`train review apply` 把转交的项所在的图片汇集为 X-AnyLabeling 复核目录 `reviews/<名称>-xany/`：图像的硬链接、标注的副本（改写成 4.0.6 的格式，别的工具写的、X-AnyLabeling 打不开的标注也能打开；内容不变，没改过的副本不写回）、列出要核对的框的 `checklist.txt`，以及来源的标注工具文件（图片来自多个来源时合成一份，属性取值取并集）。在 X-AnyLabeling 中打开、按 D 逐张修正并保存，然后 `train review apply <名称>-xany` 写回改过的副本（`imagePath` 恢复为来源中的文件名）。标注只能复制、不能链接：X-AnyLabeling 4.0.6 保存时写临时文件再替换，链接会被换成复核目录中的新文件。写回同样核对来源标注自复制以来没有变化。

### 16.5 预标注提议

二级模型对已勾选图片的预标注（§5.4）建立同样的复核集，每个提议是一项 `proposal`：标注的形状是父类别框（属性没有取值），预测是模型提议的取值与置信度，模型没有把握（低于 `--conf`）时预测为空。默认决定不是采用：每个提议都要人确认（`A` 或 `1` 采用、修改或保留为空），只有有决定的项写回，apply 报告填上与留空的数量（留空不是标注错误，不计入噪声估计）。提议不属于数据集的划分（显示为 `-`），不盲审。

### 16.6 实现顺序

1. 检测的 `--errors`：配对、排序与报告，复核集先按 §16.4 的 X-AnyLabeling 目录建立，立刻可用。**已实现**
2. 复核集的 `review.json`/`decisions.json`、`train review apply` 按决定写回，以及查看器；二级分类与检测的 `--errors` 都改用它，`scripts/train.sh` 映射端口。**已实现**
3. 预标注提议改用查看器（§16.5）。**已实现**
4. 外部复核者的修改建议（§16.7）。**已实现**

配对、复核集与写回是纯 Python，可以在 builder 中测试；查看器的页面在 builder 中用 HTTP 接口测试，交互在训练机上验证。

### 16.7 修改建议：`train review create <名称> --from <建议文件> --model <id> [--source <来源>] [--by <复核者>]`

标注之外的复核者（另一个人，或者按标注规范看图的视觉代理，例如 codex）逐框看图后提出的修改，也用同一种复核集与查看器决定：复核者只写建议文件，不改来源；人在查看器中逐条采用或否决，只有有决定的项写回。默认不是采用，所以没看过的建议不会进入标注；`apply` 按类型报告采用与否决的数量，就是这个复核者建议的正确率，可以用来判断以后它的哪类建议能放心交给它。只用于检测模型的标注。

建议文件是 JSON Lines，每行一条：

```json
{"file": "20261029_102321_00000036.json", "shape": 2, "kind": "box", "label": "标志牌(圆形)",
 "to_label": "标志牌(圆形)", "box": [1099, 423, 1179, 456], "group": "102321_36-a",
 "confidence": "high", "note": "圆牌下方的矩形附牌单独框"}
```

| 字段 | 说明 |
|---|---|
| `file` 或 `image` | 图片：图像名，或同名标注的文件名 |
| `source` | 来源；没有时用 `--source` |
| `kind` | `class`（改类）、`box`（改框，可以同时改类）、`missing`（加框）、`delete`（删框）、`attribute`（改属性） |
| `shape` | 建议针对的形状在 `shapes` 中的下标（从 0 起）；`missing` 为空 |
| `label` | 这个形状现在的类别；`missing` 是新框的类别 |
| `to_label` | `class` 必填，`box` 可选：建议的类别 |
| `box` | `box`、`missing`：建议的框 `[x1, y1, x2, y2]`（原图像素），裁剪到图像内 |
| `attributes` | `missing` 可选：新框的属性 |
| `attribute`、`to` | `attribute` 必填：属性名与建议的取值。来源的属性文件（§5.2）列出了这个类别的这个属性时，取值必须是其中之一 |
| `group`、`confidence`（`high`/`medium`）、`note` | 可选：同一处修改的几条建议（例如拆框的改框与加框）共用的分组、把握与一句理由，在查看器中显示 |

- 建议指向的形状按下标找到，类别必须与来源当前的标注相同：不同说明建议之后标注被改过，这条跳过并报告。找不到图片或下标的也跳过。新类别、框不在图像内这类写错的建议直接报错。
- 同一个形状上的改类与改框合为一项（写回时一个标注框只属于一项）；删除又修改、两种不同改法这样自相矛盾的，以及不改变任何东西的建议跳过。
- 改属性的建议每个属性一项，可以与同一个框的改类、改框并存（写回时最后应用，修改不会覆盖它）；取值与现在相同的跳过。
- 项的类型为 `suggest-class`、`suggest-box`、`suggest-add`、`suggest-delete`、`suggest-attribute`，划分显示为 `-`（不盲审），分数按把握取 1.0（`high`）或 0.5。同一张图片、同一组的项排在一起。查看器侧栏显示理由、把握、复核者与分组。改类、改框、加框、改属性用 `A` 采用，`Shift+A` 采用整组；删框用 `D` 删除；不同意就直接 `Enter` 保留标注。加框采用后在修改中补上属性，二级模型才能收入它。
- 写回与其他复核集相同（§16.2）：按图片核对来源标注自建立以来没有变化，变了的图片报告冲突、不写。


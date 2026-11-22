# 开发约定

人和 AI agent 修改本仓库时都按本文件执行。框架接口见 [docs/framework.md](docs/framework.md)，构建与部署见 [docs/deployment.md](docs/deployment.md)，模型训练与发布见 [docs/training.md](docs/training.md)，设计依据见 [docs/design.md](docs/design.md)。

## 边界

本仓库是能实现任意 DeepStream 应用的基础框架。每次修改先判断它属于**机制**（放进 `framework/`）还是**策略**（放进 `services/`、`plugins/`、`models/`、`profiles/`）：

- 新增应用、服务、插件、模型只加目录。做不到时说明框架缺少扩展点：先补扩展点；需要不同行为时给框架增加可选项，不为一个应用改变框架的公共语义。
- 框架不预设源的数量、拓扑或输出组合；新增块时同时提供 `properties:` 透传。
- 需要 SDK 的代码只放在 SDK 目标中（`dsf_ds_meta`、应用可执行文件、插件）；配置与拓扑放在不依赖 SDK 的库中，以便在开发机上测试。
- 部署工具（`framework/deploy`）在目标机运行，只用 Python 3.9 标准库，PyYAML 只在渲染时导入。训练工具（`framework/training`）可以用训练镜像中的依赖，但不依赖 GPU 的部分必须能在 builder 中测试。
- 新的第三方依赖在 `framework/cmake/DsfDependencies.cmake` 中引入；运行库进入 base 时更新 `BASE_APT_PACKAGES` 或 base Dockerfile。

## 代码

- 照周围代码的风格写；C++ 在 `-Wall -Wextra -Wpedantic` 下无警告（不是 `-Werror`，构建不会替你拦下）。
- 标识符用英文，注释与文档用中文。注释说明契约、原因和不可调换的顺序，不复述代码，不记录调试过程。
- 媒体线程（pad probe、流线程信号）只复制数据和入队；控制线程（总线、定时任务、停止流程）不做可能阻塞在管线上的调用，需要时交给自己的线程。

## 验证

- 改动代码、构建或部署文件后，完成的标准是 `docker compose build deepstream-apps` 成功：builder 带齐 SDK 与测试依赖，任何 SKIP 计为失败，再在原始 base 中做非 root、无网络自检。只改文档时不需要。新增测试依赖时装进 builder，不要让用例 SKIP。
- 迭代时用宿主的快速循环：`cmake --build build && (cd build && ctest --output-on-failure)`；只改 Python 时 `python3 -m unittest`（`PYTHONPATH` 见 `framework/cmake/DsfUnits.cmake`）。宿主缺少依赖时用例会 SKIP，不能代替镜像构建。
- 真实视频、推理、RTSP、录像收尾、engine 复用与 Linux 权限只能在目标环境验证；报告结果时说明哪些没有验证。

## 提交

格式 `<type>(<scope>): <中文主题>`，type 为 feat/fix/build/scripts/docs/test/refactor/chore，正文说明动机与影响。

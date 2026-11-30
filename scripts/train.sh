#!/usr/bin/env bash
# 在训练镜像中运行训练工具（命令见 docs/training.md）：
#   scripts/train.sh <命令> [参数…]        例如 scripts/train.sh import road-assets ~/raw --source batch-01
#   TRAIN_ROOT=<目录>                      训练根目录，默认 ~/projects/<项目名>/training
#   TRAIN_DEVICE=<设备>                    这台机器默认使用的设备，例如 1 或 0,1（docs/training.md §7）
# 镜像 tag 随 Dockerfile 与依赖文件的摘要变化，缺少时自动构建。容器以当前用户运行，挂载仓库（可写：init 与
# publish 写 models/）、训练根目录（可写）与当前目录（只读）；参数中含 / 的已有路径按真实路径只读挂载。
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
DOCKERFILE="${ROOT}/framework/docker/train.Dockerfile"
REQUIREMENTS="${ROOT}/framework/docker/train-requirements.txt"

project_value() { sed -n "s/^$1=//p" "${ROOT}/project.env" | tail -n 1; }
project="$(project_value PROJECT_NAME)"
[[ -n "${project}" ]] || { echo "PROJECT_NAME is not set in project.env" >&2; exit 2; }
image="${project}/train:$(cat "${DOCKERFILE}" "${REQUIREMENTS}" | sha256sum | cut -c1-12)"

train_root="${TRAIN_ROOT:-${HOME}/${project}/training}"
mkdir -p "${train_root}"
train_root="$(cd "${train_root}" && pwd -P)"

if ! docker image inspect "${image}" >/dev/null 2>&1; then
  echo "building ${image} (first use, or the training Dockerfile or requirements changed)" >&2
  docker build -t "${image}" --build-arg "PIP_INDEX_URL=$(project_value PIP_INDEX_URL)" \
    -f "${DOCKERFILE}" "${ROOT}/framework/docker"
fi

inside() {  # 路径是否已在可写挂载之内
  case "$1/" in "${ROOT}/"*|"${train_root}/"*) return 0 ;; *) return 1 ;; esac
}
mounts=(-v "${ROOT}:${ROOT}" -v "${train_root}:${train_root}")
workdir="$(pwd -P)"
if ! inside "${workdir}" && [[ "${workdir}" != / ]]; then
  mounts+=(-v "${workdir}:${workdir}:ro")  # 相对路径参数在容器中照常解析
fi
args=()
for arg in "$@"; do
  if [[ "${arg}" == */* && -e "${arg}" ]]; then
    path="$(realpath "${arg}")"  # 符号链接指向的目录才是要挂载的内容
    inside "${path}" || mounts+=(-v "${path}:${path}:ro")
    args+=("${path}")
  else
    args+=("${arg}")
  fi
done

gpu=()
if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; then
  gpu=(--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
fi
tty=()
[[ -t 0 && -t 1 ]] && tty=(-it)

# 复核查看器（train review serve，docs/training.md §16.3）：端口只映射到宿主的 127.0.0.1，容器内监听全部地址。
ports=()
if [[ "${1:-}" == review && "${2:-}" == serve ]]; then
  port=8765
  for ((i = 3; i <= $#; i++)); do
    case "${!i}" in
      --port) next=$((i + 1)); port="${!next:-}" ;;
      --port=*) port="${!i#--port=}" ;;
    esac
  done
  [[ "${port}" =~ ^[0-9]+$ ]] || { echo "--port needs a number" >&2; exit 2; }
  ports=(-p "127.0.0.1:${port}:${port}" -e DSF_REVIEW_HOST=0.0.0.0)
fi

# 家目录与 Ultralytics 的设置放在训练根目录：容器用户没有可写的家目录，下载的预训练权重也随之保留。
# --init：Python 作为 PID 1 时没有处理器的信号被忽略，docker 转发的 SIGTERM（关闭终端、结束后台任务）
# 就停不下训练或查看器；由 init 进程转发，Python 按默认行为退出。
exec docker run --rm --init ${tty[@]+"${tty[@]}"} ${gpu[@]+"${gpu[@]}"} ${ports[@]+"${ports[@]}"} --shm-size 8g \
  --user "$(id -u):$(id -g)" -e HOME="${train_root}/.home" -e YOLO_CONFIG_DIR="${train_root}/.home/ultralytics" \
  -e TRAIN_ROOT="${train_root}" -e TRAIN_DEVICE="${TRAIN_DEVICE:-}" "${mounts[@]}" -w "${workdir}" \
  "${image}" python3 "${ROOT}/framework/training/dsf-train.py" ${args[@]+"${args[@]}"}

#!/usr/bin/env bash
# Linux x86_64. Все локальные установки лежат в одной изолированной папке.
set -euo pipefail
cd "$(dirname "$0")/.."
base=${LAB3_HOME:-"$PWD/.lab3"}
mkdir -p "$base"
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Для этой сборки используйте Colab или Linux x86_64"; exit 1; }
for tool in git curl tar sha256sum npm python3; do command -v "$tool" >/dev/null || { echo "Не установлен $tool"; exit 1; }; done
fetch(){
  local path="$1" digest="$2" url="$3"
  if [[ ! -s "$path" ]] || ! echo "$digest  $path" | sha256sum --check --status; then
    curl -fLsS --retry 3 "$url" -o "$path.part"
    echo "$digest  $path.part" | sha256sum --check
    mv "$path.part" "$path"
  fi
}
echo '1/4  OpenCode CLI 1.19.6'
if [[ ! -x "$base/node_modules/opencode-linux-x64/bin/opencode" ]]; then
 npm install --prefix "$base" --ignore-scripts --no-fund --no-audit opencode-linux-x64@1.19.6
fi
echo '2/4  llama.cpp для CPU'
if [[ ! -x "$base/llama/llama-server" ]]; then
 fetch "$base/llama.tar.gz" 019514439e3397a7c83686c3529132bfe75787e6fd9893214a1416b84763f045 https://github.com/ggml-org/llama.cpp/releases/download/b13435/llama-b13435-bin-ubuntu-x64.tar.gz
 mkdir -p "$base/llama"
 tar xzf "$base/llama.tar.gz" --strip-components=1 -C "$base/llama"
fi
echo '3/4  Qwen3-0.6B, загрузка весов около 640 МБ'
fetch "$base/qwen.gguf" 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
echo '4/4  Отдельный Python для тестов, PyTorch CPU и интерпретатор Triton'
if [[ ! -x "$base/venv/bin/python" ]]; then
  python3 -m pip install -q --target "$base/uvlib" uv
  "$base/uvlib/bin/uv" venv --seed --python 3.12 "$base/venv"
fi
py="$base/venv/bin/python"
"$py" -m pip install --disable-pip-version-check -q 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install --disable-pip-version-check -q -r requirements.txt
"$py" -m pip check
"$base/llama/llama-server" --version
"$base/node_modules/opencode-linux-x64/bin/opencode" --version
echo 'Готово. Для первого старта OMO ещё потребуется подключение к сети.'

#!/usr/bin/env bash
set -eu
mkdir -p logs
rm -f coverage.xml pipeline_result.json logs/runner.json logs/last_run.log
exec >logs/runner.log 2>&1
step=install
finish() {
    code=$?
    tail -n 50 logs/runner.log > logs/last_run.log
    printf '{"step":"%s","returncode":%d,"log":"logs/last_run.log"}\n' "$step" "$code" > logs/runner.json
}
trap finish EXIT
if [[ "${PREINSTALLED:-0}" == 0 ]]; then
    python -m pip install --disable-pip-version-check -r requirements.txt
fi
step=pytest
python -c 'import torch,triton,os; print("torch",torch.__version__,"triton",triton.__version__,"CUDA",torch.cuda.is_available(),"TRITON_INTERPRET",os.getenv("TRITON_INTERPRET","0"))'
python -m pytest tests/ -v -s --cov=src --cov-branch --cov-report=xml --cov-report=term-missing
step=xml
test -s coverage.xml

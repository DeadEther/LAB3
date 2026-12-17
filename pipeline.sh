#!/usr/bin/env bash
# script — четыре обращения к OpenCode. local — повтор готовых тестов без LLM.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-script}
mkdir -p logs tests
read -r threshold limit < <(python -c 'import json; j=json.load(open("job.json")); print(j["threshold"],j["max_iterations"])')
case "$mode" in
  local)
    bash run_tests.sh || { cat logs/last_run.log; exit 1; }
    cat logs/last_run.log
    python audit.py "$threshold"
    exit ;;
  script|ulw|interactive) ;;
  *) echo "Режимы: script, ulw, interactive, local"; exit 1 ;;
esac
git rev-parse --show-toplevel >/dev/null
command -v opencode >/dev/null
for ((i=1; i<=limit; i++)); do
    echo "Iteration $i, $mode"
    backup=$(mktemp -d logs/backup.XXXXXXXX)
    mkdir -p "$backup/tests" "$backup/logs"
    for file in tests/test_layernorm.py tests/manifest.json requirements.txt Dockerfile logs/runner.json coverage.xml pipeline_result.json; do
        if [[ -f "$file" ]]; then mv "$file" "$backup/$file"; fi
    done
    if [[ "$mode" == script ]]; then
        for role in test-designer env-engineer test-runner coverage-auditor; do
            echo "=== $role ==="
            opencode run --agent "$role" "{\"job\":\"job.json\",\"role\":\"$role\",\"iteration\":$i}"
            if [[ "$role" != coverage-auditor ]]; then python validate.py "$role"; fi
        done
    else
        opts=()
        if [[ "$mode" == interactive ]]; then opts=(-i); fi
        opencode run "${opts[@]}" --agent 'Sisyphus - ultraworker' 'ulw {"job":"job.json","order":["test-designer","env-engineer","test-runner","coverage-auditor"],"tool":"task","serial":true,"exchange":"files only","stop_on_runner_error":true,"one_iteration":true}'
        for role in test-designer env-engineer test-runner; do python validate.py "$role"; done
    fi
    rc=0
    python audit.py "$threshold" --verify || rc=$?
    if [[ "$rc" == 0 ]]; then exit 0; fi
    if [[ "$rc" != 2 ]]; then exit "$rc"; fi
    cp pipeline_result.json logs/feedback.json
    cp pipeline_result.json "logs/iteration-$i.json"
done
exit 2

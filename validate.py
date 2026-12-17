"""Проверка файлов, полученных от каждого агента."""
import ast
import json
from pathlib import Path
import sys


def load(name):
    return json.loads(Path(name).read_text())


stage = sys.argv[1]
if stage == "test-designer":
    file = "tests/test_layernorm.py"
    manifest = load("tests/manifest.json")
    assert file in manifest["files"] and "torch" in manifest["imports"]
    code = Path(file).read_text()
    functions = [node for node in ast.parse(code).body
                 if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")]
    assert len(functions) >= 3 and "triton_layer_norm(" in code and "assert_close" in code
elif stage == "env-engineer":
    pins = load("environment.json")
    lines = set(Path("requirements.txt").read_text().splitlines())
    assert lines == {k+"=="+v for k,v in pins.items()}
    assert "FROM pytorch/pytorch:" in Path("Dockerfile").read_text()
elif stage == "test-runner":
    rc = load("logs/runner.json")["returncode"]
    if rc != 0:
        sys.exit(rc)
    assert Path("coverage.xml").stat().st_size and Path("logs/last_run.log").stat().st_size
else:
    sys.exit("Неизвестный этап")
print(stage, "OK")

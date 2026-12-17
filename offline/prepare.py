"""Создать отдельный чистый каталог для опыта с локальной моделью."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

dst = Path(sys.argv[1]).resolve()
dst.mkdir()
subprocess.run(["git","init","-b","main",str(dst)],check=True)
for name in ["src", ".opencode/agent", "offline"]:
    shutil.copytree(name, dst/name, ignore=shutil.ignore_patterns("__pycache__"))
for name in ["audit.py","run_tests.sh","job.json","environment.json","pipeline.sh","validate.py"]:
    if Path(name).exists():
        shutil.copy(name, dst/name)
for name in ["tests", "logs", ".omo"]:
    (dst/name).mkdir()
shutil.copytree("offline/templates",dst/"templates")
cfg = json.loads(Path("opencode.json").read_text())
omo = json.loads(Path(".omo/omo.jsonc").read_text())
roles = json.loads(Path("job.json").read_text())["stages"]
ids = roles + ["supervisor", "title"]
cfg.update(model="lab/supervisor",small_model="lab/title",enabled_providers=["lab"])
cfg["provider"] = {"lab": {"npm":"@ai-sdk/openai-compatible", "name":"Qwen3 local",
    "options":{"baseURL":"http://127.0.0.1:8893/v1","apiKey":"local"},
    "models":{x:{"name":x,"limit":{"context":65536,"output":4096},"tool_call":True} for x in ids}}}
for role in roles:
    p=dst/".opencode/agent"/(role+".md")
    p.write_text(p.read_text().replace("opencode/mimo-v2.6-flash-free","lab/"+role))
for name,opts in omo["agents"].items():
    opts.pop("models",None)
    opts["model"]="lab/supervisor"
(dst/".omo/omo.jsonc").write_text(json.dumps(omo,indent=2))
(dst/"opencode.json").write_text(json.dumps(cfg,indent=2))
print(dst)

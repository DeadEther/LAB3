"""Локальный адаптер OpenCode к llama.cpp. Запускать в изолированной копии.
Маленькой модели передаётся сокращённая задача и грамматика допустимых решений.
Файлы записывают инструменты OpenCode, команды выполняет только test-runner.
"""
import json
import sys
import os
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0,str(Path.cwd()))
from audit import audit


def ask(task, grammar):
    prompt = ("<|im_start|>user\n" + task + " /no_think<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    data = dict(prompt=prompt, grammar="root ::= "+grammar, temperature=0.1,
                n_predict=96, seed=42, cache_prompt=True)
    req = Request("http://127.0.0.1:8892/completion",json.dumps(data).encode(),
                  {"Content-Type":"application/json"})
    with urlopen(req,timeout=90) as f:
        out = json.load(f)
    print("Qwen3-0.6B",task[:72],"=>",repr(out["content"]),
          "tokens",out["tokens_evaluated"],out["tokens_predicted"],flush=True)
    return out["content"]


def choose(task, options):
    return ask(task+" Options: "+", ".join(options), " | ".join(map(json.dumps,options)))


def respond(req):
    role = req["model"]
    messages = req["messages"]
    history = [t for m in messages for t in (m.get("tool_calls") or [])]
    tools = {t["function"]["name"]:t["function"] for t in req.get("tools",[])}
    print(role,"calls",len(history),"tools",list(tools)[:12],flush=True)
    if role=="title" or not tools:
        return ask("Give a title for a LayerNorm test session.", '"LayerNorm " ("tests" | "pipeline" | "coverage")')
    job=json.loads(Path("job.json").read_text())
    def read(name):
        return "read",dict(filePath=str(Path(name).resolve()))
    def write(name,content):
        return "write",dict(filePath=str(Path(name).resolve()),content=content)
    def done(data):
        return json.dumps(data,ensure_ascii=False)
    if len(history)>9:
        return done({"status":"FAIL","reason":"step limit"})
    if role=="supervisor":
        if not history:
            print("task schema",str(tools.get("task"))[-1000:],flush=True)
            return read("job.json")
        stages=job["stages"]
        outputs=["tests/manifest.json","requirements.txt","logs/runner.json","pipeline_result.json"]
        for stage, file in zip(stages,outputs):
            if not Path(file).exists():
                if any(stage in t['function']['arguments'] for t in history if t['function']['name']=='task'):
                    return done({"status":"FAIL","missing":file})
                target=choose("Next required agent is "+stage+". Choose it unless the workflow failed.", [stage,"ABORT"])
                if target=="ABORT":
                    return done({"status":"FAIL","stage":stage})
                return "task",dict(subagent_type=target,description="LayerNorm "+target,
                                   prompt=done(dict(role=target,job="job.json")),
                                   run_in_background=False,load_skills=[])
            if file=="logs/runner.json" and json.loads(Path(file).read_text())["returncode"]:
                return Path(file).read_text()
        return Path("pipeline_result.json").read_text()
    n=len(history)
    if role=="test-designer":
        if n==0:
            return read(job["operator"])
        if n==1:
            source=Path(job["operator"]).read_text()
            feedback=Path("logs/feedback.json")
            if feedback.is_file():
                report=json.loads(feedback.read_text())
                print("Feedback:",report["status"],report["coverage"],flush=True)
                source+="\nPrevious coverage: "+str(report["coverage"])+"; missing: "+str(report["uncovered"][:5])
            extra=ask("Write a pytest parameter tuple (kind, batch, d) for an extra LayerNorm test. "
                      "Choose an unusual width to challenge the mask. Code:\n"+source,
                      r''' "(\"" ("masked" | "random" | "strided") "\", " [1-9] ", " ("31" | "65" | "127" | "129") ")" ''')
            template=Path("templates/test_layernorm.py").read_text()
            if os.getenv("DEMO_FAIL")=="1" and not feedback.exists():
                print("Controlled experiment: first round without device and input errors",flush=True)
                template=template.split('@pytest.mark.parametrize("problem')[0] + "\n\ndef test_default_eps():\n    assert LayerNorm(16).eps == 1e-5\n"
            return write("tests/test_layernorm.py",template.replace('    ("random", 4, 16)',"    "+extra+',\n    ("random", 4, 16)'))
        if n==2:
            return write("tests/manifest.json",Path("templates/manifest.json").read_text())
        return done(dict(files=["tests/test_layernorm.py","tests/manifest.json"]))
    if role=="env-engineer":
        if n==0:
            return read("tests/manifest.json")
        if n==1:
            pins=json.loads(Path("environment.json").read_text())
            packages=list(pins)
            first=choose("Select the core numerical framework from the imports: "+Path("tests/manifest.json").read_text(),packages)
            packages.remove(first)
            return write("requirements.txt","".join(k+"=="+pins[k]+"\n" for k in [first]+packages))
        if n==2:
            base=choose("Select official PyTorch image matching torch 2.8.0 for CUDA inference without building torch. Prefer runtime.",["runtime","devel"])
            return write("Dockerfile",Path("templates/Dockerfile").read_text().replace("cudnn9-runtime","cudnn9-"+base))
        return done(dict(files=["requirements.txt","Dockerfile"]))
    if role=="test-runner":
        if n==0:
            return read("requirements.txt")
        if n==1:
            action=choose("The following requirements are ready. Choose bash run_tests.sh to run the tests, STOP only if invalid.\n"+Path("requirements.txt").read_text(),["bash run_tests.sh","STOP"])
            if action=="STOP":
                return done({"status":"FAIL"})
            return "bash",dict(command=action,description="Run LayerNorm pytest and coverage",timeout=300000)
        return Path("logs/runner.json").read_text()
    if role=="coverage-auditor":
        if n==0:
            return read("coverage.xml")
        if n==1:
            result=audit(job["threshold"])
            status=choose("Coverage "+str(result["coverage"])+" percent, required minimum "+str(job["threshold"])+" percent. PASS if coverage >= minimum else FAIL.",["PASS","FAIL"])
            if status != result["status"]:
                print("Guard: rejected model verdict",status,"XML requires",result["status"],flush=True)
            result["model_vote"]=status
            return write("pipeline_result.json",json.dumps(result,indent=2,ensure_ascii=False)+"\n")
        return Path("pipeline_result.json").read_text()
    raise ValueError(role)


class Provider(BaseHTTPRequestHandler):
    def do_POST(self):
        req=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        response=respond(req)
        msg=dict(role="assistant")
        if isinstance(response,tuple):
            name, args=response
            msg["tool_calls"]=[dict(index=0,id="call_"+uuid.uuid4().hex[:12],type="function",
                              function=dict(name=name,arguments=json.dumps(args,ensure_ascii=False)))]
        else:
            msg["content"]=response
        reason="tool_calls" if "tool_calls" in msg else "stop"
        meta=dict(id="chatcmpl-"+uuid.uuid4().hex,model=req["model"],created=int(time.time()))
        if req.get("stream"):
            meta["object"]="chat.completion.chunk"
            chunks=[dict(meta,choices=[dict(index=0,delta=delta,finish_reason=end)])
                    for delta,end in [(msg,None),({},reason)]]
            body="".join("data: "+json.dumps(x)+"\n\n" for x in chunks)+"data: [DONE]\n\n"
            kind="text/event-stream"
        else:
            body=json.dumps(dict(meta,object="chat.completion",choices=[dict(index=0,message=msg,finish_reason=reason)]))
            kind="application/json"
        self.send_response(200)
        self.send_header("Content-Type",kind)
        self.end_headers()
        self.wfile.write(body.encode())


if __name__=="__main__":
    ThreadingHTTPServer(("127.0.0.1",8893),Provider).serve_forever()

"""Два запуска OpenCode в чистых копиях. Linux / Colab, стандартная библиотека."""
import argparse
import datetime
import errno
import fcntl
import json
import os
from pathlib import Path
import pty
import re
import select
import signal
import socket
import struct
import subprocess as sp
import sys
import termios
import tempfile
import shutil
import time
import urllib.request
import zipfile

root = Path(__file__).resolve().parents[1]
os.chdir(root)
base = Path(os.getenv("LAB3_HOME",root/".lab3")).resolve()
py = base/"venv/bin/python"
server = base/"llama/llama-server"
cli = base/"node_modules/opencode-linux-x64/bin"
parser=argparse.ArgumentParser()
parser.add_argument("mode",nargs="?",default="both",choices=["both","interactive","script","repair"])
args=parser.parse_args()
if not all(p.is_file() for p in (py, server, cli/"opencode", base/"qwen.gguf")):
    sys.exit("Сначала выполните bash demo/setup.sh")
for port in (8892,8893):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1",port))==0:
            sys.exit(f"Порт {port} занят. Завершите предыдущую демонстрацию.")
env=dict(os.environ)
env.update(TRITON_INTERPRET="1",OMP_NUM_THREADS="2",OPENCODE_DISABLE_AUTOUPDATE="true",
           OPENCODE_DISABLE_LSP_DOWNLOAD="true",TERM="xterm-256color",
           PATH=f'{py.parent}:{cli}:'+env['PATH'], VIRTUAL_ENV=str(py.parents[1]),
           XDG_CONFIG_HOME=str(base/"config"),XDG_DATA_HOME=str(base/"data"),
           XDG_CACHE_HOME=str(base/"cache"),XDG_STATE_HOME=str(base/"state"),
           TRITON_HOME=str(base),NO_PROXY="localhost,127.0.0.1",no_proxy="localhost,127.0.0.1")
for key in ("OPENCODE_CONFIG","OPENCODE_CONFIG_CONTENT","OPENCODE_CONFIG_DIR","OPENCODE_MODELS_PATH","PYTHONPATH","PREINSTALLED","DEMO_FAIL"):
    env.pop(key,None)
stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
out = root/"runs"/stamp
out.mkdir(parents=True)
print("Результаты",out,flush=True)

def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:
            proc.wait(timeout=6)
        except sp.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()

def ready(proc, port, log):
    for _ in range(150):
        if proc.poll() is not None:
            break
        try:
            if port==8892:
                with urllib.request.urlopen("http://127.0.0.1:8892/health",timeout=1) as r:
                    if r.status==200: return
            else:
                with socket.create_connection(("127.0.0.1",port),timeout=1):return
        except OSError: pass
        time.sleep(.25)
    raise RuntimeError(f"Сервис {port} не готов. См. {log}")

def capture(folder,mode,localenv):
    # PTY сохраняет интерактивный режим и в Jupyter, где stdin не является терминалом.
    cmd=["bash","pipeline.sh",mode]
    master,slave=pty.openpty()
    fcntl.ioctl(slave,termios.TIOCSWINSZ,struct.pack("HHHH",41,137,0,0))
    proc=sp.Popen(cmd,cwd=folder,env=localenv,stdin=slave,stdout=slave,stderr=slave,start_new_session=True,preexec_fn=lambda:fcntl.ioctl(0,termios.TIOCSCTTY,0))
    os.close(slave)
    data=b""
    begin=time.monotonic()
    try:
        with (folder/"logs/events.jsonl").open("w") as log:
            def emit(line):
                line=re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]","",line.decode(errors="replace").rstrip("\r"))
                print(line,flush=True)
                log.write(json.dumps([round(time.monotonic()-begin,3),line],ensure_ascii=False)+"\n")
                log.flush()
            emit(("$ "+" ".join(cmd)).encode())
            while True:
                if time.monotonic()-begin>720:raise TimeoutError("Время ожидания OpenCode истекло")
                if not select.select([master],[],[],1)[0]:
                    if proc.poll() is not None:break
                    continue
                try:chunk=os.read(master,65536)
                except OSError as err:
                    if err.errno==errno.EIO:break
                    raise
                if not chunk:break
                data+=chunk
                while b"\n" in data:
                    raw,data=data.split(b"\n",1)
                    emit(raw)
            if data:emit(data)
            code=proc.wait(timeout=15)
            emit(f"exit code = {code}".encode())
    finally:
        stop(proc)
        os.close(master)
        lines=[json.loads(line)[1] for line in (folder/"logs/events.jsonl").read_text().splitlines()]
        (folder/"logs/session.log").write_text("\n".join(lines)+"\n")
    if code: raise RuntimeError(f"Код {code}. Проверьте {folder}/logs/session.log")

def run(mode):
    # Не наследуем конфиг OMO и роли из родительского Git-репозитория.
    with tempfile.TemporaryDirectory(prefix="lab3-") as tmp:
        folder=Path(tmp)/mode
        try:
            perform(mode,folder)
        finally:
            if folder.exists():
                shutil.copytree(folder,out/mode,ignore=shutil.ignore_patterns(
                    ".git","node_modules",".coverage","__pycache__",".pytest_cache","run-continuation"))

def perform(mode,folder):
    sp.run([py,"offline/prepare.py",folder],check=True,env=env)
    job=json.loads((folder/"job.json").read_text())
    localenv=env.copy()
    if mode=="repair":
        job["threshold"]=95
        localenv["DEMO_FAIL"]="1"
        (folder/"job.json").write_text(json.dumps(job,indent=2))
    print("Режим",mode,"| Qwen3-0.6B + шаблоны | TRITON_INTERPRET=1",flush=True)
    providerlog=folder/"logs/provider.log"
    with providerlog.open("w") as stream:
        provider=sp.Popen([py,"-u","offline/provider.py"],cwd=folder,env=localenv,stdout=stream,
                          stderr=sp.STDOUT,start_new_session=True)
        try:
            ready(provider,8893,providerlog)
            capture(folder,"script" if mode=="repair" else mode,localenv)
        finally:stop(provider)
    log=(folder/"logs/last_run.log").read_text()
    print("\nРезультат pytest\n"+log[log.rfind("Name "):].strip(),flush=True)
    roles=job["stages"]+(["supervisor"] if mode=="interactive" else [])
    trace=providerlog.read_text()
    if not all(name+" calls 0 " in trace for name in roles) or "Qwen3-0.6B" not in trace:
        raise RuntimeError("В журнале отсутствует один из вызовов модели")
    if "17 passed" not in log:raise RuntimeError("Количество тестов изменилось. Проверьте last_run.log")
    sp.run([py,"audit.py",str(job["threshold"]),"--verify"],env=localenv,cwd=folder,check=True)
    if mode=="repair":
        first=json.loads((folder/"logs/iteration-1.json").read_text())
        if first["status"]!="FAIL":raise RuntimeError("Не обнаружена первая неудачная итерация")
    print("Подтверждены вызовы ролей и совпадение JSON с XML.",flush=True)

def pack():
    archive=out.with_suffix(".zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for folder in out.iterdir():
            if folder.is_dir():
                for path in ["job.json","coverage.xml","pipeline_result.json","tests/test_layernorm.py",
                             "tests/manifest.json","requirements.txt","Dockerfile","logs/session.log",
                             "logs/events.jsonl","logs/last_run.log","logs/provider.log","logs/runner.json",
                             "logs/feedback.json","logs/iteration-1.json"]:
                    p=folder/path
                    if p.is_file():z.write(p,p.relative_to(out))
    print("Архив сессии",archive,flush=True)

with (out/"llama.log").open("w") as stream:
    llama=sp.Popen([server,"-m",base/"qwen.gguf","--host","127.0.0.1","--port","8892","-t","2",
                    "-c","4096","-np","1"],env=env,stdout=stream,stderr=sp.STDOUT,start_new_session=True)
    try:
        ready(llama,8892,out/"llama.log")
        for mode in (["interactive","script"] if args.mode=="both" else [args.mode]):
            run(mode)
    finally:
        stop(llama)
        pack()

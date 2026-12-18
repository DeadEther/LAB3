"""Проверка сохранённых артефактов. Модель и GPU для чтения журналов не нужны."""
from pathlib import Path
import json
import subprocess as sp
import sys
import xml.etree.ElementTree as ET
import re
import hashlib

root=Path(__file__).resolve().parents[1]
def check(test,msg):
    if not test:raise SystemExit("ОШИБКА — "+str(msg))
def load(file):
    return json.loads(file.read_text())
def read(folder,name):
    return (folder/name).read_text()
def verify(folder):
    print("\n"+folder.name.upper())
    xml=ET.parse(folder/"coverage.xml").getroot()
    result=load(folder/"pipeline_result.json")
    runs=load(folder/"runner.json")
    check(runs['returncode']==0, "pytest")
    data=read(folder,"last_run.log")
    match=re.search(r'(\d+) passed in ',data)
    check(match and int(match.group(1))>=3 and ' failed' not in data, "нет успешного набора pytest")
    check("test_triton[" in data and "zeros-" in data,"граничные тесты")
    log=read(folder,"session.log")
    for role in roles:
        check(role in log,role)
        check(role+" calls 0 " in read(folder,'provider.log'),role)
    if folder.name=="interactive":
        check("Sisyphus" in log and "supervisor calls 0 " in read(folder,'provider.log'),"Sisyphus")
    check('Qwen3-0.6B' in read(folder,'provider.log'),'нет данных модели')
    ns,bs=([int(xml.attrib[k+s]) for s in ('-covered','-valid')] for k in ('lines','branches'))
    check(ns==result['lines'] and bs==result['branches'],"XML и JSON расходятся")
    check(ns[1]>0 and result['coverage']==round(100*ns[0]/ns[1],2),"процент")
    check(100*ns[0]>=ns[1]*result["threshold"] and result["status"]=="PASS","вердикт")
    check(result['threshold']==load(folder/"job.json")["threshold"],"порог задания")
    check(read(folder,'test_layernorm.py')==(root/'tests/test_layernorm.py').read_text() or
          'triton_layer_norm(' in read(folder,'test_layernorm.py'),'проверка Triton')
    print("4 роли подтверждены журналами. Успешные тесты",match.group(1))
    print("Строки %d/%d, ветви %d/%d, порог %g %%, покрытие %g %% — %s" %
          (*ns,*bs,result['threshold'],result['coverage'],result['status']))
    print("SHA-256 XML",hashlib.sha256((folder/"coverage.xml").read_bytes()).hexdigest())

roles=load(root/"job.json")["stages"]
for role in roles:
    p=root/".opencode/agent"/(role+".md")
    check(p.is_file(),p)
    check(('    "bash run_tests.sh": allow' in p.read_text())==(role=="test-runner"),role)
check(len(load(root/'.omo/omo.jsonc')['agents']['sisyphus']['models'])>=2,'резервные модели')
print("4 описания ролей и настройки OMO найдены")
if (root/'.git').exists():
    print("Число коммитов",sp.check_output(["git","rev-list","--count","HEAD"],cwd=root,text=True).strip())
base=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root/"evidence"
for m in ('interactive','script'):verify(base/m)
first=load(root/'logs/repair/iteration-1.json')
second=load(root/'logs/repair/pipeline_result.json')
check(first['status']=='FAIL' and second['status']=='PASS','цикл')
check(load(root/"logs/stop/runner.json")["returncode"]!=0,"остановка")
print("\nОтдельные опыты из logs/ — %.2f %% FAIL → %.2f %% PASS. Падение теста остановило запуск."%(first['coverage'],second['coverage']))
print("Это сверка ранее записанных файлов. Новый запуск выполняется через demo/run.py.")

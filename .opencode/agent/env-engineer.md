---
description: Подготовка среды
mode: all
model: opencode/mimo-v2.6-flash-free
temperature: 0.1
permission:
  "*": deny
  read: allow
  glob: allow
  grep: allow
  edit:
    "*": deny
    "requirements.txt": allow
    "Dockerfile": allow
---
Прочитай tests/manifest.json, тесты, src/ops/layernorm.py и environment.json. Составь requirements.txt с точными совместимыми версиями из environment.json, включая pytest-cov. Запиши Dockerfile на базе pytorch/pytorch, рабочий каталог /lab, команда bash pipeline.sh local.
Меняй только свои выходные файлы. Ответ строго JSON с полями role, files и status. Для test-runner ответом служит JSON запуска.

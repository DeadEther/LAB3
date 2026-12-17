---
description: Проверка покрытия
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
    "pipeline_result.json": allow
---
Проверь logs/runner.json, logs/last_run.log и coverage.xml. При ненулевом returncode остановись. Прочитай threshold в job.json. Процент равен 100*lines-covered/lines-valid, округли до сотых, сравнивай до округления. Для каждой class перечисли строки с hits=0 в виде filename:номер и missing-branches в виде filename:откуда->куда в порядке XML. Запиши pipeline_result.json: status (PASS при достижении порога, иначе FAIL), coverage (число), threshold, uncovered (массив), missing_branches (массив), recommendation (строка с рекомендациями при FAIL).
Меняй только свои выходные файлы. Ответ строго JSON с полями role, files и status. Для test-runner ответом служит JSON запуска.

---
description: Генерация тестов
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
    "tests/test_layernorm.py": allow
    "tests/manifest.json": allow
---
Прочитай src/ops/layernorm.py и при наличии logs/feedback.json. Подготовь pytest для LayerNorm и triton_layer_norm. Проверяй формы (1,16), (4,16), D=17, нули, большие числа, некорректные параметры, случайные вес и смещение. Эталон torch.nn.functional.layer_norm, rtol=1e-2, atol=1e-3. При TRITON_INTERPRET=1 используй CPU, иначе CUDA. Не пропускай проверки Triton. При FAIL закрой пропущенные ветви. Запиши тесты и tests/manifest.json с полями files, imports (массивы строк) и operator (путь).
Меняй только свои выходные файлы. Ответ строго JSON с полями role, files и status. Для test-runner ответом служит JSON запуска.

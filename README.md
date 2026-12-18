# Лабораторная работа № 3 · Тестирование LayerNorm

Конвейер OpenCode и OMO проверяет реализацию LayerNorm на PyTorch и Triton.
В [job.json](job.json) заданы порог покрытия строк 80 % и максимум две итерации.

| Агент | Результат |
| --- | --- |
| test-designer | Тесты и список импортов |
| env-engineer | requirements.txt и Dockerfile |
| test-runner | Журнал pytest и coverage.xml |
| coverage-auditor | Вердикт в pipeline_result.json |

Исходный оператор находится в [src/ops](src/ops), тесты в [tests](tests).
Инструкции агентов находятся в [.opencode/agent](.opencode/agent), конфигурация моделей в [.omo/omo.jsonc](.omo/omo.jsonc).

## Проверка сохранённых результатов

Из корня проекта на Python 3 выполните

```bash
python3 demo/check.py
```

В [интерактивном](evidence/interactive) и [скриптовом](evidence/script) режимах прошли 17 тестов. Выполнены 49 из 49 строк и 14 из 14 переходов. Эти значения получены на CPU с TRITON_INTERPRET=1.

## Новый запуск

Для Linux x86_64 или WSL нужны Git, npm, Python 3 с pip, curl, tar, sha256sum и интернет для установки зависимостей.

```bash
bash demo/setup.sh
python3 demo/run.py both
```

В интерактивном режиме Sisyphus получает запрос ulw. В скриптовом режиме pipeline.sh вызывает роли по очереди. Новые результаты сохраняются в runs/. Вместо both можно указать interactive, script или repair.

После исчерпания квоты Zen для воспроизводимых запусков использована Qwen3-0.6B через llama.cpp. Адаптер в offline/ ограничивает выбор действий модели и использует шаблоны. Итоговый вердикт сверяется с XML.

## Контрольные опыты

- [Первый запуск](logs/first) — три теста PyTorch, покрыто 20 из 49 строк.
- [Повтор при пороге 95 %](logs/repair) — покрытие выросло с 87,76 % до 100 %.
- [Ошибка pytest](logs/stop) — выполнение остановлено до аудита.
- [Компиляция для sm_75](logs/ptx.log) — проверена генерация кода без запуска на GPU.

# Дообучение Qwen3.5-0.8B с помощью LoRA для вызова функций (Function Calling)

**Автор:** Алхажали Жалал, 
**Группа:** М05-607в

LoRA-адаптер (ранг 16, все линейные слои), обучающий модель Qwen3.5-0.8B отвечать на запрос и список доступных инструментов JSON-списком вызовов функций или возвращать `[]`, если ни один инструмент не подходит.

Точность на Dev-выборке (Exact Match): **82.3%** по сравнению с 50.3% у базовой модели без примеров (Zero-shot) и 57.3% при использовании трёх примеров (Few-shot). Подробности приведены в `report.md`.

**Адаптер:** [https://huggingface.co/Jalileus/qwen35-0.8b-toolcall-lora](https://huggingface.co/Jalileus/qwen35-0.8b-toolcall-lora)

## Файлы

| Файл                      | Описание                                                             |
| ------------------------- | -------------------------------------------------------------------- |
| `train.ipynb`             | Обучение итогового адаптера и сравнительных вариантов                |
| `predict.py`              | Генерация ответов с базовой моделью или адаптером                    |
| `requirements.txt`        | Зафиксированные версии библиотек                                     |
| `test_answers_base.jsonl` | Ответы базовой модели на `test_inputs.jsonl`                         |
| `test_answers.jsonl`      | Ответы итогового адаптера на `test_inputs.jsonl`                     |
| `experiments.csv`         | Результаты экспериментов: параметры, время, память и точность на Dev |
| `report.md`               | Отчёт                                                                |

Данные курса (`data/`) и файл `score.py` не включены. В `train.ipynb` можно посмотреть, как работать с ними.

## Установка и настройка

Протестировано на бесплатной среде Google Colab с GPU T4 (16 ГБ). Используется предустановленная в Colab версия `torch`, поэтому она не указана в `requirements.txt`.

```bash
pip install -r requirements.txt
```

## Обучение

Откройте `train.ipynb` в среде выполнения T4 и запустите все ячейки последовательно сверху вниз.

Итоговый адаптер обучается в ячейке с параметрами LoRA: r=16, alpha=32, все линейные слои, 1 эпоха на обучающей выборке из 6000 примеров (5000 исходных строк и 1000 примеров с ответом «Без инструмента», сформированных из train).

Обучение занимает около 55 минут и требует примерно 6 ГБ видеопамяти. Адаптер сохраняется отдельно от весов базовой модели и занимает около 43 МБ.

Результаты могут незначительно отличаться между запусками, поскольку обучение на GPU не является полностью детерминированным.

## Генерация предсказаний

Итоговый адаптер с Hugging Face Hub:

```bash
python predict.py --adapter Jalileus/qwen35-0.8b-toolcall-lora --input data/test_inputs.jsonl --output test_answers.jsonl
```

Тот же адаптер из локальной папки (например, после обучения):

```bash
python predict.py --adapter path/to/adapter_r16_all --input data/test_inputs.jsonl --output test_answers.jsonl
```

Базовая модель без адаптера:

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

Генерация выполняется жадным декодированием (Greedy Decoding), без семплирования. Результат содержит одну строку на каждый пример в формате `{"id": ..., "calls": [...]}`. Если ответ не является корректным JSON, значение `"calls"` будет равно `null`.

Добавьте `--limit N`, чтобы обработать только первые N строк.

## Оценка качества

```bash
python predict.py --adapter Jalileus/qwen35-0.8b-toolcall-lora --input data/dev.jsonl --output dev_answers.jsonl
python score.py --pred dev_answers.jsonl --ref data/dev.jsonl --errors errors.jsonl
```

Результат на Dev: **0.8233**.

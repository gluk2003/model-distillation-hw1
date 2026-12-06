# Дистилляция и ускорение моделей — ДЗ №2

**Реальный эксперимент:** динамическая INT8-квантизация encoder модели `textattack/bert-base-uncased-SST-2` из ДЗ №1. Сравнение с FP32 в ONNX Runtime на CPU Apple M1.

Основной документ для сдачи — [REPORT.md](REPORT.md). Численные результаты и исходные измерения находятся в [results/](results/).

## Состав работы

| Файл | Назначение |
|---|---|
| [REPORT.md](REPORT.md) | Отчёт по всем семи пунктам, дизайн эксперимента, интерпретация и источники |
| [scripts/prepare.py](scripts/prepare.py) | Загрузка checkpoint, экспорт, проверка FP32-эквивалентности, INT8 PTQ и аудит графа |
| [scripts/common.py](scripts/common.py) | Зафиксированные версии источников, настройки ONNX Runtime, генератор входов |
| [scripts/experiment.py](scripts/experiment.py) | Измерения качества, latency и памяти в изолированных процессах |
| [scripts/summarize.py](scripts/summarize.py) | Проверка полноты измерений, метрики, парный bootstrap и генерация таблиц |
| [results/tables.md](results/tables.md) | Таблицы качества, задержки, размера и RSS |
| [results/summary.json](results/summary.json) | Итоговые метрики с полной точностью |
| [results/environment.json](results/environment.json) | Аппаратная и программная среда, параметры запусков, время, хеши кода |
| [results/requirements-lock.txt](results/requirements-lock.txt) | Полный список фактически установленных Python-пакетов |
| [sources/provenance.json](sources/provenance.json) | Revision модели/датасета, SHA-256, состав квантизации и проверка экспорта |
| [data/validation.json](data/validation.json) | Все 872 примера SST-2 validation в исходном порядке |
| [data/validation_inputs.npz](data/validation_inputs.npz) | Токенизированные входы B=1 без padding/усечения |

## Воспроизведение

Запуск из папки `hw2`, Python 3.11. Нужен CPU, GPU не используется. Первый запуск скачивает около 420 MiB весов; вместе с зависимостями и промежуточными моделями требуется несколько GiB диска. Обучение и платные внешние вычисления не требуются.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r results/requirements-lock.txt
.venv/bin/python scripts/prepare.py
.venv/bin/python scripts/experiment.py --output results/rerun
.venv/bin/python scripts/summarize.py --output results/rerun
```

Для установки только прямых зависимостей доступен `requirements.txt`; для точного повторения программной среды предпочтителен lock-файл. На другой ОС или CPU числа latency/RSS изменятся. CPUExecutionProvider должен быть доступен. `models/` и `.venv/` исключены из Git; модели восстанавливаются скриптом, контрольные суммы записаны в provenance.

Скрипты определяют пути относительно собственного расположения. `--output` разрешается относительно текущего каталога. Повторный запуск в `results/rerun` сохраняет новые измерения отдельно от результатов отчёта. У `experiment.py` доступны `--threads`, `--rounds`, `--samples`, `--warmup`; стандартный протокол: 4 потока, 4 прогона × 150 измерений, 30 прогревов на форму. При изменении настроек нужно интерпретировать новый эксперимент отдельно.

Для пересчёта приложенных таблиц **без скачивания и инференса** достаточно NumPy:

```bash
.venv/bin/python scripts/summarize.py
```

В `results/latency_{fp32,int8}_{0..3}.csv` сохранены все 4800 нагрузочных измерений. `quality_*.csv` и `logits_*.npy` содержат результаты на каждом примере; `memory_*.json` — шесть отдельных запусков для памяти. `prepare.log` и `experiment.log` фиксируют ход выполненного запуска.

## Сдача

Публичный репозиторий: [gluk2003/model-distillation-hw1, папка hw2](https://github.com/gluk2003/model-distillation-hw1/tree/main/hw2). В него включаются отчёт в Markdown, код, таблицы, исходные измерения, данные и описание воспроизведения. Окружение, большие модели и временные файлы игнорируются и восстанавливаются скриптами.

В условии также требуется отправить форму ДЗ, но в предоставленном PDF нет её URL. Отправка формы не выполнялась; для неё нужна ссылка из учебного курса.

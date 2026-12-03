# Hybrid Scam Detection

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-4169E1)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![Тестовые сценарии: 319](https://img.shields.io/badge/Tests-319-526F8D)
![Покрытие: 83%](https://img.shields.io/badge/Coverage-83%25-526F8D)
[![CI](https://github.com/SV-Miki/hybrid-scam-detection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SV-Miki/hybrid-scam-detection/actions/workflows/ci.yml)

Hybrid Scam Detection — исследовательская система обнаружения мошеннических
сообщений на основе классического машинного обучения и больших языковых моделей
с демонстрационным REST API. Задача — отнести англоязычный текст к классу
`scam` или `non_scam`. Исследование проверяет, может ли выборочное обращение
к LLM повысить качество классического классификатора при ограниченном числе
вызовов.

| Режим | Значение `mode` | Как принимает решение |
|---|---|---|
| **ML-only** | `ml` | Logistic Regression + Word TF-IDF, порог 0,45. Режим по умолчанию. |
| **LLM-only** | `llm` | Qwen через Ollama с инструкцией V1 и структурированным ответом. |
| **Hybrid** | `hybrid` | Экспериментальный каскад с базовым порогом ML 0,50 и вызовом Qwen в заданной зоне. |

Badges тестирования отражают последний локальный прогон.

## Данные и исследовательский процесс

В ScamBench шесть тематических категорий — трудоустройство, инвестиции,
подмена личности, лотереи и призы, техническая поддержка и займы с предоплатой.
Из **3 670** исходных оригиналов после очистки осталось **3 650**. Для снижения
риска утечки близкие тексты объединили в **3 397** групп и распределили по
выборкам целыми группами. Переформулировки наследуют выборку оригинала.
[Методика подготовки данных](docs/experiments.md) ·
[Сводка разбиения](reports/splitting/summary.json)

```mermaid
flowchart TD
    raw["ScamBench"] --> eda["EDA"]
    eda --> clean["Очистка и дедупликация"]
    clean --> groups["Группировка близких текстов"]
    subgraph selection ["Обучение и выбор конфигураций"]
        train["Train · 2 555 оригиналов"] --> fit["Обучение восьми ML-моделей"]
        fit --> compare["Сравнение ML на Validation"]
        valid["Validation · 548 оригиналов"] --> compare
        compare --> word["Выбор Logistic Regression + Word TF-IDF"]
        valid --> llm["Исследование LLM и промптов"]
        word --> cascade["Исследование Hybrid"]
        llm --> cascade
    end
    groups --> train
    groups --> valid
    groups --> heldout["Test · 547 оригиналов"]
    cascade --> frozen["Фиксация моделей, промпта, порогов и маршрута"]
    frozen --> final["Финальная оценка на Test"]
    heldout --> final
```

## Сравнение ML-моделей

Сравнили DummyClassifier, четыре варианта логистической регрессии
(признаки формата, Word TF-IDF, Char TF-IDF, Word + Char TF-IDF) и три
варианта CatBoost (структурированные признаки, MiniLM и их комбинация).

![F1 восьми ML-моделей на Validation при пороге 0,50](docs/images/ml_comparison.png)

Для приложения выбрали **Logistic Regression + Word TF-IDF** за сочетание
результата на Validation, устойчивости к переформулировкам и инференса без
семантического энкодера. При пороге 0,50 Word + Char TF-IDF имела немного
более высокий F1 на оригиналах до округления. Word TF-IDF показала наибольший
Recall среди трёх моделей, проверенных на 276 переформулировках (273/276).
[Сравнение ML](reports/ml/validation/comparison.csv) ·
[Оценка переформулировок](reports/ml/validation_rewrites/comparison.csv)

## Итоговые результаты Test

Таблица охватывает полные поднаборы — **547 оригиналов** и **275 прямых
переформулировок**. Переформулировки относятся к положительному классу,
поэтому для них показан Recall. Метрики LLM-only рассчитаны по валидным
ответам, а покрытие показывает их долю от полного поднабора.

| Конфигурация | Precision | Recall | F1 | Accuracy | Покрытие оригиналов | Recall переформулировок | Покрытие переформулировок |
|---|---:|---:|---:|---:|---:|---:|---:|
| ML-only (0,45) | 97,17% | 100,00% | 98,57% | 98,54% | 547/547 | 98,55% | 275/275 |
| ML-control (0,50) | 97,86% | 99,64% | 98,74% | 98,72% | 547/547 | 97,45% | 275/275 |
| LLM-only | 96,93% | 83,71% | 89,84% | 90,14% | 507/547 | 21,61% | 273/275 |
| Hybrid (0,50) | 97,86% | 99,64% | 98,74% | 98,72% | 547/547 | 97,45% | 275/275 |

На графике все подходы сравниваются на одних и тех же объектах с валидным
ответом LLM — **507 оригиналах** и **273 переформулировках**. ML-control
измеряет вклад LLM при том же базовом пороге, что у Hybrid. В API отдельного
режима ML-control нет. Hybrid оценивали офлайн по сохранённым ответам Qwen.
[Итоговый отчёт Test](reports/test/summary.json)

![F1 и Recall на общих поднаборах Test](docs/images/test_results.png)

### Гибридная стратегия

На Validation сравнили девять конфигураций маршрутизации. Ни одна не повысила
F1 на оригиналах или Recall на переформулировках относительно ML. Рабочий
экспериментальный маршрут **Non-scam-only** использует точную зону
`0.2472270816685495 <= score < 0.50`.

- `score < 0.2472270816685495` — решение `non_scam` по ML.
- Внутри зоны — классификация Qwen. При контролируемом отказе LLM сохраняется исходное решение ML.
- `score >= 0.50` — решение `scam` по ML.

`score` — оценка модели для класса Scam без калибровки на реальном трафике.
Целевой бюджет 5% использовался при выборе конфигурации на Validation.
Фактическая доля вызовов зависит от входного потока.

На Test из **822 объектов** в зону попали **39**. Из них для **36** был
доступен валидный ответ LLM, для **3** сработал fallback, включая один
контекстный пропуск. Изменённых итоговых меток относительно ML-control
**0**. ML-only выбран по умолчанию, поскольку прирост от каскада не
подтвердился, а обращения к LLM требуют дополнительных вычислений и
доступного Ollama. Все три режима доступны.
[Сравнение каскадов](reports/hybrid/validation/strategy_comparison.csv)

## Архитектура приложения

```mermaid
flowchart TD
    client["Swagger UI / HTTP-клиент"]
    subgraph api ["Контейнер API"]
        http["FastAPI · приём запроса"]
        service["PredictionService"]
        predictor["Predictor"]
        mode{"Режим"}
        ml["ML-only"]
        llm["LLM-only"]
        hybrid["Hybrid"]
        model["Word TF-IDF + Logistic Regression"]
        route{"Оценка ML в зоне?"}
        llmclient["LLM Client"]
        fallback["Fallback на исходную метку ML"]
        result["Результат классификации"]
        save["FastAPI · сохранение результата POST"]
        repo["PredictionRepository"]
        response["FastAPI · ответ"]

        http --> service --> predictor --> mode
        mode --> ml
        mode --> llm
        mode --> hybrid
        ml --> model
        hybrid --> model
        model -->|"ML-only · порог 0,45"| result
        model -->|"Hybrid · оценка ML"| route
        route -->|"Вне зоны · порог 0,50"| result
        route -->|"Внутри зоны"| llmclient
        llm --> llmclient
        llmclient -->|"Валидный ответ"| result
        llmclient -->|"Отказ в Hybrid"| fallback --> result
        result -->|"Возврат из Predictor"| service
        service -->|"Результат для обработчика"| save
        save --> repo
    end
    subgraph host ["Хостовая система"]
        ollama["Ollama / Qwen"]
    end
    subgraph database ["Контейнер PostgreSQL"]
        pg["PostgreSQL"]
    end
    volume[("Постоянный volume")]

    client -->|"HTTP-запрос"| http
    llmclient <-->|"HTTP · запрос и ответ"| ollama
    repo -->|"Транзакция записи"| pg
    pg --- volume
    repo -->|"Запись подтверждена"| response
    response -->|"Успешный HTTP-ответ"| client
```

Для `POST /api/v1/predict` обработчик получает результат от
`PredictionService`, сохраняет его через `PredictionRepository` и затем
возвращает успешный ответ. PostgreSQL хранит историю. Инференс выполняется
через Predictor.

## Технологический стек

| Назначение | Технологии |
|---|---|
| Обработка данных | pandas, NumPy, Hugging Face Hub |
| Классическое ML | scikit-learn, CatBoost, joblib |
| NLP и эмбеддинги | TF-IDF, Sentence Transformers, Transformers, PyTorch, all-MiniLM-L6-v2 |
| LLM | Qwen3 4B, Ollama, HTTPX |
| Визуализация | Matplotlib |
| Backend | FastAPI, Uvicorn, Pydantic, Pydantic Settings |
| База данных | PostgreSQL 16, SQLAlchemy, psycopg, Alembic |
| Инфраструктура | Docker, Docker Compose |
| Тестирование | pytest, pytest-cov |
| Инструменты разработки | Python 3.12, Poetry, Ruff, Git |

## Структура репозитория

```text
.
├── src/
│   └── hybrid_scam_detection/
│       ├── api/
│       ├── data/
│       ├── hybrid/
│       ├── llm/
│       ├── ml/
│       └── predictor.py
├── tests/
│   ├── data/
│   ├── ml/
│   ├── llm/
│   ├── hybrid/
│   ├── api/
│   └── integration/
├── reports/
├── docs/
│   ├── experiments.md
│   └── images/
├── alembic/
├── docker/
└── compose.yaml
```

## Установка и запуск

Понадобятся **Python 3.12**, **Poetry**, Docker с Compose v2 и авторизованный
доступ к ScamBench. Команды выполняются из корня клона в Unix-совместимой
оболочке. Для работы API достаточно обучить одну модель Word TF-IDF.
Обучение остальных моделей, расчёт эмбеддингов и итоговые эксперименты
для запуска API не требуются.

### 1. Получить данные и обучить модель

Примите условия доступа к файлам на [странице ScamBench](https://huggingface.co/datasets/Shouninger/ScamBench).
При входе в CLI используйте токен Hugging Face с правом чтения.

```bash
poetry install --with research
poetry run hf auth login
```

```bash
revision=48c8cb284a7f454644f4006103587da13c05a2ed
mkdir -p artifacts &&
local_reports="$(mktemp -d "$PWD/artifacts/setup.XXXXXX")" &&
poetry run python -m hybrid_scam_detection.data.download --revision "$revision" &&
poetry run python -m hybrid_scam_detection.data.prepare \
  --manifest "data/raw/$revision/manifest.json" \
  --report-dir "$local_reports/preparation" &&
poetry run python -m hybrid_scam_detection.data.split \
  --manifest "data/processed/$revision/manifest.json" \
  --report-dir "$local_reports/splitting" &&
poetry run python -m hybrid_scam_detection.ml.train \
  --manifest "data/splits/$revision/manifest.json" \
  --model logistic_word_tfidf \
  --report-dir "$local_reports/ml"
```

Отчёты этого запуска записываются в отдельный локальный каталог. Артефакты
для Compose создаются в `artifacts/models/` — `logistic_word_tfidf.joblib`
и `logistic_word_tfidf.metadata.json`. Обучение требует свободных выходных
путей. Если доверенная модель и её метаданные уже существуют, используйте
их либо обучите модель с отдельным `--model-dir` и укажите оба новых пути
в настройках.

Самостоятельно обученный артефакт может иметь другой SHA-256.
`ml.matches_research=false` означает, что он отличается от модели
финального исследования. API принимает локальную модель после проверки
структуры и SHA-256 по её метаданным. Исторические метрики относятся к
исходному исследовательскому артефакту.

### 2. Настроить окружение

```bash
test -e .env || cp .env.example .env
```

В `.env` проверьте `SCAM_API_PORT` (по умолчанию `8000`),
`SCAM_DB_PORT` (`55432`) и локальные учётные данные PostgreSQL.
Оба порта публикуются на `127.0.0.1`. При нестандартном пути модели задайте
**оба** параметра — `SCAM_ML_MODEL_PATH` и `SCAM_ML_METADATA_PATH`.
Compose подключает эти файлы только для чтения. [Пример настроек](.env.example)

**Опционально для LLM-only и Hybrid.** Запустите Ollama на хосте и загрузите модель.

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

API в контейнере обращается к `http://host.docker.internal:11434` по умолчанию.
Если этот адрес недоступен в вашей конфигурации Docker, задайте доступный из
контейнера адрес хостового Ollama через `SCAM_DOCKER_OLLAMA_BASE_URL`.
Для ML-only Ollama не нужна. При её недоступности Hybrid сохраняет решение ML.
[Настройка Ollama](https://docs.ollama.com/faq)

### 3. Собрать и запустить Compose

```bash
docker compose build api && docker compose up -d --wait
curl -fsS http://127.0.0.1:8000/health
```

Compose запускает PostgreSQL и применяет миграции через сервис `migrate`
до запуска API. Для стандартного порта [Swagger UI](http://127.0.0.1:8000/docs)
доступен по адресу `http://127.0.0.1:8000/docs`. При изменении
`SCAM_API_PORT` замените порт и в примерах запросов.

```bash
docker compose down
```

Эта команда сохраняет именованный том с историей предсказаний.

## REST API

| Метод и путь | Назначение |
|---|---|
| `GET /health` | Готовность ML и доступность PostgreSQL. |
| `GET /api/v1/model/info` | Информация о моделях, соответствие исследовательским артефактам и параметры маршрута. |
| `POST /api/v1/predict` | Классификация текста и сохранение результата. |
| `GET /api/v1/predictions` | История с пагинацией `limit` и `offset`. |
| `GET /api/v1/predictions/{id}` | Сохранённое предсказание по UUID. |

```bash
base=http://127.0.0.1:8000
curl -fsS "$base/health"
curl -fsS "$base/api/v1/model/info"

mode=ml  # Допустимые значения: ml, llm, hybrid.
curl -fsS -X POST "$base/api/v1/predict" \
  -H 'Content-Type: application/json' \
  -d "{\"text\":\"The library will be closed during the holiday weekend.\",\"mode\":\"$mode\"}"

curl -fsS "$base/api/v1/predictions?limit=5&offset=0"
# Подставьте id из ответа POST или списка истории.
prediction_id='<id>'
curl -fsS "$base/api/v1/predictions/$prediction_id"
```

Ответ содержит итоговую `label` и её источник `label_source` (`ml` или
`llm`). `ml_score` присутствует, если выполнялся ML-инференс. `llm_label`,
`explanation` и `red_flags` описывают валидный ответ LLM, если он получен.
`fallback_reason` указывает причину возврата к ML в Hybrid.
`latency_ms` измеряет классификацию в миллисекундах без записи в БД.

История хранит UUID, дату и время, режим, метку и её источник, ML-оценку,
метку LLM, причину fallback и задержку. Исходный текст, объяснение и
признаки мошенничества в историю не записываются.

## Тестирование

Последний локальный прогон — **303 passed, 16 skipped** офлайн при покрытии
**83%** и **16 passed** отдельно на PostgreSQL. Всего проверено **319**
тестовых сценариев.

GitHub Actions проверяет lock-файл, зависимости, код и форматирование через Ruff,
запускает офлайн-тесты с покрытием и отдельные интеграционные тесты PostgreSQL.
Независимый job проверяет конфигурацию Compose и собирает API-образ для Linux amd64.

```bash
poetry install --with research,dev
env -u SCAM_TEST_DB_NAME poetry run pytest --cov=hybrid_scam_detection -q
poetry run ruff check .
poetry run ruff format --check .
```

Для интеграционного набора предварительно создайте отдельную пустую базу
PostgreSQL с именем `test_scam_history` или другим именем с префиксом
`test_`. Пользователю нужны права на миграции в этой базе. Используйте
`SCAM_TEST_DB_NAME`, при необходимости также `SCAM_TEST_DB_HOST`,
`SCAM_TEST_DB_PORT`, `SCAM_TEST_DB_USER` и `SCAM_TEST_DB_PASSWORD`.
Тесты применяют и откатывают миграции в тестовой базе, поэтому запускать их
на основной базе приложения нельзя.

```bash
SCAM_TEST_DB_NAME=test_scam_history poetry run pytest -q -m integration tests/integration
```

## Выводы и ограничения

- Классическая модель показала высокий F1 внутри ScamBench. Сопоставление
  Train и Validation не выявило выраженного разрыва. Проверки групп,
  идентификаторов и текстов не обнаружили пересечений в проверенных формах.
- Уточнённая инструкция V2 и few-shot V3 не выполнили заранее заданные
  критерии улучшения относительно V1. [Отчёт V1](reports/llm/validation/summary.json) ·
  [Пилот инструкций](reports/llm/prompt_experiment/summary.json)
- Hybrid не улучшил результат ML-control. Синтетический аудит выявил
  ложные срабатывания Word TF-IDF на примерах другого распределения —
  восемь из восьми легитимных сообщений.

![Accuracy и False Positive Rate на ScamBench Test и в синтетическом аудите](docs/images/generalization.png)

Большинство Non-scam в ScamBench относится к трудоустройству и технической
поддержке. Классы различаются также по длине и формату текстов. Модель могла
частично опираться на эти закономерности и стиль обращения (shortcut learning).
Причинное влияние отдельных факторов не установлено. Аудит на 12 сообщениях
имеет диагностическое назначение. Репрезентативной внешней оценки на реальном
потоке нет. Проект предназначен для исследования и демонстрации API.
[Анализ ограничений](docs/experiments.md#анализ-ошибок-и-ограничения-исследования)

### Направления дальнейших исследований

1. Расширение разнообразия обучающих данных.
2. Независимая внешняя оценка качества.
3. Исследование контекстных классификаторов на основе предобученных Transformer-энкодеров.
4. Калибровка ML-оценок и совершенствование гибридной маршрутизации.
5. Сравнение качества и вычислительных затрат при одинаковых условиях инференса.

## Документация и источники

- [Методология, отчёты и воспроизведение экспериментов](docs/experiments.md).
- [Подготовка данных](reports/preparation/summary.json), [сравнение ML](reports/ml/validation/summary.json),
  [оценка Hybrid](reports/hybrid/validation/summary.json) и [итоговая оценка Test](reports/test/summary.json).

Авторы ScamBench — Huaye Li, Siyu Huang и Jinkyung Katie Park. Использована
ревизия `48c8cb284a7f454644f4006103587da13c05a2ed`. Исходные и обработанные
данные, а также бинарные модели остаются локальными.
[ScamBench на Hugging Face](https://huggingface.co/datasets/Shouninger/ScamBench) ·
[Публикация авторов](https://aclanthology.org/2026.findings-emnlp.404/) ·
[Лицензия датасета CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

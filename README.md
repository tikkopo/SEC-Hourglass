# House of Meanings / SEC v1.5 (Smart Evolutionary Cache)
[![DOI](https://zenodo.org)](https://doi.org/10.5281/zenodo.25645792)

**An architecture for self-evolving semantic memory, barcode filtering, and recipe compilation on top of language models without retraining their weights.**

* **Author of the concept and architecture:** Alexander Yu. Guzhov (Angarsk, Russia), 2026.
* **Core Principles:** Hourglass Topology (World A $\leftrightarrow$ Borderland $\leftrightarrow$ World B), Semantic Fusion Lines ($L_s$), Orthogonal "Surprise" Detector, Barcode Addressing, and Recipe Compilation.

## Core Concepts & Terminology

* **Hourglass Topology (World A $\leftrightarrow$ Borderland $\leftrightarrow$ World B):** Information enters from **World A** (raw reality: waves, pixels, text tokens), passes through the narrow **Borderland** (axis rotation into dimensionless invariants), and expands into **World B** (structured space of pure meanings and expert "apartments").
* **Semantic Fusion Lines ($L_s$):** Direct resonant bridges linking a physical or semantic property in World A with its dedicated expert "apartment" (normalized basis vector) in World B. When a signal matches an $L_s$ line, the system routes it instantly without brute-force recomputation.
* **Roofs & Dwellings:** **Dwellings** are the heavy original data blocks stored untouched at their addresses. **Roofs** are ultra-lightweight detector vectors ($L_s$) holding only a pure property and the address list of matching dwellings.
* **Barcode (`█░░██░`) & Recipe Compiler:** A query lights up resonant Roofs into a binary **barcode** to skip irrelevant storage. New thoughts that can be assembled from existing Roofs are stored as compact weighted **recipes** (e.g., `0.54*Ls_5 + 0.25*Ls_6`) with zero new weights allocated; genuinely novel phenomena trigger **"Surprise!"** and grow a new $L_s$ Roof from the pure orthogonal residual.
* deciphering of an abbreviation. **Smart Evolutionary Cash (SEC)**, abbreviation is written in Russian **Умно-Эволюционный Кэш (УЭК)** 

---

## Why Does This Matter? (30-Second Overview)

Classical neural networks and vector databases must **multiply a query against the entire mass of stored data**, even when 80% of the database is irrelevant to the task. Furthermore, teaching a model new concepts requires expensive weight fine-tuning that risks breaking existing capabilities.

**SEC (Smart Evolutionary Cache)** solves this as an external lightweight superstructure with **zero modifications to the base LLM weights**:
1. **Barcode Filtering ("Roofs & Dwellings"):** Ultra-lightweight detector vectors ("Roofs") sit above the knowledge base, storing only pure semantic properties and address lists of matching data. An incoming query touches only the Roofs first, lighting up a **barcode** (`█░░█░░`) and **skipping 40%–70% of irrelevant data** without computing a single dot product on it.
2. **Recipe Compiler (Memory Compression Without Loss):** When a new thought arrives, SEC first checks if it can be compiled as a **weighted recipe of existing Roofs** (e.g., `0.54*Ls_5 + 0.25*Ls_6`). If so, only a tiny pointer recipe is stored—no new weights are created. Only when a genuinely novel phenomenon triggers **"Surprise!"** does the system autonomously grow a new Roof from the pure orthogonal residual without supervision.
3. **"Do No Harm" Principle:** Base LLM weights remain completely frozen (`0%` modifications). If a topic is unfamiliar and the barcode is empty, the filter opens completely and passes control to the standard pipeline without distortion.

---

## Proven Benchmark Results (`SmolLM2-135M`, Single Pass, Zero Training)

| Metric | Classical Baseline | SEC v1.5 (Auto-Evolution) | Outcome |
| :--- | :---: | :---: | :---: |
| **Basis Vectors (20 diverse texts)** | 20 full vectors | **13 Roofs** + 7 Recipes | On-the-fly basis compression |
| **Memory Footprint (`float` count)** | 11,520 | **7,564** | **34.3% memory saved** even on a small set |
| **Search Compute Skipped** | 0% (brute force) | **40% – 70%** | **~58.0% of storage never checked** |
| **Top-1 Accuracy (100% Compiled)** | 5 / 5 (100%) | **5 / 5 (100%)** | **Zero accuracy loss** with originals removed |
| **Base LLM Weight Modifications** | Requires fine-tuning | **0% (Frozen)** | Full compatibility with existing LLMs |

> *Development Note:* This benchmark demonstrates the core **SEC-Hourglass / SEC v1.5** engine on the compact `SmolLM2-135M` model. The author is currently conducting private research on scaling the architecture to large models of the **Qwen3-4B+** class, building a universal shell for **navigation and accelerated learning** over latent states, cross-architecture **semantic communication interfaces (model-to-model telemetry)**, and hierarchical structures (**"Metropolises" of local semantic experts and imaginative reasoning**). A separate research track explores applying Semantic Fusion Lines ($L_s$) to multimodal and brain-computer interface (BCI) tasks.

---

## Quick Start Guide

### 1. Requirements
* Python 3.10+
* PyTorch (CPU or CUDA)
* `transformers` library (`pip install torch transformers safetensors`)
* Local directory with `SmolLM2-135M` weights (or HuggingFace model ID `"HuggingFaceTB/SmolLM2-135M"`)

### 2. Running the Demo Benchmark
1. Clone the repository and navigate to the project directory:
   ```bash
   git clone <YOUR_REPO_URL>
   cd SEC-Hourglass
   ```
2. Set the model path in the `MODEL_DIR` variable inside `SEC_v1_5_Demo.py` (you can set `"HuggingFaceTB/SmolLM2-135M"` for automatic download).
3. Run the script:
   ```bash
   python SEC_v1_5_Demo.py
   ```

### 3. Execution Log
```text
Loading weights: 100%|█████████████████████████████████████████████████████████████| 272/272 [00:00<00:00, 1799.31it/s]
╔══════════════════════════════════════════════════════════════════════════════╗
║        SEC v1.5: LIVE ROOF EVOLUTION & SEMANTIC RECIPE COMPILER              ║
╚══════════════════════════════════════════════════════════════════════════════╝
# 0 | res=1.00 | BC: █              | HOUSE INIT -> Anchor Roof Ls_1
# 1 | res=0.97 | BC: ░█             | SURPRISE!  -> New Roof Ls_2
# 2 | res=1.00 | BC: ░░█            | SURPRISE!  -> New Roof Ls_3
# 3 | res=0.98 | BC: ░░░█           | SURPRISE!  -> New Roof Ls_4
# 4 | res=0.92 | BC: ░░░░█          | SURPRISE!  -> New Roof Ls_5
# 5 | res=0.99 | BC: ░░░░░█         | SURPRISE!  -> New Roof Ls_6
# 6 | res=0.96 | BC: ░░░████        | SURPRISE!  -> New Roof Ls_7
# 7 | res=0.77 | BC: ░░░░██░        | RECIPE (0 weights) -> [0.54*Ls_5 + 0.25*Ls_6]
# 8 | res=0.92 | BC: ░░░░░░░█       | SURPRISE!  -> New Roof Ls_8
# 9 | res=0.82 | BC: ░░░░░░░█       | RECIPE (0 weights) -> [0.44*Ls_8]
#10 | res=0.84 | BC: ░░░░░░░█       | RECIPE (0 weights) -> [0.43*Ls_8]
#11 | res=0.81 | BC: ░░░░░░░█       | RECIPE (0 weights) -> [0.48*Ls_8]
#12 | res=0.95 | BC: █░░░░█░░█      | SURPRISE!  -> New Roof Ls_9
#13 | res=0.88 | BC: ░█░░░░░░██     | SURPRISE!  -> New Roof Ls_10
#14 | res=0.96 | BC: ░░░░░░░░░░█    | SURPRISE!  -> New Roof Ls_11
#15 | res=0.82 | BC: ░█░░░░░░██░    | RECIPE (0 weights) -> [0.49*Ls_9 + 0.21*Ls_10 + 0.12*Ls_2]
#16 | res=0.89 | BC: ░░░░░░░█░░░█   | SURPRISE!  -> New Roof Ls_12
#17 | res=0.90 | BC: ░░░░░░░█░░░██  | SURPRISE!  -> New Roof Ls_13
#18 | res=0.72 | BC: ░░░░░░░█░░░██  | RECIPE (0 weights) -> [0.51*Ls_13 + 0.34*Ls_12 + 0.20*Ls_8]
#19 | res=0.75 | BC: ░█░░█░░█░░░██  | RECIPE (0 weights) -> [0.46*Ls_13 + 0.31*Ls_12 + 0.18*Ls_2 + 0.12*Ls_8]

╔══════════════════════════════════════════════════════════════════════════════╗
║             BARCODE SEARCH CONSOLE (100% COMPILED FROM RECIPES)              ║
╚══════════════════════════════════════════════════════════════════════════════╝

Query   : "How do harmonic vibrations and energy loss work in mechanics?"
Barcode : [████░█░░░░░░░] -> Lit Roofs: Ls_1, Ls_2, Ls_3, Ls_4, Ls_6
Savings : [███████░░░░░] skipped   60% of storage (checked 8 of 20)
Match   : [Addr # 0 | sim=0.248] A pendulum swings back and forth under gravity with a steady natural frequency.

Query   : "Writing a Python training loop with gradients and tensors"
Barcode : [█░░███░░░░░█░] -> Lit Roofs: Ls_1, Ls_4, Ls_5, Ls_6, Ls_12
Savings : [███████░░░░░] skipped   60% of storage (checked 8 of 20)
Match   : [Addr # 5 | sim=0.440] Neural networks update weights using backpropagation and stochastic gradient descent.

Query   : "Peaceful silence and complete stillness in nature"
Barcode : [░░░░░░░█░░░░░] -> Lit Roofs: Ls_8
Savings : [████████░░░░] skipped   70% of storage (checked 6 of 20)
Match   : [Addr # 8 | sim=0.339] Mist hangs motionless over the silent mountain lake before sunrise.

Query   : "Supermassive black holes and stars in deep space"
Barcode : [░█░░░█░███░░░] -> Lit Roofs: Ls_2, Ls_6, Ls_8, Ls_9, Ls_10
Savings : [████░░░░░░░░] skipped   40% of storage (checked 12 of 20)
Match   : [Addr #15 | sim=0.362] Galaxies contain billions of stars rotating around a dense central core.

Query   : "Cooking a hot meal on the stove with spices"
Barcode : [░░░░░░░█░░░██] -> Lit Roofs: Ls_8, Ls_12, Ls_13
Savings : [███████░░░░░] skipped   60% of storage (checked 8 of 20)
Match   : [Addr #18 | sim=0.499] Pour hot water over roasted coffee beans and let the brew steep slowly.

╔══════════════════════════════════════════════════════════════════════════════╗
║                         FINAL EFFICIENCY PASSPORT                            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Basis Roofs: 13 instead of 20 vectors       │  Memory Saved:  34.3%         ║
║  Top-1 Accuracy (100% Compiled): 5/5 (100%)  │  LLM Weights Touched: 0%      ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

## How SEC-Hourglass / SEC v1.5 Works (Step-by-Step Mechanics)

```text
[INPUT SIGNAL / QUERY]  (World A -> Invariant Borderland -> World B)
       │
       ▼
(1) Multiply ONLY against lightweight "SEC Roofs" (kilobytes in size, LLM untouched)
       │
       ├──► Barcode lights up [█░░██░...] (known semantic axes):
       │      ├─► On Search: fetch ONLY addresses from lit Roofs (skips 40%–70% of storage)
       │      └─► On Ingest (Case 2): if reconstruction fidelity is high ->
       │            store a compact RECIPE (0.54*Ls_5 + 0.25*Ls_6), allocating zero new weights!
       │
       └──► Barcode is empty [░░░░░░] or high "Surprise!" (orthogonal residual):
              ├─► "Do No Harm" Principle (A * 1.0 = A): on an unfamiliar query, the filter
              │     opens completely, passing control to the standard pipeline.
              └─► On Live Learning (Case 1): the Conductor isolates the pure residual
                    and autonomously grows a new Roof Ls_new without retraining existing ones!
```

## Intuitive Explanation (Plain English)

Imagine you have a massive library containing 100,000 books.
How do conventional neural networks and vector databases work? To answer a single question, they **take your query and brute-force multiply it against all 100,000 books**, even when 80% of the library is completely unrelated. And if you want to teach a neural network something new, you must run expensive fine-tuning while risking damage to what it already knew.

### What Does "House of Meanings" (SEC-Hourglass) Do?

Instead of grinding data into a flat paste or retraining the model, we place a **smart, self-growing roof of pure meanings** on top of it:

1. **The "Barcode" Principle (Instant Filtering):**
   Ultra-lightweight "Detector Roofs" hang above the knowledge base (weighing thousands of times less than the data itself). When a query arrives, it touches only these Roofs first, lighting up a **visual barcode** (`█░░██░`) and **skipping 40%–70% of irrelevant data** without performing any compute on it.
2. **The "Recipe Compiler" Principle (Lossless Memory Compression):**
   When a new thought enters the system, SEC does not immediately allocate heavy memory for it. First, it asks: *"Can I assemble this thought as a recipe from the meanings I already have?"* (for example: `0.54*Ls_5 + 0.25*Ls_6`).
   * If yes—it stores a **tiny pointer recipe of 2–3 references** instead of a massive vector.
   * If it encounters something genuinely novel ("Surprise!")—it autonomously grows a new "Roof" from the pure residual without labels or supervision.
3. **The "Do No Harm" Principle:**
   The weights of the underlying neural network (`SmolLM2`, `Qwen`, etc.) are never modified (`0%` changes). When SEC encounters an unfamiliar topic, the filter opens completely, and the model operates normally with zero distortion.

### Hard Numbers on a Live Benchmark (`SmolLM2-135M`, Single Pass, Zero Training)

Even on a tiny 135M-parameter model and a small stream of 20 diverse texts (physics, code, nature, space, cooking), the system **autonomously, from scratch**:
* **Compressed the basis:** grew **13 semantic Roofs** instead of 20 full vectors, assembling the remaining 7 items as lightweight pointer recipes (**34.3% memory saved** even on a small set).
* **Filtered out noise:** during search, **an average of 58.0% of the database (40% to 70%) was never even checked**—filtered out at the entrance by the barcode.
* **Preserved 100% accuracy (5/5 Top-1 hits)**—even when we **completely deleted the original vectors** and "compiled" them on the fly from their semantic recipes!

---

# Дом Смыслов / УЭК v1.5 (Умно-Эволюционный Кэш)
**Архитектура самоэволюционирующей смысловой памяти, штрих-кодовой фильтрации и компиляции рецептов поверх языковых моделей без переобучения их весов.**

* **Автор концепта и архитектуры:** Гужов Александр Юрьевич (г. Ангарск), 2026 г.
* **Базовые принципы:** Топология «Песочных часов» (Мир A $\leftrightarrow$ Пограничье $\leftrightarrow$ Мир B), Линии Сращивания ($L_s$), ортогональный детектор «Удивления», штрих-кодовая адресация и компиляция рецептов.

## Ключевые концепты и терминология

* **Топология «Песочных часов» (Мир A $\leftrightarrow$ Пограничье $\leftrightarrow$ Мир B):** данные поступают из **Мира A** (сырая реальность: волны, пиксели, токены текста), проходят через узкое горлышко **Пограничья** (поворот осей в безразмерные инварианты) и раскрываются в **Мире B** (структурированное пространство чистых смыслов и «квартир-экспертов»).
* **Линии Сращивания смыслов ($L_s$):** прямые мосты-резонаторы, сращивающие конкретное свойство в Мире A с соответствующей нормированной «квартирой-экспертом» (базисным вектором) в Мире B. Когда сигнал попадает в резонанс с линией $L_s$, система маршрутизирует его напрямую без тяжёлого перебора всей базы.
* **Крыши и Жилища:** **Жилища** — тяжёлые исходные данные, лежащие нетронутыми по своим адресам. **Крыши** — сверхлёгкие векторы-детекторы ($L_s$), хранящие только чистое свойство и список адресов подходящих жилищ.
* **Штрих-код (`█░░██░`) и Компилятор рецептов:** запрос подсвечивает резонирующие Крыши в виде **штрих-кода**, мгновенно отсекая лишнюю базу. Новые мысли, которые можно собрать из уже известных Крыш, записываются как компактный **рецепт** (например, `0.54*Ls_5 + 0.25*Ls_6`) без создания новых весов; принципиально новые явления вызывают **«Удивление!»** и рождают новую Крышу $L_s$ из чистого ортогонального остатка.

---

## Зачем это нужно? (Объяснение за 30 секунд)

Классические нейросети и векторные базы при поиске или работе с длинной памятью вынуждены **перемножать запрос со всей массой данных подряд**, даже если 80% базы не относится к задаче. А обучение новым понятиям требует дорогого дообучения весов.

**УЭК (Умно-Эволюционный Кэш)** решает это как внешняя надстройка без изменения весов самой LLM:
1. **Штрих-кодовая фильтрация («Крыши и Жилища»):** над базой знаний формируются сверхлёгкие векторы-детекторы («Крыши»), хранящие только смысловое свойство и список адресов подходящих данных. Запрос сначала касается только Крыш, зажигает **штрих-код** (`█░░█░░`) и **отсекает 40–70% лишней базы** вообще без вычислений.
2. **Компилятор рецептов (экономия памяти):** когда поступает новая мысль, УЭК сначала проверяет, можно ли собрать её как **рецепт из уже известных Крыш** (например: `0.54*Ls_5 + 0.25*Ls_6`). Если да — сохраняется только крошечный рецепт-ссылка без создания новых весов. Если встречается принципиально новое явление («Удивление!») — система сама, без разметки, выращивает новую Крышу из чистого ортогонального остатка.
3. **Принцип «Не навреди»:** веса базовой модели остаются замороженными (`0%` изменений). Если тема незнакома и штрих-код пуст, фильтр полностью открывается, и модель работает в штатном режиме.

---

## Доказанные цифры на стенде (`SmolLM2-135M`, 1 проход без обучения)

| Метрика | Классический подход | УЭК v1.5 (Авто-эволюция) | Результат |
| :--- | :---: | :---: | :---: |
| **Базисные векторы (на 20 текстов)** | 20 полных векторов | **13 Крыш** + 7 рецептов | Ужатие базиса на лету |
| **Объём памяти (чисел `float`)** | 11 520 | **7 564** | **Экономия 34.3%** уже на малом наборе |
| **Отсев лишних проверок при поиске** | 0% (полный перебор) | **40% – 70%** | В среднем **~58% базы не проверяется** |
| **Точность Top-1 (100% Компиляция)** | 5 / 5 (100%) | **5 / 5 (100%)** | **Без потери точности** при удалении оригиналов |
| **Изменение весов базовой LLM** | Требует дообучения | **0% (заморожены)** | Полная совместимость с готовыми LLM |

> *Примечание о развитии проекта:* представленный стенд демонстрирует работу базового ядра SEC-Hourglass / УЭК v1.5 на компактной модели `SmolLM2-135M`. В настоящее время автор ведёт закрытые исследования по масштабированию архитектуры на крупные модели класса **Qwen3-4B+**, созданию универсальной оболочки навигации и ускоренного обучения поверх латентных состояний, межархитектурным интерфейсам обмена смыслами (телекоммуникации моделей), а также иерархическим структурам («Мегаполисам» локальных экспертов смыслов и образного мышления). Отдельное направление — применение Линий Сращивания ($L_s$) в мультимодальных и нейроинтерфейсных задачах.

---

## Инструкция по запуску

### 1. Требования
* Python 3.10+
* PyTorch (CPU или CUDA)
* Библиотека `transformers` (`pip install torch transformers safetensors`)
* Локальная папка с весами `SmolLM2-135M` (или ID модели с HuggingFace `HuggingFaceTB/SmolLM2-135M`)

### 2. Запуск демо-стенда
1. Склонируйте репозиторий и перейдите в папку проекта:
   ```bash
   git clone <URL_вашего_репозитория>
   cd <папка_репозитория>
   ```
2. Укажите путь к модели в переменной `MODEL_DIR` внутри файла `UEK_v1_5_Demo.py` (по умолчанию можно указать `"HuggingFaceTB/SmolLM2-135M"` для автоматической загрузки).
3. Запустите скрипт:
   ```bash
   python UEK_v1_5_Demo.py
   ```
### 3. Лог выполнения скрипта
```
Loading weights: 100%|█████████████████████████████████████████████████████████████| 272/272 [00:00<00:00, 1799.31it/s]
╔══════════════════════════════════════════════════════════════════════════════╗
║          УЭК v1.5: ЖИВАЯ ЭВОЛЮЦИЯ КРЫШ И КОМПИЛЯТОР РЕЦЕПТОВ СМЫСЛА          ║
╚══════════════════════════════════════════════════════════════════════════════╝
# 0 | ост=1.00 | ШК: █              | СТАРТ ДОМА -> Опорная Крыша Ls_1
# 1 | ост=0.97 | ШК: ░█             | УДИВЛЕНИЕ!       -> Новая Крыша Ls_2
# 2 | ост=1.00 | ШК: ░░█            | УДИВЛЕНИЕ!       -> Новая Крыша Ls_3
# 3 | ост=0.98 | ШК: ░░░█           | УДИВЛЕНИЕ!       -> Новая Крыша Ls_4
# 4 | ост=0.92 | ШК: ░░░░█          | УДИВЛЕНИЕ!       -> Новая Крыша Ls_5
# 5 | ост=0.99 | ШК: ░░░░░█         | УДИВЛЕНИЕ!       -> Новая Крыша Ls_6
# 6 | ост=0.96 | ШК: ░░░████        | УДИВЛЕНИЕ!       -> Новая Крыша Ls_7
# 7 | ост=0.77 | ШК: ░░░░██░        | РЕЦЕПТ (0 весов) -> [0.54*Ls_5 + 0.25*Ls_6]
# 8 | ост=0.92 | ШК: ░░░░░░░█       | УДИВЛЕНИЕ!       -> Новая Крыша Ls_8
# 9 | ост=0.82 | ШК: ░░░░░░░█       | РЕЦЕПТ (0 весов) -> [0.44*Ls_8]
#10 | ост=0.84 | ШК: ░░░░░░░█       | РЕЦЕПТ (0 весов) -> [0.43*Ls_8]
#11 | ост=0.81 | ШК: ░░░░░░░█       | РЕЦЕПТ (0 весов) -> [0.48*Ls_8]
#12 | ост=0.95 | ШК: █░░░░█░░█      | УДИВЛЕНИЕ!       -> Новая Крыша Ls_9
#13 | ост=0.88 | ШК: ░█░░░░░░██     | УДИВЛЕНИЕ!       -> Новая Крыша Ls_10
#14 | ост=0.96 | ШК: ░░░░░░░░░░█    | УДИВЛЕНИЕ!       -> Новая Крыша Ls_11
#15 | ост=0.82 | ШК: ░█░░░░░░██░    | РЕЦЕПТ (0 весов) -> [0.49*Ls_9 + 0.21*Ls_10 + 0.12*Ls_2]
#16 | ост=0.89 | ШК: ░░░░░░░█░░░█   | УДИВЛЕНИЕ!       -> Новая Крыша Ls_12
#17 | ост=0.90 | ШК: ░░░░░░░█░░░██  | УДИВЛЕНИЕ!       -> Новая Крыша Ls_13
#18 | ост=0.72 | ШК: ░░░░░░░█░░░██  | РЕЦЕПТ (0 весов) -> [0.51*Ls_13 + 0.34*Ls_12 + 0.20*Ls_8]
#19 | ост=0.75 | ШК: ░█░░█░░█░░░██  | РЕЦЕПТ (0 весов) -> [0.46*Ls_13 + 0.31*Ls_12 + 0.18*Ls_2 + 0.12*Ls_8]

╔══════════════════════════════════════════════════════════════════════════════╗
║             ПУЛЬТ ПОИСКА ПО ШТРИХ-КОДУ (100% КОМПИЛЯЦИЯ ИЗ РЕЦЕПТОВ)         ║
╚══════════════════════════════════════════════════════════════════════════════╝

Запрос : «How do harmonic vibrations and energy loss work in mechanics?»
Штрих-код: [████░█░░░░░░░] -> Зажглись: Ls_1, Ls_2, Ls_3, Ls_4, Ls_6
Экономия : [███████░░░░░] отсеяно   60% базы (проверено 8 из 20)
Ответ    : [Адрес # 0 | сходство=0.248] A pendulum swings back and forth under gravity with a steady natural frequency.

Запрос : «Writing a Python training loop with gradients and tensors»
Штрих-код: [█░░███░░░░░█░] -> Зажглись: Ls_1, Ls_4, Ls_5, Ls_6, Ls_12
Экономия : [███████░░░░░] отсеяно   60% базы (проверено 8 из 20)
Ответ    : [Адрес # 5 | сходство=0.440] Neural networks update weights using backpropagation and stochastic gradient descent.

Запрос : «Peaceful silence and complete stillness in nature»
Штрих-код: [░░░░░░░█░░░░░] -> Зажглись: Ls_8
Экономия : [████████░░░░] отсеяно   70% базы (проверено 6 из 20)
Ответ    : [Адрес # 8 | сходство=0.339] Mist hangs motionless over the silent mountain lake before sunrise.

Запрос : «Supermassive black holes and stars in deep space»
Штрих-код: [░█░░░█░███░░░] -> Зажглись: Ls_2, Ls_6, Ls_8, Ls_9, Ls_10
Экономия : [████░░░░░░░░] отсеяно   40% базы (проверено 12 из 20)
Ответ    : [Адрес #15 | сходство=0.362] Galaxies contain billions of stars rotating around a dense central core.

Запрос : «Cooking a hot meal on the stove with spices»
Штрих-код: [░░░░░░░█░░░██] -> Зажглись: Ls_8, Ls_12, Ls_13
Экономия : [███████░░░░░] отсеяно   60% базы (проверено 8 из 20)
Ответ    : [Адрес #18 | сходство=0.499] Pour hot water over roasted coffee beans and let the brew steep slowly.

╔══════════════════════════════════════════════════════════════════════════════╗
║                       ИТОГОВЫЙ ПАСПОРТ ЭФФЕКТИВНОСТИ                         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Базисные Крыши: 13 шт. вместо 20 векторов  │  Экономия памяти:  34.3%       ║
║  Точность Top-1 (100% Компиляция): 5/5 (100%) │  Веса LLM не тронуты (0%)    ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

## Как работает SEC-Hourglass / УЭК v1.5 (Пошаговая механика)

```text
[ВХОДНОЙ СИГНАЛ / ЗАПРОС]  (Мир A -> Пограничье инвариантов -> Мир B)
       │
       ▼
(1) Умножаем ТОЛЬКО на лёгкие «Крыши УЭК» (весят килобайты, не трогают LLM)
       │
       ├──► Штрих-код зажёгся [█░░██░...] (знакомые смысловые оси):
       │      ├─► При поиске: берём ТОЛЬКО адреса из зажжённых Крыш (отсев 40–70% базы)
       │      └─► При записи (Случай 2): если точность сборки высока ->
       │            сохраняем компактный РЕЦЕПТ (0.54*Ls_5 + 0.25*Ls_6), не плодя веса!
       │
       └──► Штрих-код пуст [░░░░░░] или высокое «Удивление!» (ортогональный остаток):
              ├─► Принцип «не навреди» (A * 1.0 = A): на незнакомом запросе фильтр
              │     полностью открывается, передавая управление в штатный конвейер.
              └─► При обучении на лету (Случай 1): Дирижёр выделяет чистый остаток
                    и сам выращивает новую Крышу Ls_new без переобучения старых!
```

## Альтернативное объяснение на пальцах

Представьте, что у вас есть огромная библиотека на 100 000 книг.
Как работают обычные нейросети и векторные базы? Чтобы найти ответ на один вопрос, они **берут ваш запрос и тупо перемножают его со всеми 100 000 книгами подряд**. Это дорого, долго и жрёт видеопамять. А если вы хотите научить нейросеть чему-то новому — её приходится долго дообучать, рискуя сломать то, что она уже умела.

### Что делает «Дом Смыслов» (SEC-Hourglass / УЭК)?

Вместо того чтобы перемалывать данные в плоский фарш или переобучать модель, мы ставим над ней **умную растущую крышу из чистых смыслов**:

1. **Принцип «Штрих-кода» (Мгновенная фильтрация):**
   Над базой знаний висят сверхлёгкие «Крыши-детекторы» (весят в тысячи раз меньше самой базы). Когда приходит запрос, он сначала касается только этих Крыш и зажигает **световой штрих-код** (`█░░██░`) и **отсекает 40%–70% лишней базы** вообще без вычислений.
2. **Принцип «Компилятора рецептов» (Экономия памяти без потери точности):**
   Когда в систему попадает новая мысль, УЭК не спешит выделять под неё тяжёлую память. Сначала он проверяет: *«А могу ли я собрать эту мысль как рецепт из тех смыслов, что у меня уже есть?»* (например: `0.54*Ls_5 + 0.25*Ls_6`).
   * Если может — он сохраняет **крошечный рецепт из 2–3 ссылок** вместо огромного вектора.
   * Если встречает что-то принципиально новое («Удивление!») — сам, без подсказок и разметки, выращивает новую «Крышу» из чистого остатка.
3. **Принцип «Не навреди»:**
   Веса самой нейросети (`SmolLM2`, `Qwen` и др.) не трогаются вообще (`0%` изменений). Если УЭК встречает незнакомую тему, фильтр полностью открывается, и модель работает в штатном режиме без малейших искажений.

### Сухие цифры на живом стенде (`SmolLM2-135M`, 1 проход без обучения)

Даже на крошечной модели (135M параметров) и на маленьком потоке из 20 разнородных текстов (физика, код, природа, космос, кулинария) система **сама, с чистого листа**:
* **Ужала базис:** вырастила **13 смысловых Крыш** вместо 20 полных векторов, а остальные 7 объектов собрала как лёгкие рецепты-ссылки (**экономия 34.3% памяти** уже на малом наборе).
* **Отсеяла балласт:** при поиске **в среднем 58.0% базы (от 40% до 70%) даже не проверялось** — отсекалось по штрих-коду на входе.
* **Сохранила 100% точность (5/5 попаданий Top-1)** — даже тогда, когда мы **вообще удалили оригинальные векторы** и на лету «скомпилировали» их заново из смысловых рецептов!

---

## Next Breakthrough: SEC-Teleport (v2.0)
See how a `3.7 KB` `.sec` experience capsule extracted from **`Qwen3-4B` (`2560D`)** is plugged into an incompatible **`SmolLM2-135M` (`576D`)** model with **zero gradient training** in the companion repository:
👉 **[SEC-Teleport: Zero-Shot Cross-Architecture Experience Teleportation](https://github.com/tikkopo/SEC-Teleport)**

---

## Intellectual Property & Non-Commercial Evaluation Notice

© 2026 Alexander Yu. Guzhov (Angarsk, Russia). All rights reserved.

The architecture, terminology (*SEC-Hourglass*, *Semantic Fusion Lines* $L_s$, *Detector Roofs*, *Recipes for Meaning*, *Barcode Addressing*), and source code (`SEC_v1_5_Demo.py`) in this repository are provided strictly for **academic review, educational study, and non-commercial local benchmarking**.

* **Commercial Use Prohibited Without License:** Any commercial deployment, integration into proprietary software/services, or derivative commercial licensing requires prior written permission and a non-exclusive/commercial license agreement from the author.
* **Next-Generation Production Architecture:** For streaming KV-cache offloading and **13.3x TTFT acceleration** on larger models (`Qwen3-4B+`), see the companion repository: [SEC-KV-Navigator](https://github.com/tikkopo/SEC-KV-Navigator).

---

## Уведомление об авторских правах и условиях использования

© 2026 Гужов Александр Юрьевич (г. Ангарск, Россия). Все права защищены.

Архитектура, терминология (*SEC-Hourglass / Дом Смыслов*, *Линии сращивания смыслов* $L_s$, *Крыши-детекторы*, *Рецепты Смыслов*, *Штрих-кодовая адресация*) и исходный код (`SEC_v1_5_Demo.py`), представленные в данном репозитории, опубликованы исключительно для **научного ознакомления, изучения и некоммерческого тестирования**.

* **Запрет коммерческого использования без соглашения:** любое коммерческое внедрение, интеграция в проприетарные продукты/сервисы или сублицензирование допускаются только на основании предварительного письменного соглашения с автором (неисключительные / коммерческие права).
* **Развитие архитектуры (v3.0):** потоковый KV-кэш и **ускорение TTFT в 13.3 раза** на моделях класса `Qwen3-4B+` представлены в репозитории [SEC-KV-Navigator](https://github.com/tikkopo/SEC-KV-Navigator).

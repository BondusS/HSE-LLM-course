# Домашнее задание 4. Full fine-tuning и LoRA

Сравниваем, как `Qwen/Qwen2.5-1.5B-Instruct` ведёт себя после полного fine-tuning и после LoRA на одном и том же text-to-SQL датасете, и как на качество влияют `r`, `alpha`, `dropout` и `target_modules`.

Код воспроизводит оба эксперимента. Веса, кэш Hugging Face и сам прогон в сдачу не входят: их считает арендованная машина с A100. Каталоги `data/` и `outputs/` перечислены в корневом `.gitignore`.

## Датасет

Вариант А. [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context): 78 577 английских пар «схема и вопрос → один SQL», колонки `question`, `context`, `answer`, лицензия CC-BY-4.0, архив около 22 МБ. Собран из очищенных WikiSQL и Spider: схема лежит в `context` как `CREATE TABLE`, сырых строк таблицы нет.

Пример с карточки датасета:

- вопрос: How many heads of the departments are older than 56?
- схема: `CREATE TABLE head (age INTEGER)`
- ответ: `SELECT COUNT(*) FROM head WHERE age > 56`

Короткий ответ даёт exact match, по которому соседние конфигурации LoRA различимы. Открытый instruction-корпус вроде Dolly оставил бы свободные ответы: ROUGE на них плохо отделяет `r=8` от `r=16`, а длинный контекст раздувает и память полного AdamW, и время аренды. Три примера уже замороженного train попадают в блок результатов после `prepare_data.py`.

Один сплит на все модели, seed 42. Пустые `question`, `context` или `answer` выкидываются до перемешивания. Дальше берутся 16 000 train, 500 validation и 500 test. Остальной корпус не используется: сетка из 17 прогонов должна уложиться в одну аренду. Индексы, revision и sha256 файлов пишет `prepare_data.py` в `data/manifest.json`.

Validation нужна только для eval loss по эпохам. Ранней остановки нет: все модели учатся ровно 2 эпохи.

## Промпт и маска

Один промпт для всех моделей. System: «ровно один SQLite-запрос, без пояснений и markdown». User: схема и вопрос. Assistant: SQL. Loss только на реплике assistant, включая `<|im_end|>`, без `<|im_start|>assistant`.

В шаблоне Qwen2.5 нет тегов `{% generation %}`. `formatting.py` разрезает общую ветку user/system/assistant так же, как в HomeWork3: текст, который рисует шаблон, не меняется, теги только задают маску. Перед обучением `train.py` проверяет три первых train-примера и выходит, если маска пустая или в неё попал system prompt.

## Метрики

1. Нормализованный exact match на 500 test. Нижний регистр, схлопнутые пробелы, одна хвостовая точка с запятой. Это качество на задаче дообучения. `b>2` и `b > 2` не считаются одним ответом; token F1 такой зазор видит.
2. Accuracy на фиксированных 200 вопросах MMLU: по 50 из `abstract_algebra`, `formal_logic`, `global_facts`, `college_chemistry`, seed 42, 0-shot, жадная буква A–D. System prompt нейтральный, не SQL. Это не полный MMLU, а один и тот же срез для всех моделей: не разучилась ли модель чужой инструкции.

С тех же SQL-генераций, без второго прохода: token F1 и доля ответов, которые являются одним SQL-запросом без пояснения, markdown и второго statement.

Декодирование жадное: у Instruct по умолчанию `do_sample=True`, поэтому `do_sample=False` передаётся явно. Стоп — `<|im_end|>`. Промпты берутся из замороженного jsonl, токенизатор — исходный Instruct, один на все модели.

Ручная проверка — первые 8 тестовых примеров, одни и те же для base, full FT и baseline LoRA. `eval.py` пишет их в `outputs/manual.md`, `make_report.py` переносит в блок результатов. Качественный разбор — в «Выводах», после просмотра файла.

## Протокол обучения

Общее для full FT и всех LoRA:

| Параметр | Значение | Зачем так |
|---|---|---|
| модель | `Qwen/Qwen2.5-1.5B-Instruct` | условие задания |
| эпохи | 2 | один бюджет шагов, без ранней остановки |
| effective batch | 16 | микробатч разный, шаг оптимизатора один |
| `max_length` | 512 | SQL короткий; обрезка, если она есть, общая |
| scheduler | cosine, warmup 5% | как в HomeWork3 |
| optimizer | `adamw_torch_fused` | полные состояния Adam, не 8-bit |
| dtype | bf16, tf32 | A100 |
| seed | 42 | тот же сплит и тот же порядок батчей |
| loss | assistant only, без packing | packing в TRL 0.23 с этой маской не смешивается |

Разное намеренно, это часть сравнения стоимости:

| | learning rate | микробатч | gradient checkpointing |
|---|---|---|---|
| full FT | `2e-5` | 1 × 16 | включён: AdamW 1.5B на 40 ГБ |
| LoRA | `1e-4` | 8 × 2 | выключен: учится только адаптер |

`2e-5` — то же значение, что у полного дообучения Instruct в HomeWork3. Для LoRA выше: учатся новые матрицы, их масштаб ещё умножается на `alpha / r`. QLoRA и 4-bit в протокол не входят.

Если full FT не влезет в 40 ГБ, прогон записывается как ошибка и очередь идёт дальше. Оптимизатор молча не подменяется. Повтор той же конфигурации: `python train.py --name full_ft --output-dir outputs/runs/full_ft` после того, как runner уберёт неуспешный каталог, либо `python run_experiments.py --only full_ft --force`.

## Сетка LoRA

Baseline: `r=16`, `alpha=32`, `dropout=0.05`, `target_modules=q_proj,k_proj,v_proj,o_proj`, `bias=none`. Это уже «все attention», отдельный такой прогон не дублируется. Масштаб адаптера — `alpha / r`; у baseline он равен 2.

Дальше меняется один фактор. Две комбинации держат `alpha / r = 2` и меняют ранг, чтобы ранг не путать с масштабом.

| Прогон | Что меняется | r | alpha | dropout | target_modules |
|---|---|---:|---:|---:|---|
| full_ft | все веса | — | — | — | все параметры |
| lora_baseline | точка отсчёта | 16 | 32 | 0.05 | q_proj, k_proj, v_proj, o_proj |
| lora_r_4 | r | 4 | 32 | 0.05 | q_proj, k_proj, v_proj, o_proj |
| lora_r_8 | r | 8 | 32 | 0.05 | q_proj, k_proj, v_proj, o_proj |
| lora_r_32 | r | 32 | 32 | 0.05 | q_proj, k_proj, v_proj, o_proj |
| lora_r_64 | r | 64 | 32 | 0.05 | q_proj, k_proj, v_proj, o_proj |
| lora_alpha_8 | alpha | 16 | 8 | 0.05 | q_proj, k_proj, v_proj, o_proj |
| lora_alpha_16 | alpha | 16 | 16 | 0.05 | q_proj, k_proj, v_proj, o_proj |
| lora_alpha_64 | alpha | 16 | 64 | 0.05 | q_proj, k_proj, v_proj, o_proj |
| lora_alpha_128 | alpha | 16 | 128 | 0.05 | q_proj, k_proj, v_proj, o_proj |
| lora_dropout_0 | dropout | 16 | 32 | 0 | q_proj, k_proj, v_proj, o_proj |
| lora_dropout_0_1 | dropout | 16 | 32 | 0.1 | q_proj, k_proj, v_proj, o_proj |
| lora_dropout_0_2 | dropout | 16 | 32 | 0.2 | q_proj, k_proj, v_proj, o_proj |
| lora_targets_qv | modules | 16 | 32 | 0.05 | q_proj, v_proj |
| lora_targets_attn_mlp | modules | 16 | 32 | 0.05 | attention и gate_proj, up_proj, down_proj |
| lora_r8_alpha16 | r и alpha, масштаб 2 | 8 | 16 | 0.05 | q_proj, k_proj, v_proj, o_proj |
| lora_r32_alpha64 | r и alpha, масштаб 2 | 32 | 64 | 0.05 | q_proj, k_proj, v_proj, o_proj |

## Запуск

На арендованной машине, из каталога `HomeWork4`. Образ уже содержит torch; скрипт его не переустанавливает. Колесо torch с PyPI собрано под CUDA 13 и на более старом драйвере не встаёт.

```bash
bash run_on_a100.sh smoke
bash run_on_a100.sh all
bash run_on_a100.sh only full_ft lora_baseline
```

`smoke` — 2 шага full FT и baseline LoRA на 64 примерах, без сохранения весов. Он ловит пустую маску и OOM до ночной очереди. `all` — подготовка данных, 17 прогонов, оценка, рисунки, подстановка чисел в блок ниже. Повтор пропускает прогон, у которого `summary.json` уже со `status=ok`. Неуспешный каталог runner переименовывает в `.stale` и запускает заново. Упавший конфиг очередь не останавливает.

По частям:

```bash
python prepare_data.py
python run_experiments.py --only full_ft lora_baseline
python eval.py --all
python plot_results.py
python make_report.py
```

Оценка base не требует обучения: `python eval.py --name base`. Ориентир на A100 40 ГБ — несколько часов на всю сетку при 2 эпохах, не сутки.

Локально, без скачивания модели и датасета:

```bash
python formatting.py
python metrics.py
python experiments.py
python -m py_compile prepare_data.py train.py run_experiments.py eval.py plot_results.py make_report.py
```

## Файлы

| Файл | Зачем |
|---|---|
| `prepare_data.py` | скачивает датасет и срез MMLU, замораживает сплит |
| `formatting.py` | промпты и теги `{% generation %}` |
| `metrics.py` | exact match, token F1, буква MMLU |
| `experiments.py` | сетка из 17 прогонов |
| `train.py` | один прогон и `summary.json` |
| `run_experiments.py` | очередь, пропуск уже успешных, запись ошибки |
| `eval.py` | base, full FT, адаптеры; `outputs/manual.md` |
| `plot_results.py` | рисунки в `figures/` |
| `make_report.py` | подставляет числа в блок результатов |
| `requirements.txt` | зависимости поверх уже стоящего torch |
| `run_on_a100.sh` | smoke, вся сетка или выбранные имена |

Корневой `Dockerfile` здесь не используется: он собирает только HomeWork2.

`summary.json` каждого прогона хранит конфиг, число обучаемых параметров, время `train()`, пик `torch.cuda.max_memory_allocated`, пик `nvidia-smi`, loss по эпохам, версии библиотек и revision модели. Метрики лежат отдельно в `outputs/eval/<name>/metrics.json`.

<!-- RESULTS:START -->

Числа ниже собраны из `outputs/runs/*/summary.json` и `outputs/eval/*/metrics.json`.
Выводы по ним — в разделе «Выводы», его этот скрипт не заполняет.

## Где считалось

GPU: NVIDIA RTX A6000, 47.4 ГиБ. Версии из summary.json: torch 2.8.0a0+5228986c39.nv25.06, transformers 4.56.1, trl 0.23.1, peft 0.17.1, datasets 3.6.0, cuda 12.9.

## Данные прогона

Revision датасета: `9d80a6a118b838d9defc3798d659a54a2ac2ff37`. Непустых строк: 78577 из 78577. Взяты 16000 train / 500 validation / 500 test, seed 42.

Длины train после шаблона: p50=114, p95=148, max=248. Доля длиннее 512: 0.000. Обрезка общая для всех прогонов, `max_length` не менялся.

Маска на первом train-примере: 24 токенов assistant из 111. plain branch: line; tool branch: missing; SQL rows have no tool calls, so the unpatched tool branch is unused.

Три примера замороженного train:

### Пример 1

Вопрос: What type is the school located in Macon, Georgia?

```
CREATE TABLE table_1973842_1 (type VARCHAR, location VARCHAR)
```

Ответ: `SELECT type FROM table_1973842_1 WHERE location = "Macon, Georgia"`

### Пример 2

Вопрос: what is the lowest rank when the constituency is edinburgh northern and leith and the swing to gain is less than 4.16?

```
CREATE TABLE table_name_61 (rank INTEGER, constituency VARCHAR, swing_to_gain VARCHAR)
```

Ответ: `SELECT MIN(rank) FROM table_name_61 WHERE constituency = "edinburgh northern and leith" AND swing_to_gain < 4.16`

### Пример 3

Вопрос: Tell me the constructor for david coulthard

```
CREATE TABLE table_name_10 (constructor VARCHAR, driver VARCHAR)
```

Ответ: `SELECT constructor FROM table_name_10 WHERE driver = "david coulthard"`

## Сравнение base, full FT и baseline LoRA

| Модель | exact match | token F1 | один SQL | MMLU | обучаемые | минуты | torch ГиБ | nvidia-smi ГиБ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0.162 (81/500) | 0.838 | 0.990 | 0.400 (80/200) | — | — | — | — |
| full_ft | 0.788 (394/500) | 0.981 | 1.000 | 0.410 (82/200) | 1 543 714 304 (100.0000%) | 68.2 | 12.82 | 13.36 |
| lora_baseline | 0.772 (386/500) | 0.978 | 1.000 | 0.395 (79/200) | 4 358 144 (0.2815%) | 13.8 | 11.37 | 12.31 |

### Loss по эпохам: full_ft

| Эпоха | train loss | eval loss |
|---:|---:|---:|
| 1 | 0.031 | 0.022 |
| 2 | 0.018 | 0.021 |

Train loss в этой таблице — последняя точка лога на эпохе, не среднее по эпохе. Среднее за весь прогон лежит в `train_metrics.train_loss`.

### Loss по эпохам: lora_baseline

| Эпоха | train loss | eval loss |
|---:|---:|---:|
| 1 | 0.035 | 0.031 |
| 2 | 0.029 | 0.027 |

Train loss в этой таблице — последняя точка лога на эпохе, не среднее по эпохе. Среднее за весь прогон лежит в `train_metrics.train_loss`.

## Сетка LoRA и full FT

| Прогон | фактор | exact | token F1 | один SQL | MMLU | обучаемые | минуты | torch ГиБ | статус |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| full_ft | full | 0.788 (394/500) | 0.981 | 1.000 | 0.410 (82/200) | 1 543 714 304 (100.0000%) | 68.2 | 12.82 | ok |
| lora_baseline | baseline | 0.772 (386/500) | 0.978 | 1.000 | 0.395 (79/200) | 4 358 144 (0.2815%) | 13.8 | 11.37 | ok |
| lora_r_4 | r | 0.762 (381/500) | 0.977 | 1.000 | 0.380 (76/200) | 1 089 536 (0.0705%) | 13.8 | 11.31 | ok |
| lora_r_8 | r | 0.776 (388/500) | 0.976 | 1.000 | 0.390 (78/200) | 2 179 072 (0.1410%) | 13.7 | 11.33 | ok |
| lora_r_32 | r | 0.774 (387/500) | 0.977 | 1.000 | 0.410 (82/200) | 8 716 288 (0.5615%) | 13.8 | 11.45 | ok |
| lora_r_64 | r | 0.772 (386/500) | 0.978 | 1.000 | 0.390 (78/200) | 17 432 576 (1.1167%) | 13.9 | 11.61 | ok |
| lora_alpha_8 | alpha | 0.744 (372/500) | 0.976 | 1.000 | 0.390 (78/200) | 4 358 144 (0.2815%) | 13.8 | 11.37 | ok |
| lora_alpha_16 | alpha | 0.766 (383/500) | 0.978 | 1.000 | 0.395 (79/200) | 4 358 144 (0.2815%) | 13.8 | 11.37 | ok |
| lora_alpha_64 | alpha | 0.782 (391/500) | 0.979 | 1.000 | 0.410 (82/200) | 4 358 144 (0.2815%) | 13.8 | 11.37 | ok |
| lora_alpha_128 | alpha | 0.792 (396/500) | 0.981 | 1.000 | 0.380 (76/200) | 4 358 144 (0.2815%) | 13.8 | 11.37 | ok |
| lora_dropout_0 | dropout | 0.776 (388/500) | 0.979 | 1.000 | 0.400 (80/200) | 4 358 144 (0.2815%) | 13.4 | 11.06 | ok |
| lora_dropout_0_1 | dropout | 0.772 (386/500) | 0.978 | 1.000 | 0.405 (81/200) | 4 358 144 (0.2815%) | 13.8 | 11.37 | ok |
| lora_dropout_0_2 | dropout | 0.768 (384/500) | 0.977 | 1.000 | 0.405 (81/200) | 4 358 144 (0.2815%) | 13.8 | 11.37 | ok |
| lora_targets_qv | target_modules | 0.752 (376/500) | 0.977 | 1.000 | 0.395 (79/200) | 2 179 072 (0.1410%) | 12.7 | 10.85 | ok |
| lora_targets_attn_mlp | target_modules | 0.796 (398/500) | 0.981 | 1.000 | 0.420 (84/200) | 18 464 768 (1.1820%) | 17.9 | 13.48 | ok |
| lora_r8_alpha16 | combination | 0.764 (382/500) | 0.977 | 1.000 | 0.395 (79/200) | 2 179 072 (0.1410%) | 13.7 | 11.33 | ok |
| lora_r32_alpha64 | combination | 0.780 (390/500) | 0.980 | 1.000 | 0.400 (80/200) | 8 716 288 (0.5615%) | 13.7 | 11.45 | ok |

![Base, full FT и baseline LoRA](figures/exact_match.png)

![Сетка LoRA](figures/lora_sweeps.png)

![Время и пик памяти](figures/cost.png)

## Ручные примеры

# Ручная проверка

Одинаковые 8 тестовых примеров для base, full FT и baseline LoRA.
Качественный разбор пишется в README после просмотра этих ответов.

## 1. row 0

**Вопрос**

Which organizations were founded in 1972, but became WOSM members until 1977?

**Схема**

```
CREATE TABLE table_104858_1 (name_of_member_organization VARCHAR, year_member_organization_was_founded VARCHAR, year_current_scouting_organization_joined_wosm VARCHAR)
```

**Эталон**

```
SELECT name_of_member_organization FROM table_104858_1 WHERE year_member_organization_was_founded = "1972" AND year_current_scouting_organization_joined_wosm = "1977"
```

**base**

```
SELECT name_of_member_organization FROM table_104858_1 WHERE year_member_organization_was_founded = '1972' AND year_current_scouting_organization_joined_wosm <= '1977'
```

**full_ft**

```
SELECT name_of_member_organization FROM table_104858_1 WHERE year_member_organization_was_founded = "1972" AND year_current_scouting_organization_joined_wosm < 1977
```

**lora_baseline**

```
SELECT name_of_member_organization FROM table_104858_1 WHERE year_member_organization_was_founded = "1972" AND year_current_scouting_organization_joined_wosm < 1977
```

## 2. row 1

**Вопрос**

What opponent has april 10 as the date?

**Схема**

```
CREATE TABLE table_name_14 (opponent VARCHAR, date VARCHAR)
```

**Эталон**

```
SELECT opponent FROM table_name_14 WHERE date = "april 10"
```

**base**

```
SELECT opponent FROM table_name_14 WHERE date = 'april 10'
```

**full_ft**

```
SELECT opponent FROM table_name_14 WHERE date = "april 10"
```

**lora_baseline**

```
SELECT opponent FROM table_name_14 WHERE date = "april 10"
```

## 3. row 2

**Вопрос**

How many audition city's are there with an episode air date of June 24, 2010?

**Схема**

```
CREATE TABLE table_27615445_1 (audition_city VARCHAR, episode_air_date VARCHAR)
```

**Эталон**

```
SELECT COUNT(audition_city) FROM table_27615445_1 WHERE episode_air_date = "June 24, 2010"
```

**base**

```
SELECT COUNT(audition_city) FROM table_27615445_1 WHERE episode_air_date = 'June 24, 2010'
```

**full_ft**

```
SELECT COUNT(audition_city) FROM table_27615445_1 WHERE episode_air_date = "June 24, 2010"
```

**lora_baseline**

```
SELECT COUNT(audition_city) FROM table_27615445_1 WHERE episode_air_date = "June 24, 2010"
```

## 4. row 3

**Вопрос**

What was the highest pick for Penn State?

**Схема**

```
CREATE TABLE table_name_57 (pick__number INTEGER, college VARCHAR)
```

**Эталон**

```
SELECT MAX(pick__number) FROM table_name_57 WHERE college = "penn state"
```

**base**

```
SELECT MAX(pick__number) FROM table_name_57 WHERE college = 'Penn State'
```

**full_ft**

```
SELECT MAX(pick__number) FROM table_name_57 WHERE college = "penn state"
```

**lora_baseline**

```
SELECT MAX(pick__number) FROM table_name_57 WHERE college = "penn state"
```

## 5. row 4

**Вопрос**

How many clubs remained when there were 4 winners from the previous round?

**Схема**

```
CREATE TABLE table_29566686_1 (clubs_remaining VARCHAR, winners_from_previous_round VARCHAR)
```

**Эталон**

```
SELECT clubs_remaining FROM table_29566686_1 WHERE winners_from_previous_round = 4
```

**base**

```
SELECT COUNT(clubs_remaining) FROM table_29566686_1 WHERE winners_from_previous_round = '4'
```

**full_ft**

```
SELECT clubs_remaining FROM table_29566686_1 WHERE winners_from_previous_round = "4"
```

**lora_baseline**

```
SELECT COUNT(clubs_remaining) FROM table_29566686_1 WHERE winners_from_previous_round = "4"
```

## 6. row 5

**Вопрос**

What is the lowest Not Outs with an average lower than 31.25, fewer than 13 matches, and fewer than 327 runs?

**Схема**

```
CREATE TABLE table_name_8 (not_outs INTEGER, runs VARCHAR, average VARCHAR, matches VARCHAR)
```

**Эталон**

```
SELECT MIN(not_outs) FROM table_name_8 WHERE average < 31.25 AND matches < 13 AND runs < 327
```

**base**

```
SELECT MIN(not_outs) FROM table_name_8 WHERE average < 31.25 AND matches < 13 AND runs < 327
```

**full_ft**

```
SELECT MIN(not_outs) FROM table_name_8 WHERE average < 31.25 AND matches < 13 AND runs < 327
```

**lora_baseline**

```
SELECT MIN(not_outs) FROM table_name_8 WHERE average < 31.25 AND matches < 13 AND runs < 327
```

## 7. row 6

**Вопрос**

What is the Street Address of the Building with 17 Floors?

**Схема**

```
CREATE TABLE table_name_70 (street_address VARCHAR, floors VARCHAR)
```

**Эталон**

```
SELECT street_address FROM table_name_70 WHERE floors = 17
```

**base**

```
SELECT street_address FROM table_name_70 WHERE floors = '17'
```

**full_ft**

```
SELECT street_address FROM table_name_70 WHERE floors = "17"
```

**lora_baseline**

```
SELECT street_address FROM table_name_70 WHERE floors = "17"
```

## 8. row 7

**Вопрос**

Who was eliminated by being pinned after a spear at  22:50?

**Схема**

```
CREATE TABLE table_29692554_2 (wrestler VARCHAR, method_of_elimination VARCHAR, time VARCHAR)
```

**Эталон**

```
SELECT wrestler FROM table_29692554_2 WHERE method_of_elimination = "Pinned after a spear" AND time = "22:50"
```

**base**

```
SELECT wrestler FROM table_29692554_2 WHERE method_of_elimination = "pinned" AND time = "22:50" AND REPLACE(method_of_elimination, "after", "") = "spear";
```

**full_ft**

```
SELECT wrestler FROM table_29692554_2 WHERE method_of_elimination = "Pinned after a spear" AND time = "22:50"
```

**lora_baseline**

```
SELECT wrestler FROM table_29692554_2 WHERE method_of_elimination = "Pinned after a spear" AND time = "22:50"
```

<!-- RESULTS:END -->

## Выводы

Считалось на NVIDIA RTX A6000, 48 ГБ; в `summary.json` объём карты — 47.4 ГиБ. Все 17 прогонов завершились со `status=ok`, метрики есть у base и у каждого прогона. Самый высокий пик `nvidia-smi` по сетке — 14.66 ГиБ у `lora_targets_attn_mlp`.

### 1. Кто выучил SQL

Base: exact match 0.162 (81/500), token F1 0.838, один SQL в 0.990 генераций. Full FT: 0.788 (394/500), token F1 0.981, один SQL в 1.000. Baseline LoRA: 0.772 (386/500), token F1 0.978, один SQL в 1.000. У всех 17 дообученных прогонов доля одного SQL равна 1.000.

Дообучение поднимает exact match с 0.162 в полосу 0.744–0.796. Нижняя точка сетки — `lora_alpha_8` (0.744), верхняя — `lora_targets_attn_mlp` (0.796). Подъём от base до худшей точки сетки — 0.582, ширина самой сетки — 0.052.

Разрыв base между token F1 0.838 и exact match 0.162 совпадает с тем, что видно на ручных примерах: каркас `SELECT` уже верный, а кавычки, регистр литерала или оператор расходятся с эталоном. Нормализация exact match — нижний регистр, схлопнутые пробелы и одна хвостовая точка с запятой; кавычки остаются частью сравнения.

Full FT выше baseline LoRA на 8 точных ответов из 500 и на 0.003 по token F1. По loss full FT ниже: средний train loss 0.033 против 0.042, eval loss в конце второй эпохи 0.021 против 0.027. Более плотная подгонка под распределение SQL даёт эти 8 ответов.

### 2. MMLU

На тех же 200 вопросах base набирает 0.400 (80/200), full FT — 0.410 (82/200), baseline LoRA — 0.395 (79/200). Вся сетка лежит между 0.380 и 0.420, то есть 76–84 верных ответа. Относительно base это сдвиг от −4 до +4. Нижний край — `lora_r_4` и `lora_alpha_128` (по 76), верхний — `lora_targets_attn_mlp` (84). Срез чужой инструкции остаётся рядом с base. Это 200 вопросов, не полный MMLU, и сдвиг на несколько ответов здесь ширина среза.

### 3. Цена

Оба режима делают 2000 шагов оптимизатора: 2 эпохи, 16 000 примеров, effective batch 16. Learning rate и микробатч разные по протоколу выше: full FT `2e-5`, микробатч 1 и gradient checkpointing; LoRA `1e-4`, микробатч 8, без checkpointing.

Full FT обучает все 1 543 714 304 параметра за 68.2 минуты, пик torch 12.82 ГиБ, пик nvidia-smi 13.36 ГиБ. Baseline LoRA обучает 4 358 144 параметра (0.2815%) за 13.8 минуты, пик torch 11.37 ГиБ, пик nvidia-smi 12.31 ГиБ. Шаг full FT занимает около 2.04 с, шаг baseline LoRA — около 0.41 с. Пики памяти при этом рядом: checkpointing и микробатч 1 держат полный AdamW около 13 ГиБ, LoRA в тех же 12 ГиБ держит активации батча 8. Самый высокий пик по сетке — 14.66 ГиБ из 47.4. Цена расходится по числу обучаемых весов и по времени шага.

### 4. Сетка

Среди одиночных факторов сильнее всего двигают exact match `alpha` (372→396 ответов) и `target_modules` (376→398). Сетка `r` при `alpha=32` двигает его на 7 ответов (381→388), `dropout` — на 4 (384→388).

**`r` при `alpha=32`.** Exact match лежит в полосе 0.762–0.776. У r=4 он 0.762 и MMLU 0.380, у r=8 — 0.776, у r=16, 32 и 64 — 0.772, 0.774 и 0.772. Время 13.7–13.9 минуты, пик torch растёт с 11.31 до 11.61 ГиБ, обучаемые параметры — с 1 089 536 до 17 432 576. Масштаб `alpha/r` на этой сетке меняется вместе с рангом: у r=4 он равен 8, у r=64 — 0.5. Ранг и масштаб здесь смешаны.

**Комбинации с `alpha/r = 2`.** `lora_r8_alpha16` — 0.764, baseline r=16 — 0.772, `lora_r32_alpha64` — 0.780. При фиксированном масштабе рост ранга от 8 до 32 добавляет 8 точных ответов. Тот же r=8 при масштабе 4 (`lora_r_8`, alpha=32) даёт 0.776, выше чем r=8 при масштабе 2. В этом диапазоне масштаб двигает SQL сильнее удвоения ранга.

**`alpha` при r=16.** Exact match растёт вместе с alpha: 0.744, 0.766, 0.772, 0.782, 0.792 при alpha 8, 16, 32, 64 и 128. Это 372, 383, 386, 391 и 396 точных ответов при тех же 4 358 144 параметрах, 13.8 минутах и пике torch 11.37 ГиБ. Средний train loss падает с 0.049 до 0.035 и подходит к full FT (0.033). У `lora_alpha_128` exact match 0.792 (на 2 ответа выше full FT) и token F1 0.981; MMLU 0.380 (76/200) — нижний край среза.

**`dropout`.** Значения 0, 0.05, 0.1 и 0.2 дают exact match 0.776, 0.772, 0.772 и 0.768. MMLU остаётся в полосе 0.395–0.405. При dropout 0 прогон занимает 13.4 минуты, пик torch 11.06 ГиБ.

**`target_modules`.** Только `q_proj` и `v_proj`: exact match 0.752, 2 179 072 параметра (0.1410%), 12.7 минуты, пик torch 10.85 ГиБ. Это самая дешёвая точка, на 10 точных ответов ниже baseline. Все проекции attention — baseline, 0.772. Attention плюс MLP (`gate_proj`, `up_proj`, `down_proj`): exact match 0.796 (398/500), token F1 0.981, MMLU 0.420 (84/200), 18 464 768 параметров (1.1820%), 17.9 минуты, пик torch 13.48 ГиБ, пик nvidia-smi 14.66 ГиБ. На 12 точных ответов выше baseline и на 4 выше full FT. Это лучший exact match и лучший MMLU во всей сетке.

### 5. Что предпочтительнее

Для этого text-to-SQL предпочтителен LoRA на attention и MLP, `lora_targets_attn_mlp`. Exact match 0.796 выше full FT (0.788), MMLU на срезе 0.420 выше full FT (0.410), обучается 1.1820% весов, `train()` занимает 17.9 минуты против 68.2. По exact match full FT третий в сетке, после attention+MLP (0.796) и `lora_alpha_128` (0.792).

По пику памяти attention+MLP дороже full FT: 14.66 ГиБ против 13.36. LoRA здесь идёт батчем 8 без checkpointing. Оба пика далеко от 47.4 ГиБ карты.

Если адаптер остаётся на attention, сильнее всего двигает `alpha`. `lora_alpha_64` даёт exact match 0.782 и MMLU 0.410 при цене baseline: 13.8 минуты и 0.2815% параметров. `lora_alpha_128` доводит exact match до 0.792 и token F1 до 0.981; MMLU на срезе при этом 0.380.

Для одного прогона достаточно baseline LoRA: exact match 0.772, 13.8 минуты, 4 358 144 обучаемых параметра, MMLU 0.395. Full FT остаётся способом получить чекпоинт без адаптера. По exact match и по времени шага удачный LoRA его перекрывает: те же 2000 шагов занимают 68.2 минуты против 13.8 у baseline и 17.9 у attention+MLP.

### 6. Восемь ручных примеров

В каждом из восьми примеров base, full FT и baseline LoRA отвечают одним оператором `SELECT`, без пояснения и markdown.

Примеры 2, 3 и 4 (дата `april 10`, `COUNT` по городу прослушивания, `MAX(pick)` для Penn State). Base ставит одинарные кавычки и сохраняет регистр из вопроса (`'Penn State'`). Full FT и LoRA повторяют эталон: двойные кавычки и нижний регистр (`"penn state"`).

Пример 6, `MIN(not_outs)` с тремя неравенствами, совпал у всех трёх, включая base.

Пример 1, организации 1972 года и формулировка until 1977. Эталон — два равенства, на 1972 и на 1977. Base пишет `<= '1977'`, full FT и LoRA пишут `< 1977` без кавычек. Столбец выбран верно, оператор из until уводит все три ответа от равенства.

Пример 5, «How many clubs remained…». Эталон выбирает столбец `clubs_remaining`, число 4 без кавычек. Base и LoRA ставят `COUNT(clubs_remaining)`. Full FT оставляет столбец и пишет `"4"`: столбец верный, от эталона остаются кавычки вокруг 4. На остальных семи примерах full FT и baseline LoRA выдают один и тот же текст.

Пример 7, адрес дома с 17 этажами. Эталон — `floors = 17`. Base пишет `'17'`, оба дообучения — `"17"`. Столбец и число те же, все три ответа расходятся с эталоном кавычками.

Пример 8, рестлер и метод `Pinned after a spear` в 22:50. Full FT и LoRA совпадают с эталоном. Base режет литерал до `"pinned"` и добавляет `REPLACE(...)`. Хвостовую точку с запятой метрика снимает; промах даёт предикат.

Ручная проверка стыкуется с метриками: base уже собирает SQL, дообучение подтягивает кавычки, регистр и часть литералов к стилю датасета. Оставшиеся промахи — формулировка until, `COUNT` там, где число уже лежит в столбце, и кавычки у числового литерала.

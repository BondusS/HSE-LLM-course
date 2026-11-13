# Homework 5: RL для function calling

Обучение только RL (без SFT) модели `Qwen/Qwen3.5-2B` ревизии `15852e8c16360a2fea060d615a32b45270f8a8fc` на `Team-ACE/ToolACE`. Метрика — `overall` из нетронутого `Task/evaluate.py`. Перед оценкой LoRA сливается в полные веса.

Seed: `42`. Ревизия ToolACE — та, которую `prepare_data.py` запишет в `data/manifest.json` в момент подготовки. Её нет, пока скрипт не запускали.

Локально проверяются только юнит-тесты. Веса, ToolACE и Docker-образ здесь не скачиваются. PDF-отчёт пишется после прогонов.

## Локально

```bash
python3 tests/test_reward.py
python3 tests/test_prepare.py
```

## A100

Сборку запускать из `HomeWork5/`, не из корня репозитория. Корневой `Dockerfile` относится к другой домашке.

```bash
docker build -t rlvr-homework .
docker run --rm -it --gpus device=0 --ipc=host -v "$PWD":/workspace -v rlvr-hf-cache:/cache rlvr-homework
bash run_on_a100.sh
```

Скрипт делает симлинки на `Task/evaluate.py` и `Task/bfcl.jsonl`, гоняет тесты, готовит данные, сверяет парсер с vLLM, делает один smoke-шаг, считает baseline, затем три обучения, merge и eval. `evaluate.py` и `bfcl.jsonl` не редактировать.

Если smoke падает по памяти или vLLM не принимает VLM, во всех трёх конфигах одновременно поставить `vllm_gpu_memory_utilization` в `0.3`. `per_device_train_batch_size` не опускать до 1, пока эффективный батч делится на `num_generations`.

## Три прогона

Общие настройки: LoRA r=16, alpha=32, dropout=0, lr `1e-5`, 4 генерации, batch 4, grad accum 4, completion 512, temperature 1, beta 0, 400 шагов, eval каждые 100 шагов на 64 промптах, colocated vLLM при 0.4 памяти GPU. Одна ось меняется между прогонами.

- `rl1`, `configs/rl1_grpo_shaped.json`: классический GRPO и shaped-награда. Гипотеза: частичный балл даёт ненулевой advantage на почти верных вызовах.
- `rl2`, `configs/rl2_drgrpo_shaped.json`: Dr. GRPO (`loss_type=dr_grpo`, `scale_rewards=none`) и та же награда. Гипотеза: без деления на std и с фиксированным Tmax длинные уточнения не занижаются относительно коротких вызовов.
- `rl3`, `configs/rl3_grpo_binary.json`: GRPO и бинарная награда. Гипотеза: плотная награда лучше exact match.

TRL 1.16 по умолчанию учит DAPO. Скрипт явно ставит `grpo` или `dr_grpo` и выходит, если такого значения нет.

## Награда

Пустой, обрезанный или сломанный XML даёт 0. Пустая генерация не считается успешным отказом от вызова.

Если золотого вызова нет, награда 1 только при непустом тексте без вызовов и без битой разметки. Если вызов нужен, а разобранных вызовов нет, награда 0. Иначе

`shaped = 0.3 * name_f1 + 0.7 * mean_arg_acc`

`name_f1` — multiset F1 имён. При F1 = 0 награда 0. `mean_arg_acc` усредняет точность аргументов только по сопоставленным вызовам одного имени: верные ключи золота делятся на число золотых ключей плюс лишние ключи предсказания. Бинарная награда равна 1 только для верного отказа от вызова или когда и F1, и точность аргументов равны 1.

## Куда пишутся результаты

- `results/base/metrics.json`, `results/base/predictions.jsonl`
- `results/rl1/`, `results/rl2/`, `results/rl3/` — те же два файла
- `checkpoints/rl1`, `checkpoints/rl2`, `checkpoints/rl3` — полные веса
- `outputs/<run>/reward_log.jsonl`, `best_checkpoint.json`
- `data/manifest.json`, `data/eda.json`, `data/token_stats.json`

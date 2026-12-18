# Этап 5: техническая ошибка сериализации и исправленный протокол GPU

## Сохранённая первая попытка

По [протоколу 31](31_stage5_gpu_protocol.md) запущена проверка CUDA и
сохранения оптимизированного графа. Провайдер CUDA активировался,
профиль подтвердил CUDA-свёртки и attention. Однако сериализованный
CUDA-граф содержит внутреннюю операцию `MemcpyFromHost` без стандартной
ONNX-схемы. `onnx.checker` отказал до проверки эквивалентности и latency.
Этот кандидат не принят как корректный экспорт и не подключён к сайту.

Артефакты сохранены в `reports/experiments/stage5_onnx_gpu/`:
исходный протокол, профиль, `failed.json` и снимок измерительного кода.
Неудачный файл `_cuda_optimized.onnx` не перезаписывается и не удаляется.
Нет оснований считать эту попытку отрицательным результатом по скорости:
измерения скорости ещё не состоялись.

## Что меняется в новой попытке

Единственная корректировка сборки кандидата:

1. Сериализация с CPUExecutionProvider, ORT_ENABLE_EXTENDED.
2. Исключены CUDA-служебные операции и аппаратно-зависимый уровень NCHWc.
3. Обязательны стандартный ONNX checker, opset≥17 и dynamic batch.
4. Затем исходный и оптимизированный графы исполняются CUDA provider
   с одинаковым ORT_ENABLE_ALL, FP32 и отключённым TF32.

Модель сайта и исходный ONNX не меняются. Оптимизированный кандидат
может содержать contrib-операции ONNX Runtime и не объявляется универсальным
экспортом для любого другого ONNX-движка.

Все остальные условия протокола 31 остаются прежними: те же веса,
три стратегии исполнения, 81 проверка точности, batch, времена, классы,
seed, прогревы, число измерений, таймер и ограничения выводов.
Дорогие FID/обучение не запускаются. Для пары resident/resident_optimized
проверяется именно эффект предварительно оптимизированного графа;
host/resident также меняет устройство семплера и RNG.

Новый каталог: `reports/experiments/stage5_onnx_gpu_v2/`.
Новый кандидат: `models/conditional_three_attn8_ema999_epoch0200_optimized_fp32.onnx`.

```bash
PYTHONPATH=/tmp/opencode/coursework-ort-gpu-1.32.0 .venv/bin/python -m src.benchmark_onnx_gpu \
  --model models/conditional_three_attn8_ema999_epoch0200.onnx \
  --checkpoint runs/conditional_three_attn8_ema999_200/epoch_0200_ema.pt \
  --optimized-model models/conditional_three_attn8_ema999_epoch0200_optimized_fp32.onnx \
  --output reports/experiments/stage5_onnx_gpu_v2 \
  --runs 100 --component-runs 300 --warmup 20 --threads 4
```

Прежние протоколы, неудачный кандидат, CPU-результаты, веса и экспорты
не исправляются задним числом. В рабочей `.venv` остаётся CPU Runtime.

# Что влияет на качество в опубликованных DDPM

[К общему обзору исследования](README.md)

Чтобы не перебирать настройки вслепую, мы сравнили нашу небольшую
U-Net с авторскими DDPM-реализациями. Выяснилось, что совпадение
формул ещё не означает сопоставимую модель: у авторов глубже сеть,
есть attention и EMA, а бюджеты обучения значительно больше.

Это обзор оснований для следующих опытов, а не обещание повторить
качество статьи. EMA и один attention-блок мы позднее проверили
[отдельно](21_three_class_ema_protocol.md); увеличение глубины и AdaGN
пока не проверялись. Приведённые ниже отличия описывают состояние
нашей модели **до** этих улучшений.

## Цель обзора

Сопоставлены наша реализация и первичные источники: оригинальный DDPM,
Improved DDPM и Guided Diffusion. Код проекта, веса и результаты не менялись;
обучение и оценка не запускались. Это обзор источников, не новый эксперимент.

## Основные различия

| Компонент | Текущий проект | Опубликованные реализации |
| --- | --- | --- |
| Размер U-Net | 2 041 155 параметров, width=64 | Оригинальный CIFAR-10 DDPM: около 35.7M, width=128; опубликованный Improved DDPM CIFAR-10 checkpoint обозначен как 50M |
| Глубина | По одному блоку на 32/16/8 и в decoder | Оригинал: четыре масштаба, несколько residual blocks на масштабе, дополнительные middle blocks |
| Attention | Нет | Оригинал: на 16×16 и в середине; улучшенные модели используют multi-head attention |
| EMA | Нет | Improved DDPM: обновление EMA после optimizer step, для генерации рекомендуются EMA-веса, типичный decay=0.9999 |
| Условие времени/класса | Сумма embeddings, additive injection в блоки | Сумма embeddings также применяется авторами; Improved/Guided Diffusion используют scale/shift после GroupNorm |
| Бюджет | 70 400 optimizer steps на 200 эпохах | Приведённый CIFAR-10 Improved DDPM checkpoint: 500 000 steps, batch=128 |
| Learning rate | ReduceLROnPlateau по noise MSE, теперь минимум 1e-5 | В оригинальном скрипте lr=2e-4 с warmup=5000; в Improved DDPM нет ReduceLROnPlateau по validation MSE |
| Регуляризация | AdamW с неуказанным weight_decay, то есть PyTorch default=0.01; dropout нет | Improved DDPM train loop явно задаёт weight_decay=0 по умолчанию; CIFAR-конфигурации используют dropout |

Сопоставление 500 000 и 70 400 шагов даёт отношение около 7.1, но это не
равные вычислительные бюджеты: отличаются размер модели, split и другие
настройки. Нельзя обещать воспроизведение качества статьи простым увеличением
эпох текущей маленькой U-Net.

## Что подтверждено источниками

### EMA

README Improved DDPM прямо рекомендует EMA-checkpoint вместо обычных весов,
указывая на лучшее качество образцов. Это мотивирует отдельную проверку,
но не даёт численного прогноза выигрыша для нашей модели. EMA должна
обновляться во время обучения; корректно восстановить её по четырём старым
checkpoint нельзя. Сравнивать нужно обычные и EMA-веса одной эпохи одной
новой траектории, при одинаковой генерации.

### AdaGN / scale-shift conditioning

Guided Diffusion, раздел 3.1, таблица 3: AdaGN даёт FID 13.06 против 15.08
для Addition + GroupNorm. Это абляция на ImageNet 128×128, 700K итераций,
а не измерение на CIFAR-10 и не обещание такого же выигрыша у нас.

Сумма class embedding и timestep embedding сама по себе корректна:
Improved DDPM, раздел 5, использует тот же принцип. В нашем блоке иной
порядок conv/norm/activation, поэтому он не идентичен даже контрольному
блоку опубликованной абляции. Слабое разделение кошки и собаки требует
диагностики, но не доказывает ошибку сложения embeddings.

### Архитектура и attention

Guided Diffusion, раздел 3, таблицы 1–2: multi-head attention,
multi-resolution attention и residual up/downsampling улучшают FID
в исследованных ImageNet-условиях. Не всякая модификация полезна:
rescaling residual connections в их таблице 1 ухудшил результат.
У оригинального DDPM attention уже присутствует — это не только
добавление более поздних моделей. Для нас отсутствие attention и меньшая
глубина — обоснованные кандидаты на проверку, не установленная причина.

### Cosine и learned variance — не универсальное решение размытия

Improved DDPM, таблица 2, CIFAR-10, 500K итераций:
при T=4000 и L_simple FID linear=2.90, cosine=3.05.
Следовательно, cosine не гарантирует улучшения FID даже у авторов.
Learned variance с hybrid loss особенно полезна для генерации с меньшим
числом DDPM-шагов; её добавление меняет loss и выход модели, а не является
простой настройкой имеющегося epsilon-only предсказателя.

Публикуемые CIFAR-10 FID около 3 получены другим протоколом: 50K генераций
и reference из полного train. Их нельзя напрямую вычитать из нашего FID
на 5000 validation-изображениях. Они показывают, что разрешение 32×32
само по себе не обрекает DDPM на размытые неузнаваемые изображения.

## Рекомендуемая последовательность

1. Сначала дешёвая проверка меток и влияния класса в PyTorch и ONNX.
2. Новый запуск прежней U-Net с накоплением EMA; обычные веса той же эпохи
   служат контролем. Не менять одновременно scheduler, optimizer и архитектуру.
3. Отдельно проверить scale/shift conditioning либо attention, один фактор
   за опыт. При большем числе параметров явно учитывать эту разницу.
4. Если приоритет — получить существенно более сильный демонстрационный
   baseline, взять за ориентир компактную версию опубликованной U-Net.
   Изменение глубины, ширины, attention и residual blocks вместе называть
   сравнением архитектурных конфигураций, не чистым эффектом attention.
5. Дополнительный бюджет обучения проверять отдельно от архитектуры.

Основной протокол сохраняется: фиксированная эпоха, одинаковые данные,
split, seed, batch, optimizer/lr, остановка и FID; без SR. Любой новый
опыт — только в новой папке. Готовые чужие веса могут быть внешним
ориентиром, но не результатом собственного обучения курсовой.

## Источники

- [Оригинальный CIFAR-10 training script](https://github.com/hojonathanho/diffusion/blob/master/scripts/run_cifar.py): ширина, scales, blocks, attention, warmup, dropout, комментарий о 35.7M.
- [Оригинальная U-Net](https://github.com/hojonathanho/diffusion/blob/master/diffusion_tf/models/unet.py): структура residual/attention blocks.
- [Improved DDPM: статья](https://arxiv.org/html/2102.09672): разделы 3–6, таблица 2 и приложение A.
- [Improved DDPM: README](https://github.com/openai/improved-diffusion): рекомендация EMA и CIFAR-10 checkpoints/configs.
- [Improved DDPM: train loop](https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/train_util.py): EMA, lr annealing, weight_decay.
- [Improved DDPM: model defaults](https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/script_util.py): scale-shift и attention.
- [Guided Diffusion: статья](https://arxiv.org/html/2105.05233): архитектурные абляции и AdaGN, раздел 3.

Ссылки на GitHub указывают на ветки, а не зафиксированные commit.
Перед заимствованием реализации нужно зафиксировать revision и лицензию;
в рамках обзора чужой код в проект не копировался.

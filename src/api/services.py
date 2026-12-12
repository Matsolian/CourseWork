"""Сценарии генерации и просмотра SR. Не зависят от FastAPI и HTTP Request."""

from contextlib import contextmanager
from functools import partial
import logging
import time

from PIL import Image
import torch

from ..data import CIFAR_CLASSES
from ..dataset_preview import load_validation_examples
from ..super_resolution import upscale
from .config import RUNTIME_NAME
from .images import encode_grid, image_to_batch
from .runtime import ModelRuntime
from .schemas import GenerateRequest

logger = logging.getLogger('uvicorn.error')


class ServiceError(Exception):
    """Ожидаемая ошибка сценария; HTTP-ответ из неё создаёт приложение."""

    def __init__(self, status_code, detail):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@contextmanager
def exclusive_processing(runtime, busy_message):
    if not runtime.lock.acquire(blocking=False):
        raise ServiceError(429, busy_message)
    try:
        yield
    finally:
        runtime.lock.release()


def enhance_image(runtime, images, padding=2):
    start = time.perf_counter()
    enhanced = upscale(runtime.sr_session, images)
    seconds = time.perf_counter() - start
    return encode_grid(torch.from_numpy(enhanced), padding=padding), seconds


class GenerationService:
    def __init__(self, runtime: ModelRuntime):
        self.runtime = runtime

    def _validate(self, request):
        runtime = self.runtime
        if runtime.session is None:
            raise ServiceError(503, runtime.error)
        if runtime.conditional and request.class_id is None:
            raise ServiceError(422, 'Выбери класс изображения')
        if runtime.conditional and request.class_id not in runtime.class_ids:
            raise ServiceError(422, 'Этот класс не поддерживается загруженной моделью')
        if not runtime.conditional and request.class_id is not None:
            raise ServiceError(422, 'Загруженная модель безусловная. Для выбора класса обучи и экспортируй conditional_unet.')
        if request.super_resolution and runtime.sr_session is None:
            raise ServiceError(503, runtime.sr_error)
        if request.steps > runtime.diffusion.steps:
            raise ServiceError(422, 'Число шагов больше числа шагов обученной модели')

    def generate(self, request: GenerateRequest):
        self._validate(request)
        runtime = self.runtime
        with exclusive_processing(runtime, 'Генерация уже идёт. Дождись её завершения.'):
            predict = partial(runtime.predict_noise, class_id=request.class_id)
            start = time.perf_counter()
            images = runtime.diffusion.sample(
                predict, request.count, request.steps, request.sampler, request.seed,
            )
            seconds = time.perf_counter() - start
            original = (images + 1) / 2
            enhanced_image, sr_seconds = None, None
            if request.super_resolution:
                enhanced_image, sr_seconds = enhance_image(runtime, original.numpy(), padding=8)
            logger.info('sampler=%s steps=%s count=%s class_id=%s seconds=%.3f',
                request.sampler, request.steps, request.count, request.class_id, seconds)
            return {
                'image': encode_grid(original),
                'enhanced_image': enhanced_image,
                'sr_seconds': sr_seconds,
                'sr_model': runtime.config.sr_path.name if request.super_resolution else None,
                'class_id': request.class_id,
                'class_name': CIFAR_CLASSES[request.class_id] if request.class_id is not None else None,
                'seconds': seconds,
                'model': runtime.config.model_path.name,
                'runtime': RUNTIME_NAME,
            }


class DatasetPreviewService:
    def __init__(self, runtime: ModelRuntime):
        self.runtime = runtime
        self._data = None

    def _load_data(self):
        if self._data is None:
            try:
                self._data = load_validation_examples(self.runtime.config.data_path)
            except (OSError, RuntimeError, ValueError) as error:
                logger.exception('Не удалось открыть локальный CIFAR-10 для просмотра SR')
                raise ServiceError(503, 'Локальный CIFAR-10 не найден или повреждён. '
                    'Подготовь датасет по README; просмотр ничего не скачивает автоматически.') from error
        return self._data

    def example(self, class_id, index):
        runtime = self.runtime
        with exclusive_processing(runtime, 'Обработка уже идёт. Дождись её завершения.'):
            dataset, by_class = self._load_data()
            indices = by_class[class_id]
            if index >= len(indices):
                raise ServiceError(404, 'Пример с таким номером отсутствует')
            dataset_index = indices[index]
            image, label = dataset[dataset_index]
            if label != class_id:
                raise ServiceError(500, 'Метка примера не совпала с выбранным классом')
            original = image_to_batch(image)
            bicubic = image_to_batch(image.resize((128, 128), Image.Resampling.BICUBIC))
            enhanced_image, seconds = None, None
            if runtime.sr_session is not None:
                enhanced_image, seconds = enhance_image(runtime, original)
            return {
                'image': encode_grid(torch.from_numpy(original)),
                'bicubic_image': encode_grid(torch.from_numpy(bicubic)),
                'enhanced_image': enhanced_image,
                'class_id': class_id,
                'class_name': CIFAR_CLASSES[class_id],
                'index': index,
                'total': len(indices),
                'dataset_index': dataset_index,
                'dataset': 'CIFAR-10',
                'split': 'validation',
                'split_seed': 42,
                'classes': [{'id': i, 'name': name} for i, name in enumerate(CIFAR_CLASSES)],
                'sr_model': runtime.config.sr_path.name if enhanced_image is not None else None,
                'sr_seconds': seconds,
                'sr_detail': runtime.sr_error,
                'runtime': RUNTIME_NAME,
            }

    def clear(self):
        self._data = None

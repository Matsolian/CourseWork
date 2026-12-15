"""FastAPI: HTML-интерфейс и генерация через ONNX Runtime на CPU."""

import base64
from contextlib import asynccontextmanager
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import threading
import time

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
import numpy as np
import onnxruntime as ort
from PIL import Image
from pydantic import BaseModel, Field
import torch
from torchvision.utils import make_grid

from .diffusion import Diffusion
from .data import CIFAR_CLASSES, conditional_class_ids
from .super_resolution import DEFAULT_PATH, upscale
from .history import read_histories
from .dataset_preview import load_validation_examples

ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger('uvicorn.error')


class GenerateRequest(BaseModel):
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    steps: int = Field(default=25, ge=1, le=1000)
    count: int = Field(default=4, ge=1, le=16)
    sampler: str = Field(default='ddim', pattern='^(ddpm|ddim)$')
    super_resolution: bool = False
    class_id: int | None = Field(default=None, ge=0, le=9, strict=True)


def encode_grid(images, padding=2):
    grid = make_grid(images, nrow=4, padding=padding)
    pixels = (grid.permute(1, 2, 0).numpy().clip(0, 1) * 255).round().astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()


def create_app(model_path=None, sr_path=None, runs_path=None, data_path=None):
    path = Path(model_path or os.getenv('MODEL_PATH', str(ROOT / 'models/conditional_three_classes200.onnx')))
    sr_path = Path(sr_path or os.getenv('SR_MODEL_PATH', str(DEFAULT_PATH)))
    runs_path = Path(runs_path or os.getenv('RUNS_PATH', str(ROOT / 'runs')))
    data_path = Path(data_path or os.getenv('DATA_PATH', str(ROOT / 'data')))
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        app.state.session = None
        app.state.conditional = False
        app.state.class_ids = []
        app.state.preview_data = None
        app.state.sr_session = None
        app.state.sr_error = 'SR-модель не найдена. Выполни python -m src.super_resolution и перезапусти сервер.'
        app.state.error = 'Модель не найдена. Сначала обучи и экспортируй её по инструкции README.'
        if path.exists() and path.with_suffix('.json').exists():
            try:
                metadata = json.loads(path.with_suffix('.json').read_text())
                num_classes = metadata['config'].get('num_classes')
                class_ids = conditional_class_ids(metadata['config'])
                app.state.diffusion = Diffusion(metadata['config']['diffusion_steps'], metadata['config']['schedule'])
                options = ort.SessionOptions()
                options.intra_op_num_threads = 4
                session = ort.InferenceSession(str(path), sess_options=options,
                    providers=['CPUExecutionProvider'])
                has_class_input = any(item.name == 'class_id' for item in session.get_inputs())
                if has_class_input != (num_classes is not None):
                    raise ValueError('ONNX и JSON не совпадают по поддержке классов')
                app.state.session = session
                app.state.conditional = has_class_input
                app.state.class_ids = class_ids or []
                app.state.error = None
            except Exception:
                logger.exception('Не удалось загрузить ONNX')
                app.state.error = 'Не удалось загрузить модель. Проверь ONNX и JSON; подробности в логе сервера.'
        if sr_path.exists():
            try:
                options = ort.SessionOptions()
                options.intra_op_num_threads = 4
                app.state.sr_session = ort.InferenceSession(str(sr_path), sess_options=options,
                    providers=['CPUExecutionProvider'])
                app.state.sr_error = None
            except Exception:
                logger.exception('Не удалось загрузить SR ONNX')
                app.state.sr_error = 'Не удалось загрузить SR-модель; подробности в логе сервера.'
        yield

    app = FastAPI(title='Учебная DDPM / DDIM', lifespan=lifespan)

    @app.get('/')
    def index():
        return FileResponse(ROOT / 'web/index.html')

    @app.get('/assets/charts.js')
    def charts_script():
        return FileResponse(ROOT / 'web/charts.js', media_type='text/javascript')

    @app.get('/assets/sr-preview.js')
    def sr_preview_script():
        return FileResponse(ROOT / 'web/sr-preview.js', media_type='text/javascript')

    @app.get('/sr/example')
    def sr_example(class_id: int = Query(default=1, ge=0, le=9),
                   index: int = Query(default=0, ge=0, le=499)):
        if not lock.acquire(blocking=False):
            raise HTTPException(429, 'Обработка уже идёт. Дождись её завершения.')
        try:
            if app.state.preview_data is None:
                try:
                    app.state.preview_data = load_validation_examples(data_path)
                except (OSError, RuntimeError, ValueError):
                    logger.exception('Не удалось открыть локальный CIFAR-10 для просмотра SR')
                    raise HTTPException(503, 'Локальный CIFAR-10 не найден или повреждён. '
                        'Подготовь датасет по README; просмотр ничего не скачивает автоматически.')
            dataset, by_class = app.state.preview_data
            indices = by_class[class_id]
            if index >= len(indices):
                raise HTTPException(404, 'Пример с таким номером отсутствует')
            dataset_index = indices[index]
            image, label = dataset[dataset_index]
            if label != class_id:
                raise HTTPException(500, 'Метка примера не совпала с выбранным классом')
            original = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255.
            bicubic = image.resize((128, 128), Image.Resampling.BICUBIC)
            bicubic = np.asarray(bicubic, dtype=np.float32).transpose(2, 0, 1)[None] / 255.
            enhanced, seconds = None, None
            if app.state.sr_session is not None:
                start = time.perf_counter()
                enhanced = upscale(app.state.sr_session, original)
                seconds = time.perf_counter() - start
            return {'image': encode_grid(torch.from_numpy(original)),
                'bicubic_image': encode_grid(torch.from_numpy(bicubic)),
                'enhanced_image': encode_grid(torch.from_numpy(enhanced)) if enhanced is not None else None,
                'class_id': class_id, 'class_name': CIFAR_CLASSES[class_id],
                'index': index, 'total': len(indices), 'dataset_index': dataset_index,
                'dataset': 'CIFAR-10', 'split': 'validation', 'split_seed': 42,
                'classes': [{'id': i, 'name': name} for i, name in enumerate(CIFAR_CLASSES)],
                'sr_model': sr_path.name if enhanced is not None else None,
                'sr_seconds': seconds, 'sr_detail': app.state.sr_error,
                'runtime': 'ONNX Runtime CPU'}
        finally:
            lock.release()

    @app.get('/experiments')
    def experiments():
        # Доступно и без ONNX: для просмотра логов веса модели не нужны.
        return read_histories(runs_path)

    @app.get('/health')
    def health():
        return {'status': 'ok' if app.state.session is not None else 'not_ready',
            'model': path.name, 'runtime': 'ONNX Runtime CPU', 'detail': app.state.error,
            'conditional': app.state.conditional,
            'classes': [{'id': i, 'name': CIFAR_CLASSES[i]} for i in app.state.class_ids],
            'super_resolution': {'ready': app.state.sr_session is not None,
                'model': sr_path.name, 'scale': 4, 'detail': app.state.sr_error}}

    @app.post('/generate')
    def generate(request: GenerateRequest):
        if app.state.session is None:
            raise HTTPException(503, app.state.error)
        if app.state.conditional and request.class_id is None:
            raise HTTPException(422, 'Выбери класс изображения')
        if app.state.conditional and request.class_id not in app.state.class_ids:
            raise HTTPException(422, 'Этот класс не поддерживается загруженной моделью')
        if not app.state.conditional and request.class_id is not None:
            raise HTTPException(422, 'Загруженная модель безусловная. Для выбора класса обучи и экспортируй conditional_unet.')
        if request.super_resolution and app.state.sr_session is None:
            raise HTTPException(503, app.state.sr_error)
        if request.steps > app.state.diffusion.steps:
            raise HTTPException(422, 'Число шагов больше числа шагов обученной модели')
        if not lock.acquire(blocking=False):
            raise HTTPException(429, 'Генерация уже идёт. Дождись её завершения.')
        try:
            def predict(image, timestep):
                inputs = {'image': image.numpy(), 'timestep': timestep.numpy()}
                if app.state.conditional:
                    # HTTP использует исходные CIFAR-ID, ONNX — локальные метки.
                    local_id = app.state.class_ids.index(request.class_id)
                    inputs['class_id'] = np.full(len(image), local_id, dtype=np.int64)
                return torch.from_numpy(app.state.session.run(['noise'], inputs)[0])

            start = time.perf_counter()
            images = app.state.diffusion.sample(predict, request.count, request.steps,
                request.sampler, request.seed)
            seconds = time.perf_counter() - start
            original = (images + 1) / 2
            enhanced_image = None
            sr_seconds = None
            if request.super_resolution:
                start = time.perf_counter()
                enhanced = upscale(app.state.sr_session, original.numpy())
                sr_seconds = time.perf_counter() - start
                enhanced_image = encode_grid(torch.from_numpy(enhanced), padding=8)
            logger.info('sampler=%s steps=%s count=%s class_id=%s seconds=%.3f',
                request.sampler, request.steps, request.count, request.class_id, seconds)
            return {'image': encode_grid(original), 'enhanced_image': enhanced_image,
                'sr_seconds': sr_seconds, 'sr_model': sr_path.name if request.super_resolution else None,
                'class_id': request.class_id,
                'class_name': CIFAR_CLASSES[request.class_id] if request.class_id is not None else None,
                'seconds': seconds, 'model': path.name, 'runtime': 'ONNX Runtime CPU'}
        finally:
            lock.release()

    return app


app = create_app()

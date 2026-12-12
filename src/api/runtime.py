"""Жизненный цикл ONNX-сессий и адаптер предсказания шума.

Здесь нет HTTP и подготовки ответов с картинками. Ничего не скачивается:
отсутствующая модель даёт состояние not_ready, а не мешает открыть сайт.
"""

import json
import logging
import threading

import numpy as np
import onnxruntime as ort
import torch

from ..data import CIFAR_CLASSES, conditional_class_ids
from ..diffusion import Diffusion
from .config import APIConfig, RUNTIME_NAME

logger = logging.getLogger('uvicorn.error')


class ModelRuntime:
    def __init__(self, config: APIConfig):
        self.config = config
        self.session = None
        self.diffusion = None
        self.class_ids = []
        self.conditional = False
        self.error = 'Модель не найдена. Сначала обучи и экспортируй её по инструкции README.'
        self.sr_session = None
        self.sr_error = 'SR-модель не найдена. Выполни python -m src.super_resolution и перезапусти сервер.'
        # Общий ограничитель для генерации и просмотра датасета.
        self.lock = threading.Lock()

    def _open_session(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.config.onnx_threads
        return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])

    def load(self):
        self._load_diffusion()
        self._load_super_resolution()

    def _load_diffusion(self):
        path = self.config.model_path
        if not path.exists() or not path.with_suffix('.json').exists():
            return
        try:
            metadata = json.loads(path.with_suffix('.json').read_text())
            config = metadata['config']
            class_ids = conditional_class_ids(config)
            diffusion = Diffusion(config['diffusion_steps'], config['schedule'])
            session = self._open_session(path)
            has_class_input = any(item.name == 'class_id' for item in session.get_inputs())
            if has_class_input != (config.get('num_classes') is not None):
                raise ValueError('ONNX и JSON не совпадают по поддержке классов')
            self.session = session
            self.diffusion = diffusion
            self.class_ids = class_ids or []
            self.conditional = has_class_input
            self.error = None
        except Exception:
            logger.exception('Не удалось загрузить ONNX')
            self.error = 'Не удалось загрузить модель. Проверь ONNX и JSON; подробности в логе сервера.'

    def _load_super_resolution(self):
        if not self.config.sr_path.exists():
            return
        try:
            self.sr_session = self._open_session(self.config.sr_path)
            self.sr_error = None
        except Exception:
            logger.exception('Не удалось загрузить SR ONNX')
            self.sr_error = 'Не удалось загрузить SR-модель; подробности в логе сервера.'

    def predict_noise(self, image, timestep, *, class_id=None):
        inputs = {'image': image.numpy(), 'timestep': timestep.numpy()}
        if self.conditional:
            # HTTP использует CIFAR-ID, а embedding ONNX — локальные 0/1/2.
            local_id = self.class_ids.index(class_id)
            inputs['class_id'] = np.full(len(image), local_id, dtype=np.int64)
        return torch.from_numpy(self.session.run(['noise'], inputs)[0])

    def health(self):
        return {
            'status': 'ok' if self.session is not None else 'not_ready',
            'model': self.config.model_path.name,
            'runtime': RUNTIME_NAME,
            'detail': self.error,
            'conditional': self.conditional,
            'classes': [{'id': i, 'name': CIFAR_CLASSES[i]} for i in self.class_ids],
            'super_resolution': {
                'ready': self.sr_session is not None,
                'model': self.config.sr_path.name,
                'scale': 4,
                'detail': self.sr_error,
            },
        }

    def close(self):
        self.session = None
        self.sr_session = None
        self.diffusion = None

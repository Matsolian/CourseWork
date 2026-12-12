"""Настройки веб-приложения, без загрузки моделей и чтения датасета."""

from dataclasses import dataclass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_NAME = 'ONNX Runtime CPU'
DEFAULT_MODEL = ROOT / 'models/conditional_three_attn8_ema999_epoch0200.onnx'


@dataclass(frozen=True)
class APIConfig:
    model_path: Path
    sr_path: Path
    runs_path: Path
    data_path: Path
    web_path: Path = ROOT / 'web'
    onnx_threads: int = 4

    @classmethod
    def from_paths(cls, model_path=None, sr_path=None, runs_path=None, data_path=None):
        return cls(
            model_path=Path(model_path or os.getenv('MODEL_PATH', str(DEFAULT_MODEL))),
            sr_path=Path(sr_path or os.getenv('SR_MODEL_PATH', str(ROOT / 'models/super_resolution.onnx'))),
            runs_path=Path(runs_path or os.getenv('RUNS_PATH', str(ROOT / 'runs'))),
            data_path=Path(data_path or os.getenv('DATA_PATH', str(ROOT / 'data'))),
        )

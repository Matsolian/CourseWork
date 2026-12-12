"""Сборка FastAPI-приложения. Запуск: uvicorn src.api:app.

HTTP-маршруты находятся в views, сценарии работы — в services,
загрузка ONNX — в runtime, пути и настройки — в config.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .config import APIConfig
from .images import encode_grid
from .runtime import ModelRuntime
from .schemas import GenerateRequest
from .services import DatasetPreviewService, GenerationService, ServiceError
from .views import router

__all__ = ['app', 'create_app', 'GenerateRequest', 'encode_grid']


def create_app(model_path=None, sr_path=None, runs_path=None, data_path=None):
    """Пути из аргументов имеют приоритет над переменными окружения."""
    config = APIConfig.from_paths(model_path, sr_path, runs_path, data_path)

    @asynccontextmanager
    async def lifespan(app):
        runtime = ModelRuntime(config)
        runtime.load()
        app.state.runtime = runtime
        app.state.generation = GenerationService(runtime)
        app.state.preview = DatasetPreviewService(runtime)
        try:
            yield
        finally:
            app.state.preview.clear()
            runtime.close()

    app = FastAPI(title='Учебная DDPM / DDIM', lifespan=lifespan)
    app.state.config = config
    app.include_router(router)

    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, error: ServiceError):
        return JSONResponse(status_code=error.status_code, content={'detail': error.detail})

    return app


app = create_app()

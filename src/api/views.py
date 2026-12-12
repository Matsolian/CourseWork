"""HTTP-маршруты: принять запрос, вызвать сценарий, вернуть ответ."""

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse

from ..history import read_histories
from .schemas import GenerateRequest

router = APIRouter()


@router.get('/')
def index(request: Request):
    return FileResponse(request.app.state.config.web_path / 'index.html')


@router.get('/assets/charts.js')
def charts_script(request: Request):
    return FileResponse(request.app.state.config.web_path / 'charts.js', media_type='text/javascript')


@router.get('/assets/sr-preview.js')
def sr_preview_script(request: Request):
    return FileResponse(request.app.state.config.web_path / 'sr-preview.js', media_type='text/javascript')


@router.get('/health')
def health(request: Request):
    return request.app.state.runtime.health()


@router.get('/experiments')
def experiments(request: Request):
    # Просмотр логов не зависит от готовности моделей.
    return read_histories(request.app.state.config.runs_path)


@router.get('/sr/example')
def sr_example(request: Request, class_id: int = Query(default=1, ge=0, le=9),
               index: int = Query(default=0, ge=0, le=499)):
    return request.app.state.preview.example(class_id, index)


@router.post('/generate')
def generate(payload: GenerateRequest, request: Request):
    return request.app.state.generation.generate(payload)

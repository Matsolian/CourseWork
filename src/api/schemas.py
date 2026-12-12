"""Входные данные HTTP-запроса и их простая валидация."""

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    steps: int = Field(default=25, ge=1, le=1000)
    count: int = Field(default=4, ge=1, le=16)
    sampler: str = Field(default='ddim', pattern='^(ddpm|ddim)$')
    super_resolution: bool = False
    class_id: int | None = Field(default=None, ge=0, le=9, strict=True)

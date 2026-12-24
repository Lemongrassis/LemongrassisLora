"""Disk space: what takes it and safe cleanup.

2 routes:
    GET  /api/disk-usage          sizes by kind + what each cleanup group would free
    POST /api/disk-usage/clean    delete the chosen groups (permanent)
"""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ...services import disk_usage as svc

router = APIRouter()


class CleanRequest(BaseModel):
    groups: list[Literal["old_states", "finished", "caches", "thumbs", "pip"]] = Field(..., min_length=1)


@router.get("/api/disk-usage")
def get_disk_usage() -> dict[str, Any]:
    return svc.report()


@router.post("/api/disk-usage/clean")
def clean_disk(body: CleanRequest) -> dict[str, Any]:
    return svc.clean(list(body.groups))

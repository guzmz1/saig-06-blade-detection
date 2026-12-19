"""Pydantic schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ReviewRequest(BaseModel):
    status: Literal["confirmed", "false_positive", "handled"] = Field(
        ..., description="人工复核结论：confirmed(确认提示) / false_positive(标记误报) / handled(已处置)"
    )
    note: str = Field(default="", max_length=500, description="复核备注")


class SettingsUpdateRequest(BaseModel):
    detection_threshold: Optional[float] = Field(default=None, ge=0.25, le=0.90)
    clip_margin_threshold: Optional[float] = Field(default=None, ge=-0.05, le=0.20)
    suppress_confuser_threshold: Optional[float] = Field(default=None, ge=0.15, le=0.85)
    enable_geometry_filter: Optional[bool] = None
    enable_person_context: Optional[bool] = None

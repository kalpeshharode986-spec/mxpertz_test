"""
schemas.py
----------
Pydantic models for API request / response validation.
"""

from pydantic import BaseModel, Field
from typing import Optional


class ResumeResult(BaseModel):
    filename: str = Field(..., description="Name of the uploaded resume file")
    match_score: float = Field(..., ge=0, le=100, description="Overall relevance score (0–100)")
    matched_skills: list[str] = Field(..., description="Skills present in both JD and resume")
    missing_skills: list[str] = Field(..., description="JD-required skills absent in resume")
    skill_coverage: float = Field(..., description="% of JD skills covered by resume")
    experience_years: Optional[int] = Field(None, description="Years of experience detected in resume")
    explanation: str = Field(..., description="2-3 line natural-language summary")


class ScreeningResponse(BaseModel):
    total_resumes: int = Field(..., description="Number of resumes processed")
    results: list[ResumeResult] = Field(..., description="Per-resume screening results sorted by score")

"""
main.py
-------
FastAPI entry-point for the Smart Resume Screening System.

Endpoint
--------
POST /screen-resumes
  Form fields:
    - job_description : str   (the JD text)
    - resumes         : list  (one or more uploaded resume files – PDF/DOCX/TXT)

  Returns JSON conforming to ScreeningResponse schema.
"""

import logging
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from parser.resume_parser import parse_resume, extract_skills
from matcher.tfidf_matcher import (
    compute_similarity_score,
    compute_skill_match,
    generate_explanation,
)
from schemas import ResumeResult, ScreeningResponse

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Smart Resume Screening System",
    description=(
        "AI-powered API that matches resumes against a Job Description using "
        "TF-IDF + Cosine Similarity and returns relevance scores with skill-gap analysis."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ──────────────────────────────────────────────────────────────────

SUPPORTED_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/msword",
    "text/plain",
}


def _validate_file(file: UploadFile) -> None:
    if file.content_type not in SUPPORTED_TYPES and not file.filename.lower().endswith(
        (".pdf", ".docx", ".doc", ".txt")
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type for '{file.filename}'. Use PDF, DOCX, or TXT.",
        )


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    """Health check."""
    return {"status": "ok", "message": "Smart Resume Screening API is running 🚀"}


@app.post(
    "/screen-resumes",
    response_model=ScreeningResponse,
    tags=["Screening"],
    summary="Screen resumes against a Job Description",
)
async def screen_resumes(
    job_description: str = Form(..., description="Paste the full Job Description text here"),
    resumes: list[UploadFile] = File(..., description="Upload one or more resume files (PDF/DOCX/TXT)"),
):
    """
    **Workflow:**
    1. Parse each uploaded resume → extract raw text, skills, experience years.
    2. Extract skills mentioned in the Job Description.
    3. For each resume:
       - Compute TF-IDF Cosine Similarity score (0–100).
       - Compute skill coverage: matched vs. missing skills.
       - Generate a natural-language explanation.
    4. Return results sorted by match score (highest first).
    """
    if not job_description.strip():
        raise HTTPException(status_code=400, detail="job_description cannot be empty.")

    if not resumes:
        raise HTTPException(status_code=400, detail="At least one resume file is required.")

    # Step 1: Extract JD skills
    jd_skills = extract_skills(job_description)
    logger.info("JD skills detected: %s", jd_skills)

    results: list[ResumeResult] = []

    for file in resumes:
        _validate_file(file)
        try:
            file_bytes = await file.read()
            logger.info("Processing: %s (%d bytes)", file.filename, len(file_bytes))

            # Step 2: Parse resume
            parsed = parse_resume(file_bytes, file.filename)

            # Step 3: Similarity score
            score = compute_similarity_score(job_description, parsed["raw_text"])

            # Step 4: Skill gap
            skill_data = compute_skill_match(jd_skills, parsed["skills"])

            # Blend: 60% TF-IDF score + 40% skill-coverage score
            blended_score = round(0.6 * score + 0.4 * skill_data["skill_coverage"], 2)

            # Step 5: Explanation
            explanation = generate_explanation(
                blended_score,
                skill_data["matched_skills"],
                skill_data["missing_skills"],
                parsed["experience_years"],
            )

            results.append(
                ResumeResult(
                    filename=file.filename,
                    match_score=blended_score,
                    matched_skills=skill_data["matched_skills"],
                    missing_skills=skill_data["missing_skills"],
                    skill_coverage=skill_data["skill_coverage"],
                    experience_years=parsed["experience_years"],
                    explanation=explanation,
                )
            )

        except Exception as exc:
            logger.error("Error processing %s: %s", file.filename, exc, exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=f"Failed to process '{file.filename}': {str(exc)}",
            )

    # Sort by score descending
    results.sort(key=lambda r: r.match_score, reverse=True)

    return ScreeningResponse(total_resumes=len(results), results=results)

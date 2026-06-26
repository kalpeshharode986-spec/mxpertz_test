"""
resume_parser.py
----------------
Extracts raw text and structured fields (skills, experience) from
PDF, DOCX, and plain-text resume files.

NLP approach: Regex + curated keyword bank (no GPU / spaCy required).
"""

import re
import io
from pathlib import Path

# ── PDF extraction ──────────────────────────────────────────────────────────
from pdfminer.high_level import extract_text as pdf_extract_text

# ── DOCX extraction ─────────────────────────────────────────────────────────
from docx import Document


# ── Curated tech-skill keyword bank ─────────────────────────────────────────
SKILL_KEYWORDS: set[str] = {
    # Programming languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "ruby", "php", "swift", "kotlin", "scala", "r", "matlab",
    # Web / Frameworks
    "react", "angular", "vue", "django", "flask", "fastapi", "spring",
    "node.js", "nodejs", "express", "next.js", "nextjs", "html", "css",
    "rest", "graphql", "grpc",
    # Data / ML / AI
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "tensorflow", "pytorch", "keras", "scikit-learn",
    "sklearn", "pandas", "numpy", "matplotlib", "seaborn", "xgboost",
    "lightgbm", "huggingface", "transformers", "bert", "gpt", "llm",
    "langchain", "rag", "vector database", "faiss", "chroma",
    # Data Engineering
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
    "spark", "hadoop", "kafka", "airflow", "dbt",
    # DevOps / Cloud
    "docker", "kubernetes", "aws", "azure", "gcp", "ci/cd", "jenkins",
    "github actions", "terraform", "ansible",
    # Soft / General
    "agile", "scrum", "git", "linux", "bash", "api", "microservices",
    "data structures", "algorithms", "oop", "design patterns",
}

# Patterns for extracting years of experience
_EXP_PATTERNS = [
    r"(\d+)\+?\s*years?\s*(?:of\s*)?(?:work\s*)?experience",
    r"experience\s*(?:of\s*)?(\d+)\+?\s*years?",
    r"(\d+)\+?\s*years?\s*(?:in|with|of)",
]


# ────────────────────────────────────────────────────────────────────────────
# Public helpers
# ────────────────────────────────────────────────────────────────────────────

def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """Return plain text from a PDF, DOCX, or TXT upload."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _text_from_pdf(file_bytes)
    elif ext in (".docx", ".doc"):
        return _text_from_docx(file_bytes)
    else:
        # Assume plain-text
        return file_bytes.decode("utf-8", errors="ignore")


def extract_skills(text: str) -> list[str]:
    """Return deduplicated list of skills found in *text* using keyword matching."""
    text_lower = text.lower()
    found: list[str] = []
    for skill in SKILL_KEYWORDS:
        # Use word-boundary aware matching
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            found.append(skill)
    return sorted(set(found))


def extract_experience_years(text: str) -> int | None:
    """
    Return the first integer representing years of experience found in *text*.
    Returns None if not detected.
    """
    text_lower = text.lower()
    for pattern in _EXP_PATTERNS:
        match = re.search(pattern, text_lower)
        if match:
            return int(match.group(1))
    return None


def parse_resume(file_bytes: bytes, filename: str) -> dict:
    """
    Full parsing pipeline.

    Returns
    -------
    dict with keys:
        - filename         : str
        - raw_text         : str
        - skills           : list[str]
        - experience_years : int | None
    """
    raw_text = extract_text_from_file(file_bytes, filename)
    skills = extract_skills(raw_text)
    exp_years = extract_experience_years(raw_text)

    return {
        "filename": filename,
        "raw_text": raw_text,
        "skills": skills,
        "experience_years": exp_years,
    }


# ────────────────────────────────────────────────────────────────────────────
# Private helpers
# ────────────────────────────────────────────────────────────────────────────

def _text_from_pdf(file_bytes: bytes) -> str:
    return pdf_extract_text(io.BytesIO(file_bytes)) or ""


def _text_from_docx(file_bytes: bytes) -> str:
    doc = Document(io.BytesIO(file_bytes))
    return "\n".join(para.text for para in doc.paragraphs)

"""
tfidf_matcher.py
----------------
Computes a 0‑100 relevance score between a Job Description and a resume
using TF-IDF vectorisation + Cosine Similarity.

Why TF-IDF + Cosine?
  • Simple, interpretable, no GPU needed.
  • Handles domain vocabulary well with custom stop-words.
  • Cosine similarity is robust to document length differences.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Ensure NLTK data is present ─────────────────────────────────────────────
for resource in ("stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))


# ────────────────────────────────────────────────────────────────────────────
# Text preprocessing
# ────────────────────────────────────────────────────────────────────────────

def _preprocess(text: str) -> str:
    """
    Lowercase → remove punctuation/numbers → tokenise →
    remove stop-words → lemmatise → rejoin.
    """
    text = text.lower()
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [_lemmatizer.lemmatize(t) for t in tokens if t not in _stop_words and len(t) > 1]
    return " ".join(tokens)


# ────────────────────────────────────────────────────────────────────────────
# Core scoring
# ────────────────────────────────────────────────────────────────────────────

def compute_similarity_score(jd_text: str, resume_text: str) -> float:
    """
    Return a cosine similarity score in [0, 100] (float, 2 dp).

    Parameters
    ----------
    jd_text     : Raw job description string
    resume_text : Raw resume text string
    """
    jd_clean = _preprocess(jd_text)
    resume_clean = _preprocess(resume_text)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([jd_clean, resume_clean])

    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(float(score) * 100, 2)


# ────────────────────────────────────────────────────────────────────────────
# Skill gap analysis
# ────────────────────────────────────────────────────────────────────────────

def compute_skill_match(
    jd_skills: list[str],
    resume_skills: list[str],
) -> dict:
    """
    Compare JD-required skills against resume skills.

    Returns
    -------
    dict with:
        matched_skills  : skills present in both
        missing_skills  : skills required by JD but absent in resume
        skill_coverage  : percentage of JD skills covered (0‑100)
    """
    jd_set = set(s.lower() for s in jd_skills)
    resume_set = set(s.lower() for s in resume_skills)

    matched = sorted(jd_set & resume_set)
    missing = sorted(jd_set - resume_set)
    coverage = round(len(matched) / len(jd_set) * 100, 2) if jd_set else 0.0

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "skill_coverage": coverage,
    }


# ────────────────────────────────────────────────────────────────────────────
# Explanation generator
# ────────────────────────────────────────────────────────────────────────────

def generate_explanation(
    score: float,
    matched_skills: list[str],
    missing_skills: list[str],
    experience_years: int | None,
) -> str:
    """
    Produce a 2-3 line human-readable explanation of the match result.
    """
    # Tier labels
    if score >= 75:
        tier = "Strong"
    elif score >= 50:
        tier = "Moderate"
    elif score >= 25:
        tier = "Weak"
    else:
        tier = "Poor"

    matched_str = ", ".join(matched_skills[:5]) if matched_skills else "none"
    missing_str = ", ".join(missing_skills[:5]) if missing_skills else "none"
    exp_str = f"{experience_years} year(s)" if experience_years is not None else "not specified"

    explanation = (
        f"{tier} match (score: {score}/100). "
        f"The resume aligns well on: {matched_str}. "
        f"Key gaps include: {missing_str}. "
        f"Detected experience: {exp_str}."
    )
    return explanation

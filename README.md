# 🤖 Smart Resume Screening System (AI-Powered)

> **Role:** AI/ML Developer Machine Test  
> **Tech Stack:** FastAPI · TF-IDF · Cosine Similarity · spaCy · NLTK · pdfminer · python-docx

---

## 📖 Approach Explanation

### How It Works

```
Job Description (text)
        │
        ▼
  ┌─────────────┐      ┌──────────────────┐
  │ Skill       │      │  Resume Files     │
  │ Extraction  │      │  (PDF/DOCX/TXT)   │
  └──────┬──────┘      └────────┬─────────┘
         │                      │
         │              ┌───────▼────────┐
         │              │ Resume Parser  │
         │              │ - Raw Text     │
         │              │ - Skills       │
         │              │ - Exp. Years   │
         │              └───────┬────────┘
         │                      │
         └──────────┬───────────┘
                    │
            ┌───────▼────────────┐
            │  TF-IDF Vectorizer │
            │  Cosine Similarity  │
            └───────┬────────────┘
                    │
            ┌───────▼────────────┐
            │  Skill Gap Analysis │
            │  matched / missing  │
            └───────┬────────────┘
                    │
            ┌───────▼────────────────────┐
            │  Blended Score (0–100)      │
            │  60% TF-IDF + 40% Skill %   │
            └───────┬────────────────────┘
                    │
            ┌───────▼──────────┐
            │  JSON Response    │
            │  + Explanation    │
            └──────────────────┘
```

### Key Design Decisions

| Decision | Rationale |
|---|---|
| **TF-IDF + Cosine Similarity** | No GPU needed, interpretable, language-agnostic |
| **Bi-gram TF-IDF** (`ngram_range=(1,2)`) | Captures phrases like "machine learning", "deep learning" |
| **Blended Score** (60% TF-IDF + 40% Skill) | Balances semantic similarity with explicit skill coverage |
| **Keyword bank for skills** | Fast, deterministic, easy to extend without retraining |
| **Regex for experience years** | Handles "2 years", "2+ years", "experience of 2 years" |
| **Multi-file upload** | Compare multiple candidates in a single API call |

---

## 🗂️ Project Structure

```
resume_screening_system/
├── main.py               # FastAPI application (entry point)
├── schemas.py            # Pydantic request/response models
├── requirement.txt       # Python dependencies
├── test_api.py           # Smoke test (no pytest dependency)
│
├── parser/
│   ├── __init__.py
│   └── resume_parser.py  # PDF/DOCX/TXT text + skill + experience extraction
│
└── matcher/
    ├── __init__.py
    └── tfidf_matcher.py  # TF-IDF scoring, skill gap, explanation generator
```

---

## ⚙️ Setup Steps

### 1 · Prerequisites
- Python **3.10+**
- pip

### 2 · Clone / navigate to the project
```bash
cd Resumme_screnning_system
```

### 3 · Create and activate a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate
```

### 4 · Install dependencies
```bash
pip install -r requirement.txt
```

### 5 · Download spaCy model (one-time)
```bash
python -m spacy download en_core_web_sm
```

---

## 🚀 How to Run the API

```bash
uvicorn main:app --reload --port 8000
```

The API will be live at: **http://localhost:8000**

| URL | Purpose |
|---|---|
| `GET  /` | Health check |
| `POST /screen-resumes` | Main screening endpoint |
| `GET  /docs` | Swagger UI (interactive) |
| `GET  /redoc` | ReDoc documentation |

---

## 📬 API Usage

### Endpoint: `POST /screen-resumes`

**Content-Type:** `multipart/form-data`

| Field | Type | Required | Description |
|---|---|---|---|
| `job_description` | string | ✅ | Full JD text |
| `resumes` | file(s) | ✅ | PDF, DOCX, or TXT resume files |

### Example with curl
```bash
curl -X POST http://localhost:8000/screen-resumes \
  -F "job_description=We need a Python ML engineer with TensorFlow and FastAPI experience." \
  -F "resumes=@resume1.pdf" \
  -F "resumes=@resume2.docx"
```

### Sample JSON Response
```json
{
  "total_resumes": 2,
  "results": [
    {
      "filename": "resume1.pdf",
      "match_score": 82.5,
      "matched_skills": ["python", "fastapi", "machine learning", "tensorflow"],
      "missing_skills": ["docker", "kubernetes"],
      "skill_coverage": 75.0,
      "experience_years": 3,
      "explanation": "Strong match (score: 82.5/100). The resume aligns well on: python, fastapi, machine learning, tensorflow. Key gaps include: docker, kubernetes. Detected experience: 3 year(s)."
    },
    {
      "filename": "resume2.docx",
      "match_score": 34.1,
      "matched_skills": ["javascript", "react"],
      "missing_skills": ["python", "tensorflow", "machine learning", "fastapi", "docker"],
      "skill_coverage": 20.0,
      "experience_years": 1,
      "explanation": "Weak match (score: 34.1/100). The resume aligns well on: javascript, react. Key gaps include: python, tensorflow, machine learning, fastapi, docker. Detected experience: 1 year(s)."
    }
  ]
}
```

### Run the quick smoke test
```bash
# (API must be running)
python test_api.py
```

---

## 🛠️ Extend / Improve

| Feature | How |
|---|---|
| Embedding-based matching | Replace TF-IDF with `sentence-transformers` (`all-MiniLM-L6-v2`) |
| More file types | Add `camelot` for tabular PDFs |
| Persistent results | Add SQLite/PostgreSQL storage |
| Batch scoring dashboard | Add a `/results` GET endpoint |

---

## 👤 Author

Built as part of the AI/ML Developer (2 Years Experience) evaluation.

"""
test_api.py
-----------
Quick smoke-test for the /screen-resumes endpoint.
Run with:  python test_api.py
(Requires the server to be running on localhost:8000)
"""

import requests

BASE_URL = "http://localhost:8000"

# ── Sample resume texts (inline as bytes) ───────────────────────────────────
RESUME_GOOD = b"""
John Doe  |  john.doe@email.com  |  github.com/johndoe
3 years of experience in Machine Learning and Data Science.

Skills: Python, Machine Learning, Deep Learning, NLP, TensorFlow, PyTorch,
        Scikit-learn, Pandas, NumPy, FastAPI, Docker, SQL, Git, REST API.

Projects:
  - Sentiment Classifier: Fine-tuned BERT for multi-class NLP classification.
  - Image Recognition API: Built a CNN with PyTorch, served via FastAPI + Docker.

Education: B.Tech Computer Science, 2021.
"""

RESUME_WEAK = b"""
Jane Smith  |  jane@email.com
1 year of experience.

Skills: HTML, CSS, JavaScript, React, Node.js.

Projects:
  - Personal portfolio website.
  - E-commerce UI.

Education: Diploma in Web Development.
"""

JD_TEXT = """
We are looking for an AI/ML Developer with 2+ years of experience.

Required Skills:
- Python (mandatory)
- Machine Learning / Deep Learning
- NLP / Transformers / BERT
- TensorFlow or PyTorch
- Scikit-learn, Pandas, NumPy
- FastAPI or Flask
- Docker
- SQL / MongoDB
- REST API development
- Git

Responsibilities:
- Build and deploy ML models.
- Develop FastAPI-based AI services.
- Fine-tune LLMs for domain-specific tasks.
"""


def run_test():
    print("=" * 60)
    print("Smart Resume Screening System – API Test")
    print("=" * 60)

    files = [
        ("resumes", ("good_resume.txt", RESUME_GOOD, "text/plain")),
        ("resumes", ("weak_resume.txt", RESUME_WEAK, "text/plain")),
    ]
    data = {"job_description": JD_TEXT}

    response = requests.post(f"{BASE_URL}/screen-resumes", files=files, data=data)

    if response.status_code != 200:
        print(f"ERROR {response.status_code}: {response.text}")
        return

    payload = response.json()
    print(f"\nTotal Resumes Processed: {payload['total_resumes']}\n")

    for idx, result in enumerate(payload["results"], 1):
        print(f"Rank #{idx}: {result['filename']}")
        print(f"  Match Score     : {result['match_score']}/100")
        print(f"  Skill Coverage  : {result['skill_coverage']}%")
        print(f"  Matched Skills  : {result['matched_skills']}")
        print(f"  Missing Skills  : {result['missing_skills']}")
        print(f"  Experience      : {result['experience_years']} yr(s)")
        print(f"  Explanation     : {result['explanation']}")
        print("-" * 60)


if __name__ == "__main__":
    run_test()

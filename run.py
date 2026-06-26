"""
run.py
------
CLI tool for Smart Resume Screening System.

Usage:
    python run.py

It will:
  1. Ask you to paste the Job Description
  2. Ask for one or more resume file paths (PDF / DOCX / TXT)
  3. Print a formatted relevance report
"""

import os
import sys

# ── Make sure local packages are importable ──────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parser.resume_parser import parse_resume, extract_skills
from matcher.tfidf_matcher import (
    compute_similarity_score,
    compute_skill_match,
    generate_explanation,
)

# ── ANSI colours (work on Windows 10+ with colorama or natively) ─────────────
try:
    import colorama
    colorama.init(autoreset=True)
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"
except ImportError:
    GREEN = YELLOW = RED = CYAN = BOLD = RESET = ""


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────

def colour_score(score: float) -> str:
    if score >= 65:
        return f"{GREEN}{BOLD}{score}/100{RESET}"
    elif score >= 35:
        return f"{YELLOW}{BOLD}{score}/100{RESET}"
    else:
        return f"{RED}{BOLD}{score}/100{RESET}"


def print_banner():
    print(f"\n{CYAN}{BOLD}{'='*60}")
    print("   Smart Resume Screening System  —  CLI Mode")
    print(f"{'='*60}{RESET}\n")


def read_jd() -> str:
    """Prompt user to paste a multi-line Job Description."""
    print(f"{BOLD}📋 Paste the Job Description below.")
    print(f"   When done, type  END  on a new line and press Enter:{RESET}\n")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip().upper() == "END":
            break
        lines.append(line)
    jd = "\n".join(lines).strip()
    if not jd:
        print(f"{RED}❌  Job Description cannot be empty. Exiting.{RESET}")
        sys.exit(1)
    print(f"\n{GREEN}✅  JD captured ({len(jd.split())} words){RESET}\n")
    return jd


def read_resume_paths() -> list[str]:
    """Prompt user to enter one or more file paths."""
    print(f"{BOLD}📂 Enter resume file path(s).")
    print(f"   Supported formats: PDF, DOCX, TXT")
    print(f"   Enter one path per line. Type  DONE  when finished:{RESET}\n")
    paths = []
    while True:
        raw = input("  Path: ").strip().strip('"').strip("'")
        if raw.upper() == "DONE":
            if not paths:
                print(f"{YELLOW}⚠️   Please enter at least one file path.{RESET}")
                continue
            break
        if not raw:
            continue
        if not os.path.isfile(raw):
            print(f"{RED}  ⚠️   File not found: {raw}  — skipping{RESET}")
            continue
        paths.append(raw)
        print(f"{GREEN}  ✅  Added: {os.path.basename(raw)}{RESET}")
    return paths


def process_resume(path: str, jd_text: str, jd_skills: list[str]) -> dict:
    """Parse one resume and compute all scores."""
    filename = os.path.basename(path)
    with open(path, "rb") as f:
        file_bytes = f.read()

    parsed     = parse_resume(file_bytes, filename)
    score      = compute_similarity_score(jd_text, parsed["raw_text"])
    skill_data = compute_skill_match(jd_skills, parsed["skills"])

    # Blended: 60% TF-IDF + 40% skill coverage
    blended    = round(0.6 * score + 0.4 * skill_data["skill_coverage"], 2)
    explanation = generate_explanation(
        blended,
        skill_data["matched_skills"],
        skill_data["missing_skills"],
        parsed["experience_years"],
    )

    return {
        "filename"        : filename,
        "match_score"     : blended,
        "tfidf_score"     : score,
        "matched_skills"  : skill_data["matched_skills"],
        "missing_skills"  : skill_data["missing_skills"],
        "skill_coverage"  : skill_data["skill_coverage"],
        "experience_years": parsed["experience_years"],
        "explanation"     : explanation,
    }


def print_result(rank: int, r: dict):
    sep = f"{CYAN}{'─'*60}{RESET}"
    print(sep)
    print(f"{BOLD}Rank #{rank}  ·  {r['filename']}{RESET}")
    print(f"  {'Match Score':<20}: {colour_score(r['match_score'])}")
    print(f"  {'TF-IDF Score':<20}: {r['tfidf_score']}/100")
    print(f"  {'Skill Coverage':<20}: {r['skill_coverage']}%")
    exp = f"{r['experience_years']} yr(s)" if r['experience_years'] is not None else "not detected"
    print(f"  {'Experience':<20}: {exp}")

    matched = ", ".join(r["matched_skills"]) if r["matched_skills"] else "none"
    missing = ", ".join(r["missing_skills"]) if r["missing_skills"] else "none"
    print(f"  {'Matched Skills':<20}: {GREEN}{matched}{RESET}")
    print(f"  {'Missing Skills':<20}: {RED}{missing}{RESET}")
    print(f"\n  💬  {r['explanation']}\n")


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────

def main():
    print_banner()

    # 1 · Get JD
    jd_text  = read_jd()
    jd_skills = extract_skills(jd_text)
    print(f"  JD Skills detected: {CYAN}{', '.join(jd_skills) or 'none'}{RESET}\n")

    # 2 · Get resume paths
    paths = read_resume_paths()
    print(f"\n{BOLD}⏳ Processing {len(paths)} resume(s)…{RESET}\n")

    # 3 · Process each resume
    results = []
    for path in paths:
        try:
            print(f"  Processing: {os.path.basename(path)} …", end=" ", flush=True)
            result = process_resume(path, jd_text, jd_skills)
            results.append(result)
            print(f"{GREEN}done{RESET}")
        except Exception as e:
            print(f"{RED}ERROR — {e}{RESET}")

    if not results:
        print(f"\n{RED}❌  No resumes could be processed. Exiting.{RESET}")
        sys.exit(1)

    # 4 · Sort by score (best first)
    results.sort(key=lambda x: x["match_score"], reverse=True)

    # 5 · Print report
    print(f"\n{CYAN}{BOLD}{'='*60}")
    print(f"  SCREENING REPORT  —  {len(results)} Resume(s)")
    print(f"{'='*60}{RESET}\n")

    for idx, res in enumerate(results, 1):
        print_result(idx, res)

    print(f"{CYAN}{'='*60}{RESET}")
    print(f"{GREEN}{BOLD}✅  Done! Best match → {results[0]['filename']} ({results[0]['match_score']}/100){RESET}\n")


if __name__ == "__main__":
    main()

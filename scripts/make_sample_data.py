"""Generate fictional resumes and a labeled query set with exact ground truth.

    python scripts/make_sample_data.py

writes data/sample_resumes/*.md and eval/queries.jsonl.

All names, companies and universities are invented. Because the generator knows every fact it
wrote, each query's set of relevant candidates is exact, which is what makes the retrieval
benchmark in eval/ trustworthy.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 7
N_CANDIDATES = 60

FIRST = [
    "Aarav",
    "Maya",
    "Omar",
    "Lina",
    "Kenji",
    "Sofia",
    "Tariq",
    "Hana",
    "Diego",
    "Priya",
    "Yusuf",
    "Elena",
    "Ravi",
    "Noor",
    "Lukas",
    "Amara",
    "Chen",
    "Fatima",
    "Mateo",
    "Isha",
    "Samir",
    "Zara",
    "Jonas",
    "Leila",
    "Arjun",
    "Mei",
    "Karim",
    "Nadia",
    "Theo",
    "Ananya",
]
LAST = [
    "Kapoor",
    "Haddad",
    "Okafor",
    "Varga",
    "Tanaka",
    "Moreau",
    "Rahman",
    "Silva",
    "Novak",
    "Iyer",
    "Costa",
    "Farouk",
    "Lindqvist",
    "Mensah",
    "Petrov",
    "Nair",
    "Quinn",
    "Saleh",
    "Bauer",
    "Ortiz",
]
TITLES = [
    "Data Scientist",
    "Senior Data Scientist",
    "Machine Learning Engineer",
    "Data Engineer",
    "Analytics Manager",
    "Backend Engineer",
    "MLOps Engineer",
]
COMPANIES = [
    "Northwind Logistics",
    "Bluepeak Bank",
    "Copperleaf Health",
    "Larkspur Retail",
    "Tidewater Telecom",
    "Saltmarsh Insurance",
    "Ironbridge Payments",
    "Pinecrest Foods",
    "Harbor Mobility",
    "Quartzline Energy",
    "Aster Learning",
    "Meridian Travel",
]
UNIS = [
    "Eastvale Institute of Technology",
    "University of Westmarch",
    "Kestrel State University",
    "Royal Danby College",
    "Ashford Polytechnic",
]
DEGREES = [
    "B.Sc. Computer Science",
    "B.Tech Electrical Engineering",
    "M.Sc. Statistics",
    "M.Sc. Data Science",
    "B.Sc. Mathematics",
    "MBA (Analytics)",
]
CERTS = [
    "AWS Certified Machine Learning - Specialty",
    "Certified Kubernetes Administrator",
    "Google Professional Data Engineer",
    "Databricks Certified Data Engineer",
    "CFA Level II",
]

# skill -> (bullet describing work with it, recruiter paraphrase that never uses the word)
SKILLS = {
    "Python": ("Wrote production services and data pipelines in Python.", None),
    "SQL": ("Wrote complex SQL for reporting and feature extraction.", None),
    "PySpark": (
        "Processed 2B+ events a day with PySpark jobs.",
        "distributed big-data processing on Spark clusters",
    ),
    "Kubernetes": (
        "Deployed model-serving containers on Kubernetes with autoscaling.",
        "container orchestration in production",
    ),
    "Docker": ("Packaged services as Docker images for CI/CD.", None),
    "Airflow": (
        "Scheduled daily pipelines as Airflow DAGs.",
        "workflow scheduling and pipeline orchestration",
    ),
    "XGBoost": ("Trained XGBoost models for risk scoring.", "gradient-boosted tree models"),
    "PyTorch": (
        "Fine-tuned transformer models in PyTorch.",
        "deep learning framework experience for training neural networks",
    ),
    "LangChain": (
        "Built retrieval-augmented chatbots with LangChain.",
        "building LLM applications grounded in company documents",
    ),
    "Time series forecasting": (
        "Forecast weekly demand at store level.",
        "predicting future demand from historical sales",
    ),
    "A/B testing": (
        "Designed and analysed A/B tests on pricing and onboarding.",
        "running controlled online experiments",
    ),
    "Tableau": (
        "Built Tableau dashboards for the leadership team.",
        "business intelligence dashboards for executives",
    ),
    "Go": ("Wrote low-latency APIs in Go.", None),
    "Terraform": ("Managed cloud infrastructure as code with Terraform.", "infrastructure-as-code"),
    "Computer vision": (
        "Built image classification and object detection models.",
        "models that understand images",
    ),
    "NLP": (
        "Built text classification and entity extraction for support tickets.",
        "natural-language understanding of customer text",
    ),
}


def make_candidate(rng: random.Random, idx: int, used: set[str]) -> dict:
    while True:
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if name not in used:
            used.add(name)
            break
    skills = rng.sample(sorted(SKILLS), k=rng.randint(5, 8))
    companies = rng.sample(COMPANIES, k=rng.randint(2, 3))
    years = rng.randint(2, 15)
    led = rng.random() < 0.35 and years >= 5
    return {
        "id": f"cand_{idx:03d}",
        "name": name,
        "title": rng.choice(TITLES),
        "years": years,
        "skills": skills,
        "companies": companies,
        "university": rng.choice(UNIS),
        "degree": rng.choice(DEGREES),
        "certs": rng.sample(CERTS, k=1) if rng.random() < 0.3 else [],
        "led_team": rng.randint(3, 12) if led else 0,
    }


def render(c: dict, rng: random.Random) -> str:
    lines = [
        f"# {c['name']}",
        f"{c['title']} | {c['years']} years of experience",
        "",
        "## Summary",
        f"{c['title']} with {c['years']} years across "
        f"{', '.join(co.split()[1].lower() for co in c['companies'])} businesses.",
        "",
        "## Experience",
    ]
    skills = list(c["skills"])
    rng.shuffle(skills)
    per_job = max(1, len(skills) // len(c["companies"]))
    for j, company in enumerate(c["companies"]):
        role = c["title"] if j == 0 else rng.choice(TITLES)
        lines.append(f"### {role}, {company} ({2024 - 3 * j - 3}-{2024 - 3 * j})")
        job_skills = skills[j * per_job : (j + 1) * per_job] or skills[:1]
        for s in job_skills:
            lines.append(f"- {SKILLS[s][0]}")
        if j == 0 and c["led_team"]:
            lines.append(
                f"- Led a team of {c['led_team']} engineers and analysts; ran hiring "
                "and quarterly planning."
            )
        lines.append("")
    lines += [
        "## Skills",
        ", ".join(sorted(c["skills"])),
        "",
        "## Education",
        f"{c['degree']}, {c['university']}",
        "",
    ]
    if c["certs"]:
        lines += ["## Certifications", *[f"- {x}" for x in c["certs"]], ""]
    return "\n".join(lines)


def queries(cands: list[dict], rng: random.Random) -> list[dict]:
    qs: list[dict] = []

    def ids(pred) -> list[str]:
        return [c["id"] for c in cands if pred(c)]

    for skill, (_, para) in SKILLS.items():
        rel = ids(lambda c, s=skill: s in c["skills"])
        if not rel:
            continue
        qs.append(
            {
                "type": "keyword",
                "query": f"Which candidates have {skill} experience?",
                "relevant": rel,
            }
        )
        if para:
            qs.append({"type": "paraphrase", "query": f"Who has done {para}?", "relevant": rel})
    for company in COMPANIES:
        rel = ids(lambda c, co=company: co in c["companies"])
        if rel:
            qs.append(
                {"type": "company", "query": f"Who has worked at {company}?", "relevant": rel}
            )
    for cert in CERTS:
        rel = ids(lambda c, x=cert: x in c["certs"])
        if rel:
            qs.append(
                {
                    "type": "keyword",
                    "query": f"Who holds the {cert} certification?",
                    "relevant": rel,
                }
            )
    for c in rng.sample(cands, 15):
        qs.append(
            {
                "type": "person",
                "query": f"Where did {c['name']} study and what degree?",
                "relevant": [c["id"]],
            }
        )
    rel = ids(lambda c: c["led_team"] > 0)
    qs.append(
        {"type": "paraphrase", "query": "Which candidates have managed people?", "relevant": rel}
    )
    for skill in ["Kubernetes", "PyTorch", "XGBoost"]:
        rel = ids(lambda c, s=skill: c["led_team"] > 0 and s in c["skills"])
        if rel:
            qs.append(
                {
                    "type": "compound",
                    "query": f"Who has led a team and also worked with {skill}?",
                    "relevant": rel,
                }
            )
    return qs


def main() -> None:
    rng = random.Random(SEED)
    used: set[str] = set()
    cands = [make_candidate(rng, i, used) for i in range(N_CANDIDATES)]
    out = ROOT / "data" / "sample_resumes"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.md"):
        old.unlink()
    for c in cands:
        (out / f"{c['id']}.md").write_text(render(c, rng), encoding="utf-8")
    qs = queries(cands, rng)
    (ROOT / "eval").mkdir(exist_ok=True)
    with open(ROOT / "eval" / "queries.jsonl", "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q) + "\n")
    print(f"wrote {len(cands)} resumes and {len(qs)} labeled queries")


if __name__ == "__main__":
    main()

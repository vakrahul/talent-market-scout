"""Skill canonicalization and once-per-posting frequency counting.

Merges spelling/casing variants (e.g., "Postgres", "PostgreSQL", "PSQL" -> "PostgreSQL")
across three layers:
  1. Curated canonical alias dictionary
  2. Learned aliases recalled from Tier 3 LangGraph Store Memory
  3. Optional LLM canonicalization over remaining unseen unique skills across batches
Counts each canonical skill AT MOST ONCE per posting_id.
"""

from __future__ import annotations

import re

from scout.models.schemas import SkillCount

_PUNCT_SPACE_RE = re.compile(r"[\s_\-/]+")

# Curated high-precision canonical skill alias map (keys normalized lowercase)
BASE_SKILL_ALIASES: dict[str, str] = {
    # Databases & Data Stores
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "ms sql": "SQL Server",
    "ms sql server": "SQL Server",
    "sql server": "SQL Server",
    "t-sql": "SQL Server",
    "tsql": "SQL Server",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "dynamo": "DynamoDB",
    "dynamodb": "DynamoDB",
    "aws dynamodb": "DynamoDB",
    "bigquery": "BigQuery",
    "google bigquery": "BigQuery",
    "gcp bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "aws redshift": "Amazon Redshift",
    "snowflake": "Snowflake",
    "snowflake db": "Snowflake",
    "redis": "Redis",
    "elasticsearch": "Elasticsearch",
    "elastic search": "Elasticsearch",
    "oracle": "Oracle DB",
    "oracle db": "Oracle DB",
    "oracle sql": "Oracle DB",
    "pl/sql": "PL/SQL",
    "plsql": "PL/SQL",
    # Languages
    "python": "Python",
    "python3": "Python",
    "python 3": "Python",
    "sql": "SQL",
    "structured query language": "SQL",
    "r": "R",
    "r programming": "R",
    "r language": "R",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ecmascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "java": "Java",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    "go": "Go",
    "golang": "Go",
    "go lang": "Go",
    "rust": "Rust",
    "scala": "Scala",
    "bash": "Bash/Shell",
    "shell": "Bash/Shell",
    "shell scripting": "Bash/Shell",
    "bash scripting": "Bash/Shell",
    # BI & Analytics
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms power bi": "Power BI",
    "microsoft power bi": "Power BI",
    "tableau": "Tableau",
    "tableau desktop": "Tableau",
    "tableau server": "Tableau",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "advanced excel": "Excel",
    "looker": "Looker",
    "looker studio": "Looker",
    "google data studio": "Looker",
    "qlik": "Qlik",
    "qlikview": "Qlik",
    "qliksense": "Qlik",
    "qlik sense": "Qlik",
    "google analytics": "Google Analytics",
    "ga4": "Google Analytics",
    "sas": "SAS",
    "spss": "SPSS",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "experimentation": "A/B Testing",
    "data visualization": "Data Visualization",
    "data viz": "Data Visualization",
    "data visualizations": "Data Visualization",
    "data visualisations": "Data Visualization",
    "dashboarding": "Data Visualization",
    "data analysis": "Data Analysis",
    "data analytics": "Data Analysis",
    "bi": "Business Intelligence",
    "business intelligence": "Business Intelligence",
    "ai": "AI",
    "artificial intelligence": "AI",
    "statistical analysis": "Statistics",
    "statistics": "Statistics",
    "etl": "ETL/ELT",
    "elt": "ETL/ELT",
    "etl/elt": "ETL/ELT",
    "data modeling": "Data Modeling",
    "data modelling": "Data Modeling",
    "data warehousing": "Data Warehousing",
    "data warehouse": "Data Warehousing",
    # Data Engineering & ML/AI
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "dbt": "dbt",
    "dbt core": "dbt",
    "dbt cloud": "dbt",
    "databricks": "Databricks",
    "hadoop": "Hadoop",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "genai": "Generative AI",
    "gen ai": "Generative AI",
    "generative ai": "Generative AI",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    # Cloud, DevOps & Infrastructure
    "aws": "AWS",
    "amazon web services": "AWS",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "ms azure": "Azure",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "docker": "Docker",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "kube": "Kubernetes",
    "terraform": "Terraform",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "ci cd": "CI/CD",
    "jenkins": "Jenkins",
    "github actions": "GitHub Actions",
    "git": "Git",
    "github": "Git",
    "gitlab": "Git",
    "linux": "Linux",
    "unix": "Linux",
    # Web, Backend & Engineering
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "angular": "Angular",
    "angularjs": "Angular",
    "vue": "Vue.js",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    "django": "Django",
    "flask": "Flask",
    "fastapi": "FastAPI",
    "spring": "Spring Boot",
    "spring boot": "Spring Boot",
    "springboot": "Spring Boot",
    ".net": ".NET",
    "dotnet": ".NET",
    "asp.net": ".NET",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful": "REST APIs",
    "restful apis": "REST APIs",
    "graphql": "GraphQL",
    "microservices": "Microservices",
    "microservice": "Microservices",
    "system design": "System Design",
    "agile": "Agile/Scrum",
    "scrum": "Agile/Scrum",
    "jira": "Jira",
    # Non-software Engineering domains (for ambiguous "Engineer" variants)
    "autocad": "AutoCAD",
    "auto cad": "AutoCAD",
    "solidworks": "SolidWorks",
    "solid works": "SolidWorks",
    "cad": "CAD",
    "revit": "Revit",
    "civil 3d": "Civil 3D",
    "matlab": "MATLAB",
    "plc": "PLC",
    "scada": "SCADA",
    "pe license": "PE License",
    "six sigma": "Six Sigma",
    "lean": "Lean Manufacturing",
}


def _norm_key(skill: str) -> str:
    cleaned = skill.strip().lower()
    cleaned = re.sub(r"^\W+|\W+$", "", cleaned)
    # Preserve c++, c#, .net, a/b testing, ci/cd, pl/sql
    if cleaned in BASE_SKILL_ALIASES:
        return cleaned
    compact = _PUNCT_SPACE_RE.sub(" ", cleaned).strip()
    return compact or cleaned


def normalize_skill_name(
    raw_skill: str,
    extra_aliases: dict[str, str] | None = None,
) -> str:
    """Resolve a raw skill string to its canonical display name."""
    raw = (raw_skill or "").strip()
    if not raw:
        return ""
    lower = raw.lower()
    norm = _norm_key(raw)

    if extra_aliases:
        if lower in extra_aliases:
            return extra_aliases[lower]
        if norm in extra_aliases:
            return extra_aliases[norm]

    if lower in BASE_SKILL_ALIASES:
        return BASE_SKILL_ALIASES[lower]
    if norm in BASE_SKILL_ALIASES:
        return BASE_SKILL_ALIASES[norm]

    # Clean casing for unmapped skills while preserving acronyms (e.g., HIPAA, SOC2, DAX)
    if raw.isupper() and len(raw) <= 6:
        return raw
    if any(ch.isupper() for ch in raw[1:]):
        return raw
    return raw.title()


def canonicalize_and_count_skills(
    posting_skills: dict[str, list[str]],
    total_relevant_postings: int,
    learned_aliases: dict[str, str] | None = None,
    llm_aliases: dict[str, str] | None = None,
    top_n: int = 20,
) -> tuple[list[SkillCount], dict[str, list[str]]]:
    """Canonicalize skills (cycle-free) and count each canonical skill AT MOST ONCE per posting_id.

    Returns:
      - `top_skills`: sorted list of SkillCount (with merged_variants & sample_posting_ids)
      - `per_posting_canonical`: mapping `posting_id -> deduplicated canonical skill list`
    """
    canonical_targets = {v.lower() for v in BASE_SKILL_ALIASES.values()}
    merged_aliases: dict[str, str] = {}
    for source_map in (learned_aliases, llm_aliases):
        if not source_map:
            continue
        for k, v in source_map.items():
            key = k.strip().lower()
            val = v.strip()
            if not key or not val or key == val.lower():
                continue
            # Cycle-prevention guard: never remap an already-canonical term or base alias
            if key in BASE_SKILL_ALIASES or key in canonical_targets:
                continue
            # Resolve target through base map so chains flatten to a single canonical display name
            val_norm = BASE_SKILL_ALIASES.get(val.lower(), val)
            if val_norm.lower() != key:
                merged_aliases[key] = val_norm

    skill_postings: dict[str, set[str]] = {}
    skill_variants: dict[str, set[str]] = {}
    per_posting_canonical: dict[str, list[str]] = {}

    for posting_id, raw_list in posting_skills.items():
        seen_for_posting: list[str] = []
        seen_set: set[str] = set()
        for raw in raw_list:
            raw_clean = (raw or "").strip()
            if not raw_clean or len(raw_clean) > 60:
                continue
            canonical = normalize_skill_name(raw_clean, extra_aliases=merged_aliases)
            if not canonical:
                continue
            skill_variants.setdefault(canonical, set()).add(raw_clean)
            if canonical not in seen_set:
                seen_set.add(canonical)
                seen_for_posting.append(canonical)
                skill_postings.setdefault(canonical, set()).add(posting_id)
        per_posting_canonical[posting_id] = seen_for_posting

    denom = max(1, total_relevant_postings)
    counts: list[SkillCount] = []
    for canonical, pids in skill_postings.items():
        sorted_pids = sorted(pids)
        variants = sorted(skill_variants.get(canonical, set()))
        counts.append(
            SkillCount(
                canonical_skill=canonical,
                count=len(sorted_pids),
                share_pct=round((len(sorted_pids) / denom) * 100.0, 1),
                merged_variants=variants,
                sample_posting_ids=sorted_pids[:10],
            )
        )

    counts.sort(key=lambda s: (-s.count, s.canonical_skill.lower()))
    return counts[:top_n], per_posting_canonical


def collect_unmapped_skills(
    posting_skills: dict[str, list[str]],
    learned_aliases: dict[str, str] | None = None,
) -> list[str]:
    """Return unique raw skills not already in BASE_SKILL_ALIASES or learned_aliases."""
    known = set(BASE_SKILL_ALIASES.keys())
    if learned_aliases:
        known.update(k.strip().lower() for k in learned_aliases.keys())

    unmapped: set[str] = set()
    for raw_list in posting_skills.values():
        for raw in raw_list:
            clean = (raw or "").strip()
            if not clean or len(clean) > 50:
                continue
            if clean.lower() not in known and _norm_key(clean) not in known:
                unmapped.add(clean)
    return sorted(unmapped)

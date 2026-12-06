"""Skill extraction, normalization, and skill gap analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# Canonical skill dictionary organized by domain category.
SKILL_CATEGORIES: dict[str, list[str]] = {
    "Programming Languages": [
        "Python",
        "Java",
        "JavaScript",
        "TypeScript",
        "C++",
        "C#",
        "C",
        "Go",
        "Rust",
        "SQL",
        "R",
        "Scala",
        "Kotlin",
        "Swift",
        "PHP",
        "Ruby",
        "Bash",
        "HTML",
        "CSS",
        "SASS",
    ],
    "Frameworks & Libraries": [
        "React",
        "Next.js",
        "Angular",
        "Vue.js",
        "Svelte",
        "Django",
        "Flask",
        "FastAPI",
        "Spring Boot",
        "Node.js",
        "Express.js",
        "Streamlit",
        "Tailwind CSS",
        "Bootstrap",
        "Material UI",
        "Redux",
        "GraphQL",
        "REST API",
        "SQLAlchemy",
        "Pydantic",
    ],
    "Machine Learning & AI": [
        "Machine Learning",
        "Deep Learning",
        "Natural Language Processing",
        "Computer Vision",
        "Scikit-learn",
        "PyTorch",
        "TensorFlow",
        "Keras",
        "Hugging Face",
        "Transformers",
        "Sentence Transformers",
        "LangChain",
        "LLMs",
        "RAG",
        "Generative AI",
        "Pandas",
        "NumPy",
        "SciPy",
        "XGBoost",
        "LightGBM",
        "OpenCV",
        "NLTK",
        "spaCy",
        "TF-IDF",
        "Feature Engineering",
        "Model Evaluation",
        "Data Analysis",
        "Data Visualization",
        "Statistics",
    ],
    "Databases & Data": [
        "PostgreSQL",
        "MySQL",
        "MongoDB",
        "SQLite",
        "Redis",
        "Elasticsearch",
        "Snowflake",
        "BigQuery",
        "Apache Spark",
        "Kafka",
        "Airflow",
        "ETL",
        "NoSQL",
        "Vector Databases",
        "FAISS",
    ],
    "Cloud & DevOps": [
        "AWS",
        "Azure",
        "Google Cloud Platform",
        "Docker",
        "Kubernetes",
        "CI/CD",
        "GitHub Actions",
        "Jenkins",
        "Terraform",
        "Linux",
        "Nginx",
        "MLflow",
        "Microservices",
    ],
    "Tools & Testing": [
        "Git",
        "GitHub",
        "GitLab",
        "Jira",
        "Pytest",
        "Unit Testing",
        "Jest",
        "Cypress",
        "Playwright",
        "Plotly",
        "Matplotlib",
        "Seaborn",
        "Power BI",
        "Tableau",
        "PyMuPDF",
        "ReportLab",
        "Figma",
        "Webpack",
        "Vite",
        "Agile",
        "Scrum",
    ],
    "Soft Skills": [
        "Communication",
        "Leadership",
        "Problem Solving",
        "Teamwork",
        "Collaboration",
        "Time Management",
        "Critical Thinking",
        "Adaptability",
        "Project Management",
        "Mentoring",
        "Presentation Skills",
        "Analytical Thinking",
        "Stakeholder Management",
        "Attention to Detail",
    ],
}

# Mapping of lowercase aliases/synonyms to canonical skill names.
SKILL_ALIASES: dict[str, list[str]] = {
    "Python": ["python", "python3", "python 3"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js", "ecmascript", "es6"],
    "TypeScript": ["typescript", "ts"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp"],
    "C": ["c"],
    "Go": ["golang", "go"],
    "Rust": ["rust"],
    "SQL": ["sql", "t-sql", "pl/sql"],
    "R": ["r"],
    "Scala": ["scala"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift"],
    "PHP": ["php"],
    "Ruby": ["ruby"],
    "Bash": ["bash", "shell scripting", "shell script"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "SASS": ["sass", "scss"],
    "React": ["react", "reactjs", "react.js"],
    "Next.js": ["next.js", "nextjs"],
    "Angular": ["angular", "angularjs"],
    "Vue.js": ["vue.js", "vuejs", "vue"],
    "Svelte": ["svelte"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi", "fast api"],
    "Spring Boot": ["spring boot", "springboot"],
    "Node.js": ["node.js", "nodejs", "node js"],
    "Express.js": ["express.js", "expressjs", "express"],
    "Streamlit": ["streamlit"],
    "Tailwind CSS": ["tailwind css", "tailwindcss", "tailwind"],
    "Bootstrap": ["bootstrap"],
    "Material UI": ["material ui", "mui"],
    "Redux": ["redux", "redux toolkit"],
    "GraphQL": ["graphql"],
    "REST API": ["rest api", "rest apis", "restful api", "restful apis", "restful"],
    "SQLAlchemy": ["sqlalchemy"],
    "Pydantic": ["pydantic"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "dl"],
    "Natural Language Processing": ["natural language processing", "nlp"],
    "Computer Vision": ["computer vision"],
    "Scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow"],
    "Keras": ["keras"],
    "Hugging Face": ["hugging face", "huggingface"],
    "Transformers": ["transformers"],
    "Sentence Transformers": ["sentence transformers", "sentence-transformers"],
    "LangChain": ["langchain"],
    "LLMs": ["llms", "llm", "large language models", "large language model"],
    "RAG": ["retrieval-augmented generation", "retrieval augmented generation", "rag"],
    "Generative AI": ["generative ai", "genai", "gen ai"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "SciPy": ["scipy"],
    "XGBoost": ["xgboost"],
    "LightGBM": ["lightgbm"],
    "OpenCV": ["opencv"],
    "NLTK": ["nltk"],
    "spaCy": ["spacy"],
    "TF-IDF": ["tf-idf", "tfidf"],
    "Feature Engineering": ["feature engineering"],
    "Model Evaluation": ["model evaluation", "model validation"],
    "Data Analysis": ["data analysis", "exploratory data analysis", "eda"],
    "Data Visualization": ["data visualization", "data visualisation"],
    "Statistics": ["statistics", "statistical analysis", "statistical modeling"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb", "mongo"],
    "SQLite": ["sqlite"],
    "Redis": ["redis"],
    "Elasticsearch": ["elasticsearch", "elastic search"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery", "google bigquery"],
    "Apache Spark": ["apache spark", "pyspark", "spark"],
    "Kafka": ["kafka", "apache kafka"],
    "Airflow": ["airflow", "apache airflow"],
    "ETL": ["etl", "elt"],
    "NoSQL": ["nosql"],
    "Vector Databases": ["vector database", "vector databases", "pinecone", "chromadb", "weaviate", "qdrant"],
    "FAISS": ["faiss"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Google Cloud Platform": ["google cloud platform", "google cloud", "gcp"],
    "Docker": ["docker", "containerization"],
    "Kubernetes": ["kubernetes", "k8s"],
    "CI/CD": ["ci/cd", "cicd", "continuous integration", "continuous deployment"],
    "GitHub Actions": ["github actions"],
    "Jenkins": ["jenkins"],
    "Terraform": ["terraform"],
    "Linux": ["linux", "ubuntu"],
    "Nginx": ["nginx"],
    "MLflow": ["mlflow"],
    "Microservices": ["microservices", "microservice architecture"],
    "Git": ["git"],
    "GitHub": ["github"],
    "GitLab": ["gitlab"],
    "Jira": ["jira"],
    "Pytest": ["pytest"],
    "Unit Testing": ["unit testing", "unit tests", "automated testing", "integration testing"],
    "Jest": ["jest"],
    "Cypress": ["cypress"],
    "Playwright": ["playwright"],
    "Plotly": ["plotly"],
    "Matplotlib": ["matplotlib"],
    "Seaborn": ["seaborn"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "PyMuPDF": ["pymupdf", "fitz"],
    "ReportLab": ["reportlab"],
    "Figma": ["figma"],
    "Webpack": ["webpack"],
    "Vite": ["vite"],
    "Agile": ["agile", "agile methodology"],
    "Scrum": ["scrum"],
    "Communication": ["communication", "written communication", "verbal communication"],
    "Leadership": ["leadership", "team leadership", "tech lead"],
    "Problem Solving": ["problem solving", "problem-solving"],
    "Teamwork": ["teamwork", "team player", "cross-functional team", "cross-functional teams"],
    "Collaboration": ["collaboration", "collaborative"],
    "Time Management": ["time management"],
    "Critical Thinking": ["critical thinking"],
    "Adaptability": ["adaptability", "adaptable"],
    "Project Management": ["project management"],
    "Mentoring": ["mentoring", "mentorship", "coaching"],
    "Presentation Skills": ["presentation skills", "presentations"],
    "Analytical Thinking": ["analytical thinking", "analytical skills"],
    "Stakeholder Management": ["stakeholder management", "stakeholders"],
    "Attention to Detail": ["attention to detail", "detail-oriented", "detail oriented"],
}

# Skills requiring case-sensitive matching on short/ambiguous tokens to avoid false positives.
CASE_SENSITIVE_ALIASES: set[str] = {"C", "R", "Go", "RAG", "ML", "DL"}


def _build_skill_to_category() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for category, skills in SKILL_CATEGORIES.items():
        for skill in skills:
            mapping[skill] = category
    return mapping


SKILL_TO_CATEGORY: dict[str, str] = _build_skill_to_category()


def _compile_patterns() -> dict[str, list[re.Pattern[str]]]:
    """Compile boundary-safe regex patterns for each canonical skill."""
    compiled: dict[str, list[re.Pattern[str]]] = {}
    for canonical, aliases in SKILL_ALIASES.items():
        patterns: list[re.Pattern[str]] = []
        for alias in aliases:
            escaped = re.escape(alias)
            # Use non-alphanumeric boundaries so C++, C#, CI/CD, Next.js match accurately
            if canonical in CASE_SENSITIVE_ALIASES and len(alias) <= 3:
                # Match exact uppercase token for C, R, Go (Go title-cased), RAG
                token = "Go" if alias == "go" else alias.upper()
                escaped_cs = re.escape(token)
                # Ensure C does not match inside C++ or C#
                if token == "C":
                    pattern_str = r"(?<![A-Za-z0-9_])C(?![A-Za-z0-9_+#])"
                elif token == "R":
                    pattern_str = r"(?<![A-Za-z0-9_.])R(?![A-Za-z0-9_+#.])"
                else:
                    pattern_str = rf"(?<![A-Za-z0-9_]){escaped_cs}(?![A-Za-z0-9_])"
                patterns.append(re.compile(pattern_str))
            else:
                pattern_str = rf"(?<![A-Za-z0-9_+#]){escaped}(?![A-Za-z0-9_+#])"
                patterns.append(re.compile(pattern_str, re.IGNORECASE))
        compiled[canonical] = patterns
    return compiled


_COMPILED_PATTERNS = _compile_patterns()


@dataclass
class SkillGapResult:
    """Comparison of extracted skills between resume and job description."""

    resume_skills: list[str]
    jd_skills: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    additional_skills: list[str]
    coverage_percentage: float
    resume_skills_by_category: dict[str, list[str]] = field(default_factory=dict)
    jd_skills_by_category: dict[str, list[str]] = field(default_factory=dict)
    matched_by_category: dict[str, list[str]] = field(default_factory=dict)
    missing_by_category: dict[str, list[str]] = field(default_factory=dict)
    technical_skills_resume: list[str] = field(default_factory=list)
    soft_skills_resume: list[str] = field(default_factory=list)
    required_jd_skills: list[str] = field(default_factory=list)
    preferred_jd_skills: list[str] = field(default_factory=list)
    matched_required_skills: list[str] = field(default_factory=list)
    missing_required_skills: list[str] = field(default_factory=list)
    matched_preferred_skills: list[str] = field(default_factory=list)
    missing_preferred_skills: list[str] = field(default_factory=list)
    required_coverage_percentage: float = 0.0
    preferred_coverage_percentage: float = 0.0
    has_explicit_preferred_section: bool = False


_PREFERRED_HEADER_RE = re.compile(
    r"^(?:preferred(?:\s+skills|\s+qualifications|\s+experience)?|"
    r"nice[\s-]+to[\s-]+have(?:\s+skills)?|"
    r"bonus(?:\s+skills|\s+qualifications)?|"
    r"desired(?:\s+skills|\s+qualifications)?|"
    r"optional(?:\s+skills|\s+qualifications)?|"
    r"good\s+to\s+have)\s*:?\s*$",
    re.IGNORECASE,
)

_REQUIRED_HEADER_RE = re.compile(
    r"^(?:required(?:\s+skills|\s+qualifications|\s+experience)?|"
    r"minimum\s+qualifications|core\s+requirements|requirements|"
    r"responsibilities|key\s+responsibilities|about\s+the\s+role|"
    r"qualifications|must[\s-]+have(?:\s+skills)?)\s*:?\s*$",
    re.IGNORECASE,
)


def split_jd_required_and_preferred(jd_text: str) -> tuple[str, str, bool]:
    """Separate job description text into required and preferred segments when labeled."""
    if not jd_text or not jd_text.strip():
        return "", "", False

    required_lines: list[str] = []
    preferred_lines: list[str] = []
    in_preferred = False
    found_preferred = False

    for raw_line in jd_text.split("\n"):
        stripped = raw_line.strip()
        cleaned_header = re.sub(r"^[•\-–—*#\s]+|[:\s]+$", "", stripped)

        if cleaned_header and _PREFERRED_HEADER_RE.match(cleaned_header):
            in_preferred = True
            found_preferred = True
            continue
        if cleaned_header and _REQUIRED_HEADER_RE.match(cleaned_header):
            in_preferred = False
            required_lines.append(raw_line)
            continue

        # Handle inline preference cues on individual bullets
        if re.search(r"\b(?:preferred|nice\s+to\s+have|bonus|a\s+plus)\b", stripped, re.IGNORECASE) and not in_preferred:
            preferred_lines.append(raw_line)
            found_preferred = True
        elif in_preferred:
            preferred_lines.append(raw_line)
        else:
            required_lines.append(raw_line)

    return "\n".join(required_lines).strip(), "\n".join(preferred_lines).strip(), found_preferred


def extract_skills(text: str) -> list[str]:
    """Extract normalized, deduplicated canonical skills from text."""
    if not text or not text.strip():
        return []

    found: list[str] = []
    seen: set[str] = set()

    # Iterate in canonical dictionary order for deterministic, clean ordering
    for category_skills in SKILL_CATEGORIES.values():
        for canonical in category_skills:
            if canonical in seen:
                continue
            for pattern in _COMPILED_PATTERNS.get(canonical, []):
                if pattern.search(text):
                    seen.add(canonical)
                    found.append(canonical)
                    break

    return found


def group_skills_by_category(skills: list[str]) -> dict[str, list[str]]:
    """Group a list of canonical skills by their domain category."""
    grouped: dict[str, list[str]] = {}
    for skill in skills:
        category = SKILL_TO_CATEGORY.get(skill, "Other")
        grouped.setdefault(category, []).append(skill)
    return grouped


def split_technical_and_soft_skills(skills: list[str]) -> tuple[list[str], list[str]]:
    """Separate canonical skills into technical skills and soft skills."""
    technical: list[str] = []
    soft: list[str] = []
    for skill in skills:
        if SKILL_TO_CATEGORY.get(skill) == "Soft Skills":
            soft.append(skill)
        else:
            technical.append(skill)
    return technical, soft


def analyze_skill_gap(resume_text: str, jd_text: str) -> SkillGapResult:
    """Extract skills from resume and JD and compute gap metrics (required vs preferred)."""
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)

    req_text, pref_text, has_pref_section = split_jd_required_and_preferred(jd_text)
    required_raw = extract_skills(req_text) if req_text else list(jd_skills)
    preferred_raw = extract_skills(pref_text) if pref_text else []

    # Required precedence: if a skill appears in both required and preferred, treat it as required
    required_set = set(required_raw)
    required_jd_skills = [s for s in jd_skills if s in required_set]
    preferred_jd_skills = [s for s in jd_skills if s in set(preferred_raw) and s not in required_set]

    # Fallback if required text had zero skills and preferred took everything
    if not required_jd_skills and preferred_jd_skills and not has_pref_section:
        required_jd_skills = list(jd_skills)
        preferred_jd_skills = []

    resume_set = set(resume_skills)
    jd_set = set(jd_skills)

    matched = [skill for skill in jd_skills if skill in resume_set]
    missing = [skill for skill in jd_skills if skill not in resume_set]
    additional = [skill for skill in resume_skills if skill not in jd_set]

    matched_required = [s for s in required_jd_skills if s in resume_set]
    missing_required = [s for s in required_jd_skills if s not in resume_set]
    matched_preferred = [s for s in preferred_jd_skills if s in resume_set]
    missing_preferred = [s for s in preferred_jd_skills if s not in resume_set]

    coverage = round((len(matched) / len(jd_skills)) * 100.0, 1) if jd_skills else 0.0
    req_coverage = round((len(matched_required) / len(required_jd_skills)) * 100.0, 1) if required_jd_skills else 0.0
    pref_coverage = round((len(matched_preferred) / len(preferred_jd_skills)) * 100.0, 1) if preferred_jd_skills else 0.0
    technical_resume, soft_resume = split_technical_and_soft_skills(resume_skills)

    return SkillGapResult(
        resume_skills=resume_skills,
        jd_skills=jd_skills,
        matched_skills=matched,
        missing_skills=missing,
        additional_skills=additional,
        coverage_percentage=coverage,
        resume_skills_by_category=group_skills_by_category(resume_skills),
        jd_skills_by_category=group_skills_by_category(jd_skills),
        matched_by_category=group_skills_by_category(matched),
        missing_by_category=group_skills_by_category(missing),
        technical_skills_resume=technical_resume,
        soft_skills_resume=soft_resume,
        required_jd_skills=required_jd_skills,
        preferred_jd_skills=preferred_jd_skills,
        matched_required_skills=matched_required,
        missing_required_skills=missing_required,
        matched_preferred_skills=matched_preferred,
        missing_preferred_skills=missing_preferred,
        required_coverage_percentage=req_coverage,
        preferred_coverage_percentage=pref_coverage,
        has_explicit_preferred_section=bool(preferred_jd_skills),
    )

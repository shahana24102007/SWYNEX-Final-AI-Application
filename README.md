# ResumeIQ — AI-Powered ATS-Friendly Resume Evaluation & Job Matching System

**SWYNEX Internship – Task 2 & Task 3 Project**

An enterprise-style, locally executed AI Resume Evaluation and Job Matching Platform built with Python, Streamlit, PyMuPDF, Sentence Transformers (`all-MiniLM-L6-v2`), Scikit-learn, Plotly, and ReportLab. It provides three **strictly separate** evaluation pillars — **ATS Compatibility Analysis**, **Intelligent Job Matching**, and **Benchmark Model Evaluation & Failure Analysis** — without requiring paid APIs or secret API keys.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Task 2 vs. Task 3 Functionality](#task-2-vs-task-3-functionality)
- [Problem Statement & Objectives](#problem-statement--objectives)
- [Key Features](#key-features)
- [ATS Compatibility Analysis](#ats-compatibility-analysis)
- [Intelligent Job Matching Methodology](#intelligent-job-matching-methodology)
- [Model Evaluation Methodology & Dataset](#model-evaluation-methodology--dataset)
- [Actual Evaluation Metrics & Failure Analysis](#actual-evaluation-metrics--failure-analysis)
- [Technology Stack](#technology-stack)
- [Project Architecture](#project-architecture)
- [Installation Instructions](#installation-instructions)
- [How to Run the Application](#how-to-run-the-application)
- [How to Run Tests](#how-to-run-tests)
- [Sample Inputs and Actual Outputs](#sample-inputs-and-actual-outputs)
- [Screenshots](#screenshots)
- [Ethical Considerations & Responsible AI](#ethical-considerations--responsible-ai)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)

---

## Project Overview

**ResumeIQ** upgrades the SWYNEX Task 2 AI Resume Analyzer into an ATS-friendly resume evaluation and benchmarked NLP platform for Task 3. Instead of collapsing unrelated signals into a single opaque number, the platform reports **ATS Compatibility**, **Job Match Similarity & Skill Coverage**, and **Model Evaluation Reliability** independently with transparent rules and disclaimers.

---

## Task 2 vs. Task 3 Functionality

### Existing Task 2 Functionality (Preserved)
- PDF resume upload, header/corruption/encryption/blank validation, and layout-sorted text extraction via PyMuPDF (`src/resume_parser.py`).
- Structured candidate information extraction (name, email, phone, education, work experience, projects, technical skills, soft skills, certifications) returning `Not detected` when absent (`src/information_extractor.py`).
- Canonical skill normalization across 7 categories with false-positive guards (`src/skill_extractor.py`).
- Local `all-MiniLM-L6-v2` semantic similarity matching with overlapping chunk pooling and Scikit-learn cosine similarity (`src/semantic_matcher.py`).
- Evidence-based recommendations (`src/recommendation_engine.py`) and downloadable ReportLab PDF screening reports (`src/report_generator.py`).
- Demonstration resumes and job descriptions in `sample_data/`.

### New Task 3 Functionality (Added)
- **Rule-Based ATS Compatibility Analyzer (`src/ats_evaluator.py`)**: Evaluates contact metadata, 10-point section completeness, recognizable headings, layout/formatting interference risks, and unique JD keyword coverage without rewarding keyword stuffing.
- **Required vs. Preferred Skill Separation (`src/skill_extractor.py`, `src/pipeline.py`)**: Distinguishes critical required skills from optional preferred qualifications, plus experience, project, and education relevance insights.
- **Labelled Evaluation Dataset & Model Evaluator (`sample_data/evaluation_dataset.json`, `src/model_evaluator.py`)**: Evaluates `all-MiniLM-L6-v2` across 33 synthetic resume-JD pairs (`9` validation for threshold calibration + `24` held-out test pairs) reporting Accuracy, Precision, Recall, Macro F1, Weighted F1, per-class metrics, and a 3×3 confusion matrix.
- **Dedicated Failure Case Analysis (`src/failure_analyzer.py`)**: Audits genuine misclassifications and 5 canonical edge-case scenarios (`Keyword Overlap Without Experience`, `Synonym Phrasing Gap`, `Short Relevant Resume`, `Shared Vocabulary Across Different Role`, `Under-Scored Relevant Projects`) plus documented model limitations.
- **Modern Enterprise AI Multi-Page UI (`app.py`, `assets/styles.css`, `.streamlit/config.toml`)**: Collapsible sidebar navigation across 8 modules (`Overview`, `Resume Analysis`, `ATS Evaluation`, `Job Matching`, `Model Evaluation`, `Failure Analysis`, `Recommendations`, `Reports`) in Midnight Navy (`#111827`), Slate Blue (`#24334B`), Electric Violet (`#8B5CF6`), Cyan (`#22D3EE`), and Mint Green (`#34D399`).
- **Separate Evaluation Report Exports (`src/report_generator.py`)**: Standalone Model Evaluation PDF and CSV exports alongside upgraded Candidate Evaluation PDF reports.

---

## Problem Statement & Objectives

### Problem Statement
Job applicants frequently lack transparent feedback on two distinct hurdles: (1) whether their resume is cleanly parseable and structurally complete for Automated Tracking Systems (ATS), and (2) how closely their actual experience and skills align semantically with a target role. Furthermore, semantic embedding prototypes often go unbenchmarked on edge cases such as keyword stuffing, non-standard skill synonyms, or short resumes.

### Objectives
1. Provide a transparent, rule-based **ATS Compatibility** assessment independent of commercial ATS claims.
2. Separate **Required** vs. **Preferred** job skills and combine them with local `all-MiniLM-L6-v2` semantic similarity and section-level insights.
3. Benchmark `all-MiniLM-L6-v2` on a labelled synthetic evaluation dataset using a leakage-free validation-only threshold calibration procedure.
4. Surface real observed model failures and document concrete architectural limitations and improvements.

---

## Key Features
- **8-Module Enterprise Sidebar**: `Overview`, `Resume Analysis`, `ATS Evaluation`, `Job Matching`, `Model Evaluation`, `Failure Analysis`, `Recommendations`, and `Reports`.
- **Non-Combined Evaluation Pillars**: ATS Compatibility, Semantic Job Match, and Benchmark Model Evaluation are displayed as distinct cards and exported in separate reports.
- **Strict Grounding**: Candidate details never invent missing fields (`Not detected` badges), and recommendations never suggest fabricating unverified experience.
- **Local & API-Free**: Runs completely offline after caching `all-MiniLM-L6-v2` (~90 MB).

---

## ATS Compatibility Analysis

Implemented in `src/ats_evaluator.py` using transparent, deterministic rules totaling 100 points:
1. **Contact Information (25 pts)**: Candidate Name (8 pts), Email Address (9 pts), Phone Number (8 pts).
2. **Section Completeness (35 pts)**: Work Experience (10 pts), Education (8 pts), Technical Skills (7 pts), Projects (6 pts), Summary & Certifications (4 pts); also tracks Soft Skills across a 10-item checklist.
3. **ATS Readability & Formatting (25 pts)**: Recognizable standard section headings (8 pts), readable text & scannable word count (7 pts), layout cleanliness checking non-ASCII glyph density, fragmented multi-column lines, long unwrapped blocks, and page count (10 pts).
4. **Unique JD Keyword Alignment (15 pts)**: Percentage of unique JD domain terms and skills found in the resume. A repetition detector flags terms repeated excessively (`>= 7` occurrences or `> 4%` word density) without awarding extra score.

> **Disclaimer:** This rule-based readiness indicator is **not** an official score from any commercial ATS (such as Workday, Greenhouse, Taleo, or iCIMS).

---

## Intelligent Job Matching Methodology

1. **Required vs. Preferred Separation**: `split_jd_required_and_preferred` parses job description headings (`Required Skills`, `Preferred Qualifications`, `Nice to Have`, etc.) and inline preference cues so missing optional skills are not treated as critical blockers.
2. **Chunk-Pooled Semantic Similarity**: `compute_semantic_match` splits long texts into overlapping 160-word chunks, computes L2-normalized `all-MiniLM-L6-v2` embeddings, and evaluates cosine similarity (`sklearn.metrics.pairwise.cosine_similarity`).
3. **Granular Insights**: Reports overall semantic similarity, section-level similarities (`Summary`, `Skills`, `Experience`, `Projects`, `Education`), and requirement-level alignment excerpts.

> **Disclaimer:** Semantic similarity measures vector proximity in embedding space — it is **not** a hiring probability or official ATS ranking.

---

## Model Evaluation Methodology & Dataset

### Dataset (`sample_data/evaluation_dataset.json`)
- **Total Pairs**: `33` clearly labelled synthetic resume-JD pairs (`9` validation + `24` held-out test).
- **Relevance Labels**: `HIGH MATCH`, `MEDIUM MATCH`, `LOW MATCH` assigned manually from documented rubric criteria.
- **Covered Scenarios**: Strong matches, partial matches, unrelated roles, similar skills using synonyms, keyword overlap without engineering experience, relevant projects with fewer exact keywords, short resumes, missing information, and cross-domain applications.

### Validation-Only Threshold Calibration
To avoid tuning thresholds on the final test set, `calibrate_thresholds_on_validation` computes similarity scores exclusively on the `9` validation pairs (`VAL-01`–`VAL-09`) and searches discrete cutoffs maximizing validation Macro F1 (with class-mean midpoint tie-breaking):
- **Validation Class Means**: `HIGH MATCH` = `69.37%`, `MEDIUM MATCH` = `45.67%`, `LOW MATCH` = `5.33%`
- **Calibrated Cutoffs**: `LOW MATCH < 19.0%`, `19.0% <= MEDIUM MATCH < 57.0%`, `HIGH MATCH >= 57.0%` (`Validation Macro F1 = 0.8857`)

---

## Actual Evaluation Metrics & Failure Analysis

Executed directly via `all-MiniLM-L6-v2` on the `24` held-out test pairs (saved in `sample_data/sample_outputs/model_evaluation_summary.json`):

### Held-Out Test Metrics
| Metric | Value |
| :--- | :---: |
| **Held-Out Test Size** | 24 pairs |
| **Accuracy** | **62.5%** (15 / 24) |
| **Macro Precision / Recall / F1** | `0.8125` / `0.6389` / **`0.6029`** |
| **Weighted Precision / Recall / F1** | `0.8359` / `0.6250` / **`0.6109`** |

### Per-Class Performance
| Relevance Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **HIGH MATCH** | 1.0000 | 0.6667 | 0.8000 | 9 |
| **MEDIUM MATCH** | 0.4375 | 1.0000 | 0.6087 | 7 |
| **LOW MATCH** | 1.0000 | 0.2500 | 0.4000 | 8 |

### 3×3 Confusion Matrix (`Actual \\ Predicted`)
| Actual \\ Predicted | HIGH MATCH | MEDIUM MATCH | LOW MATCH |
| :--- | :---: | :---: | :---: |
| **HIGH MATCH** | 6 | 3 | 0 |
| **MEDIUM MATCH** | 0 | 7 | 0 |
| **LOW MATCH** | 0 | 6 | 2 |

### Observed Failure Case Examples (9 Confirmed Failures on Test Set)
- **`EVAL-16` (Keyword Overlap Without Experience — `LOW MATCH` predicted `MEDIUM MATCH` at `33.8%`)**: Office coordinator listing Python, FastAPI, Docker, and Kubernetes under a 2-hour webinar and interests pulled the averaged bi-encoder vector upward. *Improvement*: weight Experience/Projects sections higher than Interests and add cross-encoder reranking.
- **`EVAL-17` & `EVAL-18` (Shared Vocabulary Across Different Role — `LOW MATCH` predicted `MEDIUM MATCH` at `48.5%` & `38.3%`)**: Technical Recruiter and Product Manager resumes repeated ML/Python stack terminology without hands-on coding experience. *Improvement*: verb-frame/role-intent filtering (`built/deployed` vs `screened/oversaw`).
- **`EVAL-06` (Synonym Phrasing Gap — `HIGH MATCH` predicted `MEDIUM MATCH` at `51.5%`)**: Systems engineer describing Docker/Kubernetes/AWS/CI/CD using conceptual synonyms instead of brand names scored below the `57.0%` HIGH cutoff. *Improvement*: domain synonym expansion and fine-tuned resume-JD embeddings.
- **`EVAL-07` & `EVAL-24` (Relevant Projects With Fewer Exact Keywords — `HIGH MATCH` predicted `MEDIUM MATCH` at `56.0%` & `30.7%`)**: Hands-on NLP/document-screening projects described functionally without library brand names scored conservatively. *Improvement*: capability-level requirement max-pooling.
- **`EVAL-19`, `EVAL-21`, `EVAL-22` (`LOW MATCH` predicted `MEDIUM MATCH` at `29.9%`, `28.6%`, `27.5%`)**: Short stub and adjacent/unrelated resumes scored slightly above the low `19.0%` validation cutoff, highlighting the sensitivity of threshold calibration on compact validation sets.
- **`EVAL-08` (Short Relevant Resume — `HIGH MATCH` predicted `HIGH MATCH` at `57.2%`)**: Passed just `0.2%` above the `57.0%` threshold; flagged as a borderline edge-case scenario.

---

## Technology Stack
- **Python**: `3.11+` (tested on `Python 3.14.7`)
- **Frontend**: Streamlit (`>=1.50.0`)
- **PDF Parsing**: PyMuPDF (`pymupdf`)
- **Semantic Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Metrics & Similarity**: `scikit-learn`, `numpy`, `pandas`
- **Visualizations**: `plotly`
- **PDF & CSV Exports**: `reportlab`, Python `csv`
- **Testing**: `pytest`, Streamlit `AppTest`

---

## Project Architecture

```text
Task 3/
├── app.py                                  # Enterprise 8-page Streamlit application
├── requirements.txt                        # Project dependencies
├── README.md                               # Documentation (Task 2 + Task 3)
├── .gitignore                              # Excludes venvs, caches, secrets, temp files
├── .streamlit/
│   └── config.toml                         # Midnight Navy & Electric Violet theme
├── assets/
│   └── styles.css                          # Enterprise AI SaaS styling
├── src/
│   ├── __init__.py                         # Package exports
│   ├── resume_parser.py                    # PyMuPDF PDF validation & text extraction
│   ├── information_extractor.py            # Contact & section extraction (Not detected safe)
│   ├── skill_extractor.py                  # Skill normalization + required/preferred separation
│   ├── ats_evaluator.py                    # Rule-based ATS compatibility & keyword checks
│   ├── semantic_matcher.py                 # Local all-MiniLM-L6-v2 embeddings & cosine similarity
│   ├── model_evaluator.py                  # Validation threshold calibration & sklearn metrics
│   ├── failure_analyzer.py                 # Observed failure diagnostics & limitations
│   ├── recommendation_engine.py            # Evidence-based improvement recommendations
│   ├── report_generator.py                 # Separate Candidate PDF + Model Eval PDF/CSV exports
│   └── pipeline.py                         # End-to-end orchestration pipeline
├── sample_data/
│   ├── evaluation_dataset.json             # 33 labelled synthetic evaluation pairs (9 val / 24 test)
│   ├── generate_demo_data.py               # Generates demo PDFs & real Task 2/3 sample outputs
│   ├── sample_job_descriptions/            # python_developer.txt, machine_learning_engineer.txt, frontend_developer.txt
│   ├── sample_resumes/                     # 3 fictional demonstration resumes (.txt and .pdf)
│   └── sample_outputs/                     # Actual generated JSON, CSV, and PDF outputs
└── tests/
    ├── test_resume_parser.py
    ├── test_information_extractor.py
    ├── test_skill_extractor.py
    ├── test_ats_evaluator.py
    ├── test_semantic_matcher.py
    ├── test_model_evaluator_and_failure.py
    ├── test_recommendation_and_report.py
    └── test_app_ui.py
```

---

## Installation Instructions

```powershell
cd [enter your path of the folder]
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## How to Run the Application

```powershell
streamlit run app.py
```

*(If `streamlit` is not on your Windows `PATH`, run `python -m streamlit run app.py` using your Python interpreter.)*

To regenerate all demonstration PDFs, candidate reports, and model evaluation CSV/PDF outputs:

```powershell
python sample_data/generate_demo_data.py
```

---

## How to Run Tests

```powershell
pytest -v
```

*(Latest verified run: **31 passed, 0 failed** covering PDF edge cases including empty/corrupted/password-protected/image-only PDFs, information extraction, required vs. preferred skills, ATS compatibility, `all-MiniLM-L6-v2` semantic matching, validation threshold calibration, metrics, confusion matrix, failure analysis, PDF/CSV exports, and Streamlit `AppTest` UI workflows.)*

---

## Sample Inputs and Actual Outputs

All sample resumes (`Alex Rivera`, `Priya Nair`, `Jordan Lee`) are fictional demonstration data. Actual outputs saved in `sample_data/sample_outputs/all_demo_results_summary.json`:

| Demonstration Case | ATS Compatibility | Job Match Similarity | Required Skill Coverage |
| :--- | :---: | :---: | :---: |
| **Alex Rivera** vs **Python Developer** *(Strong Match)* | **95.2%** (`Strong ATS Readiness`) | **80.1%** (`Strong Semantic Alignment`) | **71.4%** |
| **Priya Nair** vs **ML Engineer** *(Partial/Moderate Match)* | **94.3%** (`Strong ATS Readiness`) | **66.6%** (`Moderate Semantic Alignment`) | **67.9%** |
| **Jordan Lee** vs **Frontend Developer** *(Strong Match)* | **95.6%** (`Strong ATS Readiness`) | **74.7%** (`Strong Semantic Alignment`) | **73.9%** |
| **Jordan Lee** vs **Python Developer** *(Poor / Cross-Role)* | **88.6%** (`Strong ATS Readiness`) | **49.8%** (`Partial Semantic Alignment`) | **23.8%** |

---

## Screenshots

<img width="1600" height="772" alt="image" src="https://github.com/user-attachments/assets/000c7306-a98f-4710-a522-31ca5cb853f5" />
<img width="1600" height="770" alt="image" src="https://github.com/user-attachments/assets/34463908-1d47-49db-8831-5b53cf68740c" />
<img width="1600" height="777" alt="image" src="https://github.com/user-attachments/assets/8519bc3a-0601-42a2-9186-5cb9052ae38f" />
<img width="1600" height="775" alt="image" src="https://github.com/user-attachments/assets/0f2652d0-67a1-4ab5-987e-81293b476f0d" />
<img width="1476" height="906" alt="image" src="https://github.com/user-attachments/assets/90876549-96a3-40c3-a386-01aba51b7ab9" />
<img width="1475" height="897" alt="image" src="https://github.com/user-attachments/assets/a71931c6-7876-4f08-b1ba-0c61adfdea88" />

---

## Limitations
- **Compact Synthetic Evaluation Set**: `33` synthetic pairs (`24` held-out test) demonstrate directional model behavior and failure modes rather than production-scale hiring benchmarks.
- **Bi-Encoder Limitations**: `all-MiniLM-L6-v2` averages semantic token vectors, making it susceptible to keyword stuffing, non-coding roles sharing technical vocabulary, and conceptual synonyms without brand keywords.
- **No OCR Support**: Scanned image-only PDFs without selectable text are rejected with a clear error message.
- **Non-Official Scores**: Neither the ATS Compatibility indicator nor the cosine similarity score represents a commercial ATS score or probability of hiring.

---

## Ethical Considerations & Responsible AI

ResumeIQ is designed as a resume evaluation and job-matching assistance tool. It supports candidates by providing transparent feedback on resume structure, ATS compatibility, skill coverage, and semantic alignment with job descriptions. It is not intended to replace human judgment or make autonomous recruitment decisions.

### 1. Candidate Privacy & Data Protection
- Resume documents may contain personally identifiable information, including names, email addresses, phone numbers, education, and employment history.
- ResumeIQ is designed for local execution, avoiding the need for paid external AI APIs or cloud-based resume analysis.
- Users should only upload resumes they own or have explicit permission to process.
- Real candidate resumes and generated reports containing personal information should not be committed to public GitHub repositories.
- Users are responsible for protecting locally stored resumes, exported reports, and other sensitive files.

### 2. Fairness & Algorithmic Bias
- Semantic similarity models may produce biased or inconsistent results due to differences in language, terminology, writing styles, and domain representation.
- Candidates using non-standard resume formats, unconventional section headings, or alternative descriptions of their skills may receive lower scores.
- The evaluation dataset contains only 33 synthetic resume–job description pairs and is not representative of the entire job market or workforce.
- ResumeIQ does not assess a candidate's personal worth, potential, or overall professional ability.

### 3. Transparency & Explainability
- ATS Compatibility and Semantic Job Match are calculated and displayed as separate evaluation indicators.
- The ATS evaluation uses documented rule-based criteria, while semantic matching uses the `all-MiniLM-L6-v2` embedding model.
- Scores are estimates based on the implemented evaluation methodology, not official commercial ATS scores or hiring probabilities.
- Recommendations are intended to highlight potential improvements and should be reviewed against the candidate's actual qualifications.

### 4. Human Oversight & Responsible Use
- ResumeIQ must be used as a decision-support tool rather than an automated recruitment or candidate rejection system.
- Recruiters and users should independently verify extracted information, skill matches, and generated recommendations.
- Final hiring decisions should involve qualified human reviewers and consider relevant experience, demonstrated abilities, and individual circumstances.
- Candidates should never add fabricated skills, certifications, employment history, or achievements merely to improve an automated score.

### 5. Model Limitations & Accountability
- The semantic matching model may produce false positives and false negatives, as demonstrated by the documented failure cases.
- Evaluation results from a small synthetic dataset should not be interpreted as proof of real-world recruitment accuracy or fairness.
- Model outputs should be interpreted with caution, and users should not rely exclusively on automated scores when evaluating candidates.
- Further evaluation using larger, diverse, representative datasets and fairness testing is necessary before considering high-stakes recruitment applications.

**Responsible AI Statement:** ResumeIQ aims to promote transparent, evidence-based, and responsible resume evaluation. Its outputs are intended to assist human decision-making, not replace it.

---

## Future Enhancements
- Two-stage retrieval + cross-encoder reranking to distinguish hands-on engineering bullets from keyword lists or adjacent non-coding roles.
- Section-weighted embeddings (prioritizing Experience and Projects over Interests/Coursework).
- Optional OCR pipeline (Tesseract/EasyOCR) for scanned PDFs and DOCX support.
- Larger domain-specific annotated evaluation benchmark across additional industries.

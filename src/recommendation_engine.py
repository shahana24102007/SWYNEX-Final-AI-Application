"""Evidence-based resume improvement recommendations."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from src.information_extractor import NOT_DETECTED, CandidateInfo
from src.semantic_matcher import SemanticMatchResult
from src.skill_extractor import SkillGapResult

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might", "must", "can",
    "this", "that", "these", "those", "we", "you", "our", "your", "their", "they", "it",
    "its", "who", "which", "what", "when", "where", "how", "all", "any", "both", "each",
    "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same",
    "so", "than", "too", "very", "just", "about", "into", "through", "during", "before",
    "after", "above", "below", "between", "under", "over", "using", "use", "used", "work",
    "working", "role", "position", "candidate", "ideal", "looking", "seeking", "team",
    "company", "years", "year", "experience", "required", "preferred", "responsibilities",
    "requirements", "qualifications", "skills", "ability", "strong", "good", "excellent",
    "knowledge", "understanding", "familiarity", "plus", "including", "across", "within",
    "build", "building", "develop", "developing", "design", "designing", "collaborate",
    "support", "ensure", "help", "join", "well", "high", "new", "based", "etc",
    "hiring", "craft", "implement", "implementing", "maintain", "maintaining",
    "power", "powering", "next",
}

ACTION_VERBS = {
    "architected", "automated", "built", "created", "delivered", "deployed", "designed",
    "developed", "engineered", "enhanced", "evaluated", "implemented", "improved",
    "integrated", "launched", "led", "migrated", "optimized", "reduced", "refactored",
    "scaled", "streamlined", "tested", "trained", "validated",
}


@dataclass
class RecommendationReport:
    """Categorized, factual recommendations derived from resume and JD analysis."""

    missing_skill_recommendations: list[str] = field(default_factory=list)
    missing_keywords: list[str] = field(default_factory=list)
    keyword_recommendations: list[str] = field(default_factory=list)
    project_recommendations: list[str] = field(default_factory=list)
    alignment_recommendations: list[str] = field(default_factory=list)
    formatting_recommendations: list[str] = field(default_factory=list)

    def all_recommendations(self) -> list[tuple[str, list[str]]]:
        return [
            ("Missing Skills & Upskilling", self.missing_skill_recommendations),
            ("Job Description Keyword Alignment", self.keyword_recommendations),
            ("Project & Experience Impact", self.project_recommendations),
            ("Semantic Alignment with Role Requirements", self.alignment_recommendations),
            ("Formatting & Completeness", self.formatting_recommendations),
        ]


def extract_missing_jd_keywords(
    resume_text: str,
    jd_text: str,
    already_tracked_skills: list[str],
    top_n: int = 10,
) -> list[str]:
    """Identify recurring high-signal domain terms in JD that do not appear in the resume."""
    resume_lower = resume_text.lower()
    tracked_lower: set[str] = set()
    for skill in already_tracked_skills:
        s_low = skill.lower()
        tracked_lower.add(s_low)
        for part in re.split(r"[\s./]+", s_low):
            if len(part) >= 2:
                tracked_lower.add(part)

    tokens = re.findall(r"\b[a-z][a-z0-9\-/+]{2,}\b", jd_text.lower())
    counts = Counter(
        tok
        for tok in tokens
        if tok not in STOPWORDS and tok not in tracked_lower and not tok.isdigit()
    )

    missing: list[str] = []
    for word, _freq in counts.most_common(40):
        if not re.search(rf"\b{re.escape(word)}\b", resume_lower):
            missing.append(word)
        if len(missing) >= top_n:
            break
    return missing


def generate_recommendations(
    resume_text: str,
    jd_text: str,
    candidate_info: CandidateInfo,
    skill_gap: SkillGapResult,
    semantic_match: SemanticMatchResult,
    word_count: int,
) -> RecommendationReport:
    """Generate practical, non-hallucinatory resume improvement recommendations."""
    report = RecommendationReport()

    # 1. Missing skills recommendations (prioritize required skills over optional preferred skills)
    if skill_gap.missing_required_skills:
        top_missing_req = skill_gap.missing_required_skills[:8]
        report.missing_skill_recommendations.append(
            f"Critical gap — {len(skill_gap.missing_required_skills)} required skill(s) from the job description were not detected: "
            f"{', '.join(top_missing_req)}"
            + ("." if len(skill_gap.missing_required_skills) <= 8 else ", and others.")
        )
        if skill_gap.missing_preferred_skills:
            report.missing_skill_recommendations.append(
                f"Optional / nice-to-have skills not detected ({len(skill_gap.missing_preferred_skills)}): "
                f"{', '.join(skill_gap.missing_preferred_skills[:6])}. These are lower-priority differentiators rather than critical blockers."
            )
        report.missing_skill_recommendations.append(
            "Only add missing skills to your resume if you genuinely have hands-on familiarity with them; "
            "for unfamiliar requirements, consider building a small portfolio project or earning a relevant credential."
        )
    elif skill_gap.missing_preferred_skills:
        report.missing_skill_recommendations.append(
            "All required job description skills were detected in your resume. "
            f"Optional preferred skills not detected ({len(skill_gap.missing_preferred_skills)}): "
            f"{', '.join(skill_gap.missing_preferred_skills[:6])} (not critical gaps)."
        )
    elif skill_gap.missing_skills:
        top_missing = skill_gap.missing_skills[:8]
        report.missing_skill_recommendations.append(
            f"The target job description lists {len(skill_gap.missing_skills)} skill(s) not detected in your resume: "
            f"{', '.join(top_missing)}"
            + ("." if len(skill_gap.missing_skills) <= 8 else ", and others.")
        )
        report.missing_skill_recommendations.append(
            "Only add missing skills to your resume if you genuinely have hands-on familiarity with them; "
            "for unfamiliar requirements, consider building a small portfolio project or earning a relevant credential."
        )
    else:
        report.missing_skill_recommendations.append(
            "All skills detected in the target job description were also found in your resume. "
            "Focus on demonstrating depth and measurable outcomes for those matched skills."
        )

    # 2. Missing keywords
    missing_keywords = extract_missing_jd_keywords(
        resume_text=resume_text,
        jd_text=jd_text,
        already_tracked_skills=skill_gap.jd_skills + skill_gap.resume_skills,
        top_n=8,
    )
    report.missing_keywords = missing_keywords
    if missing_keywords:
        report.keyword_recommendations.append(
            f"Important domain terms in the job description not found verbatim in your resume: "
            f"{', '.join(missing_keywords)}."
        )
        report.keyword_recommendations.append(
            "Where accurate to your actual background, mirror the job description's exact terminology "
            "in your summary, experience bullets, and project descriptions."
        )
    else:
        report.keyword_recommendations.append(
            "Your resume already incorporates the primary domain terms used in the job description."
        )

    # 3. Project & experience description improvements
    if not candidate_info.projects:
        report.project_recommendations.append(
            "No dedicated 'Projects' section was detected. Adding 2–3 relevant projects with problem statements, "
            "technologies used, and concrete outcomes can strengthen alignment."
        )
    else:
        proj_text = " ".join(candidate_info.projects)
        has_metrics = bool(re.search(r"\b\d+(?:\.\d+)?%|\b\d+\+|\$\d+|\b\d+\s*(?:ms|s|users|records|rows|pages|x)\b", proj_text, re.I))
        has_action_verb = any(re.search(rf"\b{v}\b", proj_text.lower()) for v in ACTION_VERBS)
        if not has_metrics:
            report.project_recommendations.append(
                "Your detected project descriptions lack quantifiable metrics. Where truthful, include measurable "
                "results (e.g., latency reduction, accuracy/F1 improvement, test coverage, or dataset size)."
            )
        if not has_action_verb:
            report.project_recommendations.append(
                "Start project bullets with strong action verbs (e.g., Built, Engineered, Deployed, Optimized) "
                "and clearly state the tools used and problem solved."
            )
        if has_metrics and has_action_verb:
            report.project_recommendations.append(
                "Your project section includes action verbs and measurable details. Consider tailoring the top bullet "
                "of each project to highlight the matched skills for this specific role."
            )

    if not candidate_info.experience:
        report.project_recommendations.append(
            "No dedicated 'Work Experience' section was detected. If you have internships, freelance work, or "
            "relevant part-time roles, include them under a clear 'Experience' heading."
        )
    else:
        exp_text = " ".join(candidate_info.experience)
        if not re.search(r"\b\d+(?:\.\d+)?%|\b\d+\+", exp_text):
            report.project_recommendations.append(
                "Quantify impact in your Work Experience bullets (e.g., percentage improvements, volume handled, "
                "or time saved) so recruiters can quickly gauge scope."
            )

    # 4. Semantic alignment recommendations
    if semantic_match.requirement_matches:
        low_matches = [m for m in semantic_match.requirement_matches if m.similarity_pct < 45.0]
        if low_matches:
            weak_examples = "; ".join(f'"{m.requirement[:90]}" ({m.similarity_pct:.1f}%)' for m in low_matches[:2])
            report.alignment_recommendations.append(
                f"Low semantic overlap was detected for specific JD requirements such as: {weak_examples}. "
                "If you have relevant experience in these areas, make it more explicit in your bullets."
            )
        else:
            report.alignment_recommendations.append(
                "Your resume shows consistent semantic alignment across the extracted job description requirements."
            )

    if semantic_match.similarity_score < 50.0:
        report.alignment_recommendations.append(
            f"Overall semantic similarity is {semantic_match.similarity_score:.1f}% ({semantic_match.alignment_label}). "
            "Consider adding a concise 2–3 sentence Professional Summary tailored to the target role's core focus."
        )

    # 5. Formatting & completeness checks
    missing_fields: list[str] = []
    if candidate_info.name == NOT_DETECTED:
        missing_fields.append("candidate name")
    if candidate_info.email == NOT_DETECTED:
        missing_fields.append("email address")
    if candidate_info.phone == NOT_DETECTED:
        missing_fields.append("phone number")
    if not candidate_info.education:
        missing_fields.append("education section")

    if missing_fields:
        report.formatting_recommendations.append(
            f"The parser could not detect: {', '.join(missing_fields)}. Ensure standard section headings "
            "(e.g., 'Education', 'Experience', 'Projects', 'Skills') and plain text contact headers are used."
        )

    if word_count < 150:
        report.formatting_recommendations.append(
            f"Extracted resume length is relatively short ({word_count} words). Expand project and experience "
            "descriptions with technical context and outcomes."
        )
    elif word_count > 1100:
        report.formatting_recommendations.append(
            f"Extracted resume length is {word_count} words. Consider tightening bullets to keep the resume "
            "concise (typically 1–2 pages) and focused on role-relevant achievements."
        )
    else:
        report.formatting_recommendations.append(
            f"Resume length ({word_count} words) is within a healthy, readable range for technical screening."
        )

    if not candidate_info.soft_skills:
        report.formatting_recommendations.append(
            "No explicit soft skills were detected. Incorporating collaboration, communication, or problem-solving "
            "context within work/project bullets can round out your profile."
        )

    return report

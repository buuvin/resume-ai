from typing import Literal

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(..., min_length=1)
    job_description_text: str = Field(..., min_length=1)
    supplemental_text: str | None = None
    case_id: str = "adhoc"

class DomainEntities(BaseModel):
    languages: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    platforms: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    databases: list[str] = Field(default_factory=list)
    concepts: list[str] = Field(default_factory=list)

class AlignmentEvidence(BaseModel):
    source: Literal["ner", "keybert", "bulletpoints"]
    requirement: str
    sub_requirement: str = ""
    evidence: str
    alignment: float
    exact_match: bool

class RequirementItem(BaseModel):
    """A preferred requirement surfaced for display; weight is stored data."""

    text: str
    weight: float

class AnalysisResult(BaseModel):
    matched_skills: list[str]
    underrepresented_skills: list[str]
    missing_skills: list[str]
    resume_keyphrases: list[str]
    job_description_keyphrases: list[str]
    supplemental_keyphrases: list[str]
    alignment_score: float
    resume_entities: DomainEntities
    job_description_entities: DomainEntities
    supplemental_entities: DomainEntities
    alignment_evidence: list[AlignmentEvidence] = Field(default_factory=list)
    resume_title_lines: list[str] = Field(default_factory=list)
    preferred_requirements: list[RequirementItem] = Field(default_factory=list)

class ImprovementAction(BaseModel):
    """One LLM-judged recommended change (Phase 5).

    The LLM picks ``coverage`` from the C3 label set and
    ``recommended_action`` from the action set, writes the reasoning, and
    chooses which retrieved rows support the verdict. It never touches
    the deterministic score in ``AnalysisResult``.
    """

    requirement: str
    coverage: Literal["matched", "underrepresented", "missing"]
    reasoning: str
    recommended_action: Literal[
        "add_evidence", "strengthen", "reword", "remove", "reinforce"
    ]
    supporting_evidence: list[str] = Field(default_factory=list)


class ImprovementResult(BaseModel):
    rewritten_summary: str = ""
    rewritten_bullets: list[str] = []
    explanations: list[str] = []
    actions: list[ImprovementAction] = Field(default_factory=list)


class RequirementAssessment(BaseModel):
    """Phase 5 LLM verdict for one requirement (Phase 5.5 overlay).

    Carried into a refinement plan only when the action layer ran (an
    ``OPENROUTER_API_KEY`` is set); the planner is fully functional
    with it absent — fail-soft like every Phase 5 artefact.
    """

    coverage: Literal["matched", "underrepresented", "missing"]
    recommended_action: Literal[
        "add_evidence", "strengthen", "reword", "remove", "reinforce"
    ]
    reasoning: str
    # True when this bullet appears in the action's supporting_evidence.
    bullet_endorsed: bool


class RequirementSupport(BaseModel):
    """One resume bullet's support for one requirement (Phase 5.5).

    Planning only — records how strongly the bullet backs the
    requirement and what a future rewrite should do about it.
    ``requirement_score`` is the deterministic C3 score for the
    requirement (the same arithmetic as ``AnalysisResult.alignment_score``,
    per requirement); the plan-level ``preserve_requirements`` /
    ``strengthen_requirements`` lists are derived from it by the 0.70
    threshold. The independent LLM verdict overlays in ``assessment``
    without changing the score or the lists.
    """

    requirement: str
    # Best retrieval cosine across this bullet's rows for the requirement.
    alignment: float
    exact_match: bool
    # Deterministic C3 score for the requirement (0..1).
    requirement_score: float
    assessment: RequirementAssessment | None = None
    # Other resume bullets backing the same requirement.
    also_supported_by: list[str] = Field(default_factory=list)


class RefinementPlan(BaseModel):
    """A bullet-centric refinement plan (Phase 5.5).

    The sole input to the future LLM rewrite stage: a rewrite must not
    weaken anything in ``preserve_requirements`` and should strengthen
    where listed. No rewritten text is produced by this phase.
    """

    bullet: str
    # Empty for a bullet that supports no requirement (future
    # remove/reword candidate — still listed, per the artefact spec).
    supported_requirements: list[RequirementSupport] = Field(
        default_factory=list
    )
    preserve_requirements: list[str] = Field(default_factory=list)
    strengthen_requirements: list[str] = Field(default_factory=list)


class RefinementPlanResult(BaseModel):
    """All refinement plans for one analysis (Phase 5.5 artefact root)."""

    case_id: str = "adhoc"
    plans: list[RefinementPlan] = Field(default_factory=list)

class AnalyzeResponse(BaseModel):
    analysis: AnalysisResult
    improvements: ImprovementResult
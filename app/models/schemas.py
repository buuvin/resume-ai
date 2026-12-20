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

    Planning only. The LLM assessment is the primary signal for the
    plan ``decision`` (``matched`` → ``preserve``, otherwise
    ``strengthen``); when no assessment exists the deterministic C3
    score decides and ``decision_source`` records that the decision
    came from C3 rather than the LLM. ``requirement_score`` (C3) and
    ``assessment`` (LLM) are both kept so the two signals stay
    inspectable — ``signals_disagree`` flags every override.
    """

    requirement: str
    # Best retrieval cosine across this bullet's rows for the requirement.
    alignment: float
    exact_match: bool
    # Deterministic C3 score for the requirement (0..1) — diagnostic.
    requirement_score: float
    # LLM-primary plan decision; C3 only decides when assessment is None.
    decision: Literal["preserve", "strengthen"]
    # Which signal drove ``decision`` (explicit C3-fallback record).
    decision_source: Literal["llm", "c3"]
    # True when the C3 bucket of requirement_score differs from the
    # LLM's coverage verdict. Diagnostic only — the decision still
    # follows the LLM; no manual review is implied.
    signals_disagree: bool = False
    assessment: RequirementAssessment | None = None
    # Other resume bullets backing the same requirement.
    also_supported_by: list[str] = Field(default_factory=list)


class SelectedRewrite(BaseModel):
    """A Phase 5.2 decision recorded on a plan (empty in Phase 5.5).

    Phase 5.2 evaluates the candidate bullets for each strengthen
    opportunity (improvement potential, existing coverage, preservation
    risk) and may select no bullet at all when no legitimate
    improvement is possible — in which case no entry is written.
    """

    requirement: str
    target_bullet: str
    rationale: str = ""


class RefinementPlan(BaseModel):
    """A bullet-centric refinement plan (Phase 5.5).

    The sole input to the future LLM rewrite stage: a rewrite must not
    weaken anything in ``preserve_requirements`` and may address
    ``strengthen_requirements`` — opportunities, not instructions.
    ``candidate_bullets`` is a pool of linked bullets that could address
    those opportunities, never a list of mandatory rewrite targets;
    ``selected_rewrites`` stays empty until Phase 5.2 picks at most one
    candidate per opportunity (or none). No rewritten text is produced
    by this phase.
    """

    bullet: str
    # Empty for a bullet that supports no requirement (future
    # remove/reword candidate — still listed, per the artefact spec).
    supported_requirements: list[RequirementSupport] = Field(
        default_factory=list
    )
    preserve_requirements: list[str] = Field(default_factory=list)
    strengthen_requirements: list[str] = Field(default_factory=list)
    # Candidate pool: this bullet plus every other bullet linked to a
    # strengthen opportunity; empty when there are no opportunities.
    candidate_bullets: list[str] = Field(default_factory=list)
    # Populated by Phase 5.2; always empty in Phase 5.5.
    selected_rewrites: list[SelectedRewrite] = Field(default_factory=list)


class RefinementPlanResult(BaseModel):
    """All refinement plans for one analysis (Phase 5.5 artefact root)."""

    case_id: str = "adhoc"
    plans: list[RefinementPlan] = Field(default_factory=list)
    # Requirements judged "missing" (LLM primary, C3 fallback) that no
    # resume bullet links to: visible as gaps, never rewrite targets.
    unlinked_gap_requirements: list[str] = Field(default_factory=list)

class BulletRewrite(BaseModel):
    """One bullet's Phase 5.2 refinement outcome.

    The full list (every resume bullet, resume order) is produced on
    each run: untouched bullets appear with ``changed: false`` and an
    empty explanation, rejected rewrites keep the original text with
    ``"kept original: <reason>"`` recorded.
    """

    original: str
    rewritten: str
    changed: bool
    explanation: str = ""


class RefinementResult(BaseModel):
    """All Phase 5.2 rewrites for one analysis (artefact root).

    ``selected_rewrites`` holds the Stage A assignment (which bullet
    carries which strengthen opportunity); it may legitimately be empty
    when no improvement is possible.
    """

    case_id: str = "adhoc"
    # Which provider produced this result: "llm" or "local".
    provider: str = "local"
    rewrites: list[BulletRewrite] = Field(default_factory=list)
    selected_rewrites: list[SelectedRewrite] = Field(default_factory=list)


class AnalyzeResponse(BaseModel):
    analysis: AnalysisResult
    improvements: ImprovementResult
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

class AnalyzeResponse(BaseModel):
    analysis: AnalysisResult
    improvements: ImprovementResult
"""Bullet-centric refinement planning (Phase 5.5).

Inverts the requirement → evidence relationship produced by the
alignment machine and the Phase 5 action layer into per-bullet plans:
which requirements a bullet supports, which to preserve and which
present strengthening opportunities — decided by the LLM assessment
when available, with the deterministic C3 score as an explicit
fallback and diagnostic.

Planning only — no resume text is modified and no LLM rewriting happens
here. The written artefact is the sole input to the future rewrite
stage.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.models.schemas import (
    AlignmentEvidence,
    AnalysisResult,
    ImprovementAction,
    RefinementPlan,
    RefinementPlanResult,
    RequirementAssessment,
    RequirementSupport,
)
from app.services.analysis import (
    MATCHED_ALIGNMENT_THRESHOLD,
    UNDERREPRESENTED_ALIGNMENT_THRESHOLD,
    requirement_scores,
)
from app.services.evaluation import _slugify

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output"


def _c3_bucket(score: float) -> str:
    """Bucket a C3 score exactly like ``_summarize_alignment`` labels."""
    if score >= MATCHED_ALIGNMENT_THRESHOLD:
        return "matched"
    if score >= UNDERREPRESENTED_ALIGNMENT_THRESHOLD:
        return "underrepresented"
    return "missing"


def _decide(
    assessment: RequirementAssessment | None, score: float
) -> tuple[str, str, bool]:
    """Plan decision for one support: ``(decision, source, disagree)``.

    The LLM assessment is the primary signal: ``matched`` → ``preserve``
    (even when C3 is weak), ``underrepresented``/``missing`` →
    ``strengthen`` (even when C3 is strong — a linked bullet is a
    candidate, not proof). Without an assessment (fail-soft, no API
    key) the deterministic C3 0.70 threshold decides and ``source``
    records ``"c3"`` so the fallback is explicit in the artefact.
    ``disagree`` flags a C3-bucket/LLM-coverage mismatch for debugging;
    it never changes the decision.
    """
    if assessment is None:
        decision = (
            "preserve" if score >= MATCHED_ALIGNMENT_THRESHOLD else "strengthen"
        )
        return decision, "c3", False
    disagree = _c3_bucket(score) != assessment.coverage
    if assessment.coverage == "matched":
        return "preserve", "llm", disagree
    return "strengthen", "llm", disagree


def build_refinement_plans(
    analysis: AnalysisResult,
    resume_bullets: list[str],
    actions: list[ImprovementAction] | None = None,
    case_id: str = "adhoc",
) -> RefinementPlanResult:
    """Build bullet-centric refinement plans from an analysis (Phase 5.5).

    Deterministic and fail-soft: works with no ``ImprovementAction`` at
    all (every ``assessment`` stays ``None`` and every decision falls
    back to C3, recorded as ``decision_source="c3"``), so the artefact
    is always written. Only rows whose ``evidence`` is one of
    ``resume_bullets`` create links — education/certification lines are
    citable evidence but never rewrite targets, so they never become
    plans. Every bullet gets a plan, including bullets that support no
    requirement (empty support lists — future remove/reword candidates).

    Decisions are LLM-primary (``_decide``); C3 stays a diagnostic
    carried as ``requirement_score``. Requirements judged missing with
    no linked bullet anywhere land in ``unlinked_gap_requirements`` —
    visible as gaps, never automatic rewrite targets.
    """
    # Deterministic C3 score per requirement (same arithmetic as
    # AnalysisResult.alignment_score) — diagnostic only; the LLM
    # assessment decides when present.
    scores = requirement_scores(analysis.alignment_evidence)

    actions_by_requirement = {
        action.requirement: action for action in (actions or [])
    }

    # Deduplicate the universe while preserving resume order.
    bullets = list(dict.fromkeys(resume_bullets))
    bullet_set = set(bullets)

    # bullet -> requirement -> best row. Ties prefer the exact row so
    # ``exact_match`` survives when a 1.0 exact gate ties a 1.0 cosine.
    # First-seen requirement order per bullet keeps the artefact stable.
    best_rows: dict[str, dict[str, AlignmentEvidence]] = {}
    for row in analysis.alignment_evidence:
        if not row.evidence.strip() or row.evidence not in bullet_set:
            continue
        per_requirement = best_rows.setdefault(row.evidence, {})
        current = per_requirement.get(row.requirement)
        if current is None or (row.alignment, row.exact_match) > (
            current.alignment,
            current.exact_match,
        ):
            per_requirement[row.requirement] = row

    linked_requirements = {
        requirement
        for per_requirement in best_rows.values()
        for requirement in per_requirement
    }

    plans: list[RefinementPlan] = []
    for bullet in bullets:
        supports: list[RequirementSupport] = []
        for requirement, row in best_rows.get(bullet, {}).items():
            score = scores.get(requirement, 0.0)
            action = actions_by_requirement.get(requirement)
            assessment = (
                RequirementAssessment(
                    coverage=action.coverage,
                    recommended_action=action.recommended_action,
                    reasoning=action.reasoning,
                    bullet_endorsed=(
                        bullet in set(action.supporting_evidence)
                    ),
                )
                if action is not None
                else None
            )
            decision, source, disagree = _decide(assessment, score)
            supports.append(
                RequirementSupport(
                    requirement=requirement,
                    alignment=row.alignment,
                    exact_match=row.exact_match,
                    requirement_score=score,
                    decision=decision,
                    decision_source=source,
                    signals_disagree=disagree,
                    assessment=assessment,
                    also_supported_by=[
                        other
                        for other in bullets
                        if other != bullet
                        and requirement in best_rows.get(other, {})
                    ],
                )
            )
        strengthen = [
            item.requirement
            for item in supports
            if item.decision == "strengthen"
        ]
        # Candidate pool (never mandatory targets): this bullet plus
        # every other bullet linked to one of its strengthen
        # opportunities, in resume order. Phase 5.2 picks at most one
        # per opportunity — or none, when no legitimate improvement
        # exists.
        candidates = [bullet] if strengthen else []
        for item in supports:
            if item.decision != "strengthen":
                continue
            for other in item.also_supported_by:
                if other not in candidates:
                    candidates.append(other)
        plans.append(
            RefinementPlan(
                bullet=bullet,
                supported_requirements=supports,
                preserve_requirements=[
                    item.requirement
                    for item in supports
                    if item.decision == "preserve"
                ],
                strengthen_requirements=strengthen,
                candidate_bullets=candidates,
            )
        )

    # Gaps the bullet-centric plan cannot represent: judged missing
    # (LLM primary; C3 bucket under fallback) with no linked bullet
    # anywhere. Deterministic order: first appearance in the rows,
    # falling back to the action order for requirements without rows.
    unlinked_gaps: list[str] = []
    seen_gaps: set[str] = set()
    for requirement in [
        *(
            row.requirement
            for row in analysis.alignment_evidence
            if row.requirement not in linked_requirements
        ),
        *(
            action.requirement
            for action in (actions or [])
            if action.requirement not in linked_requirements
        ),
    ]:
        if requirement in seen_gaps:
            continue
        seen_gaps.add(requirement)
        action = actions_by_requirement.get(requirement)
        verdict = (
            action.coverage
            if action is not None
            else _c3_bucket(scores.get(requirement, 0.0))
        )
        if verdict == "missing":
            unlinked_gaps.append(requirement)

    return RefinementPlanResult(
        case_id=case_id,
        plans=plans,
        unlinked_gap_requirements=unlinked_gaps,
    )


def write_refinement_plans(
    result: RefinementPlanResult,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Write ``output/refinement_plan_<case_id>.json`` and return the path.

    Always written — planning is deterministic and needs no API key, so
    the artefact exists for inspection on every run.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"refinement_plan_{_slugify(result.case_id)}.json"
    path.write_text(
        json.dumps(result.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path

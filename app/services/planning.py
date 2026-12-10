"""Bullet-centric refinement planning (Phase 5.5).

Inverts the requirement → evidence relationship produced by the
alignment machine and the Phase 5 action layer into per-bullet plans:
which requirements a bullet supports, which of those are already well
covered (preserve) and which are weakly represented (strengthen).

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
from app.services.evaluation import _slugify

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output"


def build_refinement_plans(
    analysis: AnalysisResult,
    resume_bullets: list[str],
    actions: list[ImprovementAction] | None = None,
    case_id: str = "adhoc",
) -> RefinementPlanResult:
    """Build bullet-centric refinement plans from an analysis (Phase 5.5).

    Deterministic and fail-soft: works with no ``ImprovementAction`` at
    all (every ``assessment`` stays ``None``), so the artefact is
    identical with or without an API key. Only rows whose ``evidence``
    is one of ``resume_bullets`` create links — education/certification
    lines are citable evidence but never rewrite targets, so they never
    become plans. Every bullet gets a plan, including bullets that
    support no requirement (empty support lists — future remove/reword
    candidates).
    """
    # Deterministic C3 verdict per requirement: the field of record for
    # disposition. Requirements with rows always appear in exactly one
    # of these lists; the ``missing`` default below is conservative
    # (strengthen rather than preserve) for any anomaly.
    coverage: dict[str, str] = {}
    for label, requirements in (
        ("matched", analysis.matched_skills),
        ("underrepresented", analysis.underrepresented_skills),
        ("missing", analysis.missing_skills),
    ):
        for requirement in requirements:
            coverage[requirement] = label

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

    plans: list[RefinementPlan] = []
    for bullet in bullets:
        supports: list[RequirementSupport] = []
        for requirement, row in best_rows.get(bullet, {}).items():
            label = coverage.get(requirement, "missing")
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
            supports.append(
                RequirementSupport(
                    requirement=requirement,
                    alignment=row.alignment,
                    exact_match=row.exact_match,
                    coverage=label,
                    disposition=(
                        "preserve" if label == "matched" else "strengthen"
                    ),
                    assessment=assessment,
                    also_supported_by=[
                        other
                        for other in bullets
                        if other != bullet
                        and requirement in best_rows.get(other, {})
                    ],
                )
            )
        plans.append(
            RefinementPlan(
                bullet=bullet,
                supported_requirements=supports,
                preserve_requirements=[
                    item.requirement
                    for item in supports
                    if item.disposition == "preserve"
                ],
                strengthen_requirements=[
                    item.requirement
                    for item in supports
                    if item.disposition == "strengthen"
                ],
            )
        )
    return RefinementPlanResult(case_id=case_id, plans=plans)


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

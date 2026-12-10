import json

from app.models.schemas import (
    AlignmentEvidence,
    AnalysisResult,
    DomainEntities,
    ImprovementAction,
    RefinementPlanResult,
)
from app.services.planning import build_refinement_plans, write_refinement_plans


def _row(
    requirement: str,
    evidence: str,
    alignment: float = 0.5,
    exact: bool = False,
    source: str = "bulletpoints",
) -> AlignmentEvidence:
    return AlignmentEvidence(
        source=source,
        requirement=requirement,
        sub_requirement=requirement,
        evidence=evidence,
        alignment=alignment,
        exact_match=exact,
    )


def _analysis(
    rows: list[AlignmentEvidence],
    matched: tuple[str, ...] = (),
    under: tuple[str, ...] = (),
    missing: tuple[str, ...] = (),
) -> AnalysisResult:
    return AnalysisResult(
        matched_skills=list(matched),
        underrepresented_skills=list(under),
        missing_skills=list(missing),
        resume_keyphrases=[],
        job_description_keyphrases=[],
        supplemental_keyphrases=[],
        alignment_score=0.0,
        resume_entities=DomainEntities(),
        job_description_entities=DomainEntities(),
        supplemental_entities=DomainEntities(),
        alignment_evidence=rows,
    )


def test_plans_invert_rows_to_the_best_row_per_requirement():
    # Three rows for one (bullet, requirement): the best alignment wins
    # and the exact 1.0 row survives the tie-break.
    rows = [
        _row("Ship features", "Built X", 0.6),
        _row("Ship features", "Built X", 0.9),
        _row("Ship features", "Built X", 1.0, exact=True, source="ner"),
        _row("Know Python", "Built X", 0.5),
        _row("Know Python", "Used Y", 0.7),
    ]
    result = build_refinement_plans(
        _analysis(rows, matched=["Ship features"]),
        ["Built X", "Used Y"],
    )

    plans = {plan.bullet: plan for plan in result.plans}
    support = plans["Built X"].supported_requirements
    # Deduplicated to one support per requirement, first-seen order.
    assert [item.requirement for item in support] == [
        "Ship features",
        "Know Python",
    ]
    assert support[0].alignment == 1.0
    assert support[0].exact_match is True
    # Cross-bullet dependency: the same requirement leans on other bullets.
    assert support[1].also_supported_by == ["Used Y"]
    assert plans["Used Y"].supported_requirements[0].also_supported_by == [
        "Built X"
    ]


def test_disposition_follows_the_c3_verdict():
    rows = [
        _row("A matched", "Bullet", 0.9),
        _row("B under", "Bullet", 0.7),
        _row("C missing", "Bullet", 0.5),
    ]
    result = build_refinement_plans(
        _analysis(
            rows,
            matched=["A matched"],
            under=["B under"],
            missing=["C missing"],
        ),
        ["Bullet"],
    )

    plan = result.plans[0]
    assert plan.preserve_requirements == ["A matched"]
    assert plan.strengthen_requirements == ["B under", "C missing"]
    by_requirement = {
        item.requirement: item for item in plan.supported_requirements
    }
    assert by_requirement["A matched"].disposition == "preserve"
    assert by_requirement["A matched"].coverage == "matched"
    assert by_requirement["B under"].disposition == "strengthen"
    assert by_requirement["C missing"].disposition == "strengthen"


def test_assessment_overlays_without_changing_the_disposition():
    rows = [
        _row("Req", "Bullet A", 0.6),
        _row("Req", "Bullet B", 0.8),
    ]
    analysis = _analysis(rows, under=["Req"])
    # The LLM disagrees with C3 (says matched/reinforce): disposition
    # must stay C3-driven — strengthen.
    actions = [
        ImprovementAction(
            requirement="Req",
            coverage="matched",
            reasoning="solid",
            recommended_action="reinforce",
            supporting_evidence=["Bullet B"],
        )
    ]

    with_actions = build_refinement_plans(
        analysis, ["Bullet A", "Bullet B"], actions
    )
    by_bullet = {plan.bullet: plan for plan in with_actions.plans}
    support_a = by_bullet["Bullet A"].supported_requirements[0]
    support_b = by_bullet["Bullet B"].supported_requirements[0]

    assert support_a.assessment is not None
    assert support_a.assessment.coverage == "matched"
    assert support_a.assessment.bullet_endorsed is False
    assert support_b.assessment is not None
    assert support_b.assessment.bullet_endorsed is True
    assert support_a.disposition == "strengthen"
    assert support_b.disposition == "strengthen"

    # Fail-soft: no actions at all -> identical plans, assessments None.
    without_actions = build_refinement_plans(analysis, ["Bullet A", "Bullet B"])
    assert [
        (plan.bullet, plan.strengthen_requirements)
        for plan in without_actions.plans
    ] == [
        (plan.bullet, plan.strengthen_requirements)
        for plan in with_actions.plans
    ]
    assert all(
        item.assessment is None
        for plan in without_actions.plans
        for item in plan.supported_requirements
    )


def test_unlinked_bullet_still_gets_an_empty_plan():
    result = build_refinement_plans(
        _analysis([], missing=["No evidence at all"]),
        ["Orphan bullet"],
    )

    assert len(result.plans) == 1
    plan = result.plans[0]
    assert plan.bullet == "Orphan bullet"
    assert plan.supported_requirements == []
    assert plan.preserve_requirements == []
    assert plan.strengthen_requirements == []


def test_education_lines_and_placeholders_never_become_links():
    rows = [
        # Education line: citable evidence, but not in the bullet
        # universe, so it creates no link and no plan.
        _row("Degree required", "B.S. CS, Chapman University", 1.0, exact=True),
        # Placeholder row: no cited evidence.
        _row("Ship features", "", 0.0),
    ]
    result = build_refinement_plans(
        _analysis(rows, missing=["Degree required"]),
        ["Real bullet"],
    )

    assert [plan.bullet for plan in result.plans] == ["Real bullet"]
    assert result.plans[0].supported_requirements == []


def test_write_refinement_plans_slugifies_and_round_trips(tmp_path):
    result = build_refinement_plans(
        _analysis([_row("Req", "Bullet", 0.9)], matched=["Req"]),
        ["Bullet"],
        case_id="data_scientist_altera",
    )
    path = write_refinement_plans(result, output_dir=tmp_path)

    assert path == tmp_path / "refinement_plan_data_scientist_altera.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["case_id"] == "data_scientist_altera"
    assert payload["plans"][0]["bullet"] == "Bullet"
    assert payload["plans"][0]["preserve_requirements"] == ["Req"]
    assert RefinementPlanResult.model_validate(payload) == result

    # Path separators in the case_id can never escape output_dir.
    tricky = build_refinement_plans(
        _analysis([]), ["Bullet"], case_id="../../etc/passwd"
    )
    tricky_path = write_refinement_plans(tricky, output_dir=tmp_path)
    assert tricky_path.parent == tmp_path
    assert "/" not in tricky_path.name and ".." not in tricky_path.name

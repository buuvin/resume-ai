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


def _analysis(rows: list[AlignmentEvidence]) -> AnalysisResult:
    return AnalysisResult(
        matched_skills=[],
        underrepresented_skills=[],
        missing_skills=[],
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
    result = build_refinement_plans(_analysis(rows), ["Built X", "Used Y"])

    plans = {plan.bullet: plan for plan in result.plans}
    support = plans["Built X"].supported_requirements
    # Deduplicated to one support per requirement, first-seen order.
    assert [item.requirement for item in support] == [
        "Ship features",
        "Know Python",
    ]
    assert support[0].alignment == 1.0
    assert support[0].exact_match is True
    # C3 score, not a label: 1.0 covered slot at 1.0 -> 1.0; the
    # "Know Python" requirement's best row is 0.7 -> 0.7.
    assert support[0].requirement_score == 1.0
    assert support[1].requirement_score == 0.7
    # Cross-bullet dependency: the same requirement leans on other bullets.
    assert support[1].also_supported_by == ["Used Y"]
    assert plans["Used Y"].supported_requirements[0].also_supported_by == [
        "Built X"
    ]


def test_preserve_and_strengthen_follow_the_c3_score():
    # One covered slot per requirement, so the C3 score equals the best
    # row's alignment: 0.9 >= 0.70 -> preserve, else strengthen.
    rows = [
        _row("A strong", "Bullet", 0.9),
        _row("B weak", "Bullet", 0.6),
        _row("C none", "Bullet", 0.3),
    ]
    result = build_refinement_plans(_analysis(rows), ["Bullet"])

    plan = result.plans[0]
    assert plan.preserve_requirements == ["A strong"]
    assert plan.strengthen_requirements == ["B weak", "C none"]
    by_requirement = {
        item.requirement: item for item in plan.supported_requirements
    }
    assert by_requirement["A strong"].requirement_score == 0.9
    assert by_requirement["B weak"].requirement_score == 0.6
    assert by_requirement["C none"].requirement_score == 0.3


def test_assessment_overlays_without_changing_the_lists():
    # Best row 0.6 -> C3 score 0.6 < 0.70 -> strengthen.
    rows = [
        _row("Req", "Bullet A", 0.5),
        _row("Req", "Bullet B", 0.6),
    ]
    analysis = _analysis(rows)
    # The LLM disagrees with C3 (says matched/reinforce): the plan's
    # lists must stay score-driven — strengthen.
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
    assert support_a.requirement_score == 0.6
    assert support_b.requirement_score == 0.6
    assert all(
        plan.preserve_requirements == [] for plan in with_actions.plans
    )
    assert all(
        plan.strengthen_requirements == ["Req"] for plan in with_actions.plans
    )

    # Fail-soft: no actions at all -> identical plans, assessments None.
    without_actions = build_refinement_plans(analysis, ["Bullet A", "Bullet B"])
    assert [
        (plan.bullet, plan.preserve_requirements, plan.strengthen_requirements)
        for plan in without_actions.plans
    ] == [
        (plan.bullet, plan.preserve_requirements, plan.strengthen_requirements)
        for plan in with_actions.plans
    ]
    assert all(
        item.assessment is None
        for plan in without_actions.plans
        for item in plan.supported_requirements
    )


def test_unlinked_bullet_still_gets_an_empty_plan():
    result = build_refinement_plans(_analysis([]), ["Orphan bullet"])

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
    result = build_refinement_plans(_analysis(rows), ["Real bullet"])

    assert [plan.bullet for plan in result.plans] == ["Real bullet"]
    assert result.plans[0].supported_requirements == []


def test_write_refinement_plans_slugifies_and_round_trips(tmp_path):
    result = build_refinement_plans(
        _analysis([_row("Req", "Bullet", 0.9)]),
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

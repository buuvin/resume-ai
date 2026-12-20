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


def _action(
    requirement: str,
    coverage: str,
    recommended_action: str,
    supporting_evidence: list[str] | None = None,
) -> ImprovementAction:
    return ImprovementAction(
        requirement=requirement,
        coverage=coverage,  # type: ignore[arg-type]
        reasoning="test",
        recommended_action=recommended_action,  # type: ignore[arg-type]
        supporting_evidence=supporting_evidence or [],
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


def test_llm_matched_wins_over_a_weak_c3_score():
    # C3 says missing (0.30), LLM says matched -> preserve, LLM source,
    # disagreement flagged for debugging.
    rows = [_row("Req", "Bullet", 0.3)]
    result = build_refinement_plans(
        _analysis(rows),
        ["Bullet"],
        actions=[_action("Req", "matched", "reinforce", ["Bullet"])],
    )

    plan = result.plans[0]
    support = plan.supported_requirements[0]
    assert support.decision == "preserve"
    assert support.decision_source == "llm"
    assert support.signals_disagree is True
    assert support.requirement_score == 0.3  # C3 diagnostic untouched
    assert plan.preserve_requirements == ["Req"]
    assert plan.strengthen_requirements == []
    assert plan.candidate_bullets == []


def test_llm_underrepresented_wins_over_a_strong_c3_score():
    # C3 says matched (0.80), LLM says underrepresented -> strengthen,
    # disagreement flagged.
    rows = [_row("Req", "Bullet", 0.8)]
    result = build_refinement_plans(
        _analysis(rows),
        ["Bullet"],
        actions=[_action("Req", "underrepresented", "strengthen")],
    )

    plan = result.plans[0]
    support = plan.supported_requirements[0]
    assert support.decision == "strengthen"
    assert support.decision_source == "llm"
    assert support.signals_disagree is True
    assert support.requirement_score == 0.8
    assert plan.preserve_requirements == []
    assert plan.strengthen_requirements == ["Req"]
    assert plan.candidate_bullets == ["Bullet"]


def test_llm_missing_with_a_linked_bullet_is_a_strengthen_candidate():
    # A linked bullet is a candidate regardless of the C3 score: both
    # the C3-strong (0.80) and C3-weak (0.20) variants strengthen.
    rows = [
        _row("Strong C3 gap", "Bullet A", 0.8),
        _row("Weak C3 gap", "Bullet B", 0.2),
    ]
    result = build_refinement_plans(
        _analysis(rows),
        ["Bullet A", "Bullet B"],
        actions=[
            _action("Strong C3 gap", "missing", "add_evidence"),
            _action("Weak C3 gap", "missing", "add_evidence"),
        ],
    )

    by_bullet = {plan.bullet: plan for plan in result.plans}
    strong = by_bullet["Bullet A"].supported_requirements[0]
    weak = by_bullet["Bullet B"].supported_requirements[0]
    assert strong.decision == "strengthen"
    assert strong.signals_disagree is True  # c3=matched vs llm=missing
    assert weak.decision == "strengthen"
    assert weak.signals_disagree is False  # c3=missing agrees
    # Linked gaps are candidates in the plan, never unlinked gaps.
    assert by_bullet["Bullet A"].strengthen_requirements == ["Strong C3 gap"]
    assert result.unlinked_gap_requirements == []


def test_c3_fallback_when_no_assessment_exists():
    # No actions at all -> every decision comes from C3, explicitly
    # recorded as source "c3"; lists bucket at the 0.70 threshold.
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
    for item in by_requirement.values():
        assert item.decision_source == "c3"
        assert item.assessment is None
        assert item.signals_disagree is False
    assert by_requirement["A strong"].decision == "preserve"
    assert by_requirement["B weak"].decision == "strengthen"
    assert by_requirement["C none"].decision == "strengthen"
    # Candidate pool: own bullet first, no other bullets link here.
    assert plan.candidate_bullets == ["Bullet"]


def test_signals_agree_sets_no_disagreement_flag():
    # "Agree matched": one covered slot at 0.9 -> C3 matched bucket.
    # "Agree under": one slot (both rows share the sub_requirement),
    # best 0.6, covered -> C3 underrepresented bucket.
    rows = [
        _row("Agree matched", "Bullet", 0.9),
        _row("Agree under", "Bullet", 0.6),
        _row("Agree under", "", 0.0),
    ]
    result = build_refinement_plans(
        _analysis(rows),
        ["Bullet"],
        actions=[
            _action("Agree matched", "matched", "reinforce"),
            _action("Agree under", "underrepresented", "strengthen"),
        ],
    )

    by_requirement = {
        item.requirement: item
        for item in result.plans[0].supported_requirements
    }
    # 0.6 * 0.5^0.3 ~= 0.50 -> underrepresented bucket -> agrees.
    assert by_requirement["Agree matched"].signals_disagree is False
    assert by_requirement["Agree under"].signals_disagree is False
    assert by_requirement["Agree under"].decision == "strengthen"


def test_candidate_bullets_pool_includes_other_linked_bullets():
    # One strengthen opportunity linked by two bullets: both appear in
    # each plan's candidate pool (pool, not mandatory targets).
    rows = [
        _row("Gap", "Bullet A", 0.5),
        _row("Gap", "Bullet B", 0.7),
        _row("Solid", "Bullet A", 0.9),
    ]
    result = build_refinement_plans(
        _analysis(rows),
        ["Bullet A", "Bullet B"],
        actions=[
            _action("Gap", "underrepresented", "strengthen"),
            _action("Solid", "matched", "reinforce"),
        ],
    )

    by_bullet = {plan.bullet: plan for plan in result.plans}
    plan_a = by_bullet["Bullet A"]
    assert plan_a.strengthen_requirements == ["Gap"]
    assert plan_a.preserve_requirements == ["Solid"]
    assert plan_a.candidate_bullets == ["Bullet A", "Bullet B"]
    plan_b = by_bullet["Bullet B"]
    assert plan_b.candidate_bullets == ["Bullet B", "Bullet A"]
    # Candidate pool only — Phase 5.2 decides; nothing selected here.
    assert plan_a.selected_rewrites == []
    assert plan_b.selected_rewrites == []


def test_unlinked_gap_requirements_are_visible_but_never_targets():
    # "Orphan" has rows but none link to a bullet (education line) and
    # the LLM judges it missing -> reported at result level.
    # "No rows" appears only via the action list.
    # "Covered elsewhere" is unlinked but matched -> not a gap.
    rows = [
        _row("Orphan", "B.S. CS, Chapman University", 1.0, exact=True),
        _row("Covered elsewhere", "B.S. CS, Chapman University", 1.0),
        _row("Linked gap", "Real bullet", 0.4),
    ]
    result = build_refinement_plans(
        _analysis(rows),
        ["Real bullet"],
        actions=[
            _action("Orphan", "missing", "add_evidence"),
            _action("No rows", "missing", "add_evidence"),
            _action("Covered elsewhere", "matched", "reinforce"),
            _action("Linked gap", "missing", "add_evidence"),
        ],
    )

    assert result.unlinked_gap_requirements == ["Orphan", "No rows"]
    # The linked gap stays a per-bullet candidate, not an unlinked gap.
    plan = result.plans[0]
    assert plan.strengthen_requirements == ["Linked gap"]
    # Gaps never appear in any plan's rewrite lists.
    all_preserved = {
        req for p in result.plans for req in p.preserve_requirements
    }
    all_strengthened = {
        req for p in result.plans for req in p.strengthen_requirements
    }
    assert "Orphan" not in all_preserved | all_strengthened
    assert "No rows" not in all_preserved | all_strengthened


def test_unlinked_gaps_use_c3_buckets_without_actions():
    # Fail-soft: no actions -> gap verdicts come from the C3 bucket.
    rows = [
        _row("Weak orphan", "Education line, not a bullet", 0.3),
        _row("Strong orphan", "Education line, not a bullet", 0.9),
    ]
    result = build_refinement_plans(_analysis(rows), ["Real bullet"])

    assert result.unlinked_gap_requirements == ["Weak orphan"]
    assert result.plans[0].supported_requirements == []


def test_unlinked_bullet_still_gets_an_empty_plan():
    result = build_refinement_plans(_analysis([]), ["Orphan bullet"])

    assert len(result.plans) == 1
    plan = result.plans[0]
    assert plan.bullet == "Orphan bullet"
    assert plan.supported_requirements == []
    assert plan.preserve_requirements == []
    assert plan.strengthen_requirements == []
    assert plan.candidate_bullets == []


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
    rows = [
        _row("Keep", "Bullet", 0.9),
        _row("Fix", "Bullet", 0.5),
        _row("Orphan gap", "Not a bullet", 0.2),
    ]
    result = build_refinement_plans(
        _analysis(rows),
        ["Bullet"],
        actions=[
            _action("Keep", "matched", "reinforce"),
            _action("Fix", "underrepresented", "strengthen"),
            _action("Orphan gap", "missing", "add_evidence"),
        ],
        case_id="data_scientist_altera",
    )
    path = write_refinement_plans(result, output_dir=tmp_path)

    assert path == tmp_path / "refinement_plan_data_scientist_altera.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["case_id"] == "data_scientist_altera"
    assert payload["plans"][0]["bullet"] == "Bullet"
    assert payload["plans"][0]["preserve_requirements"] == ["Keep"]
    assert payload["plans"][0]["strengthen_requirements"] == ["Fix"]
    assert payload["plans"][0]["candidate_bullets"] == ["Bullet"]
    assert payload["plans"][0]["selected_rewrites"] == []
    support = payload["plans"][0]["supported_requirements"][0]
    assert support["decision"] == "preserve"
    assert support["decision_source"] == "llm"
    assert support["signals_disagree"] is False
    assert payload["unlinked_gap_requirements"] == ["Orphan gap"]
    assert RefinementPlanResult.model_validate(payload) == result

    # Path separators in the case_id can never escape output_dir.
    tricky = build_refinement_plans(
        _analysis([]), ["Bullet"], case_id="../../etc/passwd"
    )
    tricky_path = write_refinement_plans(tricky, output_dir=tmp_path)
    assert tricky_path.parent == tmp_path
    assert "/" not in tricky_path.name and ".." not in tricky_path.name

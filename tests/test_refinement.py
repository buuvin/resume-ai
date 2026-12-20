import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import (
    AlignmentEvidence,
    AnalysisResult,
    DomainEntities,
    ImprovementAction,
    RefinementResult,
    SelectedRewrite,
)
from app.services.planning import build_refinement_plans
from app.services.refinement import (
    LLMRefinementProvider,
    LocalGroundedProvider,
    default_provider,
    grounding_violation,
    refine_bullets,
    write_refinement,
)

client = TestClient(app)

RESUME = (
    "Built models with Python and pandas. "
    "Ran experiments on GPU clusters."
)
BULLET = "Built models with Python and pandas."
GROUNDED_REWRITE = (
    "Built production models with Python and pandas on GPU"
)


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


def _strengthen_plan():
    """One bullet, one strengthen opportunity, pool = [BULLET]."""
    rows = [_row("Ship ML models", BULLET, 0.5)]
    return build_refinement_plans(
        _analysis(rows),
        [BULLET],
        actions=[_action("Ship ML models", "underrepresented", "strengthen")],
        case_id="unit",
    )


def _selection(**overrides) -> SelectedRewrite:
    payload = {
        "requirement": "Ship ML models",
        "target_bullet": BULLET,
        "rationale": "strongest candidate",
    }
    payload.update(overrides)
    return SelectedRewrite(**payload)


class FakeProvider:
    """Scripted provider: fixed selections and one Stage B reply."""

    name = "fake"

    def __init__(self, selections=None, rewrite=None):
        self.selections = selections or []
        self.rewrite_result = rewrite or (BULLET, "")

    def select(self, plan, role_context):
        return list(self.selections)

    def rewrite(
        self, bullet, selections, preserve_requirements, rows, role_context
    ):
        return self.rewrite_result


def make_client(replies: list) -> SimpleNamespace:
    """A fake OpenRouter client returning one strict-JSON reply per call."""
    responses = [
        reply
        if isinstance(reply, str)
        else json.dumps(reply)
        for reply in replies
    ]
    calls: list[dict] = []

    def create(**kwargs):
        calls.append(kwargs)
        index = min(len(calls) - 1, len(responses) - 1)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=responses[index])
                )
            ]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    client.calls = calls
    return client


def test_grounding_violation_flags_ungrounded_tokens_and_numbers():
    assert grounding_violation("Built models with Python", RESUME) is None
    # Sentence-initial capitalisation is grammar, not fact.
    assert grounding_violation("Improved models with pandas", RESUME) is None
    assert grounding_violation("Ran experiments on GPU", RESUME) is None

    assert grounding_violation(
        "Built models with TensorFlow", RESUME
    ) == "ungrounded token 'TensorFlow'"
    assert grounding_violation(
        "Built models with 95% accuracy", RESUME
    ) == "ungrounded token '95'"


def test_stage_a_selections_are_filtered_to_the_candidate_pool():
    plan = _strengthen_plan()
    provider = FakeProvider(
        selections=[
            _selection(target_bullet="Ghost bullet"),
            _selection(requirement="Unknown requirement"),
            _selection(),
            _selection(rationale="duplicate"),
        ]
    )

    result = refine_bullets(plan, RESUME, "ctx", provider=provider)

    # Out-of-pool target and unknown requirement dropped; one kept,
    # duplicate for the same opportunity dropped.
    assert [
        (item.requirement, item.target_bullet, item.rationale)
        for item in result.selected_rewrites
    ] == [("Ship ML models", BULLET, "strongest candidate")]
    assert [entry.changed for entry in result.rewrites] == [False]


def test_grounding_violation_keeps_the_original_bullet():
    plan = _strengthen_plan()
    provider = FakeProvider(
        selections=[_selection()],
        rewrite=("Shipped TensorFlow models at 95%", "rewrote"),
    )

    result = refine_bullets(plan, RESUME, "ctx", provider=provider)

    entry = result.rewrites[0]
    assert entry.changed is False
    assert entry.rewritten == entry.original == BULLET
    assert entry.explanation.startswith("kept original: ungrounded token")


def test_grounded_rewrite_is_marked_changed():
    plan = _strengthen_plan()
    provider = FakeProvider(
        selections=[_selection()],
        rewrite=(GROUNDED_REWRITE, "promoted requirement terms"),
    )

    result = refine_bullets(plan, RESUME, "ctx", provider=provider)

    entry = result.rewrites[0]
    assert entry.changed is True
    assert entry.rewritten == GROUNDED_REWRITE
    assert entry.explanation == "promoted requirement terms"


def test_all_preserve_plan_yields_no_selections_and_all_unchanged():
    rows = [_row("Solid coverage", BULLET, 0.9)]
    plan = build_refinement_plans(
        _analysis(rows),
        [BULLET],
        actions=[_action("Solid coverage", "matched", "reinforce")],
        case_id="unit",
    )

    result = refine_bullets(
        plan, RESUME, "ctx", provider=LocalGroundedProvider()
    )

    # Zero selections is a valid successful result.
    assert result.selected_rewrites == []
    assert len(result.rewrites) == 1
    assert result.rewrites[0].changed is False
    assert result.rewrites[0].explanation == ""


def test_no_key_means_local_provider_and_no_text_changes():
    assert isinstance(default_provider(), LocalGroundedProvider)

    plan = _strengthen_plan()
    # provider=None -> default_provider() (conftest strips the key).
    result = refine_bullets(plan, RESUME, "ctx")

    assert result.provider == "local"
    # Selection is deterministic; text is never changed.
    assert [(s.requirement, s.target_bullet) for s in result.selected_rewrites] == [
        ("Ship ML models", BULLET)
    ]
    assert result.rewrites[0].changed is False
    assert "local provider" in result.rewrites[0].explanation


def test_write_refinement_round_trips_and_sanitises(tmp_path):
    plan = _strengthen_plan()
    result = refine_bullets(
        plan, RESUME, "ctx", provider=LocalGroundedProvider(),
        case_id="data_scientist_altera",
    )

    path = write_refinement(result, output_dir=tmp_path)

    assert path == tmp_path / "refinement_data_scientist_altera.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["case_id"] == "data_scientist_altera"
    assert payload["provider"] == "local"
    assert payload["rewrites"][0]["changed"] is False
    assert RefinementResult.model_validate(payload) == result

    # Path separators in the case_id can never escape output_dir.
    tricky = refine_bullets(
        plan, RESUME, "ctx", provider=LocalGroundedProvider(),
        case_id="../../etc/passwd",
    )
    tricky_path = write_refinement(tricky, output_dir=tmp_path)
    assert tricky_path.parent == tmp_path
    assert "/" not in tricky_path.name and ".." not in tricky_path.name


def test_llm_provider_runs_both_stages_with_mocked_client():
    plan = _strengthen_plan()
    client = make_client(
        [
            [
                {
                    "requirement": "Ship ML models",
                    "target_bullet": BULLET,
                    "rationale": "strongest",
                }
            ],
            {
                "rewritten": GROUNDED_REWRITE,
                "explanation": "promoted requirement terms",
            },
        ]
    )
    provider = LLMRefinementProvider(client=client, model="test-model")

    result = refine_bullets(
        plan,
        RESUME,
        "ctx",
        evidence_by_requirement={
            "Ship ML models": [_row("Ship ML models", BULLET, 0.5)]
        },
        provider=provider,
    )

    assert result.provider == "llm"
    assert len(result.selected_rewrites) == 1
    entry = result.rewrites[0]
    assert entry.changed is True
    assert entry.rewritten == GROUNDED_REWRITE
    # Stage A then Stage B: exactly two calls.
    assert len(client.calls) == 2
    assert client.calls[0]["temperature"] == 0
    assert client.calls[1]["temperature"] == 0


def test_llm_unparseable_replies_fail_soft():
    plan = _strengthen_plan()

    # Stage A unparseable -> no selections, Stage B never runs.
    no_selections = refine_bullets(
        plan,
        RESUME,
        "ctx",
        provider=LLMRefinementProvider(
            client=make_client(["this is not json"]), model="test-model"
        ),
    )
    assert no_selections.selected_rewrites == []
    assert no_selections.rewrites[0].changed is False

    # Stage B unparseable -> original kept with the reason recorded.
    bad_rewrite = refine_bullets(
        plan,
        RESUME,
        "ctx",
        provider=LLMRefinementProvider(
            client=make_client(
                [
                    [
                        {
                            "requirement": "Ship ML models",
                            "target_bullet": BULLET,
                            "rationale": "strongest",
                        }
                    ],
                    "this is not json",
                ]
            ),
            model="test-model",
        ),
    )
    entry = bad_rewrite.rewrites[0]
    assert entry.changed is False
    assert entry.rewritten == BULLET
    assert entry.explanation == "kept original: unparseable LLM reply"


def test_optimize_endpoint_without_key():
    response = client.post(
        "/optimize",
        data={
            "resume_text": "I built machine learning models using Python "
            "and pandas.",
            "job_description_text": "Requirements\nPython\nMachine "
            "learning model development\nSQL experience",
            "case_id": "optimize_test",
        },
    )

    assert response.status_code == 200
    data = response.json()
    rewritten = data["improvements"]["rewritten_bullets"]
    explanations = data["improvements"]["explanations"]
    # Full list, one entry per resume bullet, same length as explanations.
    assert isinstance(rewritten, list)
    assert len(explanations) == len(rewritten)
    artefact = (
        Path(__file__).resolve().parents[1]
        / "output"
        / "refinement_optimize_test.json"
    )
    assert artefact.exists()
    payload = json.loads(artefact.read_text(encoding="utf-8"))
    assert payload["provider"] == "local"
    assert len(payload["rewrites"]) == len(rewritten)

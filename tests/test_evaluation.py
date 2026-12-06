import json
from types import SimpleNamespace

from app.models.schemas import (
    AlignmentEvidence,
    ImprovementAction,
    RequirementItem,
)
from app.services.evaluation import (
    OUTPUT_DIR,
    _parse_action,
    collect_and_write_actions,
    collect_improvement_actions,
    group_evidence_by_requirement,
    write_improvement_actions,
)

REQUIREMENT = "Experience building production Python APIs"
EVIDENCE = AlignmentEvidence(
    source="bulletpoints",
    requirement=REQUIREMENT,
    sub_requirement="python apis",
    evidence="Built Python APIs for reporting",
    alignment=0.9,
    exact_match=False,
)


def make_client(reply: dict) -> SimpleNamespace:
    """A fake OpenRouter client returning one strict-JSON reply."""
    content = json.dumps(reply)
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )
    calls: list[dict] = []

    def create(**kwargs):
        calls.append(kwargs)
        return response

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        calls=calls,
    )
    return client


VALID_REPLY = {
    "coverage": "matched",
    "reasoning": "The bullet names Python APIs directly.",
    "recommended_action": "reinforce",
    "supporting_evidence": ["Built Python APIs for reporting"],
}


def test_evaluate_requirement_builds_schema_and_filters_evidence():
    client = make_client(
        {
            **VALID_REPLY,
            "supporting_evidence": [
                "Built Python APIs for reporting",
                "hallucinated metric: 10x throughput",
            ],
        }
    )
    action = collect_improvement_actions(
        [REQUIREMENT], [], "Senior AI Engineer at Acme", {REQUIREMENT: [EVIDENCE]},
        client=client,
    )

    assert len(action) == 1
    assert isinstance(action[0], ImprovementAction)
    assert action[0].requirement == REQUIREMENT
    assert action[0].coverage == "matched"
    # Hallucinated citation dropped, verbatim row kept.
    assert action[0].supporting_evidence == ["Built Python APIs for reporting"]
    # Payload is the evidence pool only — no C3 hint, requirement present.
    # No C3 hint: the payload is exactly role context + requirement + rows.
    payload = json.loads(client.calls[0]["messages"][1]["content"])
    assert set(payload) == {"role_context", "requirement", "evidence"}
    assert payload["requirement"] == REQUIREMENT
    assert payload["evidence"][0]["evidence"] == EVIDENCE.evidence


def test_required_requirements_evaluated_before_preferred():
    preferred = RequirementItem(text="Kubernetes experience", weight=0.5)
    client = make_client(VALID_REPLY)
    actions = collect_improvement_actions(
        [REQUIREMENT, "MSc in a relevant field"],
        [preferred],
        "role context",
        {REQUIREMENT: [EVIDENCE]},
        client=client,
    )

    assert [a.requirement for a in actions] == [
        REQUIREMENT,
        "MSc in a relevant field",
        "Kubernetes experience",
    ]
    # Preferred rows are judged with an empty evidence pool.
    assert json.loads(client.calls[2]["messages"][1]["content"])["evidence"] == []


def test_fail_soft_without_api_key():
    # conftest already removed the key; _build_client must return None
    # and no artefact may be written.
    actions = collect_and_write_actions(
        [REQUIREMENT], [], "role", {REQUIREMENT: [EVIDENCE]}, case_id="no_key"
    )

    assert actions == []
    assert not (OUTPUT_DIR / "improvement_action_no_key.json").exists()


def test_fail_soft_on_api_error():
    def boom(**kwargs):
        raise RuntimeError("network down")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=boom))
    )
    actions = collect_improvement_actions(
        [REQUIREMENT], [], "role", {REQUIREMENT: [EVIDENCE]}, client=client
    )

    assert actions == []


def test_fail_soft_on_unparseable_reply():
    client = make_client({})
    client.chat.completions.create = lambda **kwargs: SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Sorry, I cannot help.")
            )
        ]
    )
    actions = collect_improvement_actions(
        [REQUIREMENT], [], "role", {REQUIREMENT: [EVIDENCE]}, client=client
    )

    assert actions == []


def test_write_improvement_actions_names_file_from_case_id(tmp_path):
    actions = [
        ImprovementAction(
            requirement=REQUIREMENT,
            coverage="missing",
            reasoning="no evidence",
            recommended_action="add_evidence",
            supporting_evidence=[],
        )
    ]

    path = write_improvement_actions(actions, "ai engineer / python", tmp_path)

    assert path is not None
    assert path.name == "improvement_action_ai_engineer_python.json"
    written = json.loads(path.read_text())
    assert written["case_id"] == "ai engineer / python"
    assert written["actions"][0]["coverage"] == "missing"

    # Empty action list writes nothing.
    assert write_improvement_actions([], "x", tmp_path) is None


def test_write_improvement_actions_defaults_to_adhoc(tmp_path):
    actions = [
        ImprovementAction(
            requirement=REQUIREMENT,
            coverage="matched",
            reasoning="ok",
            recommended_action="reinforce",
            supporting_evidence=[],
        )
    ]
    path = write_improvement_actions(actions, "///", tmp_path)

    assert path is not None
    assert path.name == "improvement_action_adhoc.json"


def test_group_evidence_by_requirement_preserves_order():
    other = AlignmentEvidence(
        source="ner",
        requirement="MSc in a relevant field",
        sub_requirement="",
        evidence="MSc Computer Science",
        alignment=0.8,
        exact_match=True,
    )
    grouped = group_evidence_by_requirement([EVIDENCE, other, EVIDENCE])

    assert list(grouped) == [REQUIREMENT, "MSc in a relevant field"]
    assert len(grouped[REQUIREMENT]) == 2


def test_parse_action_rejects_bad_coverage():
    action = _parse_action(
        json.dumps({**VALID_REPLY, "coverage": "great"}), REQUIREMENT
    )
    assert action is None

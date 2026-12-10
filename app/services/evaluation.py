"""Phase 5 — OpenRouter LLM action layer (fail-soft).

The LLM judges the Phase 4R evidence pool per requirement and emits
``ImprovementAction`` verdicts. It picks ``coverage`` from the C3 label
set and ``recommended_action`` from the action set, writes the
reasoning, and chooses which retrieved rows are relevant — it never
touches the deterministic score in ``AnalysisResult``.

Fail-soft contract: without ``OPENROUTER_API_KEY`` (or on any API/parse
error) nothing is raised and no file is written.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from app.models.schemas import (
    AlignmentEvidence,
    ImprovementAction,
    RequirementItem,
)

load_dotenv()

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = os.environ.get("OPENROUTER_MODEL")

SYSTEM_PROMPT = (
    "You are an expert resume reviewer judging how well a resume covers "
    "one job requirement. You receive role/company context, one "
    "requirement, and the retrieved evidence rows (verbatim resume "
    "excerpts with similarity scores). Judge only from this evidence.\n"
    "When selecting supporting_evidence:\n"
    "- Select direct work, research, internship, or project experience "
    "over skill lists or abstract concepts.\n"
    "- Select evidence that demonstrates execution, implementation, "
    "experimentation, or measurable impact.\n"
    "- Select the strongest evidence, not merely the first matching "
    "evidence.\n"
    "- Include at most 3-5 evidence items.\n"
    "Identify the strongest supporting evidence.\n"
    "Determine coverage based on the complete set of supporting "
    "evidence.\n"
    "Rank evidence according to the strongest coverage of the "
    "requirement.\n"
    "1. Research, internship, and professional experience\n"
    "2. Academic and project experience\n"
    "3. Leadership and teaching experience\n"
    "4. Skills and concepts\n"
    "Use the highest-ranked relevant evidence available.\n"
    "Respond with STRICT JSON only — no markdown fences, no commentary — "
    "with exactly these keys:\n"
    '{"coverage": "matched" | "underrepresented" | "missing", '
    '"reasoning": "<why, grounded in the evidence>", '
    '"recommended_action": "add_evidence" | "strengthen" | "reword" | '
    '"remove" | "reinforce", '
    '"supporting_evidence": ["<verbatim strings copied from the '
    'provided evidence rows>"]}\n'
    "Rules:\n"
    "- coverage:\n"
    "1. matched: strong experiential evidence exists that directly "
    "demonstrates the requirement.\n"
    "2. underrepresented: relevant evidence exists but demonstrates "
    "only part of the requirement or lacks specificity.\n"
    "3. missing: No meaningful evidence supports the requirement.\n"
    "- recommended_action: add_evidence when nothing supports the "
    "requirement; strengthen/reword when evidence exists but is weak or "
    "poorly phrased; reinforce when coverage is already matched; remove "
    "only for irrelevant claims.\n"
    "- supporting_evidence must be copied verbatim from the provided "
    "rows; use [] when nothing supports the verdict. Never invent "
    "experience, technologies, employers or metrics."
)


def _build_client() -> OpenAI | None:
    """Build the OpenRouter client, or ``None`` when no key is set."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return None
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)


def _parse_action(content: str, requirement: str) -> ImprovementAction | None:
    """Parse the LLM's strict-JSON reply into an ``ImprovementAction``.

    The requirement is pinned from our input (never trusted from the
    reply) and ``supporting_evidence`` is filtered to strings that were
    actually provided, so hallucinated citations are dropped.
    """
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        payload = json.loads(text)
        action = ImprovementAction(
            requirement=requirement,
            coverage=payload["coverage"],
            reasoning=payload["reasoning"],
            recommended_action=payload["recommended_action"],
            supporting_evidence=payload.get("supporting_evidence", []),
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    return action


def evaluate_requirement(
    requirement: str,
    role_context: str,
    evidence_rows: list[AlignmentEvidence],
    client: OpenAI,
    model: str,
) -> ImprovementAction | None:
    """Ask the LLM to judge one requirement against its evidence pool."""
    pool = [
        {
            "source": row.source,
            "sub_requirement": row.sub_requirement,
            "evidence": row.evidence,
            "alignment": row.alignment,
            "exact_match": row.exact_match,
        }
        for row in evidence_rows
        if row.evidence
    ]
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "role_context": role_context,
                            "requirement": requirement,
                            "evidence": pool,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        )
        content = response.choices[0].message.content or ""
    except Exception:
        return None

    action = _parse_action(content, requirement)
    if action is None:
        return None
    allowed = {row.evidence for row in evidence_rows if row.evidence}
    action.supporting_evidence = [
        item for item in action.supporting_evidence if item in allowed
    ]
    return action


def collect_improvement_actions(
    required_requirements: list[str],
    preferred_requirements: list[RequirementItem],
    role_context: str,
    evidence_by_requirement: dict[str, list[AlignmentEvidence]],
    client: OpenAI | None = None,
) -> list[ImprovementAction]:
    """Evaluate required requirements first, then preferred.

    Stored weight (1.0 / 0.5) only orders the queue — it is not
    persisted. Preferred requirements have no alignment rows today, so
    they are judged with an empty evidence pool. Fail-soft: without a
    configured key this returns ``[]`` without a single API call.
    """
    if client is None:
        client = _build_client()
    if client is None:
        return []
    model = os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL)

    actions: list[ImprovementAction] = []
    queue: list[tuple[str, list[AlignmentEvidence]]] = [
        (requirement, evidence_by_requirement.get(requirement, []))
        for requirement in required_requirements
    ]
    queue.extend((item.text, []) for item in preferred_requirements)
    for requirement, rows in queue:
        action = evaluate_requirement(
            requirement, role_context, rows, client, model
        )
        if action is not None:
            actions.append(action)
    return actions


def _slugify(case_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id).strip("._")
    return slug or "adhoc"


def write_improvement_actions(
    actions: list[ImprovementAction],
    case_id: str = "adhoc",
    output_dir: Path = OUTPUT_DIR,
) -> Path | None:
    """Write ``output/improvement_action_<case_id>.json``; no-op when empty."""
    if not actions:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"improvement_action_{_slugify(case_id)}.json"
    path.write_text(
        json.dumps(
            {"case_id": case_id, "actions": [a.model_dump() for a in actions]},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def collect_and_write_actions(
    required_requirements: list[str],
    preferred_requirements: list[RequirementItem],
    role_context: str,
    evidence_by_requirement: dict[str, list[AlignmentEvidence]],
    case_id: str = "adhoc",
    client: OpenAI | None = None,
) -> list[ImprovementAction]:
    """Route-time entry point: evaluate, then persist when non-empty."""
    actions = collect_improvement_actions(
        required_requirements,
        preferred_requirements,
        role_context,
        evidence_by_requirement,
        client=client,
    )
    write_improvement_actions(actions, case_id)
    return actions


def group_evidence_by_requirement(
    rows: list[AlignmentEvidence],
) -> dict[str, list[AlignmentEvidence]]:
    """Group alignment rows by requirement, preserving first-seen order."""
    grouped: dict[str, list[AlignmentEvidence]] = {}
    for row in rows:
        grouped.setdefault(row.requirement, []).append(row)
    return grouped

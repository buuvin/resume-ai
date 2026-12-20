"""Phase 5.2 — refinement layer: rewrite bullets from the plan (fail-soft).

Consumes the Phase 5.5 refinement plan and runs two stages:

- **Stage A (``select``)** — one LLM call per case assigns each
  strengthen opportunity to the strongest candidate bullet, or to none.
- **Stage B (``rewrite``)** — one LLM call per selected bullet rewrites
  it, preserving everything in its ``preserve_requirements``.

Every rewritten bullet passes a deterministic grounding validator: any
number, capitalised token or tool-like token in the output must already
appear in the submitted resume. A violation keeps the original bullet
and records ``"kept original: <reason>"`` — grounding is enforced by
code, not by prompt.

Without ``OPENROUTER_API_KEY`` the ``LocalGroundedProvider`` runs: it
selects deterministically and never changes text, so the endpoint still
succeeds and no fact can be invented.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv
from openai import OpenAI

from app.models.schemas import (
    AlignmentEvidence,
    BulletRewrite,
    RefinementPlanResult,
    RefinementResult,
    RequirementSupport,
    SelectedRewrite,
)
from app.services.evaluation import (
    DEFAULT_MODEL,
    _build_client,
    _slugify,
)

load_dotenv()

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output"

SELECTION_SYSTEM_PROMPT = (
    "You are an expert resume reviewer assigning strengthening "
    "opportunities to the strongest available bullet in a resume.\n"
    "You receive the role context and a list of opportunities; each "
    "lists its candidate bullets with retrieval scores and the prior "
    "assessment. Choose at most one candidate bullet per opportunity, "
    "or none when no candidate can legitimately carry it — selecting "
    "nothing is a valid answer.\n"
    "Respond with STRICT JSON only — no markdown fences, no commentary "
    "— as a JSON array of objects with exactly these keys:\n"
    '[{"requirement": "<copied verbatim from the input>", '
    '"target_bullet": "<copied verbatim from that opportunity\'s '
    'candidates>", "rationale": "<why this bullet>"}]\n'
    "Rules:\n"
    "- requirement and target_bullet must be copied verbatim from the "
    "provided input; anything else is discarded.\n"
    "- At most one selection per requirement.\n"
    "- Never invent bullets, facts, metrics or technologies."
)

REWRITE_SYSTEM_PROMPT = (
    "You are an expert resume writer improving one bullet point for a "
    "target job.\n"
    "You receive the bullet, the requirements it must not weaken "
    "(preserve), the requirements selected for it to strengthen with "
    "their rationale, and the original evidence rows for those "
    "requirements.\n"
    "Respond with STRICT JSON only — no markdown fences, no commentary "
    "— with exactly these keys:\n"
    '{"rewritten": "<the rewritten bullet>", "explanation": "<what '
    'changed and why>"}\n'
    "Rules:\n"
    "- Promote or reword content that already appears in the evidence; "
    "never introduce new facts, metrics, tools, employers or dates.\n"
    "- Do not weaken any preserve requirement.\n"
    "- Keep the rewritten text a single bullet line."
)

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#._-]*")


def grounding_violation(rewritten: str, resume_text: str) -> str | None:
    """First grounding violation of ``rewritten`` against the resume.

    Every number, capitalised token (length >= 3) and token containing
    a digit must appear in the submitted resume, case-insensitively
    with commas and ``%`` stripped. Sentence-initial capitalisation is
    grammar rather than fact and is not checked. ``None`` means the
    rewrite is grounded.
    """
    haystack = resume_text.lower().replace(",", "").replace("%", "")
    words = _WORD_RE.findall(rewritten)
    for index, word in enumerate(words):
        has_digit = any(char.isdigit() for char in word)
        capitalised = word[0].isupper() and len(word) >= 3
        if not has_digit and not capitalised:
            continue
        if index == 0 and not has_digit:
            continue  # sentence-initial capitalisation is grammar
        token = word.lower().replace(",", "").replace("%", "")
        if token not in haystack:
            return f"ungrounded token '{word}'"
    return None


class RefinementProvider(Protocol):
    """Two-stage refinement: select rewrite targets, then rewrite."""

    name: str

    def select(
        self, plan: RefinementPlanResult, role_context: str
    ) -> list[SelectedRewrite]:
        """Stage A: which bullet carries which opportunity (may be [])."""
        ...

    def rewrite(
        self,
        bullet: str,
        selections: list[SelectedRewrite],
        preserve_requirements: list[str],
        evidence_rows: list[AlignmentEvidence],
        role_context: str,
    ) -> tuple[str, str]:
        """Stage B: ``(rewritten_text, explanation)`` for one bullet."""
        ...


def _opportunity_pools(plan: RefinementPlanResult) -> dict[str, list[str]]:
    """Strengthen requirement -> candidate bullets (resume order)."""
    pools: dict[str, list[str]] = {}
    for item in plan.plans:
        for support in item.supported_requirements:
            if support.decision != "strengthen":
                continue
            pool = pools.setdefault(support.requirement, [])
            for candidate in [item.bullet, *support.also_supported_by]:
                if candidate not in pool:
                    pool.append(candidate)
    return pools


def _support_for(
    plan: RefinementPlanResult, requirement: str, bullet: str
) -> RequirementSupport | None:
    for item in plan.plans:
        if item.bullet != bullet:
            continue
        for support in item.supported_requirements:
            if support.requirement == requirement:
                return support
    return None


def _opportunities(plan: RefinementPlanResult) -> list[dict]:
    """Stage A payload: one entry per distinct strengthen opportunity."""
    pools = _opportunity_pools(plan)
    opportunities: list[dict] = []
    for requirement in pools:
        candidates = []
        for bullet in pools[requirement]:
            support = _support_for(plan, requirement, bullet)
            candidates.append(
                {
                    "bullet": bullet,
                    "requirement_score": (
                        support.requirement_score if support else 0.0
                    ),
                    "alignment": support.alignment if support else 0.0,
                    "bullet_endorsed": bool(
                        support
                        and support.assessment
                        and support.assessment.bullet_endorsed
                    ),
                }
            )
        first = _support_for(plan, requirement, pools[requirement][0])
        assessment = first.assessment if first else None
        opportunities.append(
            {
                "requirement": requirement,
                "recommended_action": (
                    assessment.recommended_action if assessment else "strengthen"
                ),
                "reasoning": assessment.reasoning if assessment else "",
                "candidates": candidates,
            }
        )
    return opportunities


def _strip_fences(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return text


def _parse_selections(content: str) -> list[SelectedRewrite]:
    """Parse Stage A's strict-JSON array; unparseable → ``[]``.

    Structural parsing only — pool validation and the one-per-opportunity
    rule are enforced centrally by ``refine_bullets`` so every provider
    is gated by the same deterministic check.
    """
    try:
        payload = json.loads(_strip_fences(content))
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    selections: list[SelectedRewrite] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        requirement = item.get("requirement")
        target = item.get("target_bullet")
        if not isinstance(requirement, str) or not isinstance(target, str):
            continue
        selections.append(
            SelectedRewrite(
                requirement=requirement,
                target_bullet=target,
                rationale=str(item.get("rationale", "")),
            )
        )
    return selections


def _parse_rewrite(content: str) -> tuple[str, str] | None:
    """Parse Stage B's strict-JSON reply; unparseable → ``None``."""
    try:
        payload = json.loads(_strip_fences(content))
        rewritten = payload["rewritten"]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    if not isinstance(rewritten, str) or not rewritten.strip():
        return None
    return rewritten.strip(), str(payload.get("explanation", ""))


class LLMRefinementProvider:
    """OpenRouter-backed provider — used when an API key is set."""

    name = "llm"

    def __init__(
        self, client: OpenAI | None = None, model: str | None = None
    ) -> None:
        self.client = client if client is not None else _build_client()
        self.model = model or os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL)

    def select(
        self, plan: RefinementPlanResult, role_context: str
    ) -> list[SelectedRewrite]:
        opportunities = _opportunities(plan)
        if not opportunities or self.client is None:
            return []
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": SELECTION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "role_context": role_context,
                                "opportunities": opportunities,
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
            )
            content = response.choices[0].message.content or ""
        except Exception:
            return []
        return _parse_selections(content)

    def rewrite(
        self,
        bullet: str,
        selections: list[SelectedRewrite],
        preserve_requirements: list[str],
        evidence_rows: list[AlignmentEvidence],
        role_context: str,
    ) -> tuple[str, str]:
        if self.client is None:
            return bullet, "kept original: no API key"
        payload = {
            "bullet": bullet,
            "preserve_requirements": preserve_requirements,
            "selected_strengthen": [
                {
                    "requirement": item.requirement,
                    "rationale": item.rationale,
                }
                for item in selections
            ],
            "evidence": [
                {
                    "source": row.source,
                    "requirement": row.requirement,
                    "evidence": row.evidence,
                    "alignment": row.alignment,
                }
                for row in evidence_rows
                if row.evidence
            ],
            "role_context": role_context,
        }
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(payload, ensure_ascii=False),
                    },
                ],
            )
            content = response.choices[0].message.content or ""
        except Exception:
            return bullet, "kept original: API error"
        parsed = _parse_rewrite(content)
        if parsed is None:
            return bullet, "kept original: unparseable LLM reply"
        return parsed


class LocalGroundedProvider:
    """Keyless default: deterministic selection, no rewriting.

    Stage A picks the highest-``requirement_score`` candidate per
    opportunity. Stage B never changes text: promoting terms already
    present would be a no-op and inventing anything is forbidden, so
    the original bullet is kept with the reason recorded.
    """

    name = "local"

    def select(
        self, plan: RefinementPlanResult, role_context: str
    ) -> list[SelectedRewrite]:
        selections: list[SelectedRewrite] = []
        for opportunity in _opportunities(plan):
            best: tuple[str, float] | None = None
            for candidate in opportunity["candidates"]:
                score = float(candidate["requirement_score"])
                if best is None or score > best[1]:
                    best = (str(candidate["bullet"]), score)
            if best is None:
                continue
            selections.append(
                SelectedRewrite(
                    requirement=opportunity["requirement"],
                    target_bullet=best[0],
                    rationale="local: highest requirement_score candidate",
                )
            )
        return selections

    def rewrite(
        self,
        bullet: str,
        selections: list[SelectedRewrite],
        preserve_requirements: list[str],
        evidence_rows: list[AlignmentEvidence],
        role_context: str,
    ) -> tuple[str, str]:
        return (
            bullet,
            "kept original: local provider adds no facts "
            "(term-promotion only, no LLM)",
        )


def default_provider() -> RefinementProvider:
    """LLM provider when an API key is set, keyless local otherwise."""
    if os.environ.get("OPENROUTER_API_KEY"):
        return LLMRefinementProvider()
    return LocalGroundedProvider()


def _filter_selections(
    selections: list[SelectedRewrite], plan: RefinementPlanResult
) -> list[SelectedRewrite]:
    """Deterministic gate: in-pool target, known requirement, one each."""
    pools = _opportunity_pools(plan)
    seen: set[str] = set()
    filtered: list[SelectedRewrite] = []
    for item in selections:
        if item.requirement not in pools:
            continue
        if item.target_bullet not in pools[item.requirement]:
            continue
        if item.requirement in seen:
            continue
        seen.add(item.requirement)
        filtered.append(item)
    return filtered


def refine_bullets(
    plan: RefinementPlanResult,
    resume_text: str,
    role_context: str,
    evidence_by_requirement: dict[str, list[AlignmentEvidence]] | None = None,
    provider: RefinementProvider | None = None,
    case_id: str = "adhoc",
) -> RefinementResult:
    """Run Stage A then Stage B and return the full bullet list.

    Fail-soft at every step: no key → local provider; unparseable or
    out-of-pool selections → dropped; grounding violation → original
    bullet kept with the reason recorded. Zero selections is a valid
    successful result (every bullet unchanged).
    """
    if provider is None:
        provider = default_provider()
    selections = _filter_selections(
        provider.select(plan, role_context), plan
    )
    by_bullet: dict[str, list[SelectedRewrite]] = {}
    for item in selections:
        by_bullet.setdefault(item.target_bullet, []).append(item)

    evidence_by_requirement = evidence_by_requirement or {}
    rewrites: list[BulletRewrite] = []
    for item in plan.plans:
        chosen = by_bullet.get(item.bullet, [])
        if not chosen:
            rewrites.append(
                BulletRewrite(
                    original=item.bullet,
                    rewritten=item.bullet,
                    changed=False,
                )
            )
            continue
        rows = [
            row
            for selection in chosen
            for row in evidence_by_requirement.get(selection.requirement, [])
        ]
        rewritten, explanation = provider.rewrite(
            item.bullet,
            chosen,
            item.preserve_requirements,
            rows,
            role_context,
        )
        violation = grounding_violation(rewritten, resume_text)
        if violation is not None:
            rewrites.append(
                BulletRewrite(
                    original=item.bullet,
                    rewritten=item.bullet,
                    changed=False,
                    explanation=f"kept original: {violation}",
                )
            )
            continue
        changed = rewritten != item.bullet
        rewrites.append(
            BulletRewrite(
                original=item.bullet,
                rewritten=rewritten,
                changed=changed,
                # Keep the provider's recorded reason (e.g. "kept
                # original: ...") even when the text is unchanged.
                explanation=explanation,
            )
        )

    return RefinementResult(
        case_id=case_id,
        provider=provider.name,
        rewrites=rewrites,
        selected_rewrites=selections,
    )


def write_refinement(
    result: RefinementResult, output_dir: Path = OUTPUT_DIR
) -> Path:
    """Write ``output/refinement_<case_id>.json`` and return the path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"refinement_{_slugify(result.case_id)}.json"
    path.write_text(
        json.dumps(result.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path

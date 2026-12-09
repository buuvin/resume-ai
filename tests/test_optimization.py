import asyncio
import json
from pathlib import Path

import pytest
from fastapi import UploadFile

from app.models.schemas import AlignmentEvidence
from app.services.analysis import (
    COVERAGE_ALPHA,
    EvidencePool,
    EvidenceUnit,
    _alignment_normalize,
    _exact_match,
    _summarize_alignment,
    alignment_machine,
    build_evidence_pool,
    build_requirement_hooks,
    decompose_requirements,
    extract_domain_entities,
    is_junk_hook,
    is_soft_skill,
    preprocess_for_semantic_extraction,
    requires_education_evidence,
    write_alignment_evidence,
    write_resume_evidence,
)
from app.services.embeddings import (
    embed_document,
    extract_evidence_lines,
    extract_keyphrases,
)
from app.services.ingestion import extract_upload_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# alignment_machine's default max_evidence_per_requirement.
MAX_EVIDENCE_PER_SLOT = 10


def _load_job_description_cases() -> list[dict]:
    input_cases = PROJECT_ROOT / "input" / "job_description_cases.json"
    test_cases = PROJECT_ROOT / "tests" / "job_description_cases.json"
    cases_path = input_cases if input_cases.exists() else test_cases
    return json.loads(cases_path.read_text(encoding="utf-8"))["cases"]


def _find_resume_pdf() -> Path | None:
    input_dir = PROJECT_ROOT / "input"
    preferred_path = input_dir / "resume.pdf"
    if preferred_path.exists():
        return preferred_path

    pdf_files = sorted(input_dir.glob("*.pdf"))
    return pdf_files[0] if pdf_files else None


def _extract_resume_pdf(resume_path: Path) -> str:
    with resume_path.open("rb") as resume_file:
        upload = UploadFile(filename=resume_path.name, file=resume_file)
        return asyncio.run(extract_upload_text(upload))


def test_alignment_normalize_expands_and_canonicalizes_aliases():
    assert _alignment_normalize("AWS") == "amazon web services"
    assert _alignment_normalize("AWS Lambda") == "amazon web services"


def test_exact_match_word_boundary_containment_either_direction():
    # Sub-requirement quoted verbatim inside the bullet.
    assert _exact_match("Python APIs", "Built Python APIs for reporting")
    # Evidence as a fragment of the requirement.
    assert _exact_match("Python backend development", "Python")
    # Full equality.
    assert _exact_match("Machine learning", "machine learning")
    # Abbreviation normalisation applies to the comparison.
    assert _exact_match("AWS Lambda", "Deployed lambda on AWS")

    # Word boundaries: java is not javascript.
    assert not _exact_match("java", "javascript experience")
    # Unrelated strings stay false.
    assert not _exact_match("Python APIs", "Built reports for finance")


def test_alignment_machine_retrieves_units_against_hooks(monkeypatch):
    class FakeEmbedding:
        def __init__(self, vectors):
            self.embeddings = vectors

    vectors = {
        "Python": [1.0, 0.0],
        "PostgreSQL": [0.0, 1.0],
        "AWS": [1.0, 0.0],
        "Python backend development": [1.0, 0.0],
    }

    def fake_embed_document(text):
        return FakeEmbedding([vectors[item] for item in text.split("\n")])

    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        fake_embed_document,
    )
    # Drop the emission floors so a 0.0-alignment row survives: this test
    # is about retrieval, not emission strength (the floors have their
    # own tests below).
    monkeypatch.setattr(
        "app.services.analysis.EMISSION_FLOORS",
        {"bulletpoints": 0.0, "keybert": 0.0, "ner": 0.0},
    )

    pool = EvidencePool(
        bullets=[
            EvidenceUnit(
                text="PostgreSQL",
                embedding=[0.0, 1.0],
                keybert_phrases=[],
                ner_entities=[],
            ),
            EvidenceUnit(
                text="Python",
                embedding=[1.0, 0.0],
                keybert_phrases=[],
                ner_entities=[],
            ),
        ],
        education_lines=[],
    )
    alignments = alignment_machine(pool, ["Python backend development"])

    # The general-requirement hook (cosine) retrieves the pool units;
    # no phrases -> every gate is the whole-unit one.
    assert [
        (item.source, item.evidence, item.alignment) for item in alignments
    ] == [
        ("bulletpoints", "Python", 1.0),
        ("bulletpoints", "PostgreSQL", 0.0),
    ]
    assert all(
        item.requirement == "Python backend development"
        for item in alignments
    )
    assert all(
        item.sub_requirement == "Python backend development"
        for item in alignments
    )


def test_alignment_machine_ner_exact_gate_beats_cosine(monkeypatch):
    class FakeEmbedding:
        def __init__(self, vectors):
            self.embeddings = vectors

    vectors = {
        "Python": [1.0, 0.0],
    }

    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        lambda text: FakeEmbedding(
            [vectors[item] for item in text.split("\n")]
        ),
    )

    # The unit's whole embedding is orthogonal to the hook (cosine 0.0,
    # below every floor) — only the exact entity match retrieves it.
    pool = EvidencePool(
        bullets=[
            EvidenceUnit(
                text="Automated Python scripts for reporting",
                embedding=[0.0, 1.0],
                keybert_phrases=[],
                ner_entities=["Python"],
            )
        ],
        education_lines=[],
    )
    alignments = alignment_machine(pool, ["Python"])

    assert [
        (item.source, item.evidence, item.alignment) for item in alignments
    ] == [("ner", "Automated Python scripts for reporting", 1.0)]
    assert alignments[0].sub_requirement == "Python"


def test_alignment_machine_empty_pool_yields_placeholder_only(monkeypatch):
    class FakeEmbedding:
        embeddings = [[1.0, 0.0]]

    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        lambda _text: FakeEmbedding(),
    )

    alignments = alignment_machine(
        EvidencePool(bullets=[], education_lines=[]),
        ["Python backend development"],
    )

    assert len(alignments) == 1
    assert alignments[0].evidence == ""
    assert alignments[0].alignment == 0.0


def test_alignment_machine_drops_rows_below_floor(monkeypatch):
    class FakeEmbedding:
        def __init__(self, vectors):
            self.embeddings = vectors

    # Unit vectors, so the dot product against "Requirement" [1.0, 0.0]
    # is exactly the cosine similarity. Raise the bullet gate to 0.45:
    # 1.0, 0.8 and 0.5 survive, 0.4 and -1.0 fall below it.
    vectors = {
        "Requirement": [1.0, 0.0],
        "Strong match": [1.0, 0.0],
        "Weak match": [0.8, 0.6],
        "Borderline match": [0.5, 0.8660254037844387],
        "Below floor match": [0.4, 0.9165151389911681],
        "Negative match": [-1.0, 0.0],
    }

    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        lambda text: FakeEmbedding([vectors[item] for item in text.split("\n")]),
    )
    monkeypatch.setattr(
        "app.services.analysis.EMISSION_FLOORS",
        {"bulletpoints": 0.45, "keybert": 0.5, "ner": 0.5},
    )

    pool = EvidencePool(
        bullets=[
            EvidenceUnit(
                text=text,
                embedding=vectors[text],
                keybert_phrases=[],
                ner_entities=[],
            )
            for text in [
                "Strong match",
                "Weak match",
                "Borderline match",
                "Below floor match",
                "Negative match",
            ]
        ],
        education_lines=[],
    )
    alignments = alignment_machine(pool, ["Requirement"])

    assert [item.evidence for item in alignments] == [
        "Strong match",
        "Weak match",
        "Borderline match",
    ]
    assert alignments[-1].alignment == 0.5

    # The per-sub-requirement cap still applies to what survives the floor.
    for index in range(12):
        vectors[f"Match number {index}"] = [1.0, 0.0]

    capped_pool = EvidencePool(
        bullets=[
            EvidenceUnit(
                text=f"Match number {index}",
                embedding=[1.0, 0.0],
                keybert_phrases=[],
                ner_entities=[],
            )
            for index in range(12)
        ],
        education_lines=[],
    )
    capped = alignment_machine(capped_pool, ["Requirement"])
    assert len(capped) == 10


def test_alignment_machine_applies_per_gate_floors(monkeypatch):
    class FakeEmbedding:
        def __init__(self, vectors):
            self.embeddings = vectors

    # The whole-unit cosine fails the bullet floor (0.30 < 0.40) for
    # both phrase units; only the KeyBERT phrase gate can retrieve
    # them, and its 0.50 floor keeps 0.60 while dropping 0.40.
    vectors = {
        "Requirement": [1.0, 0.0],
        "Bullet match": [0.45, 0.8930254037844387],
        "Weak phrase match": [0.3, 0.9539392014169456],
        "Strong phrase match": [0.3, 0.9539392014169456],
    }

    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        lambda text: FakeEmbedding([vectors[item] for item in text.split("\n")]),
    )

    pool = EvidencePool(
        bullets=[
            EvidenceUnit(
                text="Bullet match",
                embedding=[0.45, 0.8930254037844387],
                keybert_phrases=[],
                ner_entities=[],
            ),
            EvidenceUnit(
                text="Weak phrase match",
                embedding=[0.3, 0.9539392014169456],
                keybert_phrases=["Weak phrase match"],
                ner_entities=[],
                phrase_embeddings={"Weak phrase match": [0.4, 0.9165151389911681]},
            ),
            EvidenceUnit(
                text="Strong phrase match",
                embedding=[0.3, 0.9539392014169456],
                keybert_phrases=["Strong phrase match"],
                ner_entities=[],
                phrase_embeddings={"Strong phrase match": [0.6, 0.8]},
            ),
        ],
        education_lines=[],
    )
    alignments = alignment_machine(pool, ["Requirement"])

    # Weak phrase: phrase cosine 0.40 fails the KeyBERT floor and the
    # unit cosine 0.30 fails the bullet floor -> no row at all.
    assert [
        (item.source, item.evidence, item.alignment) for item in alignments
    ] == [
        ("keybert", "Strong phrase match", 0.6),
        ("bulletpoints", "Bullet match", 0.45),
    ]


def test_decompose_requirements_combines_keybert_and_ner(monkeypatch):
    monkeypatch.setattr(
        "app.services.embeddings.extract_keyphrases",
        lambda _text: ["machine learning", "Python APIs"],
    )
    monkeypatch.setattr(
        "app.services.analysis.extract_domain_entities",
        lambda _text: {"concepts": ["machine learning"], "languages": ["python"]},
    )

    assert decompose_requirements(["Build machine learning APIs"]) == {
        "Build machine learning APIs": {
            "keybert": ["machine learning", "Python APIs"],
            "ner": ["machine learning", "python"],
        }
    }


def test_alignment_machine_dedupes_evidence_and_starves_loser_slots(
    monkeypatch,
):
    class FakeEmbedding:
        def __init__(self, vectors):
            self.embeddings = vectors

    vectors = {
        "Python backend development": [1.0, 0.0],
        "Python": [1.0, 0.0],
        "Python backend": [1.0, 0.0],
    }

    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        lambda text: FakeEmbedding([vectors[item] for item in text.split("\n")]),
    )

    # One unit matches all three slots at cosine 1.0; the exact KeyBERT
    # phrase match wins the tie over the whole-unit cosine gates, and
    # the unit is cited exactly once.
    pool = EvidencePool(
        bullets=[
            EvidenceUnit(
                text="Python",
                embedding=[1.0, 0.0],
                keybert_phrases=["Python"],
                ner_entities=[],
                phrase_embeddings={"Python": [1.0, 0.0]},
            )
        ],
        education_lines=[],
    )
    alignments = alignment_machine(
        pool,
        ["Python backend development"],
        requirement_subrequirements={
            "Python backend development": {
                "keybert": ["Python", "Python backend"],
                "ner": [],
            }
        },
    )

    cited = [item.evidence for item in alignments if item.evidence]
    assert cited.count("Python") == 1
    exact_row = next(
        item for item in alignments if item.evidence == "Python"
    )
    assert exact_row.source == "keybert"
    # The two losing slots fall back to placeholders and score 0.0.
    assert sum(1 for item in alignments if not item.evidence) == 2


def test_alignment_machine_exact_match_survives_cap(monkeypatch):
    class FakeEmbedding:
        def __init__(self, vectors):
            self.embeddings = vectors

    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        lambda text: FakeEmbedding([[1.0, 0.0]] * len(text.split("\n"))),
    )

    # Three units tie at cosine 1.0, but only "Zzz unit" holds an exact
    # NER match for the requirement. With cap=1 the gate priority must
    # keep the exact match even though it sorts last alphabetically.
    pool = EvidencePool(
        bullets=[
            EvidenceUnit(
                text="Alpha unit",
                embedding=[1.0, 0.0],
                keybert_phrases=[],
                ner_entities=[],
            ),
            EvidenceUnit(
                text="Beta unit",
                embedding=[1.0, 0.0],
                keybert_phrases=[],
                ner_entities=[],
            ),
            EvidenceUnit(
                text="Zzz unit",
                embedding=[0.6, 0.8],
                keybert_phrases=[],
                ner_entities=["Requirement"],
            ),
        ],
        education_lines=[],
    )
    alignments = alignment_machine(
        pool, ["Requirement"], max_evidence_per_requirement=1
    )

    assert len(alignments) == 1
    assert alignments[0].evidence == "Zzz unit"
    assert alignments[0].source == "ner"
    assert alignments[0].alignment == 1.0


def test_alignment_machine_gates_education_lines_by_requirement(monkeypatch):
    class FakeEmbedding:
        def __init__(self, vectors):
            self.embeddings = vectors

    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        lambda text: FakeEmbedding([[1.0, 0.0]] * len(text.split("\n"))),
    )

    education_line = "B.S. in Computer Science, Chapman University"
    bullet = "Led a backend team of five engineers"
    # The education line aligns perfectly with every hook; the bullet is
    # a weaker (but floor-passing) cosine match.
    bullet_vector = [0.7, 0.714142842854285]
    pool = EvidencePool(
        bullets=[
            EvidenceUnit(
                text=bullet,
                embedding=bullet_vector,
                keybert_phrases=[],
                ner_entities=[],
            )
        ],
        education_lines=[
            EvidenceUnit(
                text=education_line,
                embedding=[1.0, 0.0],
                keybert_phrases=[],
                ner_entities=[],
            )
        ],
    )
    requirements = [
        "Bachelor's degree in computer science",
        "Led backend team leadership",
    ]
    alignments = alignment_machine(pool, requirements)

    education_rows = [
        item
        for item in alignments
        if item.requirement == "Bachelor's degree in computer science"
    ]
    role_rows = [
        item
        for item in alignments
        if item.requirement == "Led backend team leadership"
    ]
    # The degree requirement may cite the gated education line...
    assert any(item.evidence == education_line for item in education_rows)
    # ...a role requirement never may.
    assert all(item.evidence != education_line for item in role_rows)
    assert any(item.evidence == bullet for item in role_rows)


def test_summarize_alignment_scores_covered_slots_with_coverage_discount():
    def row(requirement, sub_requirement, alignment, evidence):
        return AlignmentEvidence(
            source="keybert",
            requirement=requirement,
            sub_requirement=sub_requirement,
            evidence=evidence,
            alignment=alignment,
            exact_match=False,
        )

    evidence = [
        # Best row for "part one" is 0.9, not 0.6.
        row("Requirement A", "part one", 0.9, "evidence one"),
        row("Requirement A", "part one", 0.6, "evidence two"),
        row("Requirement A", "part two", 0.8, "evidence three"),
        # Placeholder: no cited evidence for this sub-requirement — it
        # only counts against coverage, never as a 0.0 in the mean.
        row("Requirement A", "part three", 0.0, ""),
        # Single-sub-requirement requirements: 0.95 -> matched.
        row("Requirement B", "Requirement B", 0.95, "solid match"),
        # Placeholder-only requirement -> missing, not silently absent.
        row("Requirement C", "Requirement C", 0.0, ""),
    ]

    matched, underrepresented, missing, score = _summarize_alignment(evidence)

    # C3: mean over COVERED sub-requirements * coverage^0.3.
    # Requirement A = 0.85 * (2/3)^0.3 = 0.7527 -> matched.
    # Requirement B = 0.95 -> matched. Requirement C = 0.0 -> missing.
    assert matched == ["Requirement A", "Requirement B"]
    assert underrepresented == []
    assert missing == ["Requirement C"]
    # Overall = mean of (0.7527, 0.95, 0.0) = 0.5676 -> 0.57.
    assert score == 0.57


def test_summarize_alignment_penalizes_sparse_coverage_not_evidence():
    def row(sub_requirement, alignment, evidence):
        return AlignmentEvidence(
            source="keybert",
            requirement="Requirement",
            sub_requirement=sub_requirement,
            evidence=evidence,
            alignment=alignment,
            exact_match=False,
        )

    # One strong match out of ten slots: the old all-slot mean scored
    # 0.09 (missing); the coverage discount scores 0.9 * 0.1^0.3 = 0.451
    # -> underrepresented instead.
    sparse = [row("only match", 0.9, "evidence")] + [
        row(f"slot {i}", 0.0, "") for i in range(9)
    ]
    _, underrepresented, missing, score = _summarize_alignment(sparse)
    assert score == 0.45
    assert underrepresented == ["Requirement"]
    assert missing == []

    # Zero covered slots stays 0.0 — coverage^alpha must not invent a
    # score from nothing.
    _, _, missing, score = _summarize_alignment([row("slot", 0.0, "")])
    assert (score, missing) == (0.0, ["Requirement"])


def test_write_alignment_evidence_groups_all_matches_by_requirement(tmp_path):
    output_path = tmp_path / "alignment_evidence.json"
    write_alignment_evidence(
        [
            AlignmentEvidence(
                source="ner",
                requirement="Python backend development",
                evidence="Python",
                alignment=0.8,
                exact_match=False,
            ),
            AlignmentEvidence(
                source="bulletpoints",
                requirement="Python backend development",
                evidence="Built Python APIs",
                alignment=0.9,
                exact_match=False,
            ),
        ],
        output_path,
    )

    output = json.loads(output_path.read_text(encoding="utf-8"))

    assert output["requirements"][0]["requirement"] == "Python backend development"
    assert len(output["requirements"][0]["evidence"]) == 2


def test_write_resume_evidence_keeps_sources_separate(tmp_path):
    output_path = tmp_path / "resume_evidence.json"
    write_resume_evidence(
        {"languages": ["python"], "concepts": ["machine learning"]},
        {"python developer"},
        ["Built Python APIs"],
        output_path,
        resume_title_lines=["Tutor | Chapman University Sept 2022 - May 2023"],
    )

    output = json.loads(output_path.read_text(encoding="utf-8"))

    assert output == {
        "resume_evidence": {
            "ner": {"languages": ["python"], "concepts": ["machine learning"]},
            "keybert": ["python developer"],
            "bulletpoints": ["Built Python APIs"],
            "titles": ["Tutor | Chapman University Sept 2022 - May 2023"],
        }
    }


def test_alignment_against_job_description_cases():
    """Run every collected job description against the configured resume PDF."""
    resume_path = _find_resume_pdf()
    if resume_path is None:
        pytest.skip(
            "Add a resume PDF to input/ to run the fixture-driven alignment test"
        )

    resume_text = _extract_resume_pdf(resume_path)
    assert resume_text, f"No text could be extracted from {resume_path}"

    extraction_text = preprocess_for_semantic_extraction(resume_text)
    embedded_resume = embed_document(extraction_text)
    resume_keyphrases = extract_keyphrases(
        extraction_text,
        embedded_document=embedded_resume,
    )
    resume_entities = extract_domain_entities(extraction_text)
    resume_evidence_lines = extract_evidence_lines(
        resume_text,
        {"experience", "projects"},
    )
    resume_bullets = resume_evidence_lines["bulletpoints"]
    resume_title_lines = resume_evidence_lines["titles"]
    pool = build_evidence_pool(resume_text, resume_bullets)
    write_resume_evidence(
        resume_entities,
        resume_keyphrases,
        resume_bullets,
        resume_title_lines=resume_title_lines,
    )

    output_dir = PROJECT_ROOT / "output"
    failures = []
    for case in _load_job_description_cases():
        evidence = alignment_machine(
            pool,
            case["expected_requirements"],
            requirement_subrequirements=decompose_requirements(
                case["expected_requirements"]
            ),
        )

        write_alignment_evidence(
            evidence,
            output_dir / f"alignment_evidence_{case['case_id']}.json",
        )
        if not evidence:
            failures.append(f"{case['case_id']}: no alignment evidence produced")
            continue
        if not all(item.requirement and item.source for item in evidence):
            failures.append(f"{case['case_id']}: malformed alignment evidence")

        # Every expected requirement must be accounted for, and none
        # invented: coverage is exact in both directions.
        covered = {item.requirement for item in evidence}
        expected = set(case["expected_requirements"])
        if covered != expected:
            failures.append(
                f"{case['case_id']}: requirement coverage mismatch "
                f"(missing={sorted(expected - covered)}, "
                f"unexpected={sorted(covered - expected)})"
            )

        # After the emission floor, placeholder rows would make a plain
        # "non-empty" check vacuous: demand at least one real citation.
        if not any(item.evidence.strip() for item in evidence):
            failures.append(f"{case['case_id']}: only placeholder rows produced")

        # No sub-requirement may emit more than the cap — this is the
        # guard against the historical row-count explosion.
        per_slot: dict[tuple[str, str], int] = {}
        for item in evidence:
            key = (item.requirement, item.sub_requirement)
            per_slot[key] = per_slot.get(key, 0) + 1
        overcrowded = sorted(
            key for key, count in per_slot.items() if count > MAX_EVIDENCE_PER_SLOT
        )
        if overcrowded:
            failures.append(
                f"{case['case_id']}: sub-requirements over the evidence cap: "
                f"{overcrowded}"
            )

        # 'skills' and 'project experience' can only enter the keybert channel
        # from heading lines, which preprocess_for_semantic_extraction removes.
        # 'keywords' is excluded from this set deliberately: the word appears
        # in genuine resume content ("identify critical skills, keywords, ...").
        heading_like_phrases = {"skills", "project experience"}
        # A PDF line-wrap leaves a continuation fragment: it starts with a
        # lowercase connective, or ends on a hyphenation break.
        continuation_starts = {
            "and",
            "or",
            "but",
            "with",
            "the",
            "to",
            "of",
            "in",
            "at",
            "for",
            "by",
            "from",
            "into",
            "onto",
            "as",
            "on",
            "is",
            "are",
            "was",
            "were",
            "this",
            "that",
            "these",
            "those",
        }
        cited_evidence = {
            item.evidence.strip().lower()
            for item in evidence
            if item.evidence.strip()  # placeholders carry no citation
        }
        if cited_evidence & heading_like_phrases:
            failures.append(
                f"{case['case_id']}: heading-like strings cited as evidence: "
                f"{sorted(cited_evidence & heading_like_phrases)}"
            )

        fragments = sorted(
            cited
            for cited in cited_evidence
            if len(cited) < 3
            or cited.endswith("-")
            or cited.split()[0] in continuation_starts
        )
        if fragments:
            failures.append(
                f"{case['case_id']}: wrap-fragment evidence cited: {fragments}"
            )

    assert not failures, "Fixture alignment failures:\n" + "\n".join(failures)


def test_requirement_hooks_store_general_and_sub_requirement_embeddings():
    requirements = [
        "Experience building NLP pipelines with large language models",
        "Master's degree in Computer Science",
    ]
    hooks = build_requirement_hooks(
        requirements, decompose_requirements(requirements)
    )

    assert sorted(hooks) == sorted(requirements)
    for requirement in requirements:
        hook = hooks[requirement]
        # The general requirement line has its own stored embedding.
        assert hook.general_embedding
        # Sub-requirement hooks come from keybert + ner, each embedded.
        assert {item.source for item in hook.sub_requirements} == {
            "keybert",
            "ner",
        }
        for item in hook.sub_requirements:
            assert item.text
            assert len(item.embedding) == len(hook.general_embedding)
        # Phrases/entities are derived views of the same hooks.
        assert hook.keybert_phrases
        assert hook.ner_entities
        assert set(hook.keybert_phrases) | set(hook.ner_entities) == {
            item.text for item in hook.sub_requirements
        }

    # Vectors are normalised, so the general embedding has unit norm.
    general = hooks[requirements[0]].general_embedding
    assert abs(sum(value * value for value in general) - 1.0) < 1e-5

    # No decomposition -> the requirement itself becomes every hook.
    fallback = build_requirement_hooks(["Ship features"])
    assert fallback["Ship features"].general_embedding
    assert [
        item.text for item in fallback["Ship features"].sub_requirements
    ] == [
        "Ship features",
        "Ship features",
    ]

    # Nothing to embed -> no hooks, never an exception.
    assert build_requirement_hooks([]) == {}


def test_evidence_pool_is_bullets_only_with_stored_matching_features():
    resume = (
        "Education\n"
        "- Master's degree in Computer Science\n"
        "Experience\n"
        "- Built NLP pipelines with large language models at Acme\n"
    )
    bullets = ["Built NLP pipelines with large language models at Acme"]

    pool = build_evidence_pool(resume, bullets)

    # Only bullets and gated section lines are ever in the pool —
    # standalone KeyBERT/NER phrases from other sections are absent.
    assert [unit.text for unit in pool.bullets] == bullets
    assert [
        unit.text for unit in pool.education_lines
    ] == ["Master's degree in Computer Science"]

    bullet = pool.bullets[0]
    assert bullet.embedding
    assert bullet.ner_entities  # e.g. natural language processing
    assert bullet.keybert_phrases
    # The cited string is the bullet itself, never a phrase/entity.
    assert bullet.text not in bullet.ner_entities

    # Empty resume -> empty pool, never an exception.
    empty = build_evidence_pool("", [])
    assert empty.bullets == [] and empty.education_lines == []


def test_education_gate_is_a_strict_deterministic_rule():
    # Strict education/certification terms survive punctuation stripping.
    assert requires_education_evidence("Bachelor's in Computer Science")
    assert requires_education_evidence("Master's degree required")
    assert requires_education_evidence("A degree is required")
    assert requires_education_evidence("AWS certification preferred")
    assert requires_education_evidence("Certified Kubernetes Administrator")

    # Role-shaped requirements stay bullet-only.
    assert not requires_education_evidence("5+ years building ML systems")
    assert not requires_education_evidence("Experience with Python")
    assert not requires_education_evidence("Master data management")


def test_soft_skill_retrieval_uses_cosine_only_with_lower_floor(monkeypatch):
    class FakeEmbedding:
        def __init__(self, vectors):
            self.embeddings = vectors

    requirement = (
        "Excellent written, verbal, and presentation communication skills."
    )
    vectors = {requirement: [1.0, 0.0]}
    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        lambda text: FakeEmbedding(
            [vectors[item] for item in text.split("\n")]
        ),
    )

    pool = EvidencePool(
        bullets=[
            # Cosine 0.30: passes the soft floor (0.25) but would fail
            # the technical bullet floor (0.40).
            EvidenceUnit(
                text="Clear documentation for stakeholders",
                embedding=[0.3, 0.9539392014169456],
                keybert_phrases=[],
                ner_entities=[],
            ),
            # Exact NER entity match (would be 1.0 via the exact gate)
            # but whole-unit cosine 0.0: exact gates are disabled for
            # soft skills, so this unit must not be retrieved.
            EvidenceUnit(
                text="Automated Python scripts for reporting",
                embedding=[0.0, 1.0],
                keybert_phrases=[],
                ner_entities=[requirement],
            ),
        ],
        education_lines=[],
    )
    # A decomposition is passed but must be ignored for soft skills:
    # the slot stays the requirement itself, not the phrases.
    alignments = alignment_machine(
        pool,
        [requirement],
        requirement_subrequirements={
            requirement: {
                "keybert": ["presentation skills"],
                "ner": ["presentation"],
            }
        },
    )

    assert [
        (item.source, item.evidence, item.alignment) for item in alignments
    ] == [("bulletpoints", "Clear documentation for stakeholders", 0.3)]
    assert alignments[0].sub_requirement == requirement


def test_soft_skill_retrieval_keeps_placeholder_when_nothing_passes(
    monkeypatch,
):
    class FakeEmbedding:
        def __init__(self, vectors):
            self.embeddings = vectors

    requirement = (
        "Excellent written, verbal, and presentation communication skills."
    )
    vectors = {requirement: [1.0, 0.0]}
    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        lambda text: FakeEmbedding(
            [vectors[item] for item in text.split("\n")]
        ),
    )

    pool = EvidencePool(
        bullets=[
            EvidenceUnit(
                text="Completely unrelated line",
                embedding=[0.0, 1.0],  # cosine 0.0 < 0.25
                keybert_phrases=[],
                ner_entities=[],
            )
        ],
        education_lines=[],
    )
    alignments = alignment_machine(pool, [requirement])

    # Coverage still sees the slot: one placeholder, no cited evidence.
    assert len(alignments) == 1
    assert alignments[0].evidence == ""
    assert alignments[0].alignment == 0.0
    assert alignments[0].sub_requirement == requirement


def test_decompose_requirements_skips_soft_skill_requirements(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "app.services.embeddings.extract_keyphrases",
        lambda text: calls.append(text) or ["junk phrase"],
    )
    monkeypatch.setattr(
        "app.services.analysis.extract_domain_entities",
        lambda _text: {"concepts": ["junk entity"]},
    )

    soft = "Excellent written, verbal, and presentation communication skills."
    technical = "Build machine learning APIs"
    decomposed = decompose_requirements([soft, technical])

    # Soft skills are never decomposed (no KeyBERT/NER extraction run
    # for them); technical requirements decompose as before.
    assert calls == [technical]
    assert decomposed == {
        soft: {},
        technical: {
            "keybert": ["junk phrase"],
            "ner": ["junk entity"],
        },
    }


def test_junk_hook_blacklist_uses_the_all_words_rule():
    # Every word blacklisted -> the KeyBERT hook dies.
    for hook in (
        "relevant experience",
        "professional work",
        "start date",
        "proficiency",
        "experience",
        "skills",
        "problem",
        "coursework",
        "internships",
        "year",
        "new",
    ):
        assert is_junk_hook(hook), hook

    # One surviving word keeps the hook alive.
    for hook in (
        "presentation communication skills",
        "research",
        "new data",
        "problem solving",
        "python tooling",
        "team leadership",
    ):
        assert not is_junk_hook(hook), hook

    # Tokenisation: hyphenated text is two words, no substring bleed.
    assert not is_junk_hook("problem-solving toolkit")
    # No substring bleed: "experienced" ≠ "experience".
    assert not is_junk_hook("Experienced engineers")
    assert is_junk_hook("")  # no surviving word -> junk


def test_build_requirement_hooks_blacklists_junk_keybert_phrases(
    monkeypatch,
):
    class FakeEmbedding:
        def __init__(self, vectors):
            self.embeddings = vectors

    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        lambda text: FakeEmbedding(
            [[1.0, 0.0] for _ in text.split("\n")]
        ),
    )

    requirement = "Proficiency in Python through coursework"
    hooks = build_requirement_hooks(
        [requirement],
        {
            requirement: {
                "keybert": ["relevant experience", "python tooling"],
                "ner": ["professional work"],
            }
        },
    )

    # The junk KeyBERT phrase died; the competency phrase survived.
    assert hooks[requirement].keybert_phrases == ["python tooling"]
    # NER hooks are taxonomy terms — never blacklisted.
    assert hooks[requirement].ner_entities == ["professional work"]

    # All KeyBERT slots die -> the full-requirement fallback takes over.
    all_junk = build_requirement_hooks(
        [requirement],
        {requirement: {"keybert": ["relevant experience", "skills"]}},
    )
    assert all_junk[requirement].keybert_phrases == [requirement]

    # The fallback is never filtered, even when the requirement line
    # itself is entirely junk words.
    junk_line = build_requirement_hooks(["Professional experience"])
    assert junk_line["Professional experience"].keybert_phrases == [
        "Professional experience"
    ]


def test_alignment_machine_blacklists_junk_keybert_slots_only(
    monkeypatch,
):
    class FakeEmbedding:
        def __init__(self, vectors):
            self.embeddings = vectors

    requirement = "Proficiency in Python through coursework"
    vectors = {
        requirement: [1.0, 0.0, 0.0],
        # Competency KeyBERT slot survives the blacklist.
        "python tooling": [0.0, 1.0, 0.0],
        # NER hooks are never blacklisted, junk-looking text or not.
        "professional work": [0.0, 0.0, 1.0],
        # Included only so a blacklist regression surfaces as a clean
        # assertion failure instead of a KeyError.
        "relevant experience": [0.0, 0.0, 1.0],
    }
    monkeypatch.setattr(
        "app.services.embeddings.embed_document",
        lambda text: FakeEmbedding(
            [vectors[item] for item in text.split("\n")]
        ),
    )

    pool = EvidencePool(
        bullets=[
            EvidenceUnit(
                text="Built Python tooling pipelines",
                embedding=[1.0, 0.0, 0.0],
                keybert_phrases=[],
                ner_entities=[],
            ),
            EvidenceUnit(
                text="Python tooling examples in docs",
                embedding=[0.0, 1.0, 0.0],
                keybert_phrases=[],
                ner_entities=[],
            ),
        ],
        education_lines=[],
    )
    alignments = alignment_machine(
        pool,
        [requirement],
        requirement_subrequirements={
            requirement: {
                "keybert": ["relevant experience", "python tooling"],
                "ner": ["professional work"],
            }
        },
    )

    # Denominator = competency-bearing slots only: the junk KeyBERT
    # slot emits no row at all, the NER slot and fallback do.
    sub_requirements = {item.sub_requirement for item in alignments}
    assert sub_requirements == {
        requirement,
        "python tooling",
        "professional work",
    }
    # Each competency slot cites a distinct bullet; the NER slot is an
    # uncovered placeholder.
    covered = {item.sub_requirement for item in alignments if item.evidence}
    assert covered == {requirement, "python tooling"}

    matched, underrepresented, missing, score = _summarize_alignment(
        alignments
    )
    # Coverage is 2/3 (not 2/4): the blacklisted slot never reaches the
    # denominator, so the requirement still scores as matched.
    assert score == round((2 / 3) ** COVERAGE_ALPHA, 2)
    assert matched == [requirement]
    assert underrepresented == [] and missing == []


def test_soft_skill_classification_matches_vocab_word_boundaries():
    # Real soft-skill requirements from the fixtures classify soft.
    assert is_soft_skill(
        "Excellent written, verbal, and presentation communication skills."
    )
    assert is_soft_skill(
        "Ability to work effectively in a collaborative, "
        "cross-functional environment."
    )
    assert is_soft_skill(
        "Strong analytical and problem-solving skills with the ability "
        "to work with large and complex datasets."
    )
    assert is_soft_skill(
        "Curiosity, sound technical judgment, and the ability to "
        "compare emerging tools."
    )

    # Technical requirements never match.
    assert not is_soft_skill(
        "Proficiency in Python and SQL demonstrated through coursework"
    )
    assert not is_soft_skill("Experience using Git or version control")
    assert not is_soft_skill(
        "Foundational experience with Databricks through coursework"
    )
    assert not is_soft_skill(
        "Bachelor's Degree in Computer Science or a related field"
    )


def test_soft_skill_classification_is_word_boundary_exact():
    # Word boundaries: no substring bleed in either direction.
    assert not is_soft_skill("Steam engine tuning")  # team ⊄ steam
    assert not is_soft_skill("Teamsuite deployment")  # team ⊄ teamsuite
    assert not is_soft_skill("Curious about compilers")  # curiosity ⊄ curious
    # ``presentations`` is listed, so both singular and plural match.
    assert is_soft_skill("Deliver presentations to stakeholders")
    assert is_soft_skill("Presentation layer communication")
    # Hyphenated vocab terms match unhyphenated text and vice versa.
    assert is_soft_skill("cross functional collaboration required")
    assert is_soft_skill("Cross-Functional Team Environment")
    # An empty requirement never matches.
    assert not is_soft_skill("")
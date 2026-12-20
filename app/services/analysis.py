import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.models.schemas import (
    AlignmentEvidence,
    AnalysisResult,
    RequirementItem,
)

ABBREVIATIONS = {
    "ml": "machine learning",
    "dl": "deep learning",
    "ds": "data science",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "js": "javascript",
    "py": "python",
    "postgres": "postgresql",
    "aws": "amazon web services",
    "gcp": "google cloud",
    "k8s": "kubernetes",
    "llm": "large language model",
    "rag": "retrieval augmented generation"
}

DOMAIN_ENTITY_TAXONOMY = {
    "languages": {
        "c": "c",
        "go": "go",
        "java": "java",
        "javascript": "javascript",
        "kotlin": "kotlin",
        "python": "python",
        "r": "r",
        "rust": "rust",
        "scala": "scala",
        "swift": "swift",
        "typescript": "typescript",
    },
    "frameworks": {
        "angular": "angular",
        "django": "django",
        "fastapi": "fastapi",
        "flask": "flask",
        "keras": "keras",
        "next js": "next.js",
        "pytorch": "pytorch",
        "react": "react",
        "scikit learn": "scikit-learn",
        "spring": "spring",
        "tensorflow": "tensorflow",
        "vue": "vue",
    },
    "platforms": {
        "amazon web services": "aws",
        "azure": "azure",
        "databricks": "databricks",
        "google cloud": "gcp",
        "heroku": "heroku",
        "kubernetes": "kubernetes",
        "snowflake": "snowflake",
        "tableau": "tableau",
    },
    "tools": {
        "airflow": "airflow",
        "docker": "docker",
        "git": "git",
        "github": "github",
        "gitlab": "gitlab",
        "jenkins": "jenkins",
        "jupyter": "jupyter",
        "kubeflow": "kubeflow",
        "mlflow": "mlflow",
        "pandas": "pandas",
        "spark": "spark",
    },
    "databases": {
        "bigquery": "bigquery",
        "dynamodb": "dynamodb",
        "elasticsearch": "elasticsearch",
        "mongodb": "mongodb",
        "mysql": "mysql",
        "postgresql": "postgresql",
        "redis": "redis",
        "sqlite": "sqlite",
    },
    "concepts": {
        "artificial intelligence": "artificial intelligence",
        "computer vision": "computer vision",
        "data engineering": "data engineering",
        "data science": "data science",
        "deep learning": "deep learning",
        "generative ai": "generative ai",
        "large language model": "large language model",
        "neural networks": "neural networks",
        "machine learning": "machine learning",
        "natural language processing": "natural language processing",
        "prompt engineering": "prompt engineering",
        "reinforcement learning": "reinforcement learning",
        "retrieval augmented generation": "retrieval augmented generation",
        "supervised learning": "supervised learning",
        "unsupervised learning": "unsupervised learning",
    },
}

SYNONYMS = {
    "aws": "amazon web services",
    "aws lambda": "amazon web services",
    "gcp": "google cloud",
}

MATCHED_ALIGNMENT_THRESHOLD = 0.70
UNDERREPRESENTED_ALIGNMENT_THRESHOLD = 0.45
# R1 slot-dilution decision (scripts/score_experiment.py, 20 hand labels):
# a requirement's score is mean(best alignment over COVERED slots) *
# coverage^COVERAGE_ALPHA. alpha=1 was the old all-slot mean (uncovered
# slots punished the score; 9/10 present requirements misclassified as
# missing), alpha=0 lets one lucky match carry a whole requirement (9/10
# absent requirements leaked). alpha=0.3 fixed 3 of the 9 dilution
# failures while keeping absent requirements mostly missing (5/10).
# A requirement with zero covered slots still scores 0.0.
COVERAGE_ALPHA = 0.3
# Emission floor per source: rows below their source's floor are never
# cited. Deliberately separate from the classification thresholds above —
# 0.45 decides how a requirement is labelled, the floor decides whether a
# piece of evidence is strong enough to appear at all. Per-source because
# the channels operate at different granularities: bullet-channel pairs
# (whole sentences) measure 0.42-0.56 on genuine matches, while KeyBERT
# phrases and NER entities reach 0.7-1.0 (measured across the five
# fixture cases in input/job_description_cases.json).
EMISSION_FLOORS = {"bulletpoints": 0.40, "keybert": 0.50, "ner": 0.50}
# Phase 5.1: emission floor for soft-skill requirements, which retrieve
# by whole-unit cosine only (no decomposition, no exact gates). Lower
# than the technical floors on purpose — weaker rows are allowed through
# so the LLM can judge which evidence actually tackles the requirement.
# Tweak later if measured.
SOFT_SKILL_EMISSION_FLOOR = 0.25
# Gate priority for the retrieval machine (Phase 4R, step 4): an exact
# NER entity match outranks an exact KeyBERT match, which outranks pure
# whole-unit cosine. Ties on equal alignment resolve in this order.
# Replaces the old per-channel SOURCE_PRIORITY tie-break ("requirement
# channel first"): evidence is now always a bullet/education line, and
# an AlignmentEvidence row's ``source`` records which gate won.
GATE_PRIORITY = ("ner", "keybert", "bulletpoints")
ALIGNMENT_EVIDENCE_OUTPUT = (
    Path(__file__).resolve().parents[2] / "output" / "alignment_evidence.json"
)
RESUME_EVIDENCE_OUTPUT = (
    Path(__file__).resolve().parents[2] / "output" / "resume_evidence.json"
)

def clean_text(text: str) -> str:
    # Normalize visually similar Unicode characters so matching is consistent
    # across copy/pasted text.
    text = unicodedata.normalize("NFKC", text or "")
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def expand_abbreviations(text: str) -> str:
    expanded_text = text
    for abbreviation, replacement in ABBREVIATIONS.items():
        # Replace short aliases like "nlp" before phrase and token matching runs.
        expanded_text = re.sub(
            rf"\b{re.escape(abbreviation)}\b",
            replacement,
            expanded_text,
        )
    return expanded_text


def extract_domain_entities(text: str) -> dict[str, list[str]]:
    """Extract canonical computer science and ML entities from normalized text."""
    normalized = expand_abbreviations(clean_text(text))
    entities = {category: set() for category in DOMAIN_ENTITY_TAXONOMY}

    for category, terms in DOMAIN_ENTITY_TAXONOMY.items():
        for term, canonical_name in terms.items():
            if re.search(rf"\b{re.escape(term)}\b", normalized):
                entities[category].add(canonical_name)

    return {
        category: sorted(found_entities)
        for category, found_entities in entities.items()
    }


MAX_SUBHEADER_LABEL_WORDS = 4


def strip_subheader_labels(text: str) -> str:
    """Separate 'Label: value' lines and keep only the value side.

    Category subheaders such as 'Programming & Tools' or 'Degree' are document
    furniture, not evidence, so they must not surface as keyphrases or
    entities. A line is treated as label:value only when the label is short
    (<= MAX_SUBHEADER_LABEL_WORDS words); longer labels indicate a sentence
    with a mid-line colon and are left untouched.
    """
    kept_lines = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        colon_index = stripped.find(":")
        if colon_index == -1:
            kept_lines.append(stripped)
            continue
        label = stripped[:colon_index]
        value = stripped[colon_index + 1 :].strip()
        if not value:
            # A bare 'Label:' line is a heading; drop it entirely.
            continue
        if len(label.split()) <= MAX_SUBHEADER_LABEL_WORDS:
            kept_lines.append(value)
        else:
            kept_lines.append(stripped)
    return "\n".join(kept_lines)


def strip_heading_lines(text: str) -> str:
    """Remove standalone heading lines from text before semantic extraction.

    Only exact heading matches are removed (never prefix matches) so that
    requirement bullets beginning with words like 'experience' survive.
    """
    heading_lookup = {
        variant
        for variants in HEADING_VARIANTS.values()
        for variant in variants
    }
    kept_lines = []
    for line in (text or "").splitlines():
        normalized = re.sub(r"[^\w\s]", " ", line).strip().lower()
        if normalized in heading_lookup:
            continue
        if line.strip():
            kept_lines.append(line.strip())
    return "\n".join(kept_lines)


def preprocess_for_semantic_extraction(text: str) -> str:
    """Clean text before NER and KeyBERT run on it.

    Heading lines and subheader labels are document furniture; feeding them to
    KeyBERT lets salient tokens like 'skills' rank as keyphrases and pollute
    the evidence pool.
    """
    return strip_subheader_labels(strip_heading_lines(text))


HEADING_VARIANTS = {
    "summary": ["summary", "professional summary", "profile"],
    "skills": ["skills", "technical skills", "skillset"],
    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "leadership experience",
    ],
    "projects": ["projects", "personal projects", "project experience"],
    "education": ["education", "academic"],
    "certifications": ["certifications", "licenses"],
    "requirements": [
        "requirements",
        "requirement",
        "qualifications",
        "qualification",
        "minimum qualifications",
        "minimum qualification",
        "must have",
    ],
    "preferred": [
        "nice to have",
        "nice-to-have",
        "preferred",
        "nice to haves",
        "preferred qualifications",
        "soft skills",
        "bonus points",
    ],
}


def parse_sections(text: str):
    """Split a resume-like text into high-level sections using common headings.

    Returns an ordered dict-like mapping of section_name -> section_text.
    If no headings are detected, returns {'body': text}.

    A line is a heading only when its normalised form *equals* a known
    variant — never when it merely starts with one — and a line that
    begins with a bullet marker is content whatever it says. Both rules
    matter for job descriptions: prefix matching used to swallow
    requirement bullets like "Experience with Git ..." and any line
    starting with "skills ..." lost its content to the heading branch.
    """
    from app.services.embeddings import BULLET_MARKER_PATTERN

    if not text or not text.strip():
        return {"body": ""}

    heading_lookup = {}
    for key, variants in HEADING_VARIANTS.items():
        for v in variants:
            heading_lookup[v] = key

    sections = {}
    current = None
    lines = text.splitlines()
    for raw in lines:
        line = raw.strip()
        if not line:
            # preserve paragraph breaks inside a section
            if current:
                sections[current] += "\n"
            continue

        key = None
        if not BULLET_MARKER_PATTERN.match(line):
            low = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", line)).strip().lower()
            key = heading_lookup.get(low)

        if key:
            current = key
            if current not in sections:
                sections[current] = ""
            continue

        if current is None:
            # initialize the first implicit section
            current = "summary"
            sections[current] = ""

        sections[current] += (line + "\n")

    # fallback: if only a single empty section or none, return the whole text as body
    if not sections:
        return {"body": text}

    return sections


def _unique_strings(values: list[str] | set[str] | None) -> list[str]:
    return list(
        dict.fromkeys(
            value.strip() for value in values or [] if value and value.strip()
        )
    )


def _alignment_normalize(text: str) -> str:
    normalized = clean_text(text)
    normalized = SYNONYMS.get(normalized, normalized)
    normalized = expand_abbreviations(normalized)
    return SYNONYMS.get(normalized, normalized)


def _exact_match(slot: str, evidence: str) -> bool:
    """Verbatim overlap between a sub-requirement and its evidence.

    Either direction counts: the normalised sub-requirement inside the
    normalised evidence (a JD phrase quoted by a bullet) or the evidence
    inside the sub-requirement (a short citable fragment of the
    requirement). Space-padding enforces word boundaries so ``java``
    never matches ``javascript``.
    """
    left = f" {_alignment_normalize(slot)} "
    right = f" {_alignment_normalize(evidence)} "
    return left in right or right in left


def decompose_requirements(
    requirements: list[str],
) -> dict[str, dict[str, list[str]]]:
    """Split each requirement into its KeyBERT phrases and NER entities.

    Returns ``{requirement: {source: [sub-requirements]}}`` for the
    decomposition sources only (``keybert`` and ``ner``). The
    ``bulletpoints`` channel is not decomposed — a JD bullet *is* a
    requirement, so its sub-requirement is the requirement itself;
    ``alignment_machine`` fills that channel in.
    """
    from app.services.embeddings import extract_keyphrases

    decomposed = {}
    for requirement in _unique_strings(requirements):
        # Phase 5.1: soft-skill requirements are never decomposed —
        # KeyBERT/NER would only produce indicator-word junk for them
        # ("ability", "experience"), so they retrieve by whole-unit
        # cosine against the requirement itself instead.
        if is_soft_skill(requirement):
            decomposed[requirement] = {}
            continue
        decomposed[requirement] = {
            "keybert": _unique_strings(extract_keyphrases(requirement)),
            "ner": _unique_strings(
                _flatten_entities(extract_domain_entities(requirement))
            ),
        }
    return decomposed


# The decomposition sources a requirement's sub-requirement hooks come
# from (the bullet channel is not decomposed — the general-requirement
# hook covers it, since a JD bullet's sub-requirement is itself).
DECOMPOSITION_SOURCES = ("keybert", "ner")


@dataclass(frozen=True)
class SubRequirementHook:
    """One sub-requirement of a requirement, with its stored embedding."""

    source: str  # "keybert" | "ner"
    text: str
    embedding: list[float]


@dataclass(frozen=True)
class RequirementHooks:
    """Retrieval hooks for one requirement (Phase 4R, step 2).

    ``general_embedding`` embeds the full requirement line; each entry
    in ``sub_requirements`` embeds one KeyBERT phrase or NER entity of
    the requirement (falling back to the requirement itself when the
    requirement has no decomposition). Retrieval (task 4) queries the
    resume evidence pool with both granularities; the keybert/ner texts
    also feed the exact-match gates.
    """

    requirement: str
    general_embedding: list[float]
    sub_requirements: list[SubRequirementHook]

    @property
    def keybert_phrases(self) -> list[str]:
        return [
            hook.text
            for hook in self.sub_requirements
            if hook.source == "keybert"
        ]

    @property
    def ner_entities(self) -> list[str]:
        return [
            hook.text for hook in self.sub_requirements if hook.source == "ner"
        ]


# Phase 5.1, task 3: words KeyBERT loves to emit as "phrases" for
# requirements ("relevant experience", "proficiency", "skills") that
# carry no competency — they retrieve weak junk evidence that drowns
# stronger rows in the improvement actions. All-words rule: a KeyBERT
# hook dies only when EVERY one of its words is on this list, so
# "relevant experience" and "professional work" die while "presentation
# communication skills", "research" and any concrete term survive.
# KeyBERT hooks only — NER hooks are taxonomy terms, never junk — and
# only for technical requirements (soft skills never get hooks, task 2).
# The full-requirement fallback hook is never filtered. Dropping these
# slots also shrinks C3's coverage denominator to competency-bearing
# concepts only (task 3).
JUNK_HOOK_WORDS: frozenset[str] = frozenset(
    {
        "experience",
        "relevant",
        "ability",
        "knowledge",
        "proficiency",
        "coursework",
        "internships",
        "year",
        "start",
        "date",
        "new",
        "professional",
        "academic",
        "personal",
        "projects",
        "work",
        "problem",
        "skills",
    }
)


def is_junk_hook(hook: str) -> bool:
    """True when every word of a KeyBERT hook is blacklisted (task 3).

    Tokenises on alphanumeric boundaries so ``problem-solving`` is two
    words and ``steam`` never counts as ``team``. An empty hook has no
    surviving word, so it counts as junk.
    """
    words = re.findall(r"[a-z0-9]+", hook.lower())
    return all(word in JUNK_HOOK_WORDS for word in words)


def build_requirement_hooks(
    requirements: list[str],
    requirement_subrequirements: dict[str, dict[str, list[str]]] | None = None,
) -> dict[str, RequirementHooks]:
    """Embed every requirement and its sub-requirements once (step 2).

    Returns ``{requirement: RequirementHooks}`` with the general
    requirement embedding and one embedding per keybert/ner
    sub-requirement slot. All hook strings are embedded in a single
    ``embed_document`` pass; an empty result (embedding dependencies
    unavailable) yields ``{}``, mirroring ``alignment_machine``'s
    fail-soft behaviour.
    """
    from app.services.embeddings import embed_document

    requirement_strings = _unique_strings(requirements)
    if not requirement_strings:
        return {}

    decomposition = requirement_subrequirements or {}

    # Same fallback rule as alignment_machine: a requirement without a
    # decomposition (or without phrases for a source) still gets hooks —
    # the requirement line itself.
    slots_by_requirement: dict[str, dict[str, list[str]]] = {}
    for requirement in requirement_strings:
        given = decomposition.get(requirement) or {}
        slots_by_requirement[requirement] = {
            source: _unique_strings(given.get(source)) or [requirement]
            for source in DECOMPOSITION_SOURCES
        }
        # Phase 5.1, task 3: junk KeyBERT hooks die (all-words rule).
        # When every KeyBERT slot dies — or there was never a
        # decomposition — the full-requirement hook takes over; it is
        # never filtered.
        surviving_keybert = [
            slot
            for slot in slots_by_requirement[requirement]["keybert"]
            if not is_junk_hook(slot)
        ]
        slots_by_requirement[requirement]["keybert"] = (
            surviving_keybert or [requirement]
        )

    hook_texts = _unique_strings(
        requirement_strings
        + [
            slot
            for requirement in requirement_strings
            for source in DECOMPOSITION_SOURCES
            for slot in slots_by_requirement[requirement][source]
        ]
    )
    embedded = embed_document("\n".join(hook_texts))
    # split_document_lines keeps every non-empty line in order, so the
    # positional zip below is safe when the counts agree.
    if len(embedded.embeddings) != len(hook_texts):
        return {}
    vectors = dict(zip(hook_texts, embedded.embeddings))

    return {
        requirement: RequirementHooks(
            requirement=requirement,
            general_embedding=vectors[requirement],
            sub_requirements=[
                SubRequirementHook(
                    source=source,
                    text=slot,
                    embedding=vectors[slot],
                )
                for source in DECOMPOSITION_SOURCES
                for slot in slots_by_requirement[requirement][source]
            ],
        )
        for requirement in requirement_strings
    }


# Education/certification carve-out (Phase 4R, step 5): requirements
# that can only be answered from a non-role section must be allowed to
# cite that section's lines. The terms are deliberately strict —
# "bachelors"/"masters" survive punctuation stripping ("Bachelor's" ->
# "bachelors"), and "degree" catches the generic phrasing.
EDUCATION_GATE_TERMS = (
    "bachelors",
    "masters",
    "degree",
    "certification",
    "certified",
)


def requires_education_evidence(requirement: str) -> bool:
    """True when a requirement may cite education/certification lines.

    Deterministic keyword rule: the requirement mentions an education
    level or a certification, so role bullets can never satisfy it and
    the education/certifications sections become a legitimate source.
    """
    normalized = re.sub(r"[^a-z0-9]", "", requirement.lower())
    return any(term in normalized for term in EDUCATION_GATE_TERMS)


# Phase 5.1, task 1: a requirement matching any of these terms is
# classified a soft skill and takes the embedding-only retrieval path
# (no KeyBERT/NER decomposition, no exact gates, lower emission floor).
# Deterministic word-boundary match on the normalised requirement; both
# sides run through ``clean_text`` so hyphenated terms ("cross-functional"
# -> "cross functional") match either spelling. Kept independent of the
# hook blacklist — the vocab decides the path, the blacklist only trims
# KeyBERT hooks on technical requirements.
SOFT_SKILL_VOCAB: tuple[str, ...] = (
    # Communication
    "communication",
    "verbal",
    "written",
    "presentation",
    "presentations",
    "stakeholder",
    "negotiation",
    # Collaboration
    "collaboration",
    "collaborative",
    "teamwork",
    "team",
    "cross-functional",
    "interpersonal",
    "active listening",
    "conflict resolution",
    # Leadership and growth
    "leadership",
    "mentorship",
    "mentoring",
    "coaching",
    "adaptability",
    "curiosity",
    "self-motivated",
    # Judgment and working style
    "critical thinking",
    "problem-solving",
    "analytical",
    "detail-oriented",
    "attention to detail",
    "time management",
)


def is_soft_skill(requirement: str) -> bool:
    """True when a requirement is classified a soft skill (Phase 5.1).

    Word-boundary containment of any ``SOFT_SKILL_VOCAB`` term in the
    normalised requirement, so ``team`` never matches ``steam`` and
    ``presentation`` never matches ``presentations`` unless listed.
    """
    normalized = f" {clean_text(requirement)} "
    return any(
        f" {clean_text(term)} " in normalized for term in SOFT_SKILL_VOCAB
    )


@dataclass(frozen=True)
class EvidenceUnit:
    """One citable resume string with its stored matching features.

    ``text`` is the only thing ever cited (Phase 4R, step 5); the
    embedding, KeyBERT phrases, NER entities and their embeddings are
    matching features for the retrieval gates (task 4), never citations
    themselves.
    """

    text: str
    embedding: list[float]
    keybert_phrases: list[str]
    ner_entities: list[str]
    phrase_embeddings: dict[str, list[float]] = field(default_factory=dict)


@dataclass(frozen=True)
class EvidencePool:
    """The resume-side retrieval pool: bullets, plus gated section lines.

    Standalone KeyBERT/NER phrases (summary, headings, orphan phrases)
    are deliberately absent — only bullets and education/certifications
    section lines can be retrieved as evidence.
    """

    bullets: list[EvidenceUnit]
    education_lines: list[EvidenceUnit]


def build_evidence_pool(
    resume_text: str,
    resume_bullets: list[str],
) -> EvidencePool:
    """Build the enriched evidence pool (Phase 4R, step 3).

    Every bullet and education/certifications line gets one stored
    embedding (single ``embed_document`` pass) plus its own KeyBERT
    phrases and NER entities, computed once per unit. Fail-soft like
    ``alignment_machine``: no embeddable text yields an empty pool.
    """
    from app.services.embeddings import (
        EmbeddedDocument,
        embed_document,
        extract_evidence_lines,
        extract_keyphrases,
    )

    bullet_texts = _unique_strings(resume_bullets)
    education_texts = _unique_strings(
        extract_evidence_lines(
            resume_text, {"education", "certifications"}
        )["bulletpoints"]
    )
    if not bullet_texts and not education_texts:
        return EvidencePool(bullets=[], education_lines=[])

    texts = bullet_texts + education_texts
    embedded = embed_document("\n".join(texts))
    if len(embedded.embeddings) != len(texts):
        return EvidencePool(bullets=[], education_lines=[])
    vectors = dict(zip(texts, embedded.embeddings))

    def parts(text: str) -> tuple[list[str], list[str]]:
        """KeyBERT phrases and NER entities of one unit, computed once."""
        vector = vectors[text]
        return (
            _unique_strings(
                extract_keyphrases(
                    text,
                    embedded_document=EmbeddedDocument(
                        lines=[text], embeddings=[vector]
                    ),
                )
            ),
            _flatten_entities(extract_domain_entities(text)),
        )

    unit_parts = {text: parts(text) for text in texts}

    # Second pass: embed every distinct phrase/entity once so the
    # retrieval gates can cosine-compare features, not just whole units.
    phrase_texts = _unique_strings(
        [
            phrase
            for keybert_phrases, ner_entities in unit_parts.values()
            for phrase in keybert_phrases + ner_entities
        ]
    )
    phrase_vectors: dict[str, list[float]] = {}
    if phrase_texts:
        phrase_document = embed_document("\n".join(phrase_texts))
        if len(phrase_document.embeddings) == len(phrase_texts):
            phrase_vectors = dict(
                zip(phrase_texts, phrase_document.embeddings)
            )

    def unit(text: str) -> EvidenceUnit:
        keybert_phrases, ner_entities = unit_parts[text]
        return EvidenceUnit(
            text=text,
            embedding=vectors[text],
            keybert_phrases=keybert_phrases,
            ner_entities=ner_entities,
            phrase_embeddings={
                phrase: phrase_vectors[phrase]
                for phrase in keybert_phrases + ner_entities
                if phrase in phrase_vectors
            },
        )

    return EvidencePool(
        bullets=[unit(text) for text in bullet_texts],
        education_lines=[unit(text) for text in education_texts],
    )


def alignment_machine(
    pool: EvidencePool,
    requirements: list[str],
    max_evidence_per_requirement: int = 10,
    requirement_subrequirements: dict[str, dict[str, list[str]]] | None = None,
) -> list[AlignmentEvidence]:
    """Retrieve candidate evidence per requirement (Phase 4R, step 4).

    Each requirement's hooks (the general-requirement embedding plus
    one embedding per keybert/ner sub-requirement, from
    ``build_requirement_hooks``) query the enriched evidence pool. A
    unit becomes a candidate through any gate, and the winning signal
    (highest alignment; ties broken by ``GATE_PRIORITY``) decides the
    row's ``source``:

    1. ``ner`` — an exact normalised entity match (value 1.0), or the
       best entity-to-hook cosine;
    2. ``keybert`` — an exact normalised phrase match (value 1.0), or
       the best phrase-to-hook cosine;
    3. ``bulletpoints`` — the whole-unit embedding cosine.

    Only signals passing their source's ``EMISSION_FLOORS`` entry
    compete. ``education_lines`` join the pool only for requirements
    passing ``requires_education_evidence``; standalone resume phrases
    never appear — the pool is bullets (plus gated section lines) only,
    so every citation is a citable string (step 5). One resume string
    is cited at most once per requirement, each sub-requirement keeps
    at most ``max_evidence_per_requirement`` rows, and slots left
    without cited evidence get placeholder rows so C3 coverage still
    sees them. Retrieval only — judging whether a candidate is strong
    is Phase 5's job.

    Phase 5.1 exception: soft-skill requirements (``is_soft_skill``)
    skip decomposition and every exact/phrase gate — whole-unit cosine
    against the requirement itself is the only signal, emitted from
    ``SOFT_SKILL_EMISSION_FLOOR`` so weaker-but-relevant rows still
    reach the LLM, which judges which evidence actually tackles the
    requirement.
    """
    requirement_strings = _unique_strings(requirements)
    if not requirement_strings or max_evidence_per_requirement < 1:
        return []

    # Phase 5.1: soft-skill requirements carry no decomposition — no
    # KeyBERT/NER hooks are embedded for them and their slots collapse
    # to the requirement itself in the loop below. Technical KeyBERT
    # hooks are also stripped of all-junk phrases (task 3), so the
    # hooks and the slots below always see the same competency-bearing
    # set; NER hooks are taxonomy terms and are never filtered.
    decomposition: dict[str, dict[str, list[str]]] = {}
    for name, sources in (requirement_subrequirements or {}).items():
        if is_soft_skill(name):
            continue
        surviving_keybert = [
            phrase
            for phrase in _unique_strings((sources or {}).get("keybert"))
            if not is_junk_hook(phrase)
        ]
        decomposition[name] = {**(sources or {}), "keybert": surviving_keybert}
    hooks_by_requirement = build_requirement_hooks(
        requirement_strings, decomposition
    )

    # Pool-wide feature arrays, built once across requirements: whole-
    # unit embeddings, every phrase/entity embedding tagged with its
    # owner unit and kind, and the normalised feature sets used by the
    # exact-match gates.
    bullets_count = len(pool.bullets)
    all_units = pool.bullets + pool.education_lines
    unit_matrix = (
        np.clip(
            np.asarray([unit.embedding for unit in all_units], dtype=float),
            -1.0,
            1.0,
        )
        if all_units
        else np.zeros((0, 0), dtype=float)
    )
    phrase_vectors: list[list[float]] = []
    phrase_owner: list[int] = []
    phrase_is_ner: list[bool] = []
    for index, unit in enumerate(all_units):
        for is_ner, phrases in (
            (True, unit.ner_entities),
            (False, unit.keybert_phrases),
        ):
            for phrase in phrases:
                vector = unit.phrase_embeddings.get(phrase)
                if vector is not None:
                    phrase_vectors.append(vector)
                    phrase_owner.append(index)
                    phrase_is_ner.append(is_ner)
    phrase_matrix = (
        np.clip(np.asarray(phrase_vectors, dtype=float), -1.0, 1.0)
        if phrase_vectors
        else np.zeros((0, 0), dtype=float)
    )
    phrase_owner_array = np.asarray(phrase_owner, dtype=int)
    ner_phrase_rows = np.asarray(
        [row for row, is_ner in enumerate(phrase_is_ner) if is_ner],
        dtype=int,
    )
    keybert_phrase_rows = np.asarray(
        [row for row, is_ner in enumerate(phrase_is_ner) if not is_ner],
        dtype=int,
    )
    unit_ner_norms = [
        {_alignment_normalize(phrase) for phrase in unit.ner_entities}
        for unit in all_units
    ]
    unit_keybert_norms = [
        {_alignment_normalize(phrase) for phrase in unit.keybert_phrases}
        for unit in all_units
    ]

    alignments: list[AlignmentEvidence] = []
    for requirement in requirement_strings:
        # Sub-requirement slots: the decomposition's keybert and ner
        # phrases (each falling back to the requirement itself) plus
        # the general requirement as the bullet-channel slot. Slots come
        # from the decomposition — not from the hooks — so placeholder
        # coverage still works when embeddings are unavailable.
        # Soft requirements have no decomposition entry (filtered above),
        # and junk KeyBERT phrases were stripped above (task 3), so
        # their slots collapse to the requirement itself.
        soft = is_soft_skill(requirement)
        given = decomposition.get(requirement) or {}
        keybert_slots = _unique_strings(given.get("keybert")) or [requirement]
        ner_slots = _unique_strings(given.get("ner")) or [requirement]
        slot_texts = _unique_strings(keybert_slots + ner_slots + [requirement])

        hooks = hooks_by_requirement.get(requirement)
        embedding_by_slot: dict[str, list[float]] = {}
        if hooks is not None:
            embedding_by_slot[requirement] = hooks.general_embedding
            embedding_by_slot.update(
                {hook.text: hook.embedding for hook in hooks.sub_requirements}
            )

        # Education lines are only ever eligible for requirements that
        # can be answered from a non-role section (step 5).
        if requires_education_evidence(requirement):
            eligible_indices = list(range(len(all_units)))
        else:
            eligible_indices = list(range(bullets_count))

        candidates: list[AlignmentEvidence] = []
        if hooks is not None and eligible_indices and unit_matrix.size:
            slot_matrix = np.clip(
                np.asarray(
                    [embedding_by_slot[slot] for slot in slot_texts],
                    dtype=float,
                ),
                -1.0,
                1.0,
            )
            unit_scores = unit_matrix @ slot_matrix.T
            phrase_scores = (
                phrase_matrix @ slot_matrix.T
                if phrase_matrix.size and not soft
                else None
            )

            for slot_index, slot in enumerate(slot_texts):
                slot_norm = _alignment_normalize(slot)
                # Best phrase cosine per unit and kind for this slot.
                ner_phrase_max = np.full(len(all_units), -np.inf)
                keybert_phrase_max = np.full(len(all_units), -np.inf)
                if phrase_scores is not None and phrase_owner_array.size:
                    scores = phrase_scores[:, slot_index]
                    np.maximum.at(
                        ner_phrase_max,
                        phrase_owner_array[ner_phrase_rows],
                        scores[ner_phrase_rows],
                    )
                    np.maximum.at(
                        keybert_phrase_max,
                        phrase_owner_array[keybert_phrase_rows],
                        scores[keybert_phrase_rows],
                    )

                for unit_index in eligible_indices:
                    signals: list[tuple[float, int, str]] = [
                        (
                            float(unit_scores[unit_index, slot_index]),
                            2,
                            "bulletpoints",
                        )
                    ]
                    # Soft skills skip every exact/phrase gate — whole-
                    # unit cosine is the only signal that competes.
                    if not soft:
                        if slot_norm in unit_ner_norms[unit_index]:
                            signals.append((1.0, 0, "ner"))
                        if slot_norm in unit_keybert_norms[unit_index]:
                            signals.append((1.0, 1, "keybert"))
                        if np.isfinite(ner_phrase_max[unit_index]):
                            signals.append(
                                (float(ner_phrase_max[unit_index]), 0, "ner")
                            )
                        if np.isfinite(keybert_phrase_max[unit_index]):
                            signals.append(
                                (
                                    float(keybert_phrase_max[unit_index]),
                                    1,
                                    "keybert",
                                )
                            )
                    # Only floor-passing signals compete; the winner's
                    # source is what the floor applies to. Soft skills
                    # use their deliberately lower floor.
                    passing = [
                        (value, rank, source)
                        for value, rank, source in signals
                        if value
                        >= (
                            SOFT_SKILL_EMISSION_FLOOR
                            if soft
                            else EMISSION_FLOORS[source]
                        )
                    ]
                    if not passing:
                        continue
                    value, _rank, source = max(
                        passing, key=lambda signal: (signal[0], -signal[1])
                    )
                    unit = all_units[unit_index]
                    candidates.append(
                        AlignmentEvidence(
                            source=source,
                            requirement=requirement,
                            sub_requirement=slot,
                            evidence=unit.text,
                            alignment=value,
                            exact_match=_exact_match(slot, unit.text),
                        )
                    )

        # De-duplicate within the requirement: one resume string is
        # cited by whichever row wins on (alignment, gate priority) and
        # never twice.
        candidates.sort(
            key=lambda item: (
                -item.alignment,
                GATE_PRIORITY.index(item.source),
                item.evidence,
                item.sub_requirement,
            )
        )
        seen_evidence: set[str] = set()
        deduped: list[AlignmentEvidence] = []
        for candidate in candidates:
            normalized_evidence = _alignment_normalize(candidate.evidence)
            if normalized_evidence in seen_evidence:
                continue
            seen_evidence.add(normalized_evidence)
            deduped.append(candidate)

        # Keep the top rows of each sub-requirement for the audit
        # artefact; scoring only ever reads a sub-requirement's best row.
        selected_by_sub_requirement: dict[str, list[AlignmentEvidence]] = {}
        for candidate in deduped:
            rows = selected_by_sub_requirement.setdefault(
                candidate.sub_requirement, []
            )
            if len(rows) < max_evidence_per_requirement:
                rows.append(candidate)

        # Slots without cited evidence get a placeholder so C3 still
        # counts them against coverage.
        for slot in slot_texts:
            rows = selected_by_sub_requirement.get(slot)
            if rows:
                alignments.extend(rows)
            else:
                alignments.append(
                    AlignmentEvidence(
                        source="bulletpoints",
                        requirement=requirement,
                        sub_requirement=slot,
                        evidence="",
                        alignment=0.0,
                        exact_match=False,
                    )
                )
    return alignments


def _flatten_entities(entities: dict[str, list[str]]) -> list[str]:
    return _unique_strings(
        [entity for category in entities.values() for entity in category]
    )


def write_alignment_evidence(
    alignment_evidence: list[AlignmentEvidence],
    output_path: Path = ALIGNMENT_EVIDENCE_OUTPUT,
) -> None:
    """Write all requirement evidence once after alignment has completed."""
    evidence_by_requirement = {}
    for item in alignment_evidence:
        evidence_by_requirement.setdefault(item.requirement, []).append(
            {
                "source": item.source,
                "sub_requirement": item.sub_requirement,
                "evidence": item.evidence,
                "alignment": item.alignment,
                "exact_match": item.exact_match,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "requirements": [
                    {
                        "requirement": requirement,
                        "evidence": evidence,
                    }
                    for requirement, evidence in evidence_by_requirement.items()
                ]
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def write_resume_evidence(
    resume_entities: dict[str, list[str]],
    resume_keyphrases: list[str] | set[str],
    resume_bullets: list[str],
    output_path: Path = RESUME_EVIDENCE_OUTPUT,
    *,
    resume_title_lines: list[str] | set[str] | None = None,
) -> None:
    """Write all collected resume evidence without requirement alignment data."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "resume_evidence": {
                    "ner": resume_entities,
                    "keybert": _unique_strings(resume_keyphrases),
                    "bulletpoints": _unique_strings(resume_bullets),
                    "titles": _unique_strings(resume_title_lines),
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def requirement_scores(
    alignment_evidence: list[AlignmentEvidence],
) -> dict[str, float]:
    """C3 score per requirement: ``mean(covered slots) * coverage**alpha``.

    The score behind ``AnalysisResult.alignment_score`` (its mean) and
    behind the ``matched``/``underrepresented``/``missing`` labels (the
    0.70/0.45 thresholds applied to these values). A placeholder row
    (no cited evidence) contributes to the coverage denominator only; a
    requirement with zero covered sub-requirements scores ``0.0``.

    Phase 5.1, task 3: junk KeyBERT hooks are blacklisted before slots
    are built, so this denominator only ever counts competency-bearing
    concepts — never indicator words like ``proficiency`` or
    ``relevant experience``.
    """
    best_alignment_by_sub_requirement: dict[tuple[str, str], float] = {}
    covered_slots: set[tuple[str, str]] = set()
    for item in alignment_evidence:
        key = (item.requirement, item.sub_requirement)
        best_alignment_by_sub_requirement[key] = max(
            best_alignment_by_sub_requirement.get(key, 0.0),
            item.alignment,
        )
        if item.evidence.strip():
            covered_slots.add(key)

    slots_by_requirement: dict[str, list[tuple[str, float]]] = {}
    for (requirement, sub_requirement), alignment in (
        best_alignment_by_sub_requirement.items()
    ):
        slots_by_requirement.setdefault(requirement, []).append(
            (sub_requirement, alignment)
        )

    scores: dict[str, float] = {}
    for requirement, slots in slots_by_requirement.items():
        covered_scores = [
            alignment
            for sub_requirement, alignment in slots
            if (requirement, sub_requirement) in covered_slots
        ]
        if not covered_scores:
            scores[requirement] = 0.0
            continue
        coverage = len(covered_scores) / len(slots)
        covered_mean = sum(covered_scores) / len(covered_scores)
        scores[requirement] = covered_mean * coverage**COVERAGE_ALPHA
    return scores


def _summarize_alignment(
    alignment_evidence: list[AlignmentEvidence],
) -> tuple[list[str], list[str], list[str], float]:
    """Summarize semantic evidence without falling back to token extraction.

    Buckets the per-requirement C3 scores (``requirement_scores``) at the
    0.70/0.45 thresholds and averages them into the overall alignment
    score. Pure arithmetic — the labels are rounded scores, never a
    semantic judgment.
    """
    best_alignment_by_requirement = requirement_scores(alignment_evidence)

    matched = {
        requirement
        for requirement, alignment in best_alignment_by_requirement.items()
        if alignment >= MATCHED_ALIGNMENT_THRESHOLD
    }
    underrepresented = {
        requirement
        for requirement, alignment in best_alignment_by_requirement.items()
        if UNDERREPRESENTED_ALIGNMENT_THRESHOLD
        <= alignment
        < MATCHED_ALIGNMENT_THRESHOLD
    }
    missing = set(best_alignment_by_requirement) - matched - underrepresented
    score = (
        sum(best_alignment_by_requirement.values())
        / len(best_alignment_by_requirement)
        if best_alignment_by_requirement
        else 0.0
    )
    return sorted(matched), sorted(underrepresented), sorted(missing), round(score, 2)

def analyze_resume(
    resume: str,
    job_description: str,
    supplemental: str,
    resume_keyphrases: set[str] | None = None,
    jd_keyphrases: set[str] | None = None,
    supplemental_keyphrases: set[str] | None = None,
    bullet_similarity: object | None = None,
    preferred_requirements: list[RequirementItem] | None = None,
    resume_raw: str | None = None,
):
    """Run alignment and summarise it.

    ``resume`` is the extraction-preprocessed text (entities/keyphrases
    only see body content); ``resume_raw`` is the original document —
    the evidence pool needs its headings to find the education and
    certifications sections (falls back to ``resume``).
    """
    resume_entities = extract_domain_entities(resume)
    jd_entities = extract_domain_entities(job_description)

    requirement_strings = getattr(bullet_similarity, "job_description_bullets", [])
    pool = build_evidence_pool(
        resume_raw if resume_raw is not None else resume,
        getattr(bullet_similarity, "resume_bullets", []),
    )
    alignment_evidence = alignment_machine(
        pool,
        requirement_strings,
        requirement_subrequirements=decompose_requirements(
            requirement_strings
        ),
    )

    matched, underrepresented, missing, score = _summarize_alignment(alignment_evidence)

    return AnalysisResult(
        matched_skills=list(matched),
        underrepresented_skills=list(underrepresented),
        missing_skills=list(missing),
        resume_keyphrases=sorted(resume_keyphrases or set()),
        job_description_keyphrases=sorted(jd_keyphrases or set()),
        supplemental_keyphrases=sorted(supplemental_keyphrases or set()),
        alignment_score=round(score, 2),
        resume_entities=resume_entities,
        job_description_entities=jd_entities,
        supplemental_entities=extract_domain_entities(supplemental),
        alignment_evidence=alignment_evidence,
        resume_title_lines=getattr(bullet_similarity, "resume_title_lines", []),
        preferred_requirements=list(preferred_requirements or []),
    )
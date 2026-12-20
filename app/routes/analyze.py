from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.models.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ImprovementResult,
    RequirementItem,
)
from app.services.analysis import (
    analyze_resume,
    preprocess_for_semantic_extraction,
    write_alignment_evidence,
    write_resume_evidence,
)
from app.services.embeddings import (
    compare_bullet_embeddings,
    embed_document,
    extract_keyphrases,
    print_bullet_similarity,
)
from app.services.evaluation import (
    collect_and_write_actions,
    group_evidence_by_requirement,
)
from app.services.ingestion import extract_upload_text
from app.services.planning import build_refinement_plans, write_refinement_plans
from app.services.refinement import refine_bullets, write_refinement
from app.services.requirements import ExtractedRequirements, extract_requirements

router = APIRouter()

def build_response(
    resume_text: str,
    job_description_text: str,
    supplemental_text: str,
    case_id: str = "adhoc",
    refine: bool = False,
):
    keyphrases = {}
    bullet_similarity = None
    extracted = ExtractedRequirements()
    try:
        documents = {
            "resume": resume_text,
            "job description": job_description_text,
            "supplemental": supplemental_text,
        }
        # NER and KeyBERT must never see heading lines or subheader labels:
        # they are document furniture and would rank as salient phrases.
        extraction_documents = {
            document_name: preprocess_for_semantic_extraction(document_text)
            for document_name, document_text in documents.items()
        }
        for document_name, document_text in extraction_documents.items():
            embedded_document = embed_document(document_text)
            keyphrases[document_name] = extract_keyphrases(
                document_text, embedded_document=embedded_document
            )
        # The extractor is the single source of truth for requirements:
        # its required lines feed the similarity matrix, and the alignment
        # machine reads them back from bullet_similarity, so both see the
        # exact same strings.
        extracted = extract_requirements(job_description_text)
        bullet_similarity = compare_bullet_embeddings(
            resume_text,
            job_description_text,
            job_bullets=[item.text for item in extracted.required],
        )
        print_bullet_similarity(bullet_similarity)
    except ModuleNotFoundError as error:
        print(
            f"[embeddings] unavailable: install the embedding and "
            f"KeyBERT dependencies ({error.name})",
            flush=True,
        )

    analysis = analyze_resume(
        extraction_documents.get("resume", resume_text),
        extraction_documents.get("job description", job_description_text),
        extraction_documents.get("supplemental", supplemental_text),
        resume_keyphrases=set(keyphrases.get("resume", [])),
        jd_keyphrases=set(keyphrases.get("job description", [])),
        supplemental_keyphrases=set(keyphrases.get("supplemental", [])),
        bullet_similarity=bullet_similarity,
        preferred_requirements=[
            RequirementItem(text=item.text, weight=item.weight)
            for item in extracted.preferred
        ],
        resume_raw=resume_text,
    )
    write_alignment_evidence(analysis.alignment_evidence)
    write_resume_evidence(
        analysis.resume_entities.model_dump(),
        analysis.resume_keyphrases,
        getattr(bullet_similarity, "resume_bullets", []),
        resume_title_lines=analysis.resume_title_lines,
    )
    # Phase 5 action layer: judge the evidence pool per requirement via
    # OpenRouter. Fail-soft — no OPENROUTER_API_KEY means no calls, no
    # file, actions=[] below.
    evidence_by_requirement = group_evidence_by_requirement(
        analysis.alignment_evidence
    )
    actions = collect_and_write_actions(
        required_requirements=list(evidence_by_requirement),
        preferred_requirements=analysis.preferred_requirements,
        role_context=job_description_text[:600],
        evidence_by_requirement=evidence_by_requirement,
        case_id=case_id,
    )
    # Phase 5.5 planning layer: invert requirements -> bullets into
    # bullet-centric refinement plans (planning only — no rewriting).
    # Deterministic and always written, so the artefact exists with or
    # without an API key; the LLM assessment is an optional overlay.
    plans = build_refinement_plans(
        analysis,
        getattr(bullet_similarity, "resume_bullets", []),
        actions,
        case_id=case_id,
    )
    write_refinement_plans(plans)
    if analysis.missing_skills:
        top_gap_list = ", ".join(analysis.missing_skills[:3])
        rewritten_summary = (
            f"Emphasize direct experience with {top_gap_list} "
            f"if it is supported by the resume or supplemental context."
        )
        explanations = [
            "The backend is still using a deterministic baseline, so this "
            "summary only points to gaps identified from the submitted text.",
        ]
    else:
        rewritten_summary = (
            "The current resume already matches the submitted job "
            "description closely."
        )
        explanations = [
            "This is a baseline analysis result and can later be replaced "
            "with an MLP or LLM-driven rewrite step.",
        ]

    rewritten_bullets: list[str] = []
    if refine:
        # Phase 5.2 refinement layer: Stage A assigns each strengthen
        # opportunity to a candidate bullet, Stage B rewrites it, and
        # the grounding validator keeps the original on any violation.
        # Fail-soft — no OPENROUTER_API_KEY means the local provider
        # runs and every bullet stays unchanged; the artefact is always
        # written. Zero selections is a valid successful result.
        refinement = refine_bullets(
            plans,
            resume_text,
            job_description_text[:600],
            evidence_by_requirement=evidence_by_requirement,
            case_id=case_id,
        )
        write_refinement(refinement)
        rewritten_bullets = [entry.rewritten for entry in refinement.rewrites]
        explanations = [entry.explanation for entry in refinement.rewrites]

    return AnalyzeResponse(
        analysis=analysis,
        improvements=ImprovementResult(
            rewritten_summary=rewritten_summary,
            rewritten_bullets=rewritten_bullets,
            explanations=explanations,
            actions=actions,
        ),
    )


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest):
    return build_response(
        request.resume_text,
        request.job_description_text,
        request.supplemental_text or "",
        case_id=request.case_id,
    )


async def _resolve_uploads(
    resume_text: str,
    job_description_text: str,
    supplemental_text: str,
    resume_file: UploadFile | None,
    job_description_file: UploadFile | None,
    supplemental_file: UploadFile | None,
) -> tuple[str, str, str]:
    """Overlay uploaded files onto the form text; 400/422 on bad input."""
    try:
        if resume_file:
            resume_text = await extract_upload_text(resume_file)
        if job_description_file:
            job_description_text = await extract_upload_text(job_description_file)
        if supplemental_file:
            supplemental_text = await extract_upload_text(supplemental_file)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    if not resume_text.strip() or not job_description_text.strip():
        raise HTTPException(
            status_code=422,
            detail="Resume and job description text or files are required.",
        )
    return (
        resume_text.strip(),
        job_description_text.strip(),
        supplemental_text.strip(),
    )


@router.post("/analyze-upload", response_model=AnalyzeResponse)
async def analyze_upload(
    resume_text: str = Form(""),
    job_description_text: str = Form(""),
    supplemental_text: str = Form(""),
    case_id: str = Form("adhoc"),
    resume_file: UploadFile | None = File(None),
    job_description_file: UploadFile | None = File(None),
    supplemental_file: UploadFile | None = File(None),
):
    resume_text, job_description_text, supplemental_text = await _resolve_uploads(
        resume_text,
        job_description_text,
        supplemental_text,
        resume_file,
        job_description_file,
        supplemental_file,
    )
    return build_response(
        resume_text,
        job_description_text,
        supplemental_text,
        case_id=case_id.strip() or "adhoc",
    )


@router.post("/optimize", response_model=AnalyzeResponse)
async def optimize(
    resume_text: str = Form(""),
    job_description_text: str = Form(""),
    supplemental_text: str = Form(""),
    case_id: str = Form("adhoc"),
    resume_file: UploadFile | None = File(None),
    job_description_file: UploadFile | None = File(None),
    supplemental_file: UploadFile | None = File(None),
):
    """Run analysis + actions + plans, then the Phase 5.2 refinement.

    Same inputs as ``/analyze-upload``; returns the analysis with
    ``improvements.rewritten_bullets`` / ``explanations`` populated
    (one entry per resume bullet, resume order). Fail-soft: without an
    API key the local provider runs and every bullet stays unchanged.
    """
    resume_text, job_description_text, supplemental_text = await _resolve_uploads(
        resume_text,
        job_description_text,
        supplemental_text,
        resume_file,
        job_description_file,
        supplemental_file,
    )
    return build_response(
        resume_text,
        job_description_text,
        supplemental_text,
        case_id=case_id.strip() or "adhoc",
        refine=True,
    )
"""Public facade for offline RAG retrieval and grounding evaluation with empty-bucket guards."""

from .contracts import (
    CorpusDiff,
    DispositionDecision,
    EvalQueryCase,
    EvalQueryOutcome,
    EvalSummaryReport,
    RetrievalHint,
    RevisionComparisonReport,
    RevisionEvalCase,
    SampleDisposition,
)
from .service import (
    RevisionEvalPlanner,
    TunnelRagEvalService,
    build_clause_index,
    clause_content_fingerprint,
    compute_cohort_fingerprint,
    default_batch_id,
    diff_clause_indexes,
)

__all__ = [
    "CorpusDiff",
    "DispositionDecision",
    "EvalQueryCase",
    "EvalQueryOutcome",
    "EvalSummaryReport",
    "RetrievalHint",
    "RevisionComparisonReport",
    "RevisionEvalCase",
    "RevisionEvalPlanner",
    "SampleDisposition",
    "TunnelRagEvalService",
    "build_clause_index",
    "clause_content_fingerprint",
    "compute_cohort_fingerprint",
    "default_batch_id",
    "diff_clause_indexes",
]

"""Data contracts for offline tunnel ventilation RAG evaluation and edge-bucket reporting."""

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class EvalQueryCase:
    """Single offline benchmark case for retrieval, grounding, and safety compliance."""

    query_id: str
    relevant_clause_ids: Tuple[str, ...]
    predicted_clause_ids: Tuple[str, ...]
    grounded_sentences: int = 0
    total_sentences: int = 0
    revoked_cited: int = 0
    acl_denied_cited: int = 0

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "EvalQueryCase":
        return cls(
            query_id=str(payload["query_id"]),
            relevant_clause_ids=tuple(str(x) for x in (payload.get("relevant_clause_ids") or ())),
            predicted_clause_ids=tuple(str(x) for x in (payload.get("predicted_clause_ids") or ())),
            grounded_sentences=int(payload.get("grounded_sentences", 0)),
            total_sentences=int(payload.get("total_sentences", 0)),
            revoked_cited=int(payload.get("revoked_cited", 0)),
            acl_denied_cited=int(payload.get("acl_denied_cited", 0)),
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "query_id": self.query_id,
            "relevant_clause_ids": list(self.relevant_clause_ids),
            "predicted_clause_ids": list(self.predicted_clause_ids),
            "grounded_sentences": self.grounded_sentences,
            "total_sentences": self.total_sentences,
            "revoked_cited": self.revoked_cited,
            "acl_denied_cited": self.acl_denied_cited,
        }


@dataclass(frozen=True)
class RetrievalHint:
    """Optional retrieval context enabling candidate-pool equivalence proof and re-run."""

    query_text: str = ""
    operator: Optional[Mapping[str, object]] = None
    as_of_utc: str = "2026-06-15T06:30:00Z"
    top_k: Optional[int] = None

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "RetrievalHint":
        operator_raw = payload.get("operator")
        if operator_raw is not None and not isinstance(operator_raw, Mapping):
            raise ValueError("retrieval.operator must be a mapping when provided.")
        top_k_raw = payload.get("top_k")
        return cls(
            query_text=str(payload.get("query_text", "")),
            operator=operator_raw,
            as_of_utc=str(payload.get("as_of_utc", "2026-06-15T06:30:00Z")),
            top_k=int(top_k_raw) if top_k_raw is not None else None,
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "query_text": self.query_text,
            "operator": dict(self.operator) if self.operator is not None else None,
            "as_of_utc": self.as_of_utc,
            "top_k": self.top_k,
        }


@dataclass(frozen=True)
class RevisionEvalCase:
    """Cohort sample for revision-comparison evaluation: a scored case plus optional retrieval hints."""

    case: EvalQueryCase
    retrieval: Optional[RetrievalHint] = None

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "RevisionEvalCase":
        retrieval_raw = payload.get("retrieval")
        hint = RetrievalHint.from_dict(retrieval_raw) if isinstance(retrieval_raw, Mapping) else None
        return cls(case=EvalQueryCase.from_dict(payload), retrieval=hint)


@dataclass(frozen=True)
class CorpusDiff:
    """Clause-level difference between the baseline and current regulation corpus."""

    withdrawn_clause_ids: Tuple[str, ...] = ()
    added_clause_ids: Tuple[str, ...] = ()
    changed_clause_ids: Tuple[str, ...] = ()

    @property
    def has_changes(self) -> bool:
        return bool(self.withdrawn_clause_ids or self.added_clause_ids or self.changed_clause_ids)

    def to_dict(self) -> Dict[str, object]:
        return {
            "withdrawn_clause_ids": list(self.withdrawn_clause_ids),
            "added_clause_ids": list(self.added_clause_ids),
            "changed_clause_ids": list(self.changed_clause_ids),
            "counts": {
                "withdrawn": len(self.withdrawn_clause_ids),
                "added": len(self.added_clause_ids),
                "changed": len(self.changed_clause_ids),
            },
        }


@dataclass(frozen=True)
class DispositionDecision:
    """Planner verdict for one cohort sample: reuse, recompute, or exclude with reason."""

    action: str  # REUSED | RECOMPUTED | EXCLUDED_STALE
    reason_code: str
    reason_detail: str
    needs_rerun: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "action": self.action,
            "reason_code": self.reason_code,
            "reason_detail": self.reason_detail,
            "needs_rerun": self.needs_rerun,
        }


@dataclass(frozen=True)
class SampleDisposition:
    """Report row recording how one sample's score was treated across the revision."""

    query_id: str
    action: str
    reason_code: str
    reason_detail: str
    included_in_current_summary: bool
    old_outcome: Optional[Dict[str, object]] = None
    new_outcome: Optional[Dict[str, object]] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "query_id": self.query_id,
            "action": self.action,
            "reason_code": self.reason_code,
            "reason_detail": self.reason_detail,
            "included_in_current_summary": self.included_in_current_summary,
            "old_outcome": self.old_outcome,
            "new_outcome": self.new_outcome,
        }


@dataclass(frozen=True)
class RevisionComparisonReport:
    """Before/after regulation-revision comparison report with per-sample dispositions."""

    status_code: str
    batch_id: str
    k: int
    cohort_fingerprint: str
    baseline: Optional[Dict[str, object]]
    current: Optional[Dict[str, object]]
    corpus_diff: Optional[Dict[str, object]]
    dispositions: Tuple[SampleDisposition, ...]
    counts: Dict[str, int]
    version_consistency: Dict[str, object]
    registration: Dict[str, object]
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "report_kind": "REVISION_COMPARISON",
            "status_code": self.status_code,
            "batch_id": self.batch_id,
            "k": self.k,
            "cohort_fingerprint": self.cohort_fingerprint,
            "baseline": self.baseline,
            "current": self.current,
            "corpus_diff": self.corpus_diff,
            "dispositions": [d.to_dict() for d in self.dispositions],
            "counts": dict(self.counts),
            "version_consistency": dict(self.version_consistency),
            "registration": dict(self.registration),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class EvalQueryOutcome:
    """Per-query offline evaluation metrics and bucket classification code."""

    query_id: str
    bucket_code: str
    recall_at_k: float
    ndcg_at_k: float
    reciprocal_rank: float
    grounding_coverage: float
    revoked_leak_flag: bool
    acl_leak_flag: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "query_id": self.query_id,
            "bucket_code": self.bucket_code,
            "recall_at_k": round(self.recall_at_k, 6),
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "reciprocal_rank": round(self.reciprocal_rank, 6),
            "grounding_coverage": round(self.grounding_coverage, 6),
            "revoked_leak_flag": self.revoked_leak_flag,
            "acl_leak_flag": self.acl_leak_flag,
        }


@dataclass(frozen=True)
class EvalSummaryReport:
    """Aggregate offline evaluation summary with safe empty-bucket diagnostics."""

    k: int
    status_code: str
    total_cases: int
    positive_cases: int
    empty_relevant_count: int
    empty_predictions_count: int
    macro_recall_at_k: float
    macro_ndcg_at_k: float
    mrr: float
    mean_grounding_coverage: float
    revoked_leak_rate: float
    acl_leak_rate: float
    false_alarm_rate: float
    per_query: Tuple[EvalQueryOutcome, ...]
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "k": self.k,
            "status_code": self.status_code,
            "total_cases": self.total_cases,
            "positive_cases": self.positive_cases,
            "empty_relevant_count": self.empty_relevant_count,
            "empty_predictions_count": self.empty_predictions_count,
            "macro_recall_at_k": round(self.macro_recall_at_k, 6),
            "macro_ndcg_at_k": round(self.macro_ndcg_at_k, 6),
            "mrr": round(self.mrr, 6),
            "mean_grounding_coverage": round(self.mean_grounding_coverage, 6),
            "revoked_leak_rate": round(self.revoked_leak_rate, 6),
            "acl_leak_rate": round(self.acl_leak_rate, 6),
            "false_alarm_rate": round(self.false_alarm_rate, 6),
            "per_query": [q.to_dict() for q in self.per_query],
        }

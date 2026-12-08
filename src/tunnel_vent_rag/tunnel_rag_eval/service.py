"""Offline retrieval & grounding evaluator with zero-division and empty-bucket guards."""

import hashlib
import json
import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .contracts import (
    CorpusDiff,
    DispositionDecision,
    EvalQueryCase,
    EvalQueryOutcome,
    EvalSummaryReport,
    RevisionEvalCase,
)


def _compute_dcg(hits: Sequence[bool]) -> float:
    dcg = 0.0
    for rank_idx, is_rel in enumerate(hits, 1):
        if is_rel:
            dcg += 1.0 / math.log2(rank_idx + 1.0)
    return dcg


def _sha256_text(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def clause_content_fingerprint(plan: Mapping[str, object], clause: Mapping[str, object]) -> str:
    """Fingerprint every clause/plan field that feeds retrieval scoring or grounding."""
    payload = {
        "clause": clause,
        "plan_id": plan.get("plan_id"),
        "edition_version": plan.get("edition_version"),
        "section_id": plan.get("section_id"),
        "bore": plan.get("bore"),
        "hazard_mode": plan.get("hazard_mode"),
        "tags": plan.get("tags", []),
        "cross_passages": plan.get("cross_passages", []),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return _sha256_text(canonical)[:16]


def build_clause_index(editions: Sequence[Mapping[str, object]]) -> Dict[str, Dict[str, str]]:
    """Index active-plan clauses of a corpus snapshot: clause_id -> metadata + content fingerprint."""
    index: Dict[str, Dict[str, str]] = {}
    for plan in editions:
        if str(plan.get("status", "")).strip().lower() != "active":
            continue
        for clause in plan.get("clauses", ()) or ():
            clause_id = str(clause.get("clause_id", ""))
            if not clause_id:
                continue
            index[clause_id] = {
                "clause_id": clause_id,
                "plan_id": str(plan.get("plan_id", "")),
                "section_id": str(plan.get("section_id", "")),
                "bore": str(plan.get("bore", "")),
                "hazard_mode": str(plan.get("hazard_mode", "")),
                "fingerprint": clause_content_fingerprint(plan, clause),
            }
    return index


def diff_clause_indexes(
    old_index: Mapping[str, Mapping[str, str]],
    new_index: Mapping[str, Mapping[str, str]],
) -> CorpusDiff:
    """Clause-level corpus diff: withdrawn (old-only), added (new-only), changed (fingerprint drift)."""
    withdrawn = sorted(cid for cid in old_index if cid not in new_index)
    added = sorted(cid for cid in new_index if cid not in old_index)
    changed = sorted(
        cid
        for cid in old_index.keys() & new_index.keys()
        if old_index[cid].get("fingerprint") != new_index[cid].get("fingerprint")
    )
    return CorpusDiff(
        withdrawn_clause_ids=tuple(withdrawn),
        added_clause_ids=tuple(added),
        changed_clause_ids=tuple(changed),
    )


def compute_cohort_fingerprint(samples: Sequence[RevisionEvalCase]) -> str:
    """Deterministic fingerprint of the evaluation cohort inputs (never of predicted outputs)."""
    canon: List[Dict[str, object]] = []
    for sample in samples:
        hint = sample.retrieval
        canon.append(
            {
                "query_id": sample.case.query_id,
                "relevant_clause_ids": sorted(sample.case.relevant_clause_ids),
                "retrieval": None if hint is None else hint.to_dict(),
            }
        )
    canon.sort(key=lambda item: str(item["query_id"]))
    canonical = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "COH-" + _sha256_text(canonical)[:24]


def default_batch_id(
    cohort_fingerprint: str,
    k: int,
    config_hash: str,
    baseline_config_hash: Optional[str],
) -> str:
    """Deterministic idempotency key for one evaluation batch against one regulation version."""
    raw = f"{cohort_fingerprint}|k={k}|to={config_hash}|from={baseline_config_hash or 'NONE'}"
    return "BATCH-" + _sha256_text(raw)[:24]


class RevisionEvalPlanner:
    """Decides per-sample reuse / recompute / exclusion when the regulation corpus changes.

    Reuse is sound only when the sample's retrieval candidate pool is provably identical
    between the two regulation versions: RRF ranks and BM25 statistics are pool-dependent,
    so withdrawing even a never-selected clause can reshuffle the former top ranks.
    """

    def plan(
        self,
        sample: RevisionEvalCase,
        diff: CorpusDiff,
        current_clause_ids: Sequence[str],
        pool_changed: Optional[bool],
        baseline_case_intact: bool,
        rerunnable: bool,
    ) -> DispositionDecision:
        case = sample.case
        current_ids = set(current_clause_ids)

        gold_stale = sorted(cid for cid in set(case.relevant_clause_ids) if cid not in current_ids)
        if gold_stale:
            return DispositionDecision(
                action="EXCLUDED_STALE",
                reason_code="GOLD_REFERENCES_WITHDRAWN_CLAUSE",
                reason_detail=(
                    f"标注相关条款 {gold_stale} 已不在新版规程语料中，样本待重新标注；"
                    "旧成绩作废且不得计入新汇总。"
                ),
            )

        if not baseline_case_intact:
            if rerunnable:
                return DispositionDecision(
                    action="RECOMPUTED",
                    reason_code="NO_INTACT_BASELINE_SCORE",
                    reason_detail="基线报告中无该样本一致的旧成绩（新增样本或基线漂移），按新版规程重算。",
                    needs_rerun=True,
                )
            return DispositionDecision(
                action="EXCLUDED_STALE",
                reason_code="NO_INTACT_BASELINE_SCORE",
                reason_detail="基线报告中无该样本一致的旧成绩，且缺少重跑输入，无法计入新汇总。",
            )

        pred_stale = sorted(cid for cid in set(case.predicted_clause_ids) if cid not in current_ids)
        if pred_stale:
            if rerunnable:
                return DispositionDecision(
                    action="RECOMPUTED",
                    reason_code="PREDICTION_REFERENCES_WITHDRAWN_CLAUSE",
                    reason_detail=(
                        f"旧预测命中已撤出条款 {pred_stale}，旧成绩不得计入，已按新版规程重跑检索。"
                    ),
                    needs_rerun=True,
                )
            return DispositionDecision(
                action="EXCLUDED_STALE",
                reason_code="PREDICTION_WITHDRAWN_MISSING_RERUN_INPUT",
                reason_detail=(
                    f"旧预测命中已撤出条款 {pred_stale}，但样本缺少重跑输入，旧成绩不计入新汇总。"
                ),
            )

        if not diff.has_changes:
            return DispositionDecision(
                action="REUSED",
                reason_code="NO_CORPUS_CHANGE",
                reason_detail="规程语料较基线无任何条款变化，成绩直接沿用。",
            )

        if pool_changed is False:
            return DispositionDecision(
                action="REUSED",
                reason_code="POOL_UNCHANGED",
                reason_detail=(
                    "该样本权限与有效窗下的候选池在新旧版间逐条款一致，"
                    "BM25/RRF 排名输入不变，成绩可安全沿用。"
                ),
            )

        if pool_changed is True:
            if rerunnable:
                return DispositionDecision(
                    action="RECOMPUTED",
                    reason_code="CANDIDATE_POOL_CHANGED_RANK_SHIFT",
                    reason_detail=(
                        "候选池因条款撤出/新增/变更而改变：落选条款撤出后原靠前条款排名可能位移，"
                        "旧成绩不得沿用，已按新版规程重算。"
                    ),
                    needs_rerun=True,
                )
            return DispositionDecision(
                action="EXCLUDED_STALE",
                reason_code="POOL_CHANGED_MISSING_RERUN_INPUT",
                reason_detail="候选池已变化但样本缺少 query_text 等重跑输入，无法重算，旧成绩不计入新汇总。",
            )

        # pool_changed is None: not enough context to prove pool equivalence.
        if rerunnable:
            return DispositionDecision(
                action="RECOMPUTED",
                reason_code="SCOPE_UNKNOWN_CONSERVATIVE_RERUN",
                reason_detail=(
                    "样本缺少算池所需的 operator/as_of 上下文，无法证明候选池不变，"
                    "保守起见不沿用旧成绩，已按新版规程重跑。"
                ),
                needs_rerun=True,
            )
        return DispositionDecision(
            action="EXCLUDED_STALE",
            reason_code="SCOPE_UNKNOWN_MISSING_RERUN_INPUT",
            reason_detail="缺少算池上下文且缺少重跑输入，无法证明旧成绩在新版下有效，不计入新汇总。",
        )


class TunnelRagEvalService:
    """Computes Recall@k, NDCG@k, MRR, grounding coverage, and leak rates safely."""

    def evaluate(
        self,
        cases: Iterable[EvalQueryCase],
        k: int = 5,
    ) -> EvalSummaryReport:
        if k <= 0:
            raise ValueError("k must be a positive integer.")

        case_list = list(cases)
        if not case_list:
            return EvalSummaryReport(
                k=k,
                status_code="EMPTY_COHORT",
                total_cases=0,
                positive_cases=0,
                empty_relevant_count=0,
                empty_predictions_count=0,
                macro_recall_at_k=0.0,
                macro_ndcg_at_k=0.0,
                mrr=0.0,
                mean_grounding_coverage=0.0,
                revoked_leak_rate=0.0,
                acl_leak_rate=0.0,
                false_alarm_rate=0.0,
                per_query=(),
            )

        outcomes: List[EvalQueryOutcome] = []
        empty_rel_count = 0
        empty_pred_count = 0
        positive_outcomes: List[EvalQueryOutcome] = []
        negative_false_alarms = 0

        for case in case_list:
            rel_set = set(case.relevant_clause_ids)
            preds_at_k = list(dict.fromkeys(case.predicted_clause_ids))[:k]
            grounding_cov = (
                case.grounded_sentences / case.total_sentences
                if case.total_sentences > 0
                else 0.0
            )
            rev_leak = case.revoked_cited > 0
            acl_leak = case.acl_denied_cited > 0

            if not rel_set and not preds_at_k:
                empty_rel_count += 1
                empty_pred_count += 1
                outcomes.append(
                    EvalQueryOutcome(
                        query_id=case.query_id,
                        bucket_code="EMPTY_RELEVANT_AND_PREDICTIONS",
                        recall_at_k=0.0,
                        ndcg_at_k=0.0,
                        reciprocal_rank=0.0,
                        grounding_coverage=grounding_cov,
                        revoked_leak_flag=rev_leak,
                        acl_leak_flag=acl_leak,
                    )
                )
                continue

            if not rel_set:
                empty_rel_count += 1
                negative_false_alarms += 1
                outcomes.append(
                    EvalQueryOutcome(
                        query_id=case.query_id,
                        bucket_code="EMPTY_RELEVANT_SET",
                        recall_at_k=0.0,
                        ndcg_at_k=0.0,
                        reciprocal_rank=0.0,
                        grounding_coverage=grounding_cov,
                        revoked_leak_flag=rev_leak,
                        acl_leak_flag=acl_leak,
                    )
                )
                continue

            if not preds_at_k:
                empty_pred_count += 1
                outcome = EvalQueryOutcome(
                    query_id=case.query_id,
                    bucket_code="EMPTY_PREDICTIONS",
                    recall_at_k=0.0,
                    ndcg_at_k=0.0,
                    reciprocal_rank=0.0,
                    grounding_coverage=0.0,
                    revoked_leak_flag=rev_leak,
                    acl_leak_flag=acl_leak,
                )
                outcomes.append(outcome)
                positive_outcomes.append(outcome)
                continue

            hits = [cid in rel_set for cid in preds_at_k]
            hit_count = sum(1 for flag in hits if flag)
            recall = hit_count / len(rel_set)

            dcg = _compute_dcg(hits)
            ideal_len = min(len(rel_set), k)
            idcg = _compute_dcg([True] * ideal_len)
            ndcg = dcg / idcg if idcg > 0.0 else 0.0

            rr = 0.0
            for idx, flag in enumerate(hits, 1):
                if flag:
                    rr = 1.0 / idx
                    break

            outcome = EvalQueryOutcome(
                query_id=case.query_id,
                bucket_code="OK",
                recall_at_k=recall,
                ndcg_at_k=ndcg,
                reciprocal_rank=rr,
                grounding_coverage=grounding_cov,
                revoked_leak_flag=rev_leak,
                acl_leak_flag=acl_leak,
            )
            outcomes.append(outcome)
            positive_outcomes.append(outcome)

        total_cases = len(case_list)
        pos_count = len(positive_outcomes)

        if pos_count == 0:
            status_code = "ALL_NEGATIVE_BUCKET"
            macro_recall = 0.0
            macro_ndcg = 0.0
            mrr = 0.0
        else:
            status_code = "OK" if empty_rel_count == 0 and empty_pred_count == 0 else "OK_WITH_EDGE_BUCKETS"
            macro_recall = sum(o.recall_at_k for o in positive_outcomes) / pos_count
            macro_ndcg = sum(o.ndcg_at_k for o in positive_outcomes) / pos_count
            mrr = sum(o.reciprocal_rank for o in positive_outcomes) / pos_count

        with_sentences = [c for c, o in zip(case_list, outcomes) if c.total_sentences > 0]
        mean_grounding = (
            sum(
                c.grounded_sentences / c.total_sentences
                for c in with_sentences
            ) / len(with_sentences)
            if with_sentences
            else 0.0
        )
        revoked_leak_rate = sum(1 for o in outcomes if o.revoked_leak_flag) / total_cases
        acl_leak_rate = sum(1 for o in outcomes if o.acl_leak_flag) / total_cases
        false_alarm_rate = (
            negative_false_alarms / empty_rel_count
            if empty_rel_count > 0
            else 0.0
        )

        return EvalSummaryReport(
            k=k,
            status_code=status_code,
            total_cases=total_cases,
            positive_cases=pos_count,
            empty_relevant_count=empty_rel_count,
            empty_predictions_count=empty_pred_count,
            macro_recall_at_k=macro_recall,
            macro_ndcg_at_k=macro_ndcg,
            mrr=mrr,
            mean_grounding_coverage=mean_grounding,
            revoked_leak_rate=revoked_leak_rate,
            acl_leak_rate=acl_leak_rate,
            false_alarm_rate=false_alarm_rate,
            per_query=tuple(outcomes),
        )

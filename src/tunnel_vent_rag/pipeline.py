"""End-to-end orchestration pipeline wiring all eight tunnel ventilation RAG subsystems."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .jetfan_cite_ledger import JetfanCiteLedgerService, LedgerExportReceipt
from .jetfan_dialog_lexer import DialogContext, JetfanDialogLexerService, LexedDialogTurn
from .section_acl_pruner import (
    AclPolicyConfig,
    OperatorAclContext,
    PlanAclDescriptor,
    SectionAclPrunerService,
)
from .smoke_rev_resolver import RevisionEditionNode, SmokeRevResolverService
from .tunnel_ground_check import GroundingEvidenceItem, TunnelGroundCheckService
from .tunnel_rag_eval import (
    DispositionDecision,
    EvalQueryCase,
    EvalSummaryReport,
    RevisionComparisonReport,
    RevisionEvalCase,
    RevisionEvalPlanner,
    SampleDisposition,
    TunnelRagEvalService,
    build_clause_index,
    clause_content_fingerprint,
    compute_cohort_fingerprint,
    default_batch_id,
    diff_clause_indexes,
)
from .vent_clause_fuser import ClauseCandidate, FuseQuerySpec, VentClauseFuserService
from .vent_edition_vault import (
    EditionTransitionRequest,
    EditionTransitionResult,
    VentEditionVaultService,
)
from .vent_wal_store import VentWalStore, WalStoreSnapshot


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_paths() -> Tuple[Path, Path]:
    root = _project_root()
    return (
        root / "configs" / "tunnel_acl_policy.json",
        root / "configs" / "vent_plans_seed.json",
    )


def default_sample_paths() -> Tuple[Path, Path, Path]:
    root = _project_root()
    return (
        root / "sample_data" / "dirty_operator_turns.json",
        root / "sample_data" / "mixed_edition_chains.json",
        root / "sample_data" / "vent_eval_cases.json",
    )


def default_revision_cohort_path() -> Path:
    return _project_root() / "sample_data" / "vent_eval_revision_cohort.json"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


REVISION_REPORT_NOTES: Tuple[str, ...] = (
    "REUSED/POOL_UNCHANGED：样本在其 operator/as_of 下的候选池于新旧规程间逐条款一致，成绩沿用。",
    "RECOMPUTED/CANDIDATE_POOL_CHANGED_RANK_SHIFT：落选条款撤出或条款新增/变更会改变候选池，"
    "原靠前条款排名可能位移，旧成绩不计入，已按新版规程重算。",
    "RECOMPUTED/PREDICTION_REFERENCES_WITHDRAWN_CLAUSE：旧预测命中已撤出条款，必须重算。",
    "EXCLUDED_STALE/GOLD_REFERENCES_WITHDRAWN_CLAUSE：标注集引用已撤出条款，样本待重新标注，旧成绩不计入新汇总。",
    "VERSION_SKEW：评测期间检出并发发版，汇总分与逐题依据须出自同一版规程，本报告未登记，请重试。",
    "登记幂等：batch_id 由队列指纹、k 与目标 config_hash 决定（或调用方指定），"
    "回执丢失后重试同一批评测返回原回执，不重复登记。",
)


def _case_dict_matches(stored: Mapping[str, object], case: EvalQueryCase) -> bool:
    """True when a stored baseline case dict carries identical scored fields to the submitted case."""
    return (
        sorted(str(x) for x in stored.get("relevant_clause_ids", ())) == sorted(case.relevant_clause_ids)
        and tuple(str(x) for x in stored.get("predicted_clause_ids", ())) == case.predicted_clause_ids
        and int(stored.get("grounded_sentences", 0)) == case.grounded_sentences
        and int(stored.get("total_sentences", 0)) == case.total_sentences
        and int(stored.get("revoked_cited", 0)) == case.revoked_cited
        and int(stored.get("acl_denied_cited", 0)) == case.acl_denied_cited
    )


class TunnelVentPipeline:
    """Coordinates lexing, pre-retrieval ACL pruning, revision filtering, RRF fusion, grounding, and ledgering."""

    def __init__(
        self,
        db_path: Optional[str | os.PathLike[str]] = None,
        acl_policy_path: Optional[str | os.PathLike[str]] = None,
        plans_seed_path: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        def_acl, def_plans = default_config_paths()
        acl_data = _load_json(Path(acl_policy_path) if acl_policy_path else def_acl)
        plans_data = _load_json(Path(plans_seed_path) if plans_seed_path else def_plans)

        target_db = (
            Path(db_path)
            if db_path is not None
            else Path(os.environ.get("TUNNEL_VENT_DB_PATH", str(Path(tempfile.gettempdir()) / "tunnel_vent_rag.sqlite3")))
        )

        self.wal_store = VentWalStore(
            db_path=target_db,
            seed_editions=plans_data.get("plans", []),
            seed_acl_policy=acl_data,
        )
        snap = self.wal_store.load_snapshot()
        self.lexer = JetfanDialogLexerService()
        self.acl_pruner = SectionAclPrunerService(
            policy=AclPolicyConfig.from_dict(snap.acl_policy),
            initial_config_hash=snap.config_hash,
        )
        self.rev_resolver = SmokeRevResolverService(initial_config_hash=snap.config_hash)
        self.fuser = VentClauseFuserService()
        self.ground_checker = TunnelGroundCheckService()
        self.cite_ledger = JetfanCiteLedgerService(initial_config_hash=snap.config_hash)
        self.vault = VentEditionVaultService(
            wal_store=self.wal_store,
            acl_pruner=self.acl_pruner,
            rev_resolver=self.rev_resolver,
            cite_ledger=self.cite_ledger,
        )
        self.evaluator = TunnelRagEvalService()
        self._turn_seq = 0

    def ask_turn(
        self,
        *,
        query: str,
        operator: OperatorAclContext,
        as_of_utc: str = "2026-06-15T06:30:00Z",
        context: Optional[DialogContext] = None,
        turn_index: int = 0,
        top_k: int = 4,
        candidate_draft: Optional[str] = None,
    ) -> Tuple[Dict[str, object], DialogContext]:
        self._turn_seq += 1
        turn_id = f"TURN-{self._turn_seq:04d}"
        snap = self.wal_store.load_snapshot()
        core, next_ctx, ledger_kwargs = self._run_retrieval_pipeline(
            query=query,
            operator=operator,
            as_of_utc=as_of_utc,
            context=context,
            turn_index=turn_index,
            top_k=top_k,
            candidate_draft=candidate_draft,
            snap=snap,
        )
        ledger_entry = self.cite_ledger.append_record(
            turn_id=turn_id,
            operator_id=operator.operator_id,
            shift_role=operator.shift_role,
            config_hash=snap.config_hash,
            **ledger_kwargs,
        )
        payload = dict(core)
        payload["turn_id"] = turn_id
        payload["ledger_entry"] = ledger_entry.to_dict()
        return payload, next_ctx

    def _run_retrieval_pipeline(
        self,
        *,
        query: str,
        operator: OperatorAclContext,
        as_of_utc: str,
        context: Optional[DialogContext],
        turn_index: int,
        top_k: int,
        candidate_draft: Optional[str],
        snap: WalStoreSnapshot,
    ) -> Tuple[Dict[str, object], DialogContext, Dict[str, object]]:
        """Ledger-free retrieval + grounding against a pinned vault snapshot.

        Returns (core_payload, next_context, ledger_kwargs). The online ``ask_turn`` appends
        the citation ledger itself; offline evaluation reuses this kernel without ledger writes.
        """
        lexed: LexedDialogTurn
        lexed, next_ctx = self.lexer.lex_turn(query, context=context, turn_index=turn_index)

        editions = snap.editions

        # Step 1: Pre-retrieval ACL pruning BEFORE any scoring
        acl_descriptors = [
            PlanAclDescriptor(
                plan_id=str(ed["plan_id"]),
                section_id=str(ed.get("section_id", "")),
                bore=str(ed.get("bore", "")),
                cross_passages=tuple(str(x) for x in ed.get("cross_passages", ())),
                required_clearance=int(ed.get("required_clearance", 1)),
                allowed_roles=tuple(str(x) for x in ed.get("allowed_roles", ())),
                tags=tuple(str(x) for x in ed.get("tags", ())),
            )
            for ed in editions
        ]
        acl_result = self.acl_pruner.prune(
            operator=operator,
            plans=acl_descriptors,
            config_hash=snap.config_hash,
        )
        authorized_set = set(acl_result.authorized_plan_ids)
        acl_denied_ids = tuple(r.plan_id for r in acl_result.denied_records)

        # Step 2: Revision-chain DAG cycle break & UTC half-open validity filtering
        rev_nodes = [
            RevisionEditionNode(
                plan_id=str(ed["plan_id"]),
                edition_version=int(ed.get("edition_version", 1)),
                status=str(ed.get("status", "active")),
                section_id=str(ed.get("section_id", "")),
                bore=str(ed.get("bore", "")),
                hazard_mode=str(ed.get("hazard_mode", "")),
                effective_start_utc=str(ed["effective_start_utc"]),
                effective_end_utc=str(ed["effective_end_utc"]),
                supersedes_plan_id=ed.get("supersedes_plan_id"),
                superseded_by=ed.get("superseded_by"),
            )
            for ed in editions
            if str(ed["plan_id"]) in authorized_set
        ]
        rev_result = self.rev_resolver.resolve(
            editions=rev_nodes,
            as_of_utc=as_of_utc,
            config_hash=snap.config_hash,
        )
        valid_plan_set = set(rev_result.valid_plan_ids)
        revoked_blocked_ids = tuple(
            b.plan_id for b in rev_result.blocked_records
            if b.status in {"revoked", "superseded"} or "SUPERSEDED" in b.reason_code or "REVOKED" in b.reason_code
        )

        # Step 3: Build eligible clause pool strictly from authorized & valid plans
        eligible_clauses: List[ClauseCandidate] = []
        for ed in editions:
            pid = str(ed["plan_id"])
            if pid not in authorized_set or pid not in valid_plan_set:
                continue
            for cl in ed.get("clauses", ()):
                eligible_clauses.append(
                    ClauseCandidate(
                        clause_id=str(cl["clause_id"]),
                        plan_id=pid,
                        edition_version=int(ed.get("edition_version", 1)),
                        section_id=str(ed.get("section_id", "")),
                        bore=str(ed.get("bore", "")),
                        hazard_mode=str(ed.get("hazard_mode", "")),
                        action_text=str(cl.get("action", "")),
                        fan_ids=tuple(str(f) for f in cl.get("fan_ids", ())),
                        cross_passages=tuple(str(x) for x in ed.get("cross_passages", ())),
                        tags=tuple(str(t) for t in ed.get("tags", ())),
                        wind_speed_mps=float(cl.get("wind_speed_mps", 0.0)),
                        direction=str(cl.get("direction", "forward")),
                        damper_state=str(cl.get("damper_state", "open")),
                        ips_weight=float(cl.get("ips_weight", 1.0)),
                    )
                )

        # If operator explicitly targeted a bore or section, ensure at least one eligible clause matches it.
        if eligible_clauses and lexed.resolved_bore is not None:
            bore_matches = [c for c in eligible_clauses if c.bore == lexed.resolved_bore]
            if not bore_matches:
                eligible_clauses = []

        if not eligible_clauses:
            has_acl_deny_for_target = any(
                r.bore == lexed.resolved_bore or r.section_id == lexed.resolved_section
                for r in acl_result.denied_records
            )
            decision = "REFUSED_ACL" if (not authorized_set or has_acl_deny_for_target) else "REFUSED_NO_VALID_PLAN"
            reason = (
                "TARGET_BORE_ACL_DENIED"
                if has_acl_deny_for_target
                else ("ALL_PLANS_ACL_DENIED" if not authorized_set else "NO_ACTIVE_EDITION_IN_WINDOW")
            )
            ledger_kwargs: Dict[str, object] = {
                "decision": decision,
                "abstained": True,
                "abstain_reason": reason,
                "acl_denied_plan_ids": acl_denied_ids,
                "revoked_blocked_plan_ids": revoked_blocked_ids,
            }
            core = {
                "config_hash": snap.config_hash,
                "vault_version": snap.version,
                "lexed": lexed.to_dict(),
                "acl_prune": acl_result.to_dict(),
                "revision_resolve": rev_result.to_dict(),
                "fusion": {"candidate_pool_size": 0, "hits": []},
                "grounding": {
                    "decision": decision,
                    "abstained": True,
                    "abstain_reason": reason,
                    "checklist_sentences": [],
                    "cited_clause_ids": [],
                    "cited_plan_ids": [],
                    "grounding_coverage": 0.0,
                },
            }
            return core, next_ctx, ledger_kwargs

        # Step 4: Hybrid BM25 + dense RRF fusion
        fuse_query = FuseQuerySpec(
            query_text=lexed.cleaned_text,
            search_terms=lexed.search_terms,
            target_bore=lexed.resolved_bore,
            target_section=lexed.resolved_section,
            target_hazard=lexed.resolved_hazard,
            target_fan_ids=lexed.resolved_fan_ids,
            target_cross_passages=lexed.resolved_cross_passages,
            top_k=top_k,
        )
        fuse_result = self.fuser.fuse(fuse_query, eligible_clauses)

        # Step 5: Sentence-level grounding check + Helmholtz OOD gate
        evidence_items = [
            GroundingEvidenceItem(
                clause_id=hit.clause_id,
                plan_id=hit.plan_id,
                edition_version=hit.edition_version,
                section_id=hit.section_id,
                bore=hit.bore,
                action_text=hit.action_text,
                fan_ids=hit.fan_ids,
                wind_speed_mps=hit.wind_speed_mps,
                direction=hit.direction,
                damper_state=hit.damper_state,
                bm25_raw=hit.bm25_raw,
                dense_raw=hit.dense_raw,
                rrf_score=hit.rrf_score,
                matched_terms=hit.matched_terms,
            )
            for hit in fuse_result.hits
        ]
        grounding_report = self.ground_checker.verify(
            query_text=lexed.cleaned_text,
            evidence_items=evidence_items,
            candidate_draft=candidate_draft,
        )

        ledger_kwargs = {
            "decision": grounding_report.decision,
            "abstained": grounding_report.abstained,
            "abstain_reason": grounding_report.abstain_reason,
            "cited_plan_ids": grounding_report.cited_plan_ids,
            "cited_clause_ids": grounding_report.cited_clause_ids,
            "acl_denied_plan_ids": acl_denied_ids,
            "revoked_blocked_plan_ids": revoked_blocked_ids,
        }
        core = {
            "config_hash": snap.config_hash,
            "vault_version": snap.version,
            "lexed": lexed.to_dict(),
            "acl_prune": acl_result.to_dict(),
            "revision_resolve": rev_result.to_dict(),
            "fusion": fuse_result.to_dict(),
            "grounding": grounding_report.to_dict(),
        }
        return core, next_ctx, ledger_kwargs

    def ask_conversation(
        self,
        *,
        turns: Sequence[str],
        operator: OperatorAclContext,
        as_of_utc: str = "2026-06-15T06:30:00Z",
        top_k: int = 4,
    ) -> Dict[str, object]:
        ctx = DialogContext()
        turn_results: List[Dict[str, object]] = []
        for idx, utterance in enumerate(turns):
            res, ctx = self.ask_turn(
                query=utterance,
                operator=operator,
                as_of_utc=as_of_utc,
                context=ctx,
                turn_index=idx,
                top_k=top_k,
            )
            turn_results.append(res)
        return {
            "operator_id": operator.operator_id,
            "shift_role": operator.shift_role,
            "turn_count": len(turn_results),
            "final_context": ctx.to_dict(),
            "turns": turn_results,
            "ledger_verification": self.cite_ledger.verify_chain().to_dict(),
        }

    def transition_edition(self, request: EditionTransitionRequest) -> EditionTransitionResult:
        return self.vault.transition(request)

    def run_eval(
        self,
        cases_payload: Optional[Sequence[Mapping[str, object]]] = None,
        k: int = 5,
    ) -> EvalSummaryReport:
        if cases_payload is None:
            _, _, eval_path = default_sample_paths()
            cases_payload = _load_json(eval_path)
        cases = [EvalQueryCase.from_dict(item) for item in cases_payload]
        return self.evaluator.evaluate(cases, k=k)

    @staticmethod
    def _operator_from_mapping(raw: Optional[Mapping[str, object]], query_id: str) -> OperatorAclContext:
        if raw is None:
            raise ValueError(f"Sample {query_id} requires a retrieval.operator mapping for re-run.")
        return OperatorAclContext(
            operator_id=str(raw.get("operator_id", "eval_operator")),
            shift_role=str(raw.get("shift_role", "duty_monitor")),
            clearance_level=int(raw.get("clearance_level", 1)),
            allowed_bores=tuple(str(x) for x in raw.get("allowed_bores", ())),
            allowed_sections=tuple(str(x) for x in raw.get("allowed_sections", ())),
            allowed_cross_passages=tuple(str(x) for x in raw.get("allowed_cross_passages", ())),
        )

    def _pool_map(
        self,
        *,
        editions: Sequence[Mapping[str, object]],
        acl_policy: Mapping[str, object],
        operator: OperatorAclContext,
        as_of_utc: str,
    ) -> Dict[str, str]:
        """Replay ACL pruning + revision filtering on a corpus snapshot.

        Returns {clause_id: content_fingerprint} for the sample's retrieval candidate pool.
        Temporary services are used so the online services' caches stay untouched.
        """
        pruner = SectionAclPrunerService(policy=AclPolicyConfig.from_dict(acl_policy))
        resolver = SmokeRevResolverService()
        descriptors = [
            PlanAclDescriptor(
                plan_id=str(ed["plan_id"]),
                section_id=str(ed.get("section_id", "")),
                bore=str(ed.get("bore", "")),
                cross_passages=tuple(str(x) for x in ed.get("cross_passages", ())),
                required_clearance=int(ed.get("required_clearance", 1)),
                allowed_roles=tuple(str(x) for x in ed.get("allowed_roles", ())),
                tags=tuple(str(x) for x in ed.get("tags", ())),
            )
            for ed in editions
        ]
        acl_result = pruner.prune(operator=operator, plans=descriptors, config_hash="eval-pool-probe")
        authorized = set(acl_result.authorized_plan_ids)
        nodes = [
            RevisionEditionNode(
                plan_id=str(ed["plan_id"]),
                edition_version=int(ed.get("edition_version", 1)),
                status=str(ed.get("status", "active")),
                section_id=str(ed.get("section_id", "")),
                bore=str(ed.get("bore", "")),
                hazard_mode=str(ed.get("hazard_mode", "")),
                effective_start_utc=str(ed["effective_start_utc"]),
                effective_end_utc=str(ed["effective_end_utc"]),
                supersedes_plan_id=ed.get("supersedes_plan_id"),
                superseded_by=ed.get("superseded_by"),
            )
            for ed in editions
            if str(ed["plan_id"]) in authorized
        ]
        rev_result = resolver.resolve(editions=nodes, as_of_utc=as_of_utc, config_hash="eval-pool-probe")
        valid = set(rev_result.valid_plan_ids)
        pool: Dict[str, str] = {}
        for ed in editions:
            if str(ed["plan_id"]) not in valid:
                continue
            for clause in ed.get("clauses", ()) or ():
                pool[str(clause["clause_id"])] = clause_content_fingerprint(ed, clause)
        return pool

    def _sample_pool_changed(
        self,
        sample: RevisionEvalCase,
        baseline_corpus: Mapping[str, object],
        snap_new: WalStoreSnapshot,
    ) -> Optional[bool]:
        hint = sample.retrieval
        if hint is None or hint.operator is None:
            return None
        operator = self._operator_from_mapping(hint.operator, sample.case.query_id)
        old_pool = self._pool_map(
            editions=baseline_corpus["editions"],  # type: ignore[index]
            acl_policy=baseline_corpus["acl_policy"],  # type: ignore[index]
            operator=operator,
            as_of_utc=hint.as_of_utc,
        )
        new_pool = self._pool_map(
            editions=snap_new.editions,
            acl_policy=snap_new.acl_policy,
            operator=operator,
            as_of_utc=hint.as_of_utc,
        )
        return old_pool != new_pool

    def _sample_rerunnable(
        self,
        sample: RevisionEvalCase,
        default_operator: Optional[Mapping[str, object]],
    ) -> bool:
        hint = sample.retrieval
        return bool(
            hint is not None
            and hint.query_text.strip()
            and (hint.operator is not None or default_operator is not None)
        )

    def rerun_case_for_eval(
        self,
        sample: RevisionEvalCase,
        *,
        snap: WalStoreSnapshot,
        k: int,
        default_operator: Optional[Mapping[str, object]] = None,
    ) -> EvalQueryCase:
        """Re-run one cohort sample's retrieval against a pinned snapshot and rebuild its case."""
        hint = sample.retrieval
        if hint is None or not hint.query_text.strip():
            raise ValueError(f"Sample {sample.case.query_id} carries no retrieval query_text for re-run.")
        operator = self._operator_from_mapping(hint.operator or default_operator, sample.case.query_id)
        core, _next_ctx, ledger_kwargs = self._run_retrieval_pipeline(
            query=hint.query_text,
            operator=operator,
            as_of_utc=hint.as_of_utc,
            context=DialogContext(),
            turn_index=0,
            top_k=hint.top_k or k,
            candidate_draft=None,
            snap=snap,
        )
        grounding = core["grounding"]  # type: ignore[assignment]
        predicted = tuple(str(hit["clause_id"]) for hit in core["fusion"]["hits"])  # type: ignore[index]
        grounded_n = len(grounding.get("checklist_sentences", ()))
        total_n = grounded_n + len(grounding.get("rejected_sentences", ()))
        cited_plans = set(ledger_kwargs.get("cited_plan_ids", ()) or ())
        revoked_cited = len(cited_plans & set(ledger_kwargs.get("revoked_blocked_plan_ids", ()) or ()))
        acl_cited = len(cited_plans & set(ledger_kwargs.get("acl_denied_plan_ids", ()) or ()))
        return EvalQueryCase(
            query_id=sample.case.query_id,
            relevant_clause_ids=sample.case.relevant_clause_ids,
            predicted_clause_ids=predicted,
            grounded_sentences=grounded_n,
            total_sentences=total_n,
            revoked_cited=revoked_cited,
            acl_denied_cited=acl_cited,
        )

    @staticmethod
    def _normalize_baseline_bundle(bundle: Mapping[str, object]) -> Dict[str, object]:
        for key in ("config_hash", "vault_version", "corpus_snapshot", "report"):
            if key not in bundle:
                raise ValueError(f"baseline_bundle is missing required key '{key}'.")
        corpus = bundle["corpus_snapshot"]
        if not isinstance(corpus, Mapping) or "editions" not in corpus or "acl_policy" not in corpus:
            raise ValueError("baseline_bundle.corpus_snapshot must contain editions and acl_policy.")
        report = bundle["report"]
        if not isinstance(report, Mapping) or "cases" not in report or "summary" not in report:
            raise ValueError("baseline_bundle.report must contain cases and summary.")
        return {
            "config_hash": str(bundle["config_hash"]),
            "vault_version": int(bundle["vault_version"]),
            "k": bundle.get("k"),
            "corpus_snapshot": corpus,
            "report": report,
        }

    def _load_registry_baseline(self, cohort_fingerprint: str, current_config_hash: str) -> Optional[Dict[str, object]]:
        # Only a report from a *different* regulation version qualifies as a before/after
        # baseline; this also makes a lost-receipt retry reproduce the identical batch_id.
        row = self.wal_store.latest_eval_report_for_cohort(cohort_fingerprint, exclude_config_hash=current_config_hash)
        if row is None:
            return None
        corpus = self.wal_store.get_corpus_snapshot(str(row["config_hash"]))
        report = row["report"]
        if corpus is None or not isinstance(report, Mapping):
            return None
        if "cases" not in report or "summary" not in report:
            return None
        return {
            "config_hash": str(row["config_hash"]),
            "vault_version": int(row["vault_version"]),
            "k": row.get("k"),
            "corpus_snapshot": corpus,
            "report": report,
        }

    def _finalize_registration(
        self,
        *,
        register: bool,
        on_before_register: Optional[Callable[["TunnelVentPipeline"], None]],
        batch_id: str,
        snap_new: WalStoreSnapshot,
        cohort_fingerprint: str,
        k: int,
        report_kind: str,
        status_code: str,
        report_payload: Mapping[str, object],
    ) -> Dict[str, object]:
        if not register:
            return {
                "outcome": "SKIPPED",
                "batch_id": batch_id,
                "receipt_id": None,
                "registered_at": None,
                "already_registered": False,
            }
        if on_before_register is not None:
            on_before_register(self)
        registration = self.wal_store.register_eval_report(
            batch_id=batch_id,
            expected_vault_version=snap_new.version,
            cohort_fingerprint=cohort_fingerprint,
            k=k,
            config_hash=snap_new.config_hash,
            report_kind=report_kind,
            status_code=status_code,
            report_json=json.dumps(report_payload, ensure_ascii=False, sort_keys=True),
            corpus_snapshot_json=json.dumps(
                {"editions": snap_new.editions, "acl_policy": snap_new.acl_policy},
                ensure_ascii=False,
                sort_keys=True,
            ),
        )
        result = registration.to_dict()
        result["already_registered"] = registration.outcome == "ALREADY_REGISTERED"
        return result

    @staticmethod
    def _version_consistency_block(
        snap_new: WalStoreSnapshot,
        registration: Mapping[str, object],
    ) -> Dict[str, object]:
        return {
            "pinned_vault_version": snap_new.version,
            "pinned_config_hash": snap_new.config_hash,
            "recomputed_samples_scored_from_pinned_snapshot": True,
            "reuse_rule": "仅当样本在其 operator/as_of 下的候选池于新旧版本间逐条款一致时才沿用旧成绩",
            "exclusion_rule": "受影响样本的旧成绩一律不计入新汇总",
            "single_version_guarantee": "汇总分与逐题依据均出自 pinned_config_hash 对应规程版本；检出并发发版时报告不予登记",
            "concurrent_transition_detected": registration.get("outcome") == "VERSION_SKEW",
        }

    def run_revision_eval(
        self,
        *,
        cases_payload: Optional[Sequence[Mapping[str, object]]] = None,
        k: int = 5,
        batch_id: Optional[str] = None,
        baseline_bundle: Optional[Mapping[str, object]] = None,
        default_operator: Optional[Mapping[str, object]] = None,
        register: bool = True,
        on_before_register: Optional[Callable[["TunnelVentPipeline"], None]] = None,
    ) -> RevisionComparisonReport:
        """Run an incremental before/after regulation-revision comparison evaluation.

        Scores are reused only for samples whose retrieval candidate pool is provably
        identical across the revision; affected samples are recomputed against the pinned
        snapshot, and stale samples that can be neither reused nor recomputed are excluded
        from the new summary (their old scores never count). Registration is idempotent
        per batch_id and guarded against concurrent edition transitions.
        """
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if cases_payload is None:
            cases_payload = _load_json(default_revision_cohort_path())
        samples = [RevisionEvalCase.from_dict(item) for item in cases_payload]
        cohort_fp = compute_cohort_fingerprint(samples)

        snap_new = self.wal_store.load_snapshot()
        baseline = (
            self._normalize_baseline_bundle(baseline_bundle)
            if baseline_bundle is not None
            else self._load_registry_baseline(cohort_fp, snap_new.config_hash)
        )

        if baseline is None:
            return self._establish_baseline(
                samples=samples,
                cohort_fp=cohort_fp,
                k=k,
                snap_new=snap_new,
                batch_id=batch_id,
                register=register,
                on_before_register=on_before_register,
            )

        new_index = build_clause_index(snap_new.editions)
        old_index = build_clause_index(baseline["corpus_snapshot"]["editions"])  # type: ignore[index]
        diff = diff_clause_indexes(old_index, new_index)

        baseline_report: Mapping[str, object] = baseline["report"]  # type: ignore[assignment]
        baseline_cases = {str(c["query_id"]): c for c in baseline_report.get("cases", [])}  # type: ignore[union-attr]
        baseline_outcomes = {
            str(q["query_id"]): q
            for q in baseline_report.get("summary", {}).get("per_query", [])  # type: ignore[union-attr]
        }

        effective_batch_id = batch_id or default_batch_id(cohort_fp, k, snap_new.config_hash, baseline["config_hash"])  # type: ignore[arg-type]
        planner = RevisionEvalPlanner()

        after_cases: List[EvalQueryCase] = []
        pending: List[Tuple[RevisionEvalCase, DispositionDecision]] = []
        for sample in samples:
            stored_case = baseline_cases.get(sample.case.query_id)
            intact = stored_case is not None and _case_dict_matches(stored_case, sample.case)
            pool_changed = self._sample_pool_changed(sample, baseline["corpus_snapshot"], snap_new)  # type: ignore[arg-type]
            rerunnable = self._sample_rerunnable(sample, default_operator)
            decision = planner.plan(sample, diff, tuple(new_index), pool_changed, intact, rerunnable)
            pending.append((sample, decision))
            if decision.action == "REUSED":
                # The stored baseline case is re-scored verbatim; its old outcome carries over.
                after_cases.append(EvalQueryCase.from_dict(stored_case))
            elif decision.action == "RECOMPUTED":
                after_cases.append(
                    self.rerun_case_for_eval(sample, snap=snap_new, k=k, default_operator=default_operator)
                )
            # EXCLUDED_STALE: old score is dropped and never enters the new summary.

        after_summary = self.evaluator.evaluate(after_cases, k=k)
        after_outcomes = {o.query_id: o.to_dict() for o in after_summary.per_query}

        dispositions: List[SampleDisposition] = []
        reused = recomputed = excluded = 0
        for sample, decision in pending:
            qid = sample.case.query_id
            if decision.action == "REUSED":
                reused += 1
                included = True
            elif decision.action == "RECOMPUTED":
                recomputed += 1
                included = True
            else:
                excluded += 1
                included = False
            dispositions.append(
                SampleDisposition(
                    query_id=qid,
                    action=decision.action,
                    reason_code=decision.reason_code,
                    reason_detail=decision.reason_detail,
                    included_in_current_summary=included,
                    old_outcome=baseline_outcomes.get(qid),
                    new_outcome=after_outcomes.get(qid),
                )
            )

        counts = {
            "total_samples": len(samples),
            "reused": reused,
            "recomputed": recomputed,
            "excluded_stale": excluded,
        }
        status_code = "OK" if excluded == 0 else "OK_WITH_EXCLUSIONS"

        report_payload: Dict[str, object] = {
            "report_kind": "REVISION_COMPARISON",
            "batch_id": effective_batch_id,
            "k": k,
            "cohort_fingerprint": cohort_fp,
            "config_hash": snap_new.config_hash,
            "vault_version": snap_new.version,
            "baseline": {
                "config_hash": baseline["config_hash"],
                "vault_version": baseline["vault_version"],
            },
            "corpus_diff": diff.to_dict(),
            "cases": [c.to_dict() for c in after_cases],
            "summary": after_summary.to_dict(),
            "dispositions": [d.to_dict() for d in dispositions],
            "counts": counts,
        }
        registration = self._finalize_registration(
            register=register,
            on_before_register=on_before_register,
            batch_id=effective_batch_id,
            snap_new=snap_new,
            cohort_fingerprint=cohort_fp,
            k=k,
            report_kind="REVISION_COMPARISON",
            status_code=status_code,
            report_payload=report_payload,
        )
        if registration["outcome"] == "VERSION_SKEW":
            status_code = "VERSION_SKEW"

        return RevisionComparisonReport(
            status_code=status_code,
            batch_id=effective_batch_id,
            k=k,
            cohort_fingerprint=cohort_fp,
            baseline={
                "config_hash": baseline["config_hash"],
                "vault_version": baseline["vault_version"],
                "k": baseline.get("k"),
                "summary": baseline_report.get("summary"),
            },
            current={
                "config_hash": snap_new.config_hash,
                "vault_version": snap_new.version,
                "k": k,
                "summary": after_summary.to_dict(),
                "scored_cases": len(after_cases),
            },
            corpus_diff=diff.to_dict(),
            dispositions=tuple(dispositions),
            counts=counts,
            version_consistency=self._version_consistency_block(snap_new, registration),
            registration=registration,
            notes=REVISION_REPORT_NOTES,
        )

    def _establish_baseline(
        self,
        *,
        samples: Sequence[RevisionEvalCase],
        cohort_fp: str,
        k: int,
        snap_new: WalStoreSnapshot,
        batch_id: Optional[str],
        register: bool,
        on_before_register: Optional[Callable[["TunnelVentPipeline"], None]],
    ) -> RevisionComparisonReport:
        """First evaluation of a cohort: score submitted predictions and register as the baseline."""
        summary = self.evaluator.evaluate([s.case for s in samples], k=k)
        effective_batch_id = batch_id or default_batch_id(cohort_fp, k, snap_new.config_hash, None)
        outcomes_by_id = {o.query_id: o.to_dict() for o in summary.per_query}
        dispositions = tuple(
            SampleDisposition(
                query_id=s.case.query_id,
                action="SCORED_FRESH",
                reason_code="NO_BASELINE_AVAILABLE",
                reason_detail="未找到可对比的历史基线，本次成绩登记为基线，供后续规程修订对比。",
                included_in_current_summary=True,
                old_outcome=None,
                new_outcome=outcomes_by_id.get(s.case.query_id),
            )
            for s in samples
        )
        report_payload: Dict[str, object] = {
            "report_kind": "BASELINE",
            "batch_id": effective_batch_id,
            "k": k,
            "cohort_fingerprint": cohort_fp,
            "config_hash": snap_new.config_hash,
            "vault_version": snap_new.version,
            "cases": [s.case.to_dict() for s in samples],
            "summary": summary.to_dict(),
        }
        status_code = "BASELINE_ESTABLISHED"
        registration = self._finalize_registration(
            register=register,
            on_before_register=on_before_register,
            batch_id=effective_batch_id,
            snap_new=snap_new,
            cohort_fingerprint=cohort_fp,
            k=k,
            report_kind="BASELINE",
            status_code=status_code,
            report_payload=report_payload,
        )
        if registration["outcome"] == "VERSION_SKEW":
            status_code = "VERSION_SKEW"
        return RevisionComparisonReport(
            status_code=status_code,
            batch_id=effective_batch_id,
            k=k,
            cohort_fingerprint=cohort_fp,
            baseline=None,
            current={
                "config_hash": snap_new.config_hash,
                "vault_version": snap_new.version,
                "k": k,
                "summary": summary.to_dict(),
                "scored_cases": len(samples),
            },
            corpus_diff=None,
            dispositions=dispositions,
            counts={
                "total_samples": len(samples),
                "reused": 0,
                "recomputed": 0,
                "excluded_stale": 0,
                "scored_fresh": len(samples),
            },
            version_consistency=self._version_consistency_block(snap_new, registration),
            registration=registration,
            notes=REVISION_REPORT_NOTES,
        )

    def export_ledger(self, export_path: str | os.PathLike[str]) -> LedgerExportReceipt:
        return self.cite_ledger.export_json_atomic(export_path)

    def run_demo(self) -> Dict[str, object]:
        turns_path, _, _ = default_sample_paths()
        scenarios = _load_json(turns_path)
        primary = scenarios[0]
        op = OperatorAclContext(
            operator_id=str(primary["operator_id"]),
            shift_role=str(primary["shift_role"]),
            clearance_level=int(primary["clearance_level"]),
            allowed_bores=tuple(primary["allowed_bores"]),
            allowed_sections=tuple(primary["allowed_sections"]),
            allowed_cross_passages=tuple(primary["allowed_cross_passages"]),
        )
        conv = self.ask_conversation(
            turns=primary["turns"],
            operator=op,
            as_of_utc=str(primary["as_of_utc"]),
        )
        eval_report = self.run_eval()
        return {
            "mode": "demo",
            "scenario_id": primary["scenario_id"],
            "vault_inventory": self.vault.inventory().to_dict(),
            "conversation": conv,
            "offline_eval": eval_report.to_dict(),
        }

    def run_degraded_scenarios(self) -> Dict[str, object]:
        turns_path, chains_path, _ = default_sample_paths()
        scenarios = _load_json(turns_path)
        chains = _load_json(chains_path)

        # 1. ACL restricted request
        acl_scn = scenarios[1]
        op_restricted = OperatorAclContext(
            operator_id=str(acl_scn["operator_id"]),
            shift_role=str(acl_scn["shift_role"]),
            clearance_level=int(acl_scn["clearance_level"]),
            allowed_bores=tuple(acl_scn["allowed_bores"]),
            allowed_sections=tuple(acl_scn["allowed_sections"]),
            allowed_cross_passages=tuple(acl_scn["allowed_cross_passages"]),
        )
        acl_outcome, _ = self.ask_turn(
            query=str(acl_scn["turns"][0]),
            operator=op_restricted,
            as_of_utc=str(acl_scn["as_of_utc"]),
        )

        # 2. OOD query abstention
        ood_scn = scenarios[2]
        op_chief = OperatorAclContext(
            operator_id=str(ood_scn["operator_id"]),
            shift_role=str(ood_scn["shift_role"]),
            clearance_level=int(ood_scn["clearance_level"]),
            allowed_bores=tuple(ood_scn["allowed_bores"]),
            allowed_sections=tuple(ood_scn["allowed_sections"]),
            allowed_cross_passages=tuple(ood_scn["allowed_cross_passages"]),
        )
        ood_outcome, _ = self.ask_turn(
            query=str(ood_scn["turns"][0]),
            operator=op_chief,
            as_of_utc=str(ood_scn["as_of_utc"]),
        )

        # 3. Cyclic & overlapping revision chain resolution
        cycle_nodes = [
            RevisionEditionNode(
                plan_id=str(item["plan_id"]),
                edition_version=int(item["edition_version"]),
                status=str(item["status"]),
                section_id=str(item["section_id"]),
                bore=str(item["bore"]),
                hazard_mode=str(item["hazard_mode"]),
                effective_start_utc=str(item["effective_start_utc"]),
                effective_end_utc=str(item["effective_end_utc"]),
                supersedes_plan_id=item.get("supersedes_plan_id"),
            )
            for item in chains["editions"]
        ]
        rev_diag = self.rev_resolver.resolve(cycle_nodes, as_of_utc=str(chains["as_of_utc"]))

        # 4. All-negative evaluation bucket
        all_neg = self.evaluator.evaluate(
            [EvalQueryCase(query_id="NEG-OOD-1", relevant_clause_ids=(), predicted_clause_ids=())],
            k=5,
        )

        # 5. Blocker-file DB fallback probe
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "blocker_file"
            blocker.write_text("regular-file-blocker", encoding="utf-8")
            _, def_plans = default_config_paths()
            def_acl, _ = default_config_paths()
            fallback_store = VentWalStore(
                db_path=blocker / "nested.sqlite3",
                seed_editions=_load_json(def_plans).get("plans", []),
                seed_acl_policy=_load_json(def_acl),
            )
            fallback_info = {
                "degraded_fallback": fallback_store.degraded_fallback,
                "fallback_reason": fallback_store.fallback_reason,
                "effective_db_path": fallback_store.effective_db_path,
            }

        return {
            "mode": "degraded",
            "acl_restricted_outcome": acl_outcome,
            "ood_abstention_outcome": ood_outcome,
            "revision_cycle_and_overlap": rev_diag.to_dict(),
            "all_negative_eval": all_neg.to_dict(),
            "blocker_path_fallback": fallback_info,
        }

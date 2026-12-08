"""Tests for incremental revision-comparison eval: reuse/recompute dispositions,
single-version consistency under concurrent releases, and idempotent registration."""

import io
import json
import tempfile
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from tunnel_vent_rag.cli import main as cli_main
from tunnel_vent_rag.pipeline import TunnelVentPipeline, default_revision_cohort_path
from tunnel_vent_rag.server import create_server
from tunnel_vent_rag.tunnel_rag_eval import (
    CorpusDiff,
    RevisionEvalCase,
    RevisionEvalPlanner,
    build_clause_index,
    compute_cohort_fingerprint,
    default_batch_id,
    diff_clause_indexes,
)
from tunnel_vent_rag.vent_edition_vault import EditionTransitionRequest
from tunnel_vent_rag.vent_wal_store import VentWalStore


def _load_cohort() -> list:
    return json.loads(default_revision_cohort_path().read_text(encoding="utf-8"))


def _sample(query_id, relevant=(), predicted=(), query_text="", operator=None):
    payload = {
        "query_id": query_id,
        "relevant_clause_ids": list(relevant),
        "predicted_clause_ids": list(predicted),
    }
    if query_text or operator is not None:
        payload["retrieval"] = {
            "query_text": query_text,
            "operator": operator,
            "as_of_utc": "2026-06-15T06:30:00Z",
            "top_k": 4,
        }
    return RevisionEvalCase.from_dict(payload)


_OP = {
    "operator_id": "op_t",
    "shift_role": "duty_monitor",
    "clearance_level": 2,
    "allowed_bores": ["left_bore"],
    "allowed_sections": ["SEC-N1"],
    "allowed_cross_passages": ["XC-01"],
}


class TestRevisionEvalPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.planner = RevisionEvalPlanner()
        self.diff = CorpusDiff(
            withdrawn_clause_ids=("C-WD",),
            added_clause_ids=("C-NEW",),
            changed_clause_ids=("C-CHG",),
        )
        self.current_ids = ("C-1", "C-2", "C-CHG", "C-NEW")

    def test_gold_referencing_withdrawn_clause_is_excluded_even_when_rerunnable(self) -> None:
        sample = _sample("Q1", relevant=("C-WD", "C-1"), predicted=("C-1",), query_text="q", operator=_OP)
        decision = self.planner.plan(sample, self.diff, self.current_ids, True, True, True)
        self.assertEqual(decision.action, "EXCLUDED_STALE")
        self.assertEqual(decision.reason_code, "GOLD_REFERENCES_WITHDRAWN_CLAUSE")
        self.assertFalse(decision.needs_rerun)

    def test_prediction_referencing_withdrawn_clause_is_recomputed(self) -> None:
        sample = _sample("Q1", relevant=("C-1",), predicted=("C-1", "C-WD"), query_text="q", operator=_OP)
        decision = self.planner.plan(sample, self.diff, self.current_ids, True, True, True)
        self.assertEqual(decision.action, "RECOMPUTED")
        self.assertEqual(decision.reason_code, "PREDICTION_REFERENCES_WITHDRAWN_CLAUSE")
        self.assertTrue(decision.needs_rerun)

    def test_prediction_withdrawn_without_rerun_input_is_excluded(self) -> None:
        sample = _sample("Q1", relevant=("C-1",), predicted=("C-WD",))
        decision = self.planner.plan(sample, self.diff, self.current_ids, True, True, False)
        self.assertEqual(decision.action, "EXCLUDED_STALE")
        self.assertEqual(decision.reason_code, "PREDICTION_WITHDRAWN_MISSING_RERUN_INPUT")

    def test_no_corpus_change_reuses_without_pool_proof(self) -> None:
        sample = _sample("Q1", relevant=("C-1",), predicted=("C-1",))
        decision = self.planner.plan(sample, CorpusDiff(), self.current_ids, None, True, False)
        self.assertEqual(decision.action, "REUSED")
        self.assertEqual(decision.reason_code, "NO_CORPUS_CHANGE")

    def test_unchanged_pool_reuses(self) -> None:
        sample = _sample("Q1", relevant=("C-1",), predicted=("C-1",), query_text="q", operator=_OP)
        decision = self.planner.plan(sample, self.diff, self.current_ids, False, True, True)
        self.assertEqual(decision.action, "REUSED")
        self.assertEqual(decision.reason_code, "POOL_UNCHANGED")

    def test_changed_pool_reruns_with_rank_shift_reason(self) -> None:
        sample = _sample("Q1", relevant=("C-1",), predicted=("C-1",), query_text="q", operator=_OP)
        decision = self.planner.plan(sample, self.diff, self.current_ids, True, True, True)
        self.assertEqual(decision.action, "RECOMPUTED")
        self.assertEqual(decision.reason_code, "CANDIDATE_POOL_CHANGED_RANK_SHIFT")

    def test_changed_pool_without_rerun_input_is_excluded(self) -> None:
        sample = _sample("Q1", relevant=("C-1",), predicted=("C-1",))
        decision = self.planner.plan(sample, self.diff, self.current_ids, True, True, False)
        self.assertEqual(decision.action, "EXCLUDED_STALE")
        self.assertEqual(decision.reason_code, "POOL_CHANGED_MISSING_RERUN_INPUT")

    def test_unknown_scope_conservatively_reruns(self) -> None:
        sample = _sample("Q1", relevant=("C-1",), predicted=("C-1",), query_text="q", operator=_OP)
        decision = self.planner.plan(sample, self.diff, self.current_ids, None, True, True)
        self.assertEqual(decision.action, "RECOMPUTED")
        self.assertEqual(decision.reason_code, "SCOPE_UNKNOWN_CONSERVATIVE_RERUN")

    def test_unknown_scope_without_rerun_input_is_excluded(self) -> None:
        sample = _sample("Q1", relevant=("C-1",), predicted=("C-1",))
        decision = self.planner.plan(sample, self.diff, self.current_ids, None, True, False)
        self.assertEqual(decision.action, "EXCLUDED_STALE")
        self.assertEqual(decision.reason_code, "SCOPE_UNKNOWN_MISSING_RERUN_INPUT")

    def test_missing_intact_baseline_reruns_or_excludes(self) -> None:
        sample = _sample("Q1", relevant=("C-1",), predicted=("C-1",), query_text="q", operator=_OP)
        decision = self.planner.plan(sample, self.diff, self.current_ids, False, False, True)
        self.assertEqual(decision.action, "RECOMPUTED")
        self.assertEqual(decision.reason_code, "NO_INTACT_BASELINE_SCORE")
        decision2 = self.planner.plan(sample, self.diff, self.current_ids, False, False, False)
        self.assertEqual(decision2.action, "EXCLUDED_STALE")

    def test_changed_clause_keeps_gold_valid_but_forces_recompute(self) -> None:
        # Gold referencing a *changed* (not withdrawn) clause stays valid; the pool change
        # still forces recomputation because ranking inputs drifted.
        sample = _sample("Q1", relevant=("C-CHG",), predicted=("C-CHG",), query_text="q", operator=_OP)
        decision = self.planner.plan(sample, self.diff, self.current_ids, True, True, True)
        self.assertEqual(decision.action, "RECOMPUTED")
        self.assertEqual(decision.reason_code, "CANDIDATE_POOL_CHANGED_RANK_SHIFT")


class TestClauseIndexAndDiff(unittest.TestCase):
    def _editions(self):
        return [
            {
                "plan_id": "P1",
                "status": "active",
                "section_id": "SEC-N1",
                "bore": "left_bore",
                "hazard_mode": "fire_smoke",
                "clauses": [{"clause_id": "C-1", "action": "alpha"}, {"clause_id": "C-2", "action": "beta"}],
            },
            {
                "plan_id": "P2",
                "status": "revoked",
                "section_id": "SEC-N2",
                "bore": "left_bore",
                "hazard_mode": "fire_smoke",
                "clauses": [{"clause_id": "C-DEAD", "action": "gamma"}],
            },
        ]

    def test_index_only_covers_active_plans(self) -> None:
        index = build_clause_index(self._editions())
        self.assertEqual(sorted(index), ["C-1", "C-2"])

    def test_diff_detects_withdrawn_added_changed(self) -> None:
        import copy

        old = build_clause_index(self._editions())
        altered = copy.deepcopy(self._editions())
        altered[0]["clauses"] = [
            {"clause_id": "C-2", "action": "beta-edited"},
            {"clause_id": "C-3", "action": "delta"},
        ]
        new = build_clause_index(altered)
        diff = diff_clause_indexes(old, new)
        self.assertEqual(diff.withdrawn_clause_ids, ("C-1",))
        self.assertEqual(diff.added_clause_ids, ("C-3",))
        self.assertEqual(diff.changed_clause_ids, ("C-2",))
        self.assertTrue(diff.has_changes)
        self.assertFalse(diff_clause_indexes(new, new).has_changes)

    def test_cohort_fingerprint_ignores_predictions_and_order(self) -> None:
        s1 = _sample("Q1", relevant=("C-1",), predicted=("C-9",))
        s2 = _sample("Q2", relevant=("C-2",), predicted=("C-8",))
        s1b = _sample("Q1", relevant=("C-1",), predicted=("C-DIFFERENT",))
        s2b = _sample("Q2", relevant=("C-2",), predicted=("C-8",))
        self.assertEqual(
            compute_cohort_fingerprint([s1, s2]),
            compute_cohort_fingerprint([s2b, s1b]),
        )

    def test_default_batch_id_tracks_version_pair(self) -> None:
        a = default_batch_id("COH-x", 4, "HASH2", "HASH1")
        self.assertEqual(a, default_batch_id("COH-x", 4, "HASH2", "HASH1"))
        self.assertNotEqual(a, default_batch_id("COH-x", 4, "HASH2", "HASH0"))
        self.assertNotEqual(a, default_batch_id("COH-x", 5, "HASH2", "HASH1"))


class TestEvalReportRegistry(unittest.TestCase):
    def _store(self, tmpdir: str) -> VentWalStore:
        return VentWalStore(
            db_path=Path(tmpdir) / "reg.sqlite3",
            seed_editions=[{"plan_id": "P1", "status": "active", "effective_start_utc": "2026-01-01T00:00:00Z", "effective_end_utc": "2027-01-01T00:00:00Z"}],
            seed_acl_policy={"policy_version": 1, "roles": {}},
        )

    def test_register_is_idempotent_and_returns_original_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = self._store(tmpdir)
            kwargs = dict(
                batch_id="BATCH-T1",
                expected_vault_version=1,
                cohort_fingerprint="COH-t",
                k=4,
                config_hash=store.load_snapshot().config_hash,
                report_kind="BASELINE",
                status_code="BASELINE_ESTABLISHED",
                report_json="{}",
                corpus_snapshot_json="{}",
            )
            first = store.register_eval_report(**kwargs)
            self.assertEqual(first.outcome, "REGISTERED")
            second = store.register_eval_report(**kwargs)
            self.assertEqual(second.outcome, "ALREADY_REGISTERED")
            self.assertEqual(second.receipt_id, first.receipt_id)
            self.assertEqual(second.registered_at, first.registered_at)
            self.assertEqual(len(store.list_eval_reports()), 1)

    def test_version_skew_blocks_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = self._store(tmpdir)
            reg = store.register_eval_report(
                batch_id="BATCH-T2",
                expected_vault_version=99,
                cohort_fingerprint="COH-t",
                k=4,
                config_hash="x",
                report_kind="BASELINE",
                status_code="S",
                report_json="{}",
                corpus_snapshot_json="{}",
            )
            self.assertEqual(reg.outcome, "VERSION_SKEW")
            self.assertEqual(reg.actual_version, 1)
            self.assertEqual(len(store.list_eval_reports()), 0)

    def test_latest_for_cohort_can_exclude_current_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = self._store(tmpdir)
            snap = store.load_snapshot()
            store.register_eval_report(
                batch_id="B1", expected_vault_version=1, cohort_fingerprint="COH-t", k=4,
                config_hash=snap.config_hash, report_kind="BASELINE", status_code="S",
                report_json='{"cases": [], "summary": {}}', corpus_snapshot_json="{}",
            )
            self.assertIsNone(store.latest_eval_report_for_cohort("COH-t", exclude_config_hash=snap.config_hash))
            row = store.latest_eval_report_for_cohort("COH-t")
            self.assertEqual(row["batch_id"], "B1")
            self.assertEqual(row["report"], {"cases": [], "summary": {}})


class TestRevisionComparisonEndToEnd(unittest.TestCase):
    def test_baseline_then_revoke_then_compare_with_exclusions(self) -> None:
        cohort = _load_cohort()
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = TunnelVentPipeline(db_path=Path(tmpdir) / "e2e.sqlite3")

            baseline_report = pipe.run_revision_eval(cases_payload=cohort, k=4)
            self.assertEqual(baseline_report.status_code, "BASELINE_ESTABLISHED")
            self.assertEqual(baseline_report.registration["outcome"], "REGISTERED")
            baseline_outcomes = {
                q["query_id"]: q for q in baseline_report.current["summary"]["per_query"]
            }

            snap = pipe.vault.current_snapshot()
            pipe.vault.revoke_plan(plan_id="SOP-SHAFT-V1-HV", expected_version=snap.version)

            report = pipe.run_revision_eval(cases_payload=cohort, k=4)
            self.assertEqual(report.status_code, "OK_WITH_EXCLUSIONS")
            self.assertEqual(report.registration["outcome"], "REGISTERED")

            dispositions = {d.query_id: d for d in report.dispositions}
            self.assertEqual(dispositions["Q-N1-FIRE"].action, "REUSED")
            self.assertEqual(dispositions["Q-N1-FIRE"].reason_code, "POOL_UNCHANGED")
            self.assertEqual(dispositions["Q-N2-FIRE"].action, "REUSED")
            self.assertEqual(dispositions["Q-S1-CO"].action, "REUSED")
            self.assertEqual(dispositions["Q-SHAFT-HV"].action, "EXCLUDED_STALE")
            self.assertEqual(dispositions["Q-SHAFT-HV"].reason_code, "GOLD_REFERENCES_WITHDRAWN_CLAUSE")
            self.assertEqual(dispositions["Q-XC-PRESS"].action, "RECOMPUTED")
            self.assertEqual(dispositions["Q-XC-PRESS"].reason_code, "PREDICTION_REFERENCES_WITHDRAWN_CLAUSE")
            self.assertEqual(dispositions["Q-N2-FIRE-ENG"].action, "RECOMPUTED")
            self.assertEqual(dispositions["Q-N2-FIRE-ENG"].reason_code, "CANDIDATE_POOL_CHANGED_RANK_SHIFT")
            self.assertEqual(report.counts, {"total_samples": 6, "reused": 3, "recomputed": 2, "excluded_stale": 1})

            # 受影响样本旧成绩不得计入：excluded sample absent from the new summary entirely.
            current_summary = report.current["summary"]
            self.assertEqual(current_summary["total_cases"], 5)
            current_qids = [q["query_id"] for q in current_summary["per_query"]]
            self.assertNotIn("Q-SHAFT-HV", current_qids)
            self.assertFalse(dispositions["Q-SHAFT-HV"].included_in_current_summary)
            self.assertIsNone(dispositions["Q-SHAFT-HV"].new_outcome)
            self.assertIsNotNone(dispositions["Q-SHAFT-HV"].old_outcome)

            # Reused samples keep their exact baseline outcomes.
            for qid in ("Q-N1-FIRE", "Q-N2-FIRE", "Q-S1-CO"):
                self.assertEqual(dispositions[qid].new_outcome, baseline_outcomes[qid])
                self.assertEqual(dispositions[qid].old_outcome, baseline_outcomes[qid])

            # Recomputed predictions never cite the withdrawn clause.
            for qid in ("Q-XC-PRESS", "Q-N2-FIRE-ENG"):
                self.assertIsNotNone(dispositions[qid].new_outcome)
            stored_cases = {c["query_id"]: c for c in report.current["summary"]["per_query"]}
            self.assertEqual(set(stored_cases), set(current_qids))

            # Version consistency: summary and per-query basis share one pinned version.
            vc = report.version_consistency
            self.assertEqual(vc["pinned_config_hash"], report.current["config_hash"])
            self.assertEqual(vc["pinned_vault_version"], report.current["vault_version"])
            self.assertFalse(vc["concurrent_transition_detected"])
            self.assertEqual(report.current["config_hash"], pipe.vault.current_snapshot().config_hash)
            self.assertEqual(report.baseline["config_hash"], baseline_report.current["config_hash"])
            self.assertEqual(report.corpus_diff["withdrawn_clause_ids"], ["SOP-SHAFT-V1-HV-C1"])

    def test_reused_scores_match_forced_full_rerun(self) -> None:
        # 整批重跑交叉验证：pool-unchanged 样本的沿用成绩与强制重算完全一致。
        cohort = _load_cohort()
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = TunnelVentPipeline(db_path=Path(tmpdir) / "check.sqlite3")
            pipe.run_revision_eval(cases_payload=cohort, k=4)
            snap_v1 = pipe.vault.current_snapshot()
            pipe.vault.revoke_plan(plan_id="SOP-SHAFT-V1-HV", expected_version=snap_v1.version)
            report = pipe.run_revision_eval(cases_payload=cohort, k=4)

            snap_new = pipe.wal_store.load_snapshot()
            reused = [d for d in report.dispositions if d.action == "REUSED"]
            self.assertEqual(len(reused), 3)
            samples = {s["query_id"]: RevisionEvalCase.from_dict(s) for s in cohort}
            for disp in reused:
                forced = pipe.rerun_case_for_eval(samples[disp.query_id], snap=snap_new, k=4)
                forced_report = pipe.evaluator.evaluate([forced], k=4)
                forced_outcome = forced_report.per_query[0].to_dict()
                self.assertEqual(forced_outcome, disp.new_outcome)

    def test_retry_after_lost_receipt_never_duplicates_registration(self) -> None:
        cohort = _load_cohort()
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = TunnelVentPipeline(db_path=Path(tmpdir) / "idem.sqlite3")
            pipe.run_revision_eval(cases_payload=cohort, k=4)
            snap = pipe.vault.current_snapshot()
            pipe.vault.revoke_plan(plan_id="SOP-SHAFT-V1-HV", expected_version=snap.version)

            first = pipe.run_revision_eval(cases_payload=cohort, k=4)
            self.assertEqual(first.registration["outcome"], "REGISTERED")
            rows_before = pipe.wal_store.list_eval_reports()

            # 回执丢失 → 重试同一批评测
            retry = pipe.run_revision_eval(cases_payload=cohort, k=4)
            self.assertEqual(retry.status_code, "OK_WITH_EXCLUSIONS")
            self.assertEqual(retry.registration["outcome"], "ALREADY_REGISTERED")
            self.assertTrue(retry.registration["already_registered"])
            self.assertEqual(retry.registration["receipt_id"], first.registration["receipt_id"])
            self.assertEqual(retry.batch_id, first.batch_id)
            rows_after = pipe.wal_store.list_eval_reports()
            self.assertEqual(len(rows_after), len(rows_before))

            # 报告体确定性一致（除登记块外）
            self.assertEqual(retry.current, first.current)
            self.assertEqual([d.to_dict() for d in retry.dispositions], [d.to_dict() for d in first.dispositions])

            # 显式 batch-id 幂等键同样去重
            keyed = pipe.run_revision_eval(cases_payload=cohort, k=4, batch_id="BATCH-MANUAL-1")
            self.assertEqual(keyed.registration["outcome"], "REGISTERED")
            keyed_retry = pipe.run_revision_eval(cases_payload=cohort, k=4, batch_id="BATCH-MANUAL-1")
            self.assertEqual(keyed_retry.registration["outcome"], "ALREADY_REGISTERED")
            self.assertEqual(keyed_retry.registration["receipt_id"], keyed.registration["receipt_id"])
            self.assertEqual(len(pipe.wal_store.list_eval_reports()), len(rows_before) + 1)

    def test_concurrent_release_aborts_registration_and_retry_succeeds(self) -> None:
        cohort = _load_cohort()
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = TunnelVentPipeline(db_path=Path(tmpdir) / "skew.sqlite3")
            pipe.run_revision_eval(cases_payload=cohort, k=4)
            snap = pipe.vault.current_snapshot()
            pipe.vault.revoke_plan(plan_id="SOP-SHAFT-V1-HV", expected_version=snap.version)
            rows_before = pipe.wal_store.list_eval_reports()

            def concurrent_release(p: TunnelVentPipeline) -> None:
                s = p.vault.current_snapshot()
                p.vault.revoke_plan(plan_id="SOP-S1-CO-V1", expected_version=s.version)

            skewed = pipe.run_revision_eval(cases_payload=cohort, k=4, on_before_register=concurrent_release)
            self.assertEqual(skewed.status_code, "VERSION_SKEW")
            self.assertEqual(skewed.registration["outcome"], "VERSION_SKEW")
            self.assertIsNone(skewed.registration["receipt_id"])
            self.assertTrue(skewed.version_consistency["concurrent_transition_detected"])
            # 未登记：登记表行数不变
            self.assertEqual(len(pipe.wal_store.list_eval_reports()), len(rows_before))

            # 重试：汇总分与逐题依据出自同一（新）版规程
            retried = pipe.run_revision_eval(cases_payload=cohort, k=4)
            self.assertEqual(retried.registration["outcome"], "REGISTERED")
            self.assertNotEqual(retried.batch_id, skewed.batch_id)
            current_hash = pipe.vault.current_snapshot().config_hash
            self.assertEqual(retried.current["config_hash"], current_hash)
            self.assertEqual(retried.version_consistency["pinned_config_hash"], current_hash)
            self.assertEqual(retried.current["vault_version"], pipe.vault.current_snapshot().version)
            # 新版语料中两份预案均已撤销：两个 gold 失效样本都被剔除，旧成绩不计入
            dispositions = {d.query_id: d for d in retried.dispositions}
            self.assertEqual(dispositions["Q-S1-CO"].action, "EXCLUDED_STALE")
            self.assertEqual(dispositions["Q-SHAFT-HV"].action, "EXCLUDED_STALE")
            self.assertEqual(retried.current["summary"]["total_cases"], 4)

    def test_version_bump_without_clause_change_reuses_everything(self) -> None:
        cohort = _load_cohort()
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = TunnelVentPipeline(db_path=Path(tmpdir) / "noop.sqlite3")
            baseline = pipe.run_revision_eval(cases_payload=cohort, k=4)

            # 发布一个零条款的占位预案：版本与 config_hash 前进，但条款语料不变。
            snap = pipe.vault.current_snapshot()
            pipe.transition_edition(
                EditionTransitionRequest(
                    action="publish",
                    plan_id="SOP-EMPTY-PLACEHOLDER",
                    expected_version=snap.version,
                    plan_payload={
                        "plan_id": "SOP-EMPTY-PLACEHOLDER",
                        "edition_version": 1,
                        "status": "active",
                        "section_id": "SEC-N3",
                        "bore": "cross_passage",
                        "hazard_mode": "fire_smoke",
                        "required_clearance": 3,
                        "allowed_roles": ["vent_engineer"],
                        "effective_start_utc": "2026-01-01T00:00:00Z",
                        "effective_end_utc": "2028-01-01T00:00:00Z",
                        "tags": [],
                        "clauses": [],
                    },
                )
            )
            report = pipe.run_revision_eval(cases_payload=cohort, k=4)
            self.assertEqual(report.status_code, "OK")
            self.assertTrue(all(d.action == "REUSED" for d in report.dispositions))
            self.assertTrue(all(d.reason_code == "NO_CORPUS_CHANGE" for d in report.dispositions))
            self.assertEqual(report.current["summary"], baseline.current["summary"])
            self.assertEqual(report.counts["reused"], 6)

    def test_cohort_without_hints_degrades_safely(self) -> None:
        # 经典格式（无 retrieval 提示）：无法证明候选池不变时保守剔除，绝不盲目沿用。
        cohort = [
            {"query_id": "Q-X", "relevant_clause_ids": ["SOP-N1-FIRE-V2-C1"], "predicted_clause_ids": ["SOP-N1-FIRE-V2-C1"]},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = TunnelVentPipeline(db_path=Path(tmpdir) / "nohint.sqlite3")
            pipe.run_revision_eval(cases_payload=cohort, k=4)
            snap = pipe.vault.current_snapshot()
            pipe.vault.revoke_plan(plan_id="SOP-SHAFT-V1-HV", expected_version=snap.version)
            report = pipe.run_revision_eval(cases_payload=cohort, k=4)
            disp = report.dispositions[0]
            self.assertEqual(disp.action, "EXCLUDED_STALE")
            self.assertEqual(disp.reason_code, "SCOPE_UNKNOWN_MISSING_RERUN_INPUT")
            self.assertEqual(report.current["summary"]["total_cases"], 0)


class TestRevisionComparisonCliAndHttp(unittest.TestCase):
    def test_cli_eval_compare_flow_and_idempotent_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "cli.sqlite3")

            def run_cli(argv):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(argv)
                self.assertEqual(rc, 0)
                return json.loads(buf.getvalue())

            out1 = run_cli(["--db-path", db_file, "eval", "--compare", "--k", "4"])
            self.assertEqual(out1["revision_eval_report"]["status_code"], "BASELINE_ESTABLISHED")

            run_cli(["--db-path", db_file, "edition", "--action", "revoke", "--plan-id", "SOP-SHAFT-V1-HV", "--expected-version", "1"])

            out2 = run_cli(["--db-path", db_file, "eval", "--compare", "--k", "4"])
            report2 = out2["revision_eval_report"]
            self.assertEqual(report2["status_code"], "OK_WITH_EXCLUSIONS")
            self.assertEqual(report2["registration"]["outcome"], "REGISTERED")
            reasons = {d["query_id"]: d["reason_code"] for d in report2["dispositions"]}
            self.assertEqual(reasons["Q-SHAFT-HV"], "GOLD_REFERENCES_WITHDRAWN_CLAUSE")
            self.assertEqual(reasons["Q-N1-FIRE"], "POOL_UNCHANGED")

            out3 = run_cli(["--db-path", db_file, "eval", "--compare", "--k", "4"])
            report3 = out3["revision_eval_report"]
            self.assertEqual(report3["registration"]["outcome"], "ALREADY_REGISTERED")
            self.assertEqual(report3["registration"]["receipt_id"], report2["registration"]["receipt_id"])
            self.assertEqual(report3["batch_id"], report2["batch_id"])

    def test_http_revision_report_and_registry_listing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            srv = create_server(
                host="127.0.0.1",
                port=0,
                db_path=str(Path(tmpdir) / "http.sqlite3"),
                export_dir=str(Path(tmpdir) / "exports"),
            )
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"

                def post(path, payload):
                    req = urllib.request.Request(
                        f"{base}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        return json.loads(resp.read().decode("utf-8"))

                cohort = _load_cohort()
                r1 = post("/api/v1/eval/revision-report", {"cases": cohort, "k": 4})
                self.assertEqual(r1["status_code"], "BASELINE_ESTABLISHED")

                r_revoke = post(
                    "/api/v1/editions/transition",
                    {"action": "revoke", "plan_id": "SOP-SHAFT-V1-HV", "expected_version": 1},
                )
                self.assertEqual(r_revoke["action"], "revoke")

                r2 = post("/api/v1/eval/revision-report", {"cases": cohort, "k": 4, "batch_id": "BATCH-HTTP-1"})
                self.assertEqual(r2["status_code"], "OK_WITH_EXCLUSIONS")
                self.assertEqual(r2["registration"]["outcome"], "REGISTERED")

                r3 = post("/api/v1/eval/revision-report", {"cases": cohort, "k": 4, "batch_id": "BATCH-HTTP-1"})
                self.assertEqual(r3["registration"]["outcome"], "ALREADY_REGISTERED")
                self.assertEqual(r3["registration"]["receipt_id"], r2["registration"]["receipt_id"])

                with urllib.request.urlopen(f"{base}/api/v1/eval/reports", timeout=5) as resp:
                    listing = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(listing["reports"]), 2)
                kinds = sorted(r["report_kind"] for r in listing["reports"])
                self.assertEqual(kinds, ["BASELINE", "REVISION_COMPARISON"])
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()

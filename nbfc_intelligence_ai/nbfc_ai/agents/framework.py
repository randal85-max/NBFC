"""Multi-agent framework: 10 agents, JSON-schema'd outputs, execution logs, LangGraph orchestration
(with an equivalent built-in DAG runner when LangGraph is unavailable).

Agents NEVER mutate source data: inputs are deep-copied and a hash is compared after the run.
"""
from __future__ import annotations

import copy, hashlib, json, time, uuid
from datetime import datetime
from typing import Any, Callable
import pandas as pd

from ..core.ratios import Financials, compute_ratios
from ..core.projections import project
from ..ecl.engine import compute_ecl, ECLConfig
from ..bank.statement import classify, indicators
from ..ml.early_warning import rule_score, anomaly_flags
from ..portfolio.analytics import risk_indicators
from ..security.security import mask_text, safe_error


def _hash(obj) -> str:
    if isinstance(obj, pd.DataFrame):
        return hashlib.sha256(pd.util.hash_pandas_object(obj, index=True).values.tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(obj, default=str, sort_keys=True).encode()).hexdigest()


def validate_schema(data: dict, schema: dict):
    """Minimal JSON-schema subset: required keys + primitive types."""
    for k, t in schema.items():
        if k not in data:
            raise ValueError(f"Output missing required key '{k}'")
        if t and not isinstance(data[k], t):
            raise TypeError(f"Output key '{k}' expected {t}, got {type(data[k])}")


class Agent:
    name = "BaseAgent"
    schema: dict = {"summary": str}

    def __init__(self, db=None):
        self.db = db

    def execute(self, state: dict) -> dict:  # override
        raise NotImplementedError

    def run(self, state: dict, run_id: str) -> dict:
        started = datetime.now().isoformat(timespec="seconds")
        inputs_hash = {k: _hash(v) for k, v in state.items() if isinstance(v, (pd.DataFrame, dict, list))}
        status, err, out = "success", None, {}
        try:
            out = self.execute(copy.deepcopy(state))
            validate_schema(out, self.schema)
            after = {k: _hash(v) for k, v in state.items() if isinstance(v, (pd.DataFrame, dict, list))}
            if after != inputs_hash:
                raise RuntimeError("Agent attempted to modify source data")
        except Exception as e:      # noqa: BLE001
            status, err = "failed", safe_error(e)
            out = {"summary": f"{self.name} failed", "error": err}
        if self.db:
            self.db.execute("INSERT INTO agent_logs(run_id,agent,task,status,started_at,finished_at,input_json,output_json,error)"
                            " VALUES(?,?,?,?,?,?,?,?,?)",
                            (run_id, self.name, state.get("task", ""), status, started,
                             datetime.now().isoformat(timespec="seconds"), json.dumps(list(state)),
                             json.dumps({k: v for k, v in out.items() if isinstance(v, (str, int, float, bool, list, dict))},
                                        default=str)[:4000], err))
        out["_status"] = status
        return out


class DocumentIntelligenceAgent(Agent):
    name = "DocumentIntelligenceAgent"
    schema = {"summary": str, "documents": list}

    def execute(self, s):
        docs = []
        for d in s.get("documents", []):
            n = d.lower()
            kind = ("Bank statement" if "bank" in n or "stmt" in n else "GST return" if "gst" in n else
                    "ITR" if "itr" in n else "Financial statements" if any(x in n for x in ("balance", "audit", "fs")) else
                    "Sanction letter" if "sanction" in n else "Unclassified")
            docs.append({"file": d, "type": kind})
        return {"summary": f"Classified {len(docs)} documents", "documents": docs}


class FinancialAnalysisAgent(Agent):
    name = "FinancialAnalysisAgent"
    schema = {"summary": str, "ratios": list}

    def execute(self, s):
        r = compute_ratios(Financials(**s["financials"]))
        return {"summary": f"Computed {len(r)} ratios", "ratios": r}


class CreditRiskAgent(Agent):
    name = "CreditRiskAgent"
    schema = {"summary": str, "assessment": dict}

    def execute(self, s):
        ratios = {r["name"]: r["value"] for r in s.get("ratios", [])}
        flags = []
        if (ratios.get("DSCR") or 9) < 1.25: flags.append("DSCR below 1.25 (policy threshold - configurable)")
        if (ratios.get("Current Ratio") or 9) < 1.0: flags.append("Current ratio below 1.0")
        if (ratios.get("TOL / TNW") or 0) > 3: flags.append("TOL/TNW above 3")
        bank = s.get("bank_indicators", {})
        if bank.get("cheque_returns", 0) > 0: flags.append("Cheque/NACH returns in bank statement")
        level = "High" if len(flags) >= 3 else "Moderate" if flags else "Low"
        return {"summary": f"Preliminary risk level: {level}",
                "assessment": {"level": level, "flags": flags,
                               "disclaimer": "AI-generated preliminary view - not a credit sanction decision."}}


class ECLAgent(Agent):
    name = "ECLAgent"
    schema = {"summary": str, "ecl_total": float, "stage_summary": list}

    def execute(self, s):
        res = compute_ecl(s["loans"], s.get("ecl_config") or ECLConfig())
        return {"summary": f"ECL computed for {len(res['accounts'])} accounts", "ecl_total": float(res["accounts"]["ecl"].sum()),
                "stage_summary": res["summary"].reset_index().to_dict("records")}


class EarlyWarningAgent(Agent):
    name = "EarlyWarningAgent"
    schema = {"summary": str, "high_risk_ids": list}

    def execute(self, s):
        d = rule_score(s["ews_features"])
        hi = d.loc[d["risk_band"].isin(["High", "Critical"]), "loan_id"].tolist()
        return {"summary": f"{len(hi)} high/critical accounts", "high_risk_ids": hi}


class BankingIntelligenceAgent(Agent):
    name = "BankingIntelligenceAgent"
    schema = {"summary": str, "indicators": dict}

    def execute(self, s):
        from ..bank.statement import normalise_columns
        b = s["bank_df"]
        if "credit" not in b.columns:
            b = normalise_columns(b)
        ind = indicators(classify(b))
        slim = {k: v for k, v in ind.items() if isinstance(v, (int, float, str, list)) and v is not None}
        return {"summary": f"Analysed {ind['months_covered']} months", "indicators": slim}


class RegulatoryResearchAgent(Agent):
    name = "RegulatoryResearchAgent"
    schema = {"summary": str, "citations": list}

    def execute(self, s):
        from ..regulatory.kb import RegulatoryKB
        hits = RegulatoryKB(self.db).search(s.get("query", "")) if self.db else []
        return {"summary": f"{len(hits)} cited passages" if hits else
                "No uploaded regulatory document matched; upload official documents in Settings > Regulatory.",
                "citations": hits}


class ReportingAgent(Agent):
    name = "ReportingAgent"
    schema = {"summary": str, "narrative": str}

    def execute(self, s):
        parts = []
        for k in ("credit_risk", "ecl", "early_warning", "banking"):
            if k in s.get("results", {}):
                parts.append(f"{k.replace('_', ' ').title()}: {s['results'][k].get('summary', '')}")
        llm = s.get("llm")
        text = "\n".join(parts)
        if llm:
            text = llm.complete("Write a concise credit note from these findings:\n" + text,
                                names=s.get("mask_names"))
        return {"summary": "Narrative prepared", "narrative": text + "\n\n[AI-generated preliminary note - not a sanction decision]"}


class ValidationAgent(Agent):
    name = "ValidationAgent"
    schema = {"summary": str, "issues": list}

    def execute(self, s):
        issues = []
        for k, v in s.get("results", {}).items():
            if v.get("_status") != "success":
                issues.append(f"{k}: agent failed")
        pr = s.get("projection")
        if pr and not all(pr["checks"].values()):
            issues.append(f"Projection integrity checks failed: {pr['checks']}")
        if "ecl" in s.get("results", {}) and "loans" in s:
            e = s["results"]["ecl"]
            if e.get("ecl_total", 0) < 0:
                issues.append("Negative ECL")
        return {"summary": "All checks passed" if not issues else f"{len(issues)} issue(s)", "issues": issues}


ROUTES = {  # keyword -> agents needed
    "appraisal": ["financial", "banking", "credit_risk", "reporting", "validation"],
    "ecl": ["ecl", "reporting", "validation"],
    "early warning": ["early_warning", "reporting", "validation"],
    "bank": ["banking", "reporting", "validation"],
    "regulat": ["regulatory"],
    "full": ["financial", "banking", "credit_risk", "ecl", "early_warning", "regulatory", "reporting", "validation"],
}


class MasterOrchestrator(Agent):
    name = "MasterOrchestratorAgent"
    schema = {"summary": str}

    def __init__(self, db=None, llm=None):
        super().__init__(db)
        self.llm = llm
        self.agents = {"documents": DocumentIntelligenceAgent(db), "financial": FinancialAnalysisAgent(db),
                       "credit_risk": CreditRiskAgent(db), "ecl": ECLAgent(db), "early_warning": EarlyWarningAgent(db),
                       "banking": BankingIntelligenceAgent(db), "regulatory": RegulatoryResearchAgent(db),
                       "reporting": ReportingAgent(db), "validation": ValidationAgent(db)}

    CANONICAL = ["documents", "financial", "banking", "credit_risk", "ecl", "early_warning",
                 "regulatory", "reporting", "validation"]

    def plan(self, instruction: str) -> list[str]:
        """Union of agents for every matched keyword (canonical order); 'full' if none match."""
        t = instruction.lower()
        hit = {a for kw, agents in ROUTES.items() if kw in t for a in agents}
        if not hit:
            hit = set(ROUTES["full"])
        return [a for a in self.CANONICAL if a in hit]

    def _ready(self, a: str, state: dict) -> bool:
        need = {"financial": "financials", "banking": "bank_df", "ecl": "loans",
                "early_warning": "ews_features"}
        return a not in need or need[a] in state

    def orchestrate(self, instruction: str, data: dict) -> dict:
        run_id = uuid.uuid4().hex[:8]
        plan = self.plan(instruction)
        state = dict(data, task=instruction, results={}, llm=self.llm)
        skipped = []
        order = [a for a in plan if a not in ("reporting", "validation")] + \
                [a for a in plan if a in ("reporting", "validation")]
        for a in order:
            if not self._ready(a, state):
                skipped.append(a)
                continue
            out = self.agents[a].run(state, run_id)
            state["results"][a] = out
            if a == "financial":
                state["ratios"] = out.get("ratios", [])
            if a == "banking":
                state["bank_indicators"] = out.get("indicators", {})
        return {"run_id": run_id, "plan": plan, "skipped_missing_input": skipped,
                "results": {k: {kk: vv for kk, vv in v.items()} for k, v in state["results"].items()},
                "summary": f"Executed {len(state['results'])} agents; skipped {skipped}"}

    def orchestrate_langgraph(self, instruction: str, data: dict) -> dict:
        """Same pipeline expressed as a LangGraph StateGraph (used when the package is installed)."""
        from langgraph.graph import StateGraph, END
        from typing import TypedDict

        class S(TypedDict, total=False):
            payload: dict
        run_id = uuid.uuid4().hex[:8]
        plan = [a for a in self.plan(instruction) if self._ready(a, data)]
        state0 = dict(data, task=instruction, results={}, llm=self.llm)
        g = StateGraph(S)

        def node(a):
            def f(s):
                st = s["payload"]
                out = self.agents[a].run(st, run_id)
                st["results"][a] = out
                if a == "financial": st["ratios"] = out.get("ratios", [])
                if a == "banking": st["bank_indicators"] = out.get("indicators", {})
                return {"payload": st}
            return f
        for a in plan:
            g.add_node(a, node(a))
        g.set_entry_point(plan[0])
        for x, y in zip(plan, plan[1:]):
            g.add_edge(x, y)
        g.add_edge(plan[-1], END)
        final = g.compile().invoke({"payload": state0})["payload"]
        return {"run_id": run_id, "plan": plan, "results": final["results"], "engine": "langgraph"}

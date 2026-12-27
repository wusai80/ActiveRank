"""Fixed-handle, shared-prefix probes for isolating observation feedback.

This module has no access to targets. Calls and costs shared across branches must
be charged once physically and attributed to each standalone policy path.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from .backend import ModelError
from .budget import BudgetExceeded
from .index import CheapIndex
from .selector import EvidenceStore, render_answer, slots_from, validate_selection

BRANCHES = ("blind_fixed", "feedback_fixed", "feedback_stop")


def verify_next(response, handles, observations, count, exact, feedback, slots):
    assessments = response.get("assessments")
    if not isinstance(assessments, list):
        raise ModelError("assessments must be a list")
    assessed = []
    for item in assessments:
        if not isinstance(item, dict) or not isinstance(item.get("quote_id"), str) or item.get("status") not in (
                "supports", "partial", "irrelevant", "unreadable"):
            raise ModelError("invalid evidence assessment")
        assessed.append(item["quote_id"])
    expected = {o["quote_id"] for o in observations} if feedback else set()
    if set(assessed) != expected or len(assessed) != len(expected):
        raise ModelError("assessments must exactly cover visible observations")
    sufficient, missing = response.get("sufficient"), response.get("missing_slots")
    if type(sufficient) is not bool:
        raise ModelError("invalid sufficiency flag")
    if sufficient:
        if missing != []:
            raise ModelError("sufficient evidence cannot have missing slots")
        if not any(item['status'] == 'supports' for item in assessments):
            raise ModelError("sufficient evidence needs at least one supporting observation")
    else:
        slots_from(missing)
    if not feedback and (sufficient or missing != slots):
        raise ModelError("blind control cannot claim feedback or change missing slots")
    ids, stop = validate_selection(response, handles, count, exact)
    if not exact and stop != sufficient:
        raise ModelError("early STOP must agree with sufficiency")
    return ids, stop


def prepare_prefix(example, backend, image_root, budget=3, seed=42):
    if budget not in (2, 3, 5) or budget > len(example.candidates):
        raise ValueError("unsupported or infeasible OPEN budget")
    started = time.perf_counter()
    handles = CheapIndex(example, seed=seed, mode="balanced").find([example.question], top_r=6)
    count = max(1, budget // 2)
    request = {"question": example.question, "handles": handles,
               "allowed_ids": [h["quote_id"] for h in handles], "max_select": count,
               "required_count": count, "exact_count": True}
    decision = backend.call("probe_plan", request)
    slots = slots_from(decision.get("slots"))
    ids, _ = validate_selection(decision, handles, count, True)
    store = EvidenceStore(example, Path(image_root), backend, budget)
    store.open(ids)
    snapshot = {"q_id": example.q_id, "question": example.question, "budget": budget, "seed": seed,
                "handles": handles, "slots": slots, "opened_ids": ids,
                "observations": deepcopy(store.observations), "first_decision": decision,
                "trace": deepcopy(backend.ledger.events), "cost_usd_upper": backend.ledger.spent_usd_upper,
                "latency_ms": (time.perf_counter()-started)*1000}
    snapshot["prefix_id"] = hashlib.sha256(json.dumps(snapshot,sort_keys=True).encode()).hexdigest()
    return snapshot


def finish_result(example, backend, method, store, selected, started, budget, seed, decisions,
                  status, error, answer, citations, prefix=None, stop_reason="open_budget"):
    prefix_cost = prefix["cost_usd_upper"] if prefix else 0.0
    return {"q_id":example.q_id, "method":method, "open_budget":budget, "seed":seed,
            "backend":backend.name, "index_mode":"balanced", "clue_chars":96,
            "protocol":"frozen_handles_probe_v1", "status":status, "error":error,
            "stop_reason":stop_reason, "matched_open_count":method!="feedback_stop",
            "rounds":sum(e.get('stage') == 'open' for e in backend.ledger.events),
            "opened_ids":store.opened_ids, "selected_ids":selected, "citations":citations,
            "answer":answer, "observations":store.observations, "decisions":decisions,
            "cost_usd_upper":backend.ledger.spent_usd_upper,
            "shared_prefix_cost_usd_upper":prefix_cost,
            "incremental_physical_cost_usd_upper":backend.ledger.spent_usd_upper-prefix_cost,
            "attributed_path_latency_ms":(prefix["latency_ms"] if prefix else 0)+(time.perf_counter()-started)*1000,
            "shared_prefix_id":prefix["prefix_id"] if prefix else None,
            "trace":backend.ledger.events,
            "cost_scope":"Per-policy attributed API ceiling includes shared prefix; actual shared calls charged once in run summary."}


def run_branch(example, backend, image_root, prefix, method):
    if method not in BRANCHES or example.q_id != prefix["q_id"]:
        raise ValueError("invalid branch or prefix")
    # The runner creates a ledger carrying the prefix once for path attribution.
    if abs(backend.ledger.spent_usd_upper-prefix["cost_usd_upper"])>1e-12:
        raise ValueError("branch ledger must include exactly the prefix cost")
    started=time.perf_counter()
    store=EvidenceStore(example,Path(image_root),backend,prefix["budget"])
    store.opened_ids=list(prefix["opened_ids"])
    store.observations=deepcopy(prefix["observations"])
    selected=list(store.opened_ids)
    decisions=[{"phase":"first", "handles":deepcopy(prefix["handles"]),
                "ids":list(selected), "raw_response":deepcopy(prefix["first_decision"])}]
    status,error,answer,citations,stop_reason="ok",None,"",[],"open_budget"
    try:
        handles=[h for h in prefix["handles"] if h["quote_id"] not in store.opened_ids]
        feedback=method!="blind_fixed"
        visible=deepcopy(store.observations) if feedback else []
        remaining=prefix["budget"]-len(selected)
        request={"question":example.question, "slots":prefix["slots"], "handles":handles,
                 "allowed_ids":[h["quote_id"] for h in handles], "already_opened_ids":list(selected),
                 "observed_ids":[o["quote_id"] for o in visible],
                 "observations":visible, "feedback_enabled":feedback, "max_select":remaining,
                 "exact_count":method!="feedback_stop"}
        response=backend.call("probe_next",request)
        decision={"phase":"next", "handles":handles, "feedback_enabled":feedback,
                  "raw_response":response,"valid":False}
        decisions.append(decision)
        ids,stop=verify_next(response,handles,visible,remaining,method!="feedback_stop",feedback,prefix["slots"])
        decision.update(ids=ids,stop=stop,valid=True)
        if stop:
            stop_reason="sufficient"
        else:
            store.open(ids)
            selected.extend(ids)
        result=backend.call("answer",{"question":example.question,"observations":store.observations})
        answer,citations=render_answer(result,selected)
    except (BudgetExceeded,ModelError,OSError) as exc:
        status="budget_exhausted" if isinstance(exc,BudgetExceeded) else "error"
        error=str(exc)
        stop_reason=status
    return finish_result(example,backend,method,store,selected,started,prefix["budget"],prefix["seed"],
                         decisions,status,error,answer,citations,prefix,stop_reason)


def run_one_shot(example,backend,image_root,budget=3,seed=42):
    if budget not in (2, 3, 5) or budget > len(example.candidates):
        raise ValueError("unsupported or infeasible OPEN budget")
    started=time.perf_counter()
    store=EvidenceStore(example,Path(image_root),backend,budget)
    status,error,answer,citations,selected="ok",None,"",[],[]
    decisions=[]
    try:
        handles=CheapIndex(example,seed=seed,mode="balanced").find([example.question],top_r=6)
        response=backend.call("probe_plan",{"question":example.question,"handles":handles,
                             "allowed_ids":[h["quote_id"] for h in handles],"max_select":budget,
                             "required_count":budget,"exact_count":True})
        slots_from(response.get("slots"))
        decision={"handles":handles,"raw_response":response,"valid":False}
        decisions.append(decision)
        selected,_=validate_selection(response,handles,budget,True)
        decision.update(ids=selected,valid=True)
        store.open(selected)
        result=backend.call("answer",{"question":example.question,"observations":store.observations})
        answer,citations=render_answer(result,selected)
    except (BudgetExceeded,ModelError,OSError) as exc:
        status="budget_exhausted" if isinstance(exc,BudgetExceeded) else "error"
        error=str(exc)
    return finish_result(example,backend,"one_shot_fixed",store,selected,started,budget,seed,decisions,
                         status,error,answer,citations)

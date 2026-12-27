"""FIND / OPEN / STOP executor and four comparable experiment arms."""
import base64
import mimetypes
from pathlib import Path
import re
import time
from .backend import ModelError
from .budget import BudgetExceeded
from .data import Example, image_path
from .index import CheapIndex

METHODS = ("topk", "one_shot", "active", "full_listwise")


def slots_from(value):
    if not isinstance(value, list) or not 1 <= len(value) <= 4:
        raise ModelError("planner must return 1-4 slots")
    if any(not isinstance(s, str) or not s.strip() or len(s) > 500 for s in value):
        raise ModelError("invalid evidence slot")
    return value


def validate_selection(result, handles, maximum, exact):
    ids, stop = result.get("ids"), result.get("stop")
    if type(stop) is not bool or not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ModelError("invalid selection schema")
    if len(ids) != len(set(ids)) or not set(ids) <= {h["quote_id"] for h in handles}:
        raise ModelError("duplicate or unavailable ID")
    if len(ids) > maximum or (exact and (stop or len(ids) != maximum)):
        raise ModelError("selection violates OPEN quota")
    if (stop and ids) or (not stop and not ids):
        raise ModelError("STOP must have no IDs; OPEN requires IDs")
    return ids, stop


def render_answer(response, selected):
    """Validate and render the same answer schema for selectors and offline diagnostics."""
    answer, citations = response.get("answer"), response.get("citations")
    if not isinstance(answer, str) or not answer.strip() or not isinstance(citations, list):
        raise ModelError("invalid answer schema")
    if not all(isinstance(c, str) for c in citations) or len(citations) != len(set(citations)) or not set(citations) <= set(selected):
        raise ModelError("answer cites unavailable evidence")
    inline = {"text" + x for x in re.findall(r"\[(\d+)\]", answer)} | set(re.findall(r"\((image\d+)\)", answer))
    if not inline <= set(citations):
        raise ModelError("inline answer cites an undeclared ID")
    missing = [c for c in citations if c not in inline]
    if missing:
        markers = [f"[{c[4:]}]" if c.startswith("text") else f"({c})" for c in missing]
        answer += "\n\nEvidence: " + " ".join(markers)
    return answer, citations


class EvidenceStore:
    """Only the executor holds this store; planners receive handles and observations."""

    def __init__(self, example: Example, root: Path, backend, max_open: int):
        self._candidates = {c.quote_id: c for c in example.candidates}
        self.question, self.root, self.backend = example.question, root, backend
        self.max_open, self.opened_ids, self.observations = max_open, [], []

    def open(self, ids: list[str], selection_budget=None):
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= self._candidates.keys():
            raise ModelError("invalid OPEN IDs")
        if set(ids) & set(self.opened_ids):
            raise ModelError("repeat OPEN is forbidden")
        if len(ids) + len(self.opened_ids) > self.max_open:
            raise BudgetExceeded("OPEN count exhausted")
        stage = "full_inspect" if selection_budget is not None else "inspect"
        self.backend.preflight(stage)  # before raw text/pixels are made available
        started = time.perf_counter()
        evidence, media = [], []
        # Check paths for the whole batch before opening any payload.
        paths = {}
        for qid in ids:
            c = self._candidates[qid]
            if c.modality == "image":
                path = image_path(self.root, c.img_path)
                if not path.is_file():
                    raise FileNotFoundError(f"missing image for {qid}: run fetch_images first")
                if path.stat().st_size > 32 * 1024 * 1024:
                    raise ModelError("image exceeds 32 MiB")
                paths[qid] = path
        event = {"stage": "open", "ids": ids[:], "images": len(paths), "cost_usd_upper": 0.0}
        self.backend.ledger.record(event)
        self.opened_ids.extend(ids)
        try:
            for qid in ids:
                c = self._candidates[qid]
                if c.modality == "text":
                    evidence.append({"quote_id": qid, "text": c.text})
                else:
                    path = paths[qid]
                    mime = mimetypes.guess_type(path.name)[0]
                    if mime not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
                        raise ModelError("unsupported image format")
                    evidence.append({"quote_id": qid, "image_number": len(media) // 2 + 1})
                    media.extend([{"type": "text", "text": f"Evidence {qid}:"},
                                  {"type": "image_url", "image_url": {
                                      "url": f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode(),
                                      "detail": "original"}}])
            payload = {"question": self.question, "evidence": evidence}
            if selection_budget is not None:
                payload["selection_budget"] = selection_budget
            result = self.backend.call(stage, payload, media)
            observations = result.get("observations")
            if not isinstance(observations, list) or len(observations) != len(ids):
                raise ModelError("reader must return one observation per opened ID")
            observed_ids = []
            cleaned = []
            for o in observations:
                if not isinstance(o, dict) or not isinstance(o.get("quote_id"), str):
                    raise ModelError("invalid observation ID")
                if not isinstance(o.get("content"), str) or not o["content"].strip() or len(o["content"]) > 2000:
                    raise ModelError("invalid observation content")
                observed_ids.append(o["quote_id"])
                cleaned.append({"quote_id": o["quote_id"], "content": o["content"]})
            if len(set(observed_ids)) != len(ids) or set(observed_ids) != set(ids):
                raise ModelError("reader invented or duplicated an ID")
            self.observations.extend(cleaned)
            if selection_budget is not None:
                self.selected_ids, _ = validate_selection(
                    {"ids": result.get("selected_ids"), "stop": False},
                    [{"quote_id": qid} for qid in ids], selection_budget, True)
            return cleaned
        finally:
            event["latency_ms"] = (time.perf_counter() - started) * 1000


def run(example, backend, method, budget=3, image_root=Path("."), seed=42,
        clue_chars=96, exact_count=True, index_mode="lexical"):
    if method not in METHODS or budget not in (2, 3, 5):
        raise ValueError("unknown method or unsupported OPEN budget")
    started = time.perf_counter()
    k = min(budget, len(example.candidates))
    index = CheapIndex(example, clue_chars, seed, mode=index_mode)
    store = EvidenceStore(example, Path(image_root), backend,
                          len(example.candidates) if method == "full_listwise" else k)
    selected, answer, citations, rounds = [], "", [], 0
    status, stop_reason, error = "ok", "open_budget", None
    decisions = []
    try:
        def find(slots, excluded=()):
            t = time.perf_counter()
            handles = index.find(slots, excluded, 6)
            backend.ledger.record({"stage": "find", "latency_ms": (time.perf_counter() - t) * 1000,
                                   "cost_usd_upper": 0.0})
            return handles

        def select(slots, handles, observations, count):
            result = backend.call("select", {"question": example.question, "slots": slots,
                                  "handles": handles, "observations": observations,
                                  "allowed_ids": [h["quote_id"] for h in handles],
                                  "already_opened_ids": list(store.opened_ids),
                                  "max_select": count, "exact_count": exact_count})
            decision = {"slots": slots, "handles": handles, "raw_response": result, "valid": False}
            decisions.append(decision)
            ids, stop = validate_selection(result, handles, count, exact_count)
            decision.update(ids=ids, stop=stop, valid=True)
            return ids, stop

        if method == "topk":
            selected = [h["quote_id"] for h in find([example.question])[:k]]
            store.open(selected)
            rounds = 1
        elif method == "full_listwise":
            # Deliberately pays for ALL candidates. Final evidence K is not an inspection budget.
            all_ids = [h["quote_id"] for h in index.find([example.question], top_r=len(example.candidates))]
            store.open(all_ids, selection_budget=k)
            rounds = 1
            selected = store.selected_ids
        else:
            slots = slots_from(backend.call("plan", {"question": example.question}).get("slots"))
            for round_no in range(1, (2 if method == "active" else 1) + 1):
                remaining = k - len(store.opened_ids)
                if remaining == 0:
                    break
                batch_size = max(1, (k + 1) // 2) if method == "active" and round_no == 1 else remaining
                handles = find(slots, store.opened_ids)
                batch, stop = select(slots, handles, store.observations, min(batch_size, len(handles)))
                if stop:
                    stop_reason = "sufficient"
                    break
                store.open(batch)
                rounds += 1
                selected.extend(batch)
                if method == "active" and round_no == 1 and len(selected) < k:
                    update = backend.call("update", {"question": example.question,
                                          "slots": slots, "observations": store.observations})
                    if type(update.get("sufficient")) is not bool:
                        raise ModelError("invalid sufficient flag")
                    if update["sufficient"] and not exact_count:
                        stop_reason = "sufficient"
                        break
                    # In matched-count ablation, keep probing even when already sufficient.
                    slots = slots_from(update.get("slots") or ([example.question] if update["sufficient"] else []))
        chosen = [o for o in store.observations if o["quote_id"] in selected]
        response = backend.call("answer", {"question": example.question, "observations": chosen})
        answer, citations = render_answer(response, selected)
    except (BudgetExceeded, ModelError, OSError) as exc:
        status = "budget_exhausted" if isinstance(exc, BudgetExceeded) else "error"
        stop_reason = status
        error = str(exc)
        answer, citations = "", []
    return {"q_id": example.q_id, "method": method, "open_budget": budget,
            "matched_open_count": exact_count, "backend": backend.name,
            "candidate_count": len(example.candidates), "seed": seed, "clue_chars": clue_chars,
            "index_mode": index_mode,
            "status": status, "stop_reason": stop_reason, "error": error, "rounds": rounds,
            "opened_ids": store.opened_ids, "selected_ids": selected, "citations": citations,
            "answer": answer, "observations": store.observations, "decisions": decisions,
            "cost_usd_upper": backend.ledger.spent_usd_upper,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "trace": backend.ledger.events,
            "cost_scope": "API token cost ceiling; CPU/network dollars unpriced; wall latency measured"}

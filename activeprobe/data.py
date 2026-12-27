"""Strict MMDocRAG adapter; online objects never carry evaluation labels."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re


@dataclass(frozen=True)
class Candidate:
    quote_id: str
    modality: str
    kind: str
    page_id: int
    layout_id: int
    text: str = ""
    img_path: str = ""


@dataclass(frozen=True)
class Example:
    q_id: int
    question: str
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True)
class Target:
    q_id: int
    gold_quotes: tuple[str, ...]
    answer_short: str


def parse_record(row: dict) -> tuple[Example, Target]:
    if type(row.get("q_id")) is not int or not isinstance(row.get("question"), str) or not row["question"].strip():
        raise ValueError("q_id must be an integer and question must be nonempty")
    candidates = []
    for field, modality, prefix in [("text_quotes", "text", "text"), ("img_quotes", "image", "image")]:
        if not isinstance(row.get(field), list):
            raise ValueError(f"{field} must be a list")
        for q in row[field]:
            qid = q.get("quote_id")
            if not isinstance(qid, str) or not re.fullmatch(prefix + r"[1-9]\d*", qid):
                raise ValueError(f"invalid quote_id in {field}")
            for position in ("page_id", "layout_id"):
                if type(q.get(position)) is not int:
                    raise ValueError(f"invalid {position} for {qid}")
            value = q.get("text" if modality == "text" else "img_path")
            if not isinstance(value, str) or (modality == "image" and not value.strip()):
                raise ValueError(f"invalid payload for {qid}")
            # Official dev data contains empty text quotes. Preserve, do not repair/drop.
            # 'table' is a real img_quotes type; do not mistake it for text.
            kind = q.get("type")
            if kind not in ("text", "image", "table"):
                raise ValueError(f"unsupported quote type for {qid}")
            candidates.append(Candidate(qid, modality, kind, q["page_id"], q["layout_id"],
                                        value if modality == "text" else "",
                                        value if modality == "image" else ""))
    ids = [q.quote_id for q in candidates]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("empty pool or duplicate quote IDs")
    gold = row.get("gold_quotes")
    if not isinstance(gold, list) or not all(isinstance(x, str) for x in gold):
        raise ValueError("gold_quotes must be a list of IDs")
    if len(gold) != len(set(gold)) or not set(gold).issubset(ids):
        raise ValueError("duplicate or out-of-pool gold IDs")
    if not isinstance(row.get("answer_short"), str):
        raise ValueError("answer_short must be a string")
    # No img_description, answer_interleaved, domain, or question_type crosses this boundary.
    return (Example(row["q_id"], row["question"], tuple(candidates)),
            Target(row["q_id"], tuple(gold), row["answer_short"]))


def load_dataset(path: str | Path):
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                example, target = parse_record(json.loads(line))
                if example.q_id in seen:
                    raise ValueError("duplicate question ID")
                seen.add(example.q_id)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"invalid dataset line {line_no}: {exc}") from exc
            yield example, target


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_path(root: Path, relative: str) -> Path:
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("image path escapes image root")
    return path

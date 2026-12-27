"""A cheap, deterministic lexical index over strictly bounded clues only."""
from dataclasses import asdict, dataclass
import hashlib
import math
import re
from .data import Example


def terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower()))


@dataclass(frozen=True)
class Handle:
    quote_id: str
    modality: str
    kind: str
    page_id: int
    layout_id: int
    clue: str
    score: float = 0.0


class CheapIndex:
    MODES = ("lexical", "balanced")

    def __init__(self, example: Example, clue_chars: int = 96, seed: int = 42, mode: str = "lexical"):
        if not 0 <= clue_chars <= 160:
            raise ValueError("main-protocol clue_chars must be between 0 and 160")
        self.seed = seed
        if mode not in self.MODES:
            raise ValueError("unknown cheap-index mode")
        self.mode = mode
        self.handles = tuple(Handle(q.quote_id, q.modality, q.kind, q.page_id, q.layout_id,
                                    q.text[:clue_chars] if q.modality == "text" else "")
                             for q in example.candidates)

    def find(self, slots: list[str], excluded=(), top_r: int = 6) -> list[dict]:
        if type(top_r) is not int or top_r < 1:
            raise ValueError("top_r must be a positive integer")
        query = terms(" ".join(slots))
        result = []
        for h in self.handles:
            if h.quote_id in excluded:
                continue
            tokens = terms(h.clue + " " + h.kind)
            score = len(tokens & query) / math.sqrt(max(1, len(query) * len(tokens)))
            row = asdict(h)
            row["score"] = score
            result.append(row)
        def key(row):
            tie = hashlib.sha256(f"{self.seed}:{row['quote_id']}".encode()).hexdigest()
            return (-row["score"], tie)
        ranked = sorted(result, key=key)
        if self.mode == "lexical":
            return ranked[:top_r]
        # Reserve ceil(r/3) handles for image exploration when available. Never use labels,
        # descriptions, pixels or body text beyond the fixed cheap-view prefix.
        text = [r for r in ranked if r["modality"] == "text"]
        pictures = [r for r in ranked if r["modality"] == "image"]
        anchors = [r for r in text if r["score"] > 0][:2]
        def picture_key(row):
            distance = min(((abs(row["page_id"] - a["page_id"]),
                             abs(row["layout_id"] - a["layout_id"])) for a in anchors),
                           default=(float("inf"), float("inf")))
            return (-row["score"], *distance, key(row)[1])
        pictures.sort(key=picture_key)
        picture_count = min(len(pictures), max((top_r + 2) // 3, top_r - len(text)))
        chosen = pictures[:picture_count] + text[:max(0, top_r - picture_count)]
        return sorted(chosen, key=key)

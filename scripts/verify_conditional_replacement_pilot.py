"""Check persisted native answers and locks; does not judge semantic correctness."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "outputs/conditional-replacement-pilot-20261115"


def read(path):
    return json.loads(path.read_text())


def main():
    for filename in ["selection-lock.json", "first-pass-lock.json", "answer-lock.json"]:
        for name, digest in read(P / filename).items():
            assert hashlib.sha256((P / name).read_bytes()).hexdigest() == digest, name
    contexts = read(P / "contexts.json")
    first = read(P / "first-pass-answers.json")
    revised = read(P / "revised-answers.json")
    counts = {}
    for q, groups in contexts.items():
        assert set(first[q]) == {"A0", "B0"}
        assert set(revised[q]) == {"A1", "B1"}
        for arm, answer in {**first[q], **revised[q]}.items():
            n = len(answer.split())
            assert n <= 240, (q, arm, n)
            citations = set(re.findall(r"\[(D\d{3})\]", answer))
            selected = groups[arm[0]]["selected_ids"]
            assert len(selected) == len(set(selected)) == 10
            assert citations and citations <= set(selected)
            counts[f"{q}|{arm}"] = n
    for t in read(P / "assessment.json")["target_facts"]:
        q = t["query"]
        assert t["B0_text"] in first[q]["B0"]
        assert t["B1_text"] in revised[q]["B1"]
        assert t["source"] in contexts[q]["B"]["selected_ids"]
        assert t["source"] not in contexts[q]["A"]["selected_ids"]
    source = ROOT / "outputs/lancer-self-pilot-20261115"
    for name, digest in read(source / "manifest.json").items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
    report = {"answers_checked": len(counts), "word_counts": counts,
              "citations_within_own_context": True, "locks_unchanged": True,
              "original_pilot_files_unchanged": True,
              "semantic_quality_automatically_verified": False}
    (P / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Prepare shared verbatim text observations and hash-bound image reader jobs.

No target files, network calls, old model outputs, or reference notes are used.
Pending image jobs are never converted to observations or complete states.
"""
from pathlib import Path

from .backend import PROMPTS, SYSTEM_PREFIX
from .data import Candidate, Example, image_path, sha256
from .utility_measurement import digest, exact_keys, nonempty


EMPTY_TEXT = "[Empty source text; no readable information was supplied in this candidate.]"


def prepare_readouts(rows, image_manifest, image_root):
    if not isinstance(rows, list) or not rows:
        raise ValueError("nonempty online examples required")
    images = {}
    for entry in image_manifest["files"]:
        if entry["path"] in images:
            raise ValueError("duplicate image manifest path")
        images[entry["path"]] = entry
    seen_questions, checked_images, records, jobs = set(), set(), [], []
    for row in rows:
        exact_keys(row, ("q_id", "question", "candidates"))
        if type(row["q_id"]) is not int or row["q_id"] in seen_questions:
            raise ValueError("invalid or duplicate q_id")
        seen_questions.add(row["q_id"])
        nonempty(row["question"])
        if not isinstance(row["candidates"], list) or not row["candidates"]:
            raise ValueError("empty candidate pool")
        candidates, ids = [], set()
        for item in row["candidates"]:
            exact_keys(item, ("quote_id", "modality", "kind", "page_id", "layout_id", "text", "img_path"))
            candidate = Candidate(**item)
            nonempty(candidate.quote_id)
            if candidate.quote_id in ids or candidate.modality not in ("text", "image"):
                raise ValueError("duplicate ID or invalid modality")
            if not isinstance(candidate.text, str) or not isinstance(candidate.img_path, str):
                raise ValueError("invalid source content")
            ids.add(candidate.quote_id)
            candidates.append(candidate)
        example = Example(row["q_id"], row["question"], tuple(candidates))
        for candidate in example.candidates:
            base = {"q_id": example.q_id, "quote_id": candidate.quote_id,
                    "modality": candidate.modality, "source_sha256": digest(row)}
            if candidate.modality == "text":
                empty = not candidate.text.strip()
                records.append({**base, "status": "ready_empty_text" if empty else "ready_verbatim_text",
                                "observation": {"quote_id": candidate.quote_id,
                                                "content": EMPTY_TEXT if empty else candidate.text},
                                "source_text_sha256": digest(candidate.text),
                                "source_text_chars": len(candidate.text), "model_calls": 0,
                                "reader": "deterministic_verbatim_v1", "truncated": False})
            else:
                nonempty(candidate.img_path)
                entry = images.get(candidate.img_path)
                if entry is None:
                    raise ValueError("image missing from verified manifest")
                path = image_path(Path(image_root), candidate.img_path)
                if candidate.img_path not in checked_images:
                    if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
                        raise ValueError("missing or changed image bytes")
                    checked_images.add(candidate.img_path)
                payload = {"question": example.question,
                           "evidence": [{"quote_id": candidate.quote_id, "image_number": 1}]}
                job_id = digest({**base, "image_sha256": entry["sha256"]})
                jobs.append({"job_id": job_id, **base, "stage": "inspect",
                             "system": SYSTEM_PREFIX + PROMPTS["inspect"], "payload": payload,
                             "image": {"path": candidate.img_path, "sha256": entry["sha256"], "bytes": entry["bytes"]},
                             "status": "pending", "question_conditioned": True})
                records.append({**base, "status": "pending_image_reader", "job_id": job_id,
                                "observation": None, "model_calls": 0})
    return {"readouts": records, "image_jobs": jobs,
            "summary": {"questions": len(seen_questions), "candidate_count": len(records),
                        "ready_text": sum(r["status"] == "ready_verbatim_text" for r in records),
                        "ready_empty_text": sum(r["status"] == "ready_empty_text" for r in records),
                        "pending_images": len(jobs), "unique_image_files": len(checked_images),
                        "new_model_api_calls": 0, "complete_states": 0,
                        "independent_quality_calibration_completed": False,
                        "reader_policy": "verbatim text / one question-conditioned image inspection per candidate",
                        "image_job_count_note": "same image under different questions remains a separate reader job"}}

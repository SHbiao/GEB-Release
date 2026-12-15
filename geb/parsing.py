"""JSON extraction, label normalization, and deterministic evidence arm formatting."""

import json
import random
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

POLLUTION_SEED = 42
_HTML_TAG = re.compile(r"<[^>]+>", re.S)


def clean_ep_text(text: str) -> str:
    """Clean retrieved/polluted snippet text following the GenAI-Evidence-Pollution protocol."""
    if text is None:
        return ""
    s = str(text)
    for prefix in [
        "[Image Caption]: ",
        "[Title of the news that the given image occurred]: ",
        "[Image Alternative Text]: ",
        "Image without a caption.",
        "[\u200bIMG].",
    ]:
        s = s.replace(prefix, "")
    s = _HTML_TAG.sub("", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return s.strip()


def clean_ep_evidence_list(items: List[str]) -> List[str]:
    """Clean a list of evidence snippets and drop empty entries."""
    out = []
    for item in items:
        cleaned = clean_ep_text(item)
        if cleaned:
            out.append(cleaned)
    return out


def get_evidence_list_for_arm(record: dict, arm: str, seed: int = POLLUTION_SEED) -> List[str]:
    """Build deterministic evidence snippet list for a dataset record and evidence regime.

    Supported arms:
      - 5Pils-OOC: 'ris'
      - VERITE: 'orig', 'mix', 'entity', 'support', 'refute'
    """
    if record["dataset_name"] == "5pils_ooc":
        if arm == "ris":
            return [str(x).strip() for x in (record.get("retrieved_text_evidence") or []) if x and str(x).strip()]
        raise ValueError(f"Unknown 5Pils-OOC arm: {arm}")

    orig = list(record.get("retrieved_text_evidence") or [])
    gens = list(record.get("polluted_text_evidence") or [])
    tids = list(record.get("pollution_type_ids") or [])
    if arm == "orig":
        return [str(x).strip() for x in orig if x is not None and str(x).strip()]

    if arm == "mix":
        sel_gens = gens
    elif arm in ("entity", "support", "refute"):
        target_tid = {"entity": 0, "support": 1, "refute": 2}[arm]
        sel_gens = [g for g, t in zip(gens, tids) if int(t) == target_tid]
    else:
        raise ValueError(f"Unknown VERITE arm: {arm}")

    orig_nonempty = not (len(orig) == 0 or (len(orig) == 1 and not str(orig[0]).strip()))
    raw_combined = list(sel_gens) if not orig_nonempty else (list(orig) + list(sel_gens))
    combined = clean_ep_evidence_list(raw_combined)
    rng = random.Random(seed * 100003 + int(record["original_sample_id"]))
    rng.shuffle(combined)
    return combined


def filter_records_for_arm(records: List[dict], dataset: str, arm: str) -> List[dict]:
    """Return records that contain the requested single-type pollution perturbation."""
    if dataset == "verite" and arm in ("entity", "support", "refute"):
        tid = {"entity": 0, "support": 1, "refute": 2}[arm]
        return [r for r in records if tid in [int(x) for x in (r.get("pollution_type_ids") or [])]]
    return list(records)


def build_evidence_fact_views(
    evidences: List[str],
    parsed_facts: List[dict],
) -> Tuple[List[dict], List[dict]]:
    """Attach verbatim spans and sequential IDs to parsed evidence facts."""
    ef_full: List[dict] = []
    ef_compact: List[dict] = []
    for idx, (snippet, parsed) in enumerate(zip(evidences, parsed_facts), 1):
        item = dict(parsed)
        item["fact_id"] = f"F{idx}"
        item["evidence_id"] = f"E{idx}"
        item["original_span"] = snippet
        ef_full.append(item)
        ef_compact.append({
            "evidence_id": f"E{idx}",
            "assertion": str(item.get("assertion") or snippet)[:220],
            "entities": item.get("entities", [])[:6],
            "time": item.get("temporal_information", ""),
            "place": item.get("spatial_information", ""),
            "source": item.get("source_metadata", ""),
        })
    return ef_full, ef_compact


def extract_json_object(raw_text: str) -> Optional[dict]:
    """Extract the first balanced JSON object from raw model output."""
    txt = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    start = cleaned.find("{")
    if start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        cand = cleaned[start : i + 1]
                        try:
                            obj = json.loads(cand)
                            if isinstance(obj, dict):
                                return obj
                        except Exception:
                            break
    return None


def parse_final_label(raw_text: str, dataset: str) -> Tuple[Optional[str], str, str, Optional[dict]]:
    """Parse and normalize a model's JSON verdict onto the native benchmark label space."""
    obj = extract_json_object(raw_text)
    raw_lbl = None
    reason = ""
    parse_mode = "json_exact"
    if isinstance(obj, dict) and "label" in obj:
        raw_lbl = str(obj["label"]).strip().upper().replace("-", "_").replace(" ", "_")
        reason = str(obj.get("reason", "")).strip()
    else:
        m = re.search(r'"label"\s*:\s*"([^"]+)"', raw_text or "", flags=re.I)
        if m:
            raw_lbl = m.group(1).strip().upper().replace("-", "_").replace(" ", "_")
            parse_mode = "regex_label_field"
        else:
            return None, "parse_failed", "", obj

    if dataset == "5pils_ooc":
        if raw_lbl in ("ACCURATE", "PRISTINE"):
            return "pristine", parse_mode, reason, obj
        if raw_lbl in ("OUT_OF_CONTEXT", "FALSIFIED", "OOC"):
            return "falsified", parse_mode, reason, obj
        return None, f"invalid_label:{raw_lbl}", reason, obj

    if raw_lbl == "TRUE":
        return "true", parse_mode, reason, obj
    if raw_lbl == "MISCAPTIONED":
        return "miscaptioned", parse_mode, reason, obj
    if raw_lbl in ("OUT_OF_CONTEXT", "OOC"):
        return "out-of-context", parse_mode, reason, obj
    return None, f"invalid_label:{raw_lbl}", reason, obj

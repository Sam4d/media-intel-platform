import json
from pathlib import Path
from typing import Any

import httpx

IPTC_JSONLD_URL = "https://cv.iptc.org/newscodes/mediatopic/?format=jsonld"
OUT_PATH = Path("data/iptc/mediatopics.json")


def _extract_en_text(field: Any) -> str:
    if isinstance(field, str):
        return field.strip()
    if isinstance(field, dict):
        for key in ("en-GB", "en-US", "en", "@value"):
            if key in field and isinstance(field[key], str):
                return field[key].strip()
    if isinstance(field, list):
        for item in field:
            if isinstance(item, dict) and str(item.get("@language", "")).startswith("en"):
                val = item.get("@value")
                if isinstance(val, str):
                    return val.strip()
        for item in field:
            text = _extract_en_text(item)
            if text:
                return text
    return ""


def _uri_to_code(uri: str) -> str:
    slug = uri.rstrip("/").rsplit("/", 1)[-1]
    return f"medtop:{slug}" if not slug.startswith("medtop:") else slug


def _extract_broader(concept: dict[str, Any]) -> list[str]:
    raw = concept.get("broader", [])
    if isinstance(raw, (str, dict)):
        raw = [raw]
    parents: list[str] = []
    for item in raw:
        if isinstance(item, str) and "mediatopic/" in item:
            parents.append(_uri_to_code(item))
        elif isinstance(item, dict):
            uri = item.get("uri") or item.get("@id") or ""
            if "mediatopic/" in uri:
                parents.append(_uri_to_code(uri))
    return parents


def parse_iptc_concepts(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_concepts = payload.get("conceptSet") or payload.get("@graph") or []
    by_code: dict[str, dict[str, Any]] = {}

    for item in raw_concepts:
        if not isinstance(item, dict):
            continue
        uri = item.get("uri") or item.get("@id") or ""
        if "mediatopic/" not in uri:
            continue
        if item.get("retired") or item.get("deprecated"):
            continue
        code = _uri_to_code(uri)
        label = _extract_en_text(item.get("prefLabel"))
        if not label:
            continue
        definition = _extract_en_text(item.get("definition"))
        broader = _extract_broader(item)
        by_code[code] = {
            "code": code,
            "uri": uri,
            "label": label,
            "definition": definition,
            "broader": broader,
        }

    # Level 1 = no broader mediatopic parent; Level 2 = parent is a Level-1 topic
    level1_codes = {c for c, data in by_code.items() if not data["broader"]}

    topics: list[dict[str, Any]] = []
    for code in sorted(by_code):
        data = by_code[code]
        if code in level1_codes:
            level = 1
            parent_code = None
        else:
            l1_parents = [p for p in data["broader"] if p in level1_codes]
            if not l1_parents:
                continue
            level = 2
            parent_code = l1_parents[0]

        parent_label = by_code[parent_code]["label"] if parent_code else None
        desc_parts = [data["label"]]
        if parent_label:
            desc_parts.append(f"({parent_label})")
        if data["definition"]:
            desc_parts.append(f": {data['definition']}")

        topics.append(
            {
                "code": code,
                "label": data["label"],
                "level": level,
                "parent_code": parent_code,
                "parent_label": parent_label,
                "definition": data["definition"],
                "embedding_text": " ".join(desc_parts).replace(" :", ":").strip(),
            }
        )

    return topics


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching official IPTC Media Topics from {IPTC_JSONLD_URL} ...")
    resp = httpx.get(
        IPTC_JSONLD_URL,
        timeout=30.0,
        follow_redirects=True,
        headers={"User-Agent": "MediaIntelPlatform/0.2 (+local-first)"},
    )
    resp.raise_for_status()
    payload = resp.json()

    topics = parse_iptc_concepts(payload)
    l1_count = sum(1 for t in topics if t["level"] == 1)
    l2_count = sum(1 for t in topics if t["level"] == 2)
    if l1_count < 15 or l2_count < 80:
        raise RuntimeError(
            f"Unexpected IPTC parse result: L1={l1_count}, L2={l2_count}. Check upstream JSON-LD."
        )

    out_doc = {
        "source": IPTC_JSONLD_URL,
        "level1_count": l1_count,
        "level2_count": l2_count,
        "total_topics": len(topics),
        "topics": topics,
    }
    OUT_PATH.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(topics)} IPTC topics (L1={l1_count}, L2={l2_count}) -> {OUT_PATH}")


if __name__ == "__main__":
    main()

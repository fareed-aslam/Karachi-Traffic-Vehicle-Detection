"""Class ontology and label-alias resolution.

Different public datasets name the same vehicle differently ("autorickshaw",
"auto rickshaw", "tuk-tuk", ...).  This module maps any source name onto the
project classes without silently guessing.

Rules:
  * ``strict=True`` (default)  -> unknown / ambiguous names raise, or map to None
                                  only if explicitly listed in ``mapping``.
  * ``strict=False``           -> best-effort fuzzy match, warnings printed.

Nothing here mutates labels; ``prepare_dataset.py`` uses the resolved map.
"""

from __future__ import annotations

import difflib
import re
from typing import Iterable

from .common import classes, load_config, setup_logger

LOG = setup_logger("classes")

# Source-name synonyms seen in public datasets and in our own Roboflow export.
ALIASES: dict[str, set[str]] = {
    "rickshaw": {
        "rickshaw", "rickshaws", "auto rickshaw", "auto-rickshaw", "autorickshaw",
        "auto_rickshaw", "auto", "tuk tuk", "tuktuk", "tuk-tuk", "three wheeler",
        "three-wheeler", "3 wheeler", "threewheel", "jinrikisha", "cng",
    },
    "bus": {
        "bus", "buses", "coach", "bus coach", "bus/coach", "minibus", "mini bus",
        "minivan", "van",
    },
    "motorcycle": {
        "motorcycle", "motorcycles", "motorbike", "motor bike", "motor cycle",
        "bike", "bikes", "scooter", "two wheeler", "2 wheeler",
    },
}

# Names that are valid in a source dataset but must never be merged into a
# project class by accident. They resolve to None unless mapped explicitly.
NEGATIVE_NAMES = {
    "person", "people", "pedestrian", "rider", "driver", "traffic sign",
    "traffic light", "vehicle fallback", "car", "bicycle", "train", "boat",
    "airplane", "animal", "pole", "road", "sidewalk", "building", "sky",
}


def normalize(name: str) -> str:
    """Lowercase, strip punctuation/underscores, collapse whitespace."""
    text = str(name).strip().lower()
    text = re.sub(r"[_\-/]+", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _alias_index() -> dict[str, str]:
    idx: dict[str, str] = {}
    for canon, names in ALIASES.items():
        idx[normalize(canon)] = canon
        for n in names:
            idx[normalize(n)] = canon
    return idx


_ALIAS_INDEX = _alias_index()


def resolve(name: str, cfg: dict | None = None, strict: bool = True) -> str | None:
    """Map a source class name onto a canonical class (or None)."""
    cfg = cfg or load_config()
    canon_classes = classes(cfg)
    key = normalize(name)

    if key in _ALIAS_INDEX and _ALIAS_INDEX[key] in canon_classes:
        return _ALIAS_INDEX[key]

    # Exact match on the canonical name itself (handles custom class lists).
    if key in {normalize(c) for c in canon_classes}:
        return next(c for c in canon_classes if normalize(c) == key)

    if key in NEGATIVE_NAMES:
        return None

    if not strict:
        match = difflib.get_close_matches(key, list(_ALIAS_INDEX), n=1, cutoff=0.85)
        if match:
            cand = _ALIAS_INDEX[match[0]]
            if cand in canon_classes:
                LOG.warning("Fuzzy-matched source class %r -> %r", name, cand)
                return cand

    if strict:
        LOG.warning("Unmapped source class %r -> dropped (map it explicitly if needed)", name)
    return None


def build_mapping(
    source_names: Iterable[str],
    explicit: dict[str, str | None] | None = None,
    cfg: dict | None = None,
    strict: bool = True,
) -> dict[str, str | None]:
    """Build a full source-class -> canonical-class map.

    ``explicit`` wins over automatic aliases. A value of ``None`` (or "null")
    explicitly drops that class. Unlisted, unknown classes are dropped.
    """
    cfg = cfg or load_config()
    canon = set(classes(cfg))
    explicit = {normalize(k): v for k, v in (explicit or {}).items()}
    mapping: dict[str, str | None] = {}

    for name in source_names:
        key = normalize(name)
        if key in explicit:
            target = explicit[key]
            if target in ("", "null", "none", "-", None):
                mapping[name] = None
                continue
            target = normalize(str(target)).replace(" ", "_")
            if target not in canon:
                raise ValueError(
                    f"Explicit mapping for {name!r} -> {target!r} is not one of {sorted(canon)}"
                )
            mapping[name] = target
            continue
        mapping[name] = resolve(name, cfg=cfg, strict=strict)

    dropped = [k for k, v in mapping.items() if v is None]
    if dropped:
        LOG.info("Classes dropped from this source: %s", ", ".join(map(str, dropped)))
    return mapping


def validate_targets(mapping: dict[str, str | None], cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    valid = set(classes(cfg))
    bad = {v for v in mapping.values() if v is not None and v not in valid}
    if bad:
        raise ValueError(f"Mapping produced unknown classes: {sorted(bad)}; valid: {sorted(valid)}")


def describe(cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    lines = ["Canonical classes:", ""]
    for i, name in enumerate(classes(cfg)):
        disp = (cfg.get("display_names") or {}).get(name, name)
        lines.append(f"  {i}: {name:<16} ({disp})")
    return "\n".join(lines)

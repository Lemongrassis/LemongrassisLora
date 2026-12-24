"""Caption variations for families that cache text embeddings.

Tag shuffle and dropout normally change the caption on every step, which a text cache can't
follow. Instead each image gets a fixed set of variations, built once from a seed and encoded
before training, and every visit of the image takes the next one.

A caption of the form ``tag, tag, tag. Natural language text`` varies only in its tag part: the
first ``keep_tags`` tags stay in place (the trigger), the rest are shuffled and a share is dropped.
The text after the tags is untouched. A caption without a tag list has just one variation.
"""

from __future__ import annotations

import hashlib
import random
import re


_MAX_TAG_WORDS = 4
_MIN_TAGS = 3
MIN_TAGS_KEPT = 3


#: Order of ``moss_caption_type_weights``
CAPTION_TYPES = ("tags", "long", "medium", "short")
_SECTION = re.compile(r"^\[(medium|short)\][ \t]*$", re.MULTILINE)


def split_sections(caption: str) -> tuple[str, dict[str, str]]:
    """``(caption, {"medium": ..., "short": ...})`` of a caption file.

    A .txt may carry shorter descriptions of the same image below the caption, each under its own
    ``[medium]`` or ``[short]`` line. Every mode except ``types`` trains on the caption alone.
    """
    parts = _SECTION.split(caption)
    extra = {name: text.strip() for name, text in zip(parts[1::2], parts[2::2]) if text.strip()}
    return parts[0].strip(), extra


def build_type_variations(caption: str, sections: dict[str, str], count: int, weights,
                          *, keep_tags: int = 1, seed: int = 0) -> list[str]:
    """``count`` slots, each one caption type drawn by ``weights`` (see ``CAPTION_TYPES``).

    As in the BluFlow trainer the draw happens once, before training: with one slot an image keeps
    the same type for the whole run, with more its visits walk the slots, and repeated types stay
    repeated so the weights hold. Types the image doesn't have are left out. The descriptions
    start with the ``keep_tags`` first tags, otherwise only the tag type would carry the trigger.
    """
    head, separator, text = caption.partition(". ")
    if not separator:
        head, text = (caption.rstrip("."), "") if caption.count(",") >= 2 else ("", caption)
    tags = [t.strip() for t in head.split(",") if t.strip()]
    trigger = ", ".join(tags[:keep_tags])
    texts = {"long": text.strip(), **sections}
    forms = {"tags": ", ".join(tags)}
    forms.update({name: f"{trigger}. {body}" if trigger else body for name, body in texts.items() if body})
    names = [(name, float(w)) for name, w in zip(CAPTION_TYPES, weights) if forms.get(name) and float(w) > 0]
    if count <= 0 or not names:
        return [caption]
    out = []
    for slot in range(count):
        digest = hashlib.sha256(f"types\0{seed}\0{slot}\0{caption}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        out.append(forms[rng.choices([n for n, _ in names], [w for _, w in names])[0]])
    return out


def _is_tag_list(text: str) -> bool:
    tags = [t.strip() for t in text.split(",")]
    return len(tags) >= _MIN_TAGS and all(t and len(t.split()) <= _MAX_TAG_WORDS for t in tags)


def split_tags(caption: str) -> tuple[list[str], str]:
    """``(tags, text)`` of a caption; no tags when it doesn't start with a tag list."""
    caption = caption.strip()
    head, separator, tail = caption.partition(". ")
    if separator and _is_tag_list(head):
        return [t.strip() for t in head.split(",")], tail.strip()
    if not separator and _is_tag_list(caption.rstrip(".")):
        return [t.strip() for t in caption.rstrip(".").split(",")], ""
    return [], caption


def build_variation(tags: list[str], text: str, rng: random.Random, *, keep_tags: int = 1,
                    tag_dropout: float = 0.0, min_tags_kept: int = MIN_TAGS_KEPT) -> str:
    head, tail = tags[:keep_tags], list(tags[keep_tags:])
    rng.shuffle(tail)
    drop = min(int(len(tail) * tag_dropout + 0.5), max(0, len(head) + len(tail) - min_tags_kept))
    if drop > 0:
        dropped = set(rng.sample(range(len(tail)), drop))
        tail = [tag for i, tag in enumerate(tail) if i not in dropped]
    tag_text = ", ".join(head + tail)
    return f"{tag_text}. {text}" if text else tag_text


def build_variations(caption: str, count: int, *, keep_tags: int = 1, tag_dropout: float = 0.0,
                     seed: int = 0) -> list[str]:
    """The distinct variations of a caption, the same on every run for the same inputs."""
    tags, text = split_tags(caption)
    if count <= 0 or not tags:
        return [caption]
    out: dict[str, None] = {}
    for slot in range(count):
        digest = hashlib.sha256(f"{seed}\0{keep_tags}\0{tag_dropout}\0{slot}\0{caption}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        out[build_variation(tags, text, rng, keep_tags=keep_tags, tag_dropout=tag_dropout)] = None
    return list(out)


def variation_slot(visit: int, count: int, key: str, seed: int = 0) -> int:
    """Which variation a visit takes: every cycle of ``count`` visits covers each one once, in a new order."""
    cycle, offset = divmod(visit, count)
    order = list(range(count))
    digest = hashlib.sha256(f"{seed}\0{cycle}\0{key}".encode("utf-8")).digest()
    random.Random(int.from_bytes(digest[:8], "big")).shuffle(order)
    return order[offset]


# --- KohakuMoss mode -------------------------------------------------------------------------
# KohakuMoss's ``tags`` caption template (kohakumoss_data/caption/template.py::TagTemplate):
# the whole .txt is a comma-separated tag list; the first ``keep`` tags stay in front, every
# other tag is dropped on its own with probability ``tag_dropout`` (no floor), the survivors are
# shuffled, underscores become spaces, webui escapes ``\(`` are undone, joined with ", ".
# ``CAPTION_VARIANTS`` renderings are fixed per (seed, image, slot) and every visit draws one
# uniformly at random (resolution/base.py::Planner.item), not in cycles.

_KOHAKU_ESCAPE = re.compile(r"\\([()\[\]{}])")


def _kohaku_normalize(tag: str) -> str:
    return _KOHAKU_ESCAPE.sub(r"\1", tag.replace("_", " "))


def build_variations_kohakumoss(caption: str, count: int, *, keep_tags: int = 1,
                                tag_dropout: float = 0.0, seed: int = 0) -> list[str]:
    """``count`` renderings of a tag caption, KohakuMoss style; duplicates are kept so a random
    pick has KohakuMoss's odds."""
    tags = [t.strip() for t in caption.split(",") if t.strip()]
    if count <= 0 or not tags:
        return [caption]
    out = []
    for slot in range(count):
        digest = hashlib.sha256(f"kohakumoss\0{seed}\0{slot}\0{caption}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        head, body = tags[:keep_tags], tags[keep_tags:]
        if tag_dropout > 0:
            body = [t for t in body if rng.random() >= tag_dropout]
        rng.shuffle(body)
        out.append(", ".join(_kohaku_normalize(t) for t in head + body))
    return out


def random_slot(visit: int, count: int, key: str, seed: int = 0) -> int:
    """KohakuMoss pick: an independent uniform draw for every visit."""
    digest = hashlib.sha256(f"kohakumoss-pick\0{seed}\0{visit}\0{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big")).randrange(count)

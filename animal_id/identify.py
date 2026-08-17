"""Turn per-label AudioSet scores into an animal identification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from animal_id.labels import (
    ANIMAL_GROUPS,
    GENERIC_ANIMAL_LABELS,
    normalize_label,
)

DEFAULT_THRESHOLD = 0.15
DEFAULT_TOP_K = 5


@dataclass
class Evidence:
    label: str
    score: float


@dataclass
class AnimalHit:
    animal: str
    score: float
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class Identification:
    animal: str | None
    confidence: float
    hits: list[AnimalHit]
    raw_top: list[Evidence]
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def identify_from_scores(
    label_scores: dict[str, float],
    *,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_THRESHOLD,
) -> Identification:
    """Map model label probabilities onto animal names.

    AudioSet is multi-label, so ``label_scores`` should already be sigmoid
    probabilities in ``[0, 1]``, not a softmax distribution.
    """
    normalized = {
        normalize_label(name): (name, float(score)) for name, score in label_scores.items()
    }
    hits = _aggregate_animals(normalized)
    raw_top = [
        Evidence(label=name, score=float(score))
        for name, score in sorted(
            label_scores.items(), key=lambda item: item[1], reverse=True
        )[:top_k]
    ]

    above = [hit for hit in hits if hit.score >= threshold]
    generic = _generic_animal_score(normalized)

    if above:
        best = above[0]
        alternatives = ", ".join(
            f"{hit.animal} {hit.score:.0%}" for hit in above[1:top_k]
        )
        message = f"{best.animal} ({best.score:.0%})"
        if alternatives:
            message += f". Also possible: {alternatives}"
        return Identification(
            animal=best.animal,
            confidence=best.score,
            hits=above[:top_k],
            raw_top=raw_top,
            message=message,
        )

    if generic >= threshold:
        return Identification(
            animal="Animal (unspecified)",
            confidence=generic,
            hits=[],
            raw_top=raw_top,
            message=f"An animal, but no specific species cleared {threshold:.0%}.",
        )

    top_desc = ", ".join(f"{item.label} {item.score:.0%}" for item in raw_top[:3]) or "n/a"
    return Identification(
        animal=None,
        confidence=0.0,
        hits=[],
        raw_top=raw_top,
        message=f"No animal detected. Top sounds: {top_desc}.",
    )


def format_identification(result: Identification) -> str:
    lines = [result.message]
    if result.hits:
        lines.append("")
        lines.append("Ranked animals:")
        for hit in result.hits:
            evidence = ", ".join(
                f"{item.label} {item.score:.0%}" for item in hit.evidence[:4]
            )
            lines.append(f"  {hit.animal:18} {hit.score:6.1%}    ({evidence})")
    if result.raw_top:
        lines.append("")
        lines.append("Raw AudioSet labels:")
        for item in result.raw_top:
            lines.append(f"  {item.label:40} {item.score:6.1%}")
    return "\n".join(lines)


def _aggregate_animals(
    normalized: dict[str, tuple[str, float]],
) -> list[AnimalHit]:
    hits: list[AnimalHit] = []
    for group in ANIMAL_GROUPS:
        evidence: list[Evidence] = []
        best = 0.0
        for member in group.members:
            match = normalized.get(normalize_label(member))
            if match is None:
                continue
            original, score = match
            if score <= 0:
                continue
            evidence.append(Evidence(label=original, score=score))
            if score > best:
                best = score
        if best <= 0:
            continue
        evidence.sort(key=lambda item: item.score, reverse=True)
        hits.append(AnimalHit(animal=group.name, score=best, evidence=evidence))
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return hits


def _generic_animal_score(normalized: dict[str, tuple[str, float]]) -> float:
    best = 0.0
    for label in GENERIC_ANIMAL_LABELS:
        match = normalized.get(normalize_label(label))
        if match is not None:
            best = max(best, match[1])
    return best

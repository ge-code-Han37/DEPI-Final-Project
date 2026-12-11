"""Direct DASS-42 scoring (the measurement, not the model).

Kept separate from the ML estimators on purpose: scoring 42 complete answers is
deterministic arithmetic and is the reference measure. The models predict a
subscale band from the *other* subscales' items and are reported as estimates.
"""

from ai.modeling.config import CUTOFFS, ITEMS, LEVELS, TARGETS


def validate_responses(responses):
    """Accept {item_number: 1..4} or a 42-length sequence; return {1..42: 1..4}."""
    if isinstance(responses, dict):
        data = {int(k): int(v) for k, v in responses.items()}
    else:
        seq = list(responses)
        if len(seq) != 42:
            raise ValueError(f"Expected 42 answers, got {len(seq)}")
        data = {i + 1: int(v) for i, v in enumerate(seq)}

    missing = [i for i in range(1, 43) if i not in data]
    if missing:
        raise ValueError(f"Missing DASS-42 items: {missing}")
    bad = {i: v for i, v in data.items() if v not in (1, 2, 3, 4)}
    if bad:
        raise ValueError(
            f"DASS-42 answers must be 1..4 (1 = did not apply at all). Bad: {bad}"
        )
    return data


def band(target, score):
    mild, moderate, severe, extreme = CUTOFFS[target]
    if score <= mild:
        return LEVELS[0]
    if score <= moderate:
        return LEVELS[1]
    if score <= severe:
        return LEVELS[2]
    if score <= extreme:
        return LEVELS[3]
    return LEVELS[4]


def score_dass42(responses):
    """Deterministic subscale scores (0..42) and severity bands."""
    data = validate_responses(responses)
    out = {}
    for target in TARGETS:
        score = sum(data[i] - 1 for i in ITEMS[target])
        out[target] = {"score": score, "band": band(target, score),
                       "binary": "Normal" if score <= CUTOFFS[target][0]
                       else "At-least-Mild"}
    return out

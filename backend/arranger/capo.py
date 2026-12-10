from __future__ import annotations

from collections import Counter
from typing import List, Sequence

from backend.arranger.theory import (
    simplify_chord,
    transpose_chord,
    transpose_key,
)
from backend.arranger.voicings import get_voicing, voicing_transition_cost
from backend.schema import CapoCandidate, DifficultyLevel

# Guitarists overwhelmingly favor these open play keys for acoustic sing-along
PREFERRED_PLAY_KEYS = {
    "C": 1.35,
    "G": 1.40,
    "D": 0.90,
    "A": 0.70,
    "E": 0.55,
    "Am": 1.30,
    "Em": 1.35,
    "Dm": 0.85,
}


def evaluate_capo_candidates(
    original_key: str,
    original_chords: Sequence[str],
    difficulty: DifficultyLevel = "standard",
    max_capo: int = 7,
) -> List[CapoCandidate]:
    """Rank Capo positions 0..max_capo by real-world acoustic guitar playability."""
    valid_chords = [c for c in original_chords if c and c != "N"]
    if not valid_chords:
        return [
            CapoCandidate(
                capo=0,
                play_key=original_key,
                score=100.0,
                barre_count=0,
                open_ratio=1.0,
                avg_transition_cost=0.0,
                unique_chords=[],
                reason="原调直接弹奏",
            )
        ]

    candidates: List[CapoCandidate] = []
    for capo in range(0, max_capo + 1):
        play_key = transpose_key(original_key, -capo)
        transposed = [
            simplify_chord(
                transpose_chord(c, -capo, target_key=play_key),
                difficulty=difficulty,
            )
            for c in valid_chords
        ]
        voicings = [get_voicing(c) for c in transposed]

        total = len(voicings)
        barre_hits = sum(1 for v in voicings if v.is_barre)
        open_hits = sum(1 for v in voicings if v.is_open)
        open_ratio = open_hits / total
        avg_diff = sum(v.difficulty for v in voicings) / total

        # Compute transition cost across actual chord changes
        transitions: List[float] = []
        for i in range(1, total):
            if voicings[i].symbol != voicings[i - 1].symbol:
                transitions.append(voicing_transition_cost(voicings[i - 1], voicings[i]))
        avg_trans = sum(transitions) / len(transitions) if transitions else 0.0

        unique_counts = Counter(transposed)
        unique_barre = sum(
            1 for sym in unique_counts if get_voicing(sym).is_barre
        )
        unique_sorted = [sym for sym, _ in unique_counts.most_common()]

        # Weighted playability score (higher is better, scaled ~0..100)
        barre_weight = 14.0 if difficulty == "beginner" else 9.0 if difficulty == "standard" else 5.5
        barre_ratio = barre_hits / total
        key_bonus = PREFERRED_PLAY_KEYS.get(play_key, 0.0) * 6.5
        # Slight penalty for high capo (capo 0..5 sounds fullest on acoustic guitar)
        capo_penalty = 0.85 * capo + (2.5 if capo >= 6 else 0.0)

        score = (
            70.0
            + 22.0 * open_ratio
            + key_bonus
            - barre_weight * barre_ratio * 3.0
            - 3.8 * unique_barre
            - 4.2 * avg_diff
            - 4.5 * avg_trans
            - capo_penalty
        )

        # Build concise Chinese recommendation reason
        parts = [f"{play_key}调指法"]
        if capo == 0:
            parts.append("免变调夹")
        else:
            parts.append(f"夹{capo}品")
        if unique_barre == 0:
            parts.append("0个大横按")
        else:
            parts.append(f"{unique_barre}个横按")
        parts.append(f"开放和弦{int(round(open_ratio * 100))}%")

        candidates.append(
            CapoCandidate(
                capo=capo,
                play_key=play_key,
                score=round(score, 2),
                barre_count=unique_barre,
                open_ratio=round(open_ratio, 3),
                avg_transition_cost=round(avg_trans, 3),
                unique_chords=unique_sorted[:10],
                reason=" · ".join(parts),
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates

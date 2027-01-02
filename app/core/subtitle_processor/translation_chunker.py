"""Parameterized semantic & timing boundary chunker for subtitle translation."""

from bisect import bisect_right
from dataclasses import asdict, dataclass, field
import hashlib
from itertools import accumulate
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Sequence

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_TERMINAL_PUNCT_RE = re.compile(r"[。？！?!…][”’」』）)】\"']*\s*$")
_OPEN_CLAUSE_RE = re.compile(r"(?:[、,，；;:：]|(?:て|で|が|けど|けれど|から|ので|し|ながら|ば|たら))\s*$")


@dataclass
class ChunkingConfig:
    """All chunk-sizing, boundary-scoring, and neighbor-cutoff thresholds (never hardcoded)."""

    min_items: int = 6
    max_items: int = 20
    max_input_tokens: int = 1800
    scene_gap_sec: float = 2.0
    pause_gap_sec: float = 0.8
    neighbor_cutoff_gap_sec: float = 3.0
    context_before_lines: int = 2
    context_after_lines: int = 2
    weight_scene_gap: float = 3.0
    weight_pause_gap: float = 2.0
    weight_terminal_punct: float = 1.5
    penalty_overlap_gap: float = -3.0
    penalty_open_clause: float = -2.0
    request_cost: float = 0.0


@dataclass
class TranslationChunk:
    """One semantic batch with read-only boundary neighbors."""

    keys: List[str]
    items: Dict[str, Any]
    before: List[Any] = field(default_factory=list)
    after: List[Any] = field(default_factory=list)
    estimated_tokens: int = 0
    window: Dict[str, Any] = field(default_factory=dict)


def estimate_row_tokens(row: Any) -> int:
    """Lightweight provider-agnostic token estimate for one subtitle row including JSON framing."""
    text = str(row.get("src", "")) if isinstance(row, dict) else str(row or "")
    cjk_count = len(_CJK_RE.findall(text))
    latin_words = len(_LATIN_WORD_RE.findall(text))
    # ~1.5 tokens per CJK char, ~1.3 per Latin word, + 22 tokens for JSON keys/timestamps
    return int(cjk_count * 1.5 + latin_words * 1.3) + 22


def _row_gap(row: Any) -> float:
    if isinstance(row, dict):
        try:
            return float(row.get("gap", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _row_text(row: Any) -> str:
    if isinstance(row, dict):
        return str(row.get("src", "") or "")
    return str(row or "")


def _boundary_score(prev_row: Any, next_row: Any, cfg: ChunkingConfig) -> float:
    """Score cutting a chunk between prev_row and next_row (higher = cleaner dialogue boundary)."""
    score = 0.0
    gap = _row_gap(next_row)
    if gap < 0.0:
        score += cfg.penalty_overlap_gap
    elif gap >= cfg.scene_gap_sec:
        score += cfg.weight_scene_gap
    elif gap >= cfg.pause_gap_sec:
        score += cfg.weight_pause_gap

    prev_text = _row_text(prev_row).strip()
    if _TERMINAL_PUNCT_RE.search(prev_text):
        score += cfg.weight_terminal_punct
    elif _OPEN_CLAUSE_RE.search(prev_text):
        score += cfg.penalty_open_clause
    return score


def _collect_before(all_rows: Sequence[Any], start_idx: int, cfg: ChunkingConfig) -> List[Any]:
    """Collect up to context_before_lines read-only neighbors, cutting off across long silences."""
    if cfg.context_before_lines <= 0 or start_idx <= 0:
        return []
    collected: List[Any] = []
    cumulative_gap = 0.0
    for idx in range(start_idx - 1, max(-1, start_idx - 1 - cfg.context_before_lines), -1):
        # Gap between row[idx] and row[idx + 1] is stored on row[idx + 1]
        gap = max(0.0, _row_gap(all_rows[idx + 1]))
        cumulative_gap += gap
        if cfg.neighbor_cutoff_gap_sec > 0 and cumulative_gap >= cfg.neighbor_cutoff_gap_sec:
            break
        collected.append(all_rows[idx])
    collected.reverse()
    return collected


def _collect_after(all_rows: Sequence[Any], end_idx: int, cfg: ChunkingConfig) -> List[Any]:
    """Collect up to context_after_lines read-only neighbors, cutting off across long silences."""
    n = len(all_rows)
    if cfg.context_after_lines <= 0 or end_idx >= n:
        return []
    collected: List[Any] = []
    cumulative_gap = 0.0
    for idx in range(end_idx, min(n, end_idx + cfg.context_after_lines)):
        gap = max(0.0, _row_gap(all_rows[idx]))
        cumulative_gap += gap
        if cfg.neighbor_cutoff_gap_sec > 0 and cumulative_gap >= cfg.neighbor_cutoff_gap_sec:
            break
        collected.append(all_rows[idx])
    return collected


def _boundary_loss(rows, i, cfg):
    best = cfg.weight_scene_gap + cfg.weight_terminal_punct
    return max(0.0, best - _boundary_score(rows[i - 1], rows[i], cfg))


def _plan_cuts(rows, tokens, cfg, min_items, max_items, max_tokens):
    """Balance per-process cost and dialogue boundaries over the entire ordered track."""
    n = len(rows)
    prefix = list(accumulate(tokens, initial=0))
    costs = [0.0] * (n + 1)
    cuts = [n] * n
    losses = [0.0] + [_boundary_loss(rows, i, cfg) for i in range(1, n)] + [0.0]
    for start in range(n - 1, -1, -1):
        limit = bisect_right(prefix, prefix[start] + max_tokens, lo=start + 1) - 1
        # Preserve the single oversized row fallback and never exceed either cap otherwise.
        end = max(start + 1, min(start + max_items, limit))
        if end == n:
            continue
        first = min(start + min_items, end)
        # Prefer the fuller request on ties. A high penalty still discourages splitting a clause.
        cut = min(range(end, first - 1, -1), key=lambda j: losses[j] + costs[j])
        cuts[start] = cut
        costs[start] = cfg.request_cost + losses[cut] + costs[cut]
    return cuts


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _stable_cuts(rows, tokens, cfg, cuts, cache_dir, scope):
    """Keep a previous full-track partition only when its dialogue boundaries still fit.

    This file contains hashes, never translations. The caller always rebuilds
    live neighbours and the translator still checks the complete prompt window.
    """
    from app.core.utils.atomic_io import atomic_write_json

    path = Path(cache_dir) / "translation_plans" / (_digest(["cuts-v1", scope, asdict(cfg)]) + ".json")
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = None
    # Request IDs and row numbers can change after a deletion. Match the two
    # adjacent cues by their actual words, timing and silence on both sides.
    fingerprints = [_digest([r.get("src"), r.get("start"), r.get("dur"), r.get("gap")]) for r in rows]
    n = len(rows)
    ends = []
    start = 0
    while start < n:
        start = cuts[start]
        ends.append(start)

    def manifest(points):
        return {
            "boundaries": [fingerprints[i - 1:i + 1] for i in points[:-1]],
            "batches": [_digest(fingerprints[a:b]) for a, b in zip([0] + points, points)],
        }

    fresh = manifest(ends)
    if previous == fresh:
        return cuts

    def reuse_previous_partition():
        if not isinstance(previous, dict):
            return False
        pairs, batches = previous.get("boundaries"), previous.get("batches")
        if (not isinstance(pairs, list) or not isinstance(batches, list)
                or not 0 < len(pairs) < len(ends) or len(batches) != len(pairs) + 1):
            return False
        positions = {fp: i for i, fp in enumerate(fingerprints)}
        if len(positions) != n:
            return False
        points = []
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[1], str):
                return False
            i = positions.get(pair[1], 0)
            if not i or fingerprints[i - 1] != pair[0]:
                return False
            points.append(i)
        points.append(n)
        # A tied weakest cut can still hide several worse cuts elsewhere.
        if (sum(_boundary_loss(rows, i, cfg) for i in points[:-1])
                > sum(_boundary_loss(rows, i, cfg) for i in ends[:-1])):
            return False
        # Keep only established pause/scene boundaries. Never introduce a
        # weaker minimum cut than a fresh plan, or split an unfinished clause.
        weakest = min(_boundary_score(rows[i - 1], rows[i], cfg) for i in ends[:-1])
        minimum = max(cfg.weight_pause_gap, weakest)
        for a, b in zip([0] + points, points):
            if not 0 < b - a <= cfg.max_items or sum(tokens[a:b]) > cfg.max_input_tokens:
                return False
            if b < n and (b - a < cfg.min_items or _boundary_score(rows[b - 1], rows[b], cfg) < minimum):
                return False
        retained = manifest(points)
        # Never merge across a new context break. An unchanged batch already
        # contained exactly these words, timestamps and pauses before the edit.
        cutoff = cfg.neighbor_cutoff_gap_sec if cfg.neighbor_cutoff_gap_sec > 0 else cfg.scene_gap_sec
        omitted = {i for i in set(ends[:-1]).difference(points) if _row_gap(rows[i]) >= cutoff}
        if omitted:
            for a, b, old, new in zip([0] + points, points, batches, retained["batches"]):
                if old != new and any(i in omitted for i in range(a + 1, b)):
                    return False
        hits = sum(a == b for a, b in zip(batches, retained["batches"]))
        if hits * 2 <= len(batches) or hits <= sum(a == b for a, b in zip(batches, fresh["batches"])):
            return False
        for a, b in zip([0] + points, points):
            cuts[a] = b
        return retained

    selected = reuse_previous_partition() or fresh
    if selected == previous:
        return cuts
    try:
        atomic_write_json(path, selected, keep_backup=False)
    except OSError:
        pass  # A layout hint is optional. Never interrupt a translation for it.
    return cuts


def chunk_subtitle_rows(
    subtitle_dict: Dict[str, Any],
    config: ChunkingConfig | None = None,
    *,
    plan_cache=None,
) -> List[TranslationChunk]:
    """Partition ordered subtitle rows into semantic/timing-aware chunks with cutoff neighbors."""
    cfg = config or ChunkingConfig()
    keys = list(subtitle_dict.keys())
    rows = list(subtitle_dict.values())
    n = len(keys)
    if n == 0:
        return []

    max_items = max(1, int(cfg.max_items))
    min_items = max(1, min(int(cfg.min_items), max_items))
    max_tokens = max(100, int(cfg.max_input_tokens))
    row_tokens = [estimate_row_tokens(r) for r in rows]
    cuts = (_plan_cuts(rows, row_tokens, cfg, min_items, max_items, max_tokens)
            if cfg.request_cost > 0 else None)
    if cuts is not None and plan_cache and n > max_items:
        cuts = _stable_cuts(rows, row_tokens, cfg, cuts, *plan_cache)

    chunks: List[TranslationChunk] = []
    start = 0
    while start < n:
        # Determine hard upper bound from both max_items and max_input_tokens
        token_sum = 0
        hard_end = start
        while cuts is None and hard_end < min(n, start + max_items):
            next_cost = row_tokens[hard_end]
            if hard_end > start and token_sum + next_cost > max_tokens:
                break
            token_sum += next_cost
            hard_end += 1

        if cuts is not None:
            cut = cuts[start]
        elif hard_end >= n:
            cut = n
        elif hard_end - start <= min_items:
            cut = hard_end
        else:
            # Search for the highest-scoring boundary inside [start + min_items, hard_end]
            best_cut = hard_end
            best_score = float("-inf")
            for candidate in range(start + min_items, hard_end + 1):
                if candidate >= n:
                    score = cfg.weight_scene_gap + 1.0
                else:
                    score = _boundary_score(rows[candidate - 1], rows[candidate], cfg)
                # Mild preference for fuller batches when boundary scores tie
                tie_bias = (candidate - start) * 0.02
                if score + tie_bias > best_score:
                    best_score = score + tie_bias
                    best_cut = candidate
            cut = best_cut

        slice_keys = keys[start:cut]
        slice_items = {k: subtitle_dict[k] for k in slice_keys}
        before = _collect_before(rows, start, cfg)
        after = _collect_after(rows, cut, cfg)
        est = sum(row_tokens[start:cut]) + sum(estimate_row_tokens(r) for r in (*before, *after))
        chunks.append(
            TranslationChunk(
                keys=slice_keys,
                items=slice_items,
                before=before,
                after=after,
                estimated_tokens=est,
            )
        )
        start = cut

    return chunks


def subsplit_chunk(
    subtitle_chunk: Dict[str, Any],
    max_sub_items: int,
    *,
    before: Sequence[Any] = (),
    after: Sequence[Any] = (),
) -> List[TranslationChunk]:
    """Reduce output size only. Keep every sibling as ordered read-only context."""
    keys = list(subtitle_chunk)
    rows = list(subtitle_chunk.values())
    n = len(keys)
    cap = max(1, int(max_sub_items))
    if n == 0 or n <= cap:
        return [
            TranslationChunk(
                keys=keys,
                items=dict(subtitle_chunk),
                before=list(before),
                after=list(after),
                estimated_tokens=sum(estimate_row_tokens(r) for r in rows),
            )
        ]

    sub_cfg = ChunkingConfig(
        min_items=max(1, min(cap // 2, cap)),
        max_items=cap,
        max_input_tokens=max(1800, cap * 120),
        context_before_lines=0,
        context_after_lines=0,
    )
    sub_chunks = chunk_subtitle_rows(subtitle_chunk, sub_cfg)
    result: List[TranslationChunk] = []
    offset = 0
    for sc in sub_chunks:
        count = len(sc.keys)
        end = offset + count
        sub_before = [*before, *rows[:offset]]
        sub_after = [*rows[end:], *after]
        result.append(
            TranslationChunk(
                keys=sc.keys,
                items=sc.items,
                before=sub_before,
                after=sub_after,
                estimated_tokens=sc.estimated_tokens,
            )
        )
        offset = end
    return result

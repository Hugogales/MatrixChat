"""Turn-taking and language metrics on a matrix conversation's column timeline.

The input is a plain per-column representation: a list of columns, each a
mapping ``agent -> token_id`` holding only the agents that speak in that
column (an empty mapping is an all-silent column). A sequence of length
``num_agents`` with ``None`` for silent agents is accepted too. This is what
the timed converter renders for human data (``data.convert._render_timed_columns``)
and what :meth:`training.werewolf_rl.game.Table.push_column` receives, so the
same functions measure human games and RL self-play days.

Helpers convert other representations into it: :func:`columns_from_matrix`
(``[A, T]``/``[1, A, T]`` ids + activity, e.g. a rollout or a converter
example), :func:`columns_from_example` and :func:`days_from_game_result`
(the free-discussion spans of a recorded ``play_game`` result).

Units: one column = one token slot. An *utterance* is a maximal run of
consecutive columns in which one agent speaks. Text metrics decode tokens
with a ``decode(ids) -> str`` callable (or any tokenizer with ``.decode``).
All functions are pure.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

Column = Mapping[int, int]
Decode = Callable[[List[int]], str]

_WORD_RE = re.compile(r"\w+(?:['\u2019]\w+)*")


# ----------------------------------------------------------------------------
# Input normalization
# ----------------------------------------------------------------------------
def normalize_columns(columns: Iterable) -> List[Dict[int, int]]:
    """Return columns as ``{agent: token_id}`` dicts (silent agents absent)."""
    out = []
    for col in columns:
        if isinstance(col, Mapping):
            out.append({int(a): int(t) for a, t in col.items() if t is not None})
        else:
            out.append({a: int(t) for a, t in enumerate(col) if t is not None})
    return out


def _to_nested_list(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
    if hasattr(x, "tolist"):
        x = x.tolist()
    return x


def columns_from_matrix(input_ids, activity, start: int = 0, end: Optional[int] = None) -> List[Dict[int, int]]:
    """Columns ``[start, end)`` of an ``[A, T]`` (or ``[1, A, T]``) matrix pair."""
    ids = _to_nested_list(input_ids)
    act = _to_nested_list(activity)
    if ids and ids[0] and isinstance(ids[0][0], list):  # [1, A, T]
        ids, act = ids[0], act[0]
    num_agents = len(ids)
    num_cols = len(ids[0]) if num_agents else 0
    end = num_cols if end is None else min(end, num_cols)
    return [
        {a: int(ids[a][c]) for a in range(num_agents) if act[a][c]}
        for c in range(max(0, start), end)
    ]


def columns_from_example(example: Mapping, start: int = 0) -> List[Dict[int, int]]:
    """Columns of a converter example (``input_ids`` + ``input_activity_mask``)."""
    return columns_from_matrix(example["input_ids"], example["input_activity_mask"], start=start)


def days_from_game_result(result: Mapping) -> List[Dict]:
    """Free-discussion days of a recorded ``play_game`` result.

    Needs ``result["rollout"]`` (``input_ids``/``activity``) and
    ``result["events"]["discussion_spans"]``. Returns one dict per day with
    ``columns``, ``players`` (seats alive during that day's discussion),
    ``names`` and ``day``.
    """
    rollout = result["rollout"]
    events = result.get("events", {})
    names = list(events.get("names") or result.get("names") or [])
    alive_by_day = {d["day"]: list(d["alive"]) for d in events.get("days", [])}
    days = []
    for span in events.get("discussion_spans", []):
        cols = columns_from_matrix(rollout["input_ids"], rollout["activity"], span["start"], span["end"])
        players = alive_by_day.get(span.get("day"))
        if players is None:
            players = list(range(len(names))) if names else sorted({a for c in cols for a in c})
        days.append({"day": span.get("day"), "columns": cols, "players": players, "names": names})
    return days


def as_decode(tokenizer_or_decode) -> Decode:
    if tokenizer_or_decode is None:
        return lambda ids: ""
    if hasattr(tokenizer_or_decode, "decode"):
        tok = tokenizer_or_decode
        return lambda ids: tok.decode(list(ids), skip_special_tokens=True)
    return tokenizer_or_decode


# ----------------------------------------------------------------------------
# Structure
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Utterance:
    agent: int
    start: int  # first column
    end: int    # one past the last column
    tokens: Tuple[int, ...]

    @property
    def length(self) -> int:
        return self.end - self.start


def extract_utterances(columns: Sequence[Column]) -> List[Utterance]:
    """Maximal single-agent speaking runs, ordered by (start, agent)."""
    open_runs: Dict[int, Tuple[int, List[int]]] = {}
    done: List[Utterance] = []
    for c, col in enumerate(columns):
        for a in [a for a in open_runs if a not in col]:
            start, toks = open_runs.pop(a)
            done.append(Utterance(a, start, c, tuple(toks)))
        for a, tok in col.items():
            if a in open_runs:
                open_runs[a][1].append(tok)
            else:
                open_runs[a] = (c, [tok])
    for a, (start, toks) in open_runs.items():
        done.append(Utterance(a, start, len(columns), tuple(toks)))
    done.sort(key=lambda u: (u.start, u.agent))
    return done


def speaking_columns(columns: Sequence[Column], agent: int) -> int:
    return sum(agent in col for col in columns)


def overlap_rate(columns: Sequence[Column], agent: int) -> Optional[float]:
    """Fraction of ``agent``'s speaking columns in which someone else also speaks."""
    spoken = [col for col in columns if agent in col]
    if not spoken:
        return None
    return sum(len(col) >= 2 for col in spoken) / len(spoken)


def run_lengths_before(columns: Sequence[Column]) -> List[Dict[int, int]]:
    """``out[c][a]`` = consecutive columns ``a`` spoke immediately before column ``c``."""
    out: List[Dict[int, int]] = []
    run: Dict[int, int] = {}
    for col in columns:
        out.append(dict(run))
        run = {a: run.get(a, 0) + 1 for a in col}
    return out


def interruption_flags(columns: Sequence[Column], utterances: Sequence[Utterance],
                       min_run: int = 3) -> List[bool]:
    """Per utterance: does it start while another agent is mid-utterance?

    Mid-utterance = the other agent speaks in the start column AND had
    already spoken at least ``min_run`` consecutive columns before it.
    """
    before = run_lengths_before(columns)
    flags = []
    for u in utterances:
        col = columns[u.start]
        prior = before[u.start]
        flags.append(any(b != u.agent and b in col and prior.get(b, 0) >= min_run for b in col))
    return flags


def overlap_episodes(columns: Sequence[Column]) -> List[int]:
    """Lengths (in columns) of maximal runs of columns with 2+ speakers."""
    lengths, run = [], 0
    for col in columns:
        if len(col) >= 2:
            run += 1
        elif run:
            lengths.append(run)
            run = 0
    if run:
        lengths.append(run)
    return lengths


def silence_gaps(columns: Sequence[Column]) -> List[int]:
    """Lengths of all-silent stretches strictly between the first and last spoken columns."""
    spoken = [c for c, col in enumerate(columns) if col]
    if len(spoken) < 2:
        return []
    return [b - a - 1 for a, b in zip(spoken, spoken[1:]) if b - a > 1]


def own_gaps(utterances: Sequence[Utterance], agent: int) -> List[int]:
    """Columns between the end of one of ``agent``'s utterances and the start of its next."""
    mine = [u for u in utterances if u.agent == agent]
    return [b.start - a.end for a, b in zip(mine, mine[1:])]


def gini(values: Sequence[float]) -> Optional[float]:
    """Gini coefficient of non-negative values (0 = perfectly even)."""
    vals = sorted(float(v) for v in values)
    n, total = len(vals), sum(vals)
    if n == 0 or total <= 0:
        return None
    weighted = sum((i + 1) * v for i, v in enumerate(vals))
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n


# ----------------------------------------------------------------------------
# Text
# ----------------------------------------------------------------------------
def words(text: str) -> List[str]:
    return _WORD_RE.findall(text)


def distinct_n(word_lists: Sequence[Sequence[str]], n: int = 2) -> Tuple[Optional[float], int]:
    """(unique n-grams / n-grams, n-gram count), n-grams taken within each list."""
    grams = []
    for ws in word_lists:
        lowered = [w.lower() for w in ws]
        grams.extend(tuple(lowered[i:i + n]) for i in range(len(lowered) - n + 1))
    if not grams:
        return None, 0
    return len(set(grams)) / len(grams), len(grams)


def top_token_share(tokens: Sequence[int]) -> Optional[float]:
    """Share of ``tokens`` taken by the single most frequent token."""
    if not tokens:
        return None
    return Counter(tokens).most_common(1)[0][1] / len(tokens)


def repeated_ngram_fraction(tokens: Sequence[int], n: int = 4) -> Tuple[Optional[float], int]:
    """(fraction of n-gram occurrences repeating an earlier one, n-gram count).

    Computed over the agent's whole token stream in column order, the same
    stream :func:`training.werewolf_rl.rewards.text_penalty_targets` uses.
    """
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return None, 0
    return (len(grams) - len(set(grams))) / len(grams), len(grams)


def name_pattern(names: Iterable[str]) -> Optional[re.Pattern]:
    names = sorted({nm for nm in names if nm}, key=len, reverse=True)
    if not names:
        return None
    return re.compile(r"(?<!\w)(" + "|".join(re.escape(nm) for nm in names) + r")(?!\w)")


def count_name_mentions(text: str, pattern: Optional[re.Pattern]) -> int:
    return len(pattern.findall(text)) if pattern is not None else 0


# ----------------------------------------------------------------------------
# Everything for one day
# ----------------------------------------------------------------------------
@dataclass
class MetricConfig:
    interrupt_min_run: int = 3
    short_utterance_words: int = 2
    self_rep_ngram: int = 4
    # Text metrics are None for a player below these amounts of text.
    min_bigrams_distinct: int = 10
    min_tokens_filler: int = 20
    min_ngrams_self_rep: int = 10
    # Names never counted as mentions (e.g. names that are also role words).
    exclude_names: Tuple[str, ...] = ()


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def day_metrics(columns, decode=None, names: Optional[Sequence[str]] = None,
                players: Optional[Sequence[int]] = None, cfg: Optional[MetricConfig] = None) -> Dict:
    """All metrics for one day of public discussion.

    ``names[a]`` is agent ``a``'s name (for name-mention rates); ``players``
    are the agents present (default: ``range(len(names))`` or every agent
    that speaks), so silent players count in shares and the Gini.

    Returns ``{"game": scalars, "players": {agent: scalars},
    "utterances": [{agent, start, tokens, words, interruption}],
    "overlap_lengths": [...], "silence_gaps": [...], "own_gaps": {agent: [...]}}``.
    """
    cfg = cfg or MetricConfig()
    columns = normalize_columns(columns)
    decode = as_decode(decode)
    names = list(names or [])
    if players is None:
        players = list(range(len(names))) if names else sorted({a for c in columns for a in c})
    players = list(players)
    excluded = {nm.lower() for nm in cfg.exclude_names}

    utts = extract_utterances(columns)
    interrupts = interruption_flags(columns, utts, cfg.interrupt_min_run)
    texts = [decode(list(u.tokens)) for u in utts]
    word_lists = [words(t) for t in texts]
    utt_records = [
        {"agent": u.agent, "start": u.start, "tokens": u.length, "words": len(w), "interruption": f}
        for u, w, f in zip(utts, word_lists, interrupts)
    ]

    speak_cols = {a: speaking_columns(columns, a) for a in players}
    total_speak = sum(speak_cols.values())
    n_players = len(players)
    player_out: Dict[int, Dict] = {}
    own: Dict[int, List[int]] = {}
    for a in players:
        idx = [i for i, u in enumerate(utts) if u.agent == a]
        toks = [t for i in idx for t in utts[i].tokens]
        share = speak_cols[a] / total_speak if total_speak else None
        rec = {
            "n_utterances": len(idx),
            "speaking_columns": speak_cols[a],
            "speaking_share": share,
            "relative_share": share * n_players if share is not None else None,
        }
        own[a] = own_gaps(utts, a)
        if idx:
            n_words = [len(word_lists[i]) for i in idx]
            rec["mean_utterance_words"] = sum(n_words) / len(idx)
            rec["mean_utterance_tokens"] = sum(utts[i].length for i in idx) / len(idx)
            rec["short_utterance_share"] = sum(w <= cfg.short_utterance_words for w in n_words) / len(idx)
            rec["overlap_rate"] = overlap_rate(columns, a)
            rec["interruption_rate"] = sum(interrupts[i] for i in idx) / len(idx)
            rec["mean_own_gap"] = _mean(own[a])
            d2, n_bi = distinct_n([word_lists[i] for i in idx], 2)
            rec["distinct_2"] = d2 if n_bi >= cfg.min_bigrams_distinct else None
            rec["filler_share"] = top_token_share(toks) if len(toks) >= cfg.min_tokens_filler else None
            rep, n_ng = repeated_ngram_fraction(toks, cfg.self_rep_ngram)
            rec["self_repetition"] = rep if n_ng >= cfg.min_ngrams_self_rep else None
            others = [names[b] for b in players if b != a and b < len(names) and names[b].lower() not in excluded]
            pat = name_pattern(others)
            mentions = [count_name_mentions(texts[i], pat) for i in idx]
            total_words = sum(n_words)
            rec["name_mention_rate"] = sum(m > 0 for m in mentions) / len(idx) if pat is not None else None
            rec["name_mentions_per_100_words"] = (100.0 * sum(mentions) / total_words
                                                  if pat is not None and total_words else None)
        player_out[a] = rec

    overlaps = overlap_episodes(columns)
    gaps = silence_gaps(columns)
    spoken_idx = [c for c, col in enumerate(columns) if col]
    span = (spoken_idx[-1] - spoken_idx[0] + 1) if spoken_idx else 0
    spoken_cells = sum(len(col) for col in columns)
    game = {
        "day_length": len(columns),
        "n_players": n_players,
        "n_utterances": len(utts),
        "mean_utterance_words": _mean([r["words"] for r in utt_records]),
        "mean_utterance_tokens": _mean([r["tokens"] for r in utt_records]),
        "short_utterance_share": (_mean([float(r["words"] <= cfg.short_utterance_words) for r in utt_records])),
        "overlap_rate": (sum(len(col) for col in columns if len(col) >= 2) / spoken_cells) if spoken_cells else None,
        "interruption_rate": _mean([float(f) for f in interrupts]),
        "overlap_columns_fraction": (sum(len(col) >= 2 for col in columns) / len(columns)) if columns else None,
        "mean_overlap_length": _mean(overlaps),
        "mean_silence_gap": _mean(gaps),
        "silence_fraction": (sum(1 for c in range(spoken_idx[0], spoken_idx[-1] + 1) if not columns[c]) / span
                             if span else None),
        "speaking_gini": gini([speak_cols[a] for a in players]),
        "distinct_2": _mean([player_out[a].get("distinct_2") for a in players]),
        "filler_share": _mean([player_out[a].get("filler_share") for a in players]),
        "self_repetition": _mean([player_out[a].get("self_repetition") for a in players]),
        "name_mention_rate": _mean([player_out[a].get("name_mention_rate") for a in players]),
    }
    return {
        "game": game,
        "players": player_out,
        "utterances": utt_records,
        "overlap_lengths": overlaps,
        "silence_gaps": gaps,
        "own_gaps": own,
    }


# ----------------------------------------------------------------------------
# Distribution summaries / bands
# ----------------------------------------------------------------------------
SPACES = ("linear", "log", "log1p")


def _transform(x: float, space: str) -> float:
    if space == "log":
        return math.log(x)
    if space == "log1p":
        return math.log1p(x)
    return x


def _inverse(y: float, space: str) -> float:
    if space == "log":
        return math.exp(y)
    if space == "log1p":
        return math.expm1(y)
    return y


def percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default) of pre-sorted values."""
    if not sorted_vals:
        return float("nan")
    pos = (len(sorted_vals) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def summarize(values: Iterable[Optional[float]], space: str = "linear",
              bounds: Tuple[Optional[float], Optional[float]] = (None, None),
              ks: Sequence[float] = (1, 2)) -> Dict:
    """n/mean/std/percentiles, plus mean +- k std bands in ``space``.

    Log-space bands are ``inverse(mu_log +- k sigma_log)``; ``bounds`` clips
    bands to a metric's natural range (e.g. ``(0, 1)`` for rates).
    """
    if space not in SPACES:
        raise ValueError(f"space must be one of {SPACES}")
    vals = sorted(float(v) for v in values if v is not None and not math.isnan(float(v)))
    n = len(vals)
    out: Dict = {"n": n, "space": space}
    if not n:
        return out
    mean = sum(vals) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    out.update(mean=mean, std=std, min=vals[0], max=vals[-1],
               zero_fraction=sum(v == 0 for v in vals) / n)
    out["percentiles"] = {str(q): percentile(vals, q) for q in (5, 10, 25, 50, 75, 90, 95)}
    if n > 2 and std > 0:
        out["skewness"] = sum(((v - mean) / std) ** 3 for v in vals) / n
    usable = [v for v in vals if space == "linear" or (v > 0 if space == "log" else v > -1)]
    t = [_transform(v, space) for v in usable]
    mu = sum(t) / len(t) if t else float("nan")
    sd = math.sqrt(sum((x - mu) ** 2 for x in t) / (len(t) - 1)) if len(t) > 1 else 0.0
    if space != "linear":
        out[f"{space}_mean"] = mu
        out[f"{space}_std"] = sd
        out["n_excluded_from_transform"] = n - len(usable)
    lo_b, hi_b = bounds
    for k in ks:
        lo, hi = _inverse(mu - k * sd, space), _inverse(mu + k * sd, space)
        if lo_b is not None:
            lo = max(lo, lo_b)
        if hi_b is not None:
            hi = min(hi, hi_b)
        out[f"band_k{k:g}"] = [lo, hi]
        out[f"frac_outside_k{k:g}"] = sum(v < lo or v > hi for v in vals) / n
    return out


def band_violation(value: float, band: Sequence[float]) -> float:
    """Distance outside ``[lo, hi]`` (0 inside), for later use as a hinge."""
    lo, hi = band
    return max(0.0, lo - value, value - hi)

#!/usr/bin/env python3
"""Human reference bands for Werewolf turn-taking/language metrics.

Renders every Werewolf-Among-Us game onto the same column timeline the
training data uses (``data.adapters.werewolf`` -> optional overlap cleaning ->
``data.convert._render_timed_columns``), drops the synthetic prelude
(self-introductions + private role reveals), and measures each public day
with :mod:`training.werewolf_rl.conv_metrics`.

Writes ``<out_dir>/human_bands.json`` (per metric: n, mean, std, log-space
mean/std where used, percentiles, k=1/k=2 bands) and one histogram per
metric under ``<out_dir>/plots/`` plus ``overview.png``.

``--overlay DIR`` measures model games in DIR the same way and overlays them
(``*.pt`` ``play_game`` results with a ``rollout``, ``*.json`` with a
``rollout`` of nested lists, or ``*.json`` of the simple form
``{"names": [...], "days": [{"columns": [{"0": tok, ...}, ...], "players": [...]}]}``).

    python scripts/analysis/werewolf_human_bands.py
    python scripts/analysis/werewolf_human_bands.py --overlay diagnostics/run2_profile/games
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time
from typing import Dict, List, Optional

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from training.werewolf_rl import conv_metrics as cm  # noqa: E402

ONUW_ROLE_WORDS = ("Werewolf", "Minion", "Mason", "Seer", "Robber", "Troublemaker", "Drunk",
                   "Insomniac", "Hunter", "Tanner", "Villager", "Doppelganger")

# key: (level, space, bounds, label). level selects where values come from:
#   utterance -> one value per utterance, episode -> one per overlap/gap,
#   player -> one per player per day, game -> one per day.
#
# Log space is used for the clearly right-skewed, strictly positive duration
# metrics (linear skewness > ~1.5, long right tail): utterance length, overlap
# episode length, gaps. Bounded rates and near-symmetric per-player/per-game
# means stay linear.
METRICS = {
    "utterance_words": ("utterance", "log", (0, None), "words per utterance"),
    "utterance_tokens": ("utterance", "log", (1, None), "tokens (columns) per utterance"),
    "player_mean_utterance_words": ("player", "linear", (0, None), "player mean words / utterance"),
    "short_utterance_share": ("player", "linear", (0, 1), "share of utterances with <=2 words"),
    "overlap_rate": ("player", "linear", (0, 1), "overlap rate (share of own speaking cols)"),
    "interruption_rate": ("player", "linear", (0, 1), "interruptions per utterance"),
    "overlap_length": ("episode", "log", (1, None), "overlap episode length (cols)"),
    "silence_gap": ("episode", "log", (1, None), "all-silent gap length (cols)"),
    "own_gap": ("episode", "log", (1, None), "player's own gap between turns (cols)"),
    "player_mean_own_gap": ("player", "log", (1, None), "player mean own gap (cols)"),
    "speaking_share": ("player", "linear", (0, 1), "player speaking share"),
    "relative_share": ("player", "linear", (0, None), "speaking share x n_players"),
    "speaking_gini": ("game", "linear", (0, 1), "Gini of speaking columns"),
    "distinct_2": ("player", "linear", (0, 1), "distinct-2 (word bigrams)"),
    "filler_share": ("player", "linear", (0, 1), "top-token share of player's tokens"),
    "name_mention_rate": ("player", "linear", (0, 1), "share of utterances naming another player"),
    "name_mentions_per_100_words": ("player", "linear", (0, None), "other-player names per 100 words"),
    "self_repetition": ("player", "linear", (0, 1), "repeated token 4-gram fraction"),
    "day_length": ("game", "linear", (1, None), "day length (cols)"),
    "silence_fraction": ("game", "linear", (0, 1), "silent cols / spoken span"),
    "game_mean_utterance_words": ("game", "linear", (0, None), "game mean words / utterance"),
    "game_overlap_rate": ("game", "linear", (0, 1), "game overlap rate"),
    "game_interruption_rate": ("game", "linear", (0, 1), "game interruptions / utterance"),
    "game_n_utterances": ("game", "linear", (1, None), "utterances per day"),
}

# Suggested use as a penalty band: k, which side(s) to penalize, and why.
SUGGESTIONS = {
    "utterance_words": (2, "upper", "1-2 word utterances are ~25% of human utterances (p10=1), so only the "
                                    "upper tail is a usable per-utterance limit"),
    "utterance_tokens": (2, "upper", "same as utterance_words, in column units"),
    "player_mean_utterance_words": (2, "both", "near-normal; lower side catches fragment/burst talking, "
                                               "upper side monologues"),
    "short_utterance_share": (2, "upper", "fragment-talk detector; k=1 (0.33) if bursts persist"),
    "overlap_rate": (2, "upper", "zero-inflated; human overlap here is a 1-s timestamp-collision artifact"),
    "interruption_rate": (2, "upper", "72% of human players have 0; artifact of the converter (see caveats)"),
    "overlap_length": (2, "upper", "log-normal-ish; lower bound ~1 column is not binding"),
    "silence_gap": (1, "upper", "pause columns are capped at 8 by the converter, so the k=2 upper bound "
                                "(>8) can never bind"),
    "own_gap": (2, "both", "lower side penalizes stop-restart fragmenting, upper side disappearing"),
    "player_mean_own_gap": (2, "both", "per-player version of own_gap"),
    "speaking_share": (2, "both", "depends on players per game; prefer relative_share"),
    "relative_share": (2, "both", "player-count normalized share (1 = equal); divide by n_players for a share"),
    "speaking_gini": (2, "upper", "an even table is not a problem; domination is"),
    "distinct_2": (2, "lower", "length-dependent (shorter text -> higher distinct-2); only low is bad"),
    "filler_share": (2, "upper", "token-spam detector; low values are fine"),
    "name_mention_rate": (2, "upper", "k=1 lower (0.013) optional to encourage addressing players"),
    "name_mentions_per_100_words": (2, "upper", "20% zeros; companion to name_mention_rate"),
    "self_repetition": (2, "upper", "length-dependent (more text -> more repeats); only high is bad"),
    "day_length": (None, "monitor", "human day = one ~5-15 min ONUW discussion; RL days are capped "
                                    "(max_discussion_columns=600) and multi-day, not comparable"),
    "silence_fraction": (2, "both", "near-normal; silence columns capped at 8 per pause"),
    "game_mean_utterance_words": (2, "both", "game-level monitor"),
    "game_overlap_rate": (2, "upper", "game-level monitor"),
    "game_interruption_rate": (2, "upper", "game-level monitor"),
    "game_n_utterances": (None, "monitor", "depends on day length; not comparable to capped RL days"),
}


# ----------------------------------------------------------------------------
# Human games -> columns
# ----------------------------------------------------------------------------
def build_tokenize(model_path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)

    def tokenize(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    return tok, tokenize


def _render(conv, tokenize, cfg):
    from data.convert import _render_timed_columns
    from data.overlap_cleaner import clean_timed_conversation

    if cfg.clean_timed_overlaps:
        conv = clean_timed_conversation(conv, tokenize, overlap_keep_tokens=cfg.werewolf_overlap_keep_tokens,
                                        inter_turn_gap_seconds=cfg.clean_inter_turn_gap_seconds)
    row_of = {sp: sp for sp in range(len(conv.speakers))}
    return _render_timed_columns(conv, tokenize, row_of, cfg)[0]


def human_day_columns(conv, tokenize, cfg):
    """Public-day columns of one adapter conversation (prelude removed).

    The prelude is the first ``2 * n_players`` turns. Normally it renders
    first as sequential solo columns and is simply cut off (``ok=True``).
    If public turns are timestamped before/inside it (clip-reset games),
    the day is rendered from the public turns alone (``ok=False``).
    """
    import copy

    n_prelude = 2 * len(conv.speakers)
    prelude_tokens = [(t.speaker, tok) for t in conv.turns[:n_prelude] for tok in tokenize(t.text)]
    columns = _render(conv, tokenize, cfg)
    n = len(prelude_tokens)
    if [tuple(c.items()) for c in columns[:n]] == [((sp, tok),) for sp, tok in prelude_tokens]:
        return columns[n:], True
    public = copy.copy(conv)
    public.turns = conv.turns[n_prelude:]
    return _render(public, tokenize, cfg), False


_TS_RE = re.compile(r"^(\d+):(\d{1,2})$")


def unroll_clip_resets(game, min_jump_seconds=60.0, gap_seconds=1.0):
    """Copy of ``game`` whose timestamp resets (Ego4D clip boundaries) are unrolled.

    A backward jump of more than ``min_jump_seconds`` starts a new clip; it is
    shifted to begin ``gap_seconds`` after the previous clip's last utterance.
    Small backward jitters are left as they are. Returns ``(game, n_resets)``.
    """
    def parse(ts):
        m = _TS_RE.match(str(ts).strip())
        return int(m.group(1)) * 60 + int(m.group(2)) if m else None

    dialogue = [dict(d) for d in game.get("Dialogue") or []]
    offset, prev, last_shifted, resets = 0, None, None, 0
    for d in dialogue:
        t = parse(d.get("timestamp", ""))
        if t is None:
            continue
        if prev is not None and t < prev - min_jump_seconds:
            offset = last_shifted + gap_seconds - t
            resets += 1
        prev = t
        shifted = int(t + offset)
        last_shifted = shifted if last_shifted is None else max(last_shifted, shifted)
        d["timestamp"] = f"{shifted // 60:02d}:{shifted % 60:02d}"
    out = dict(game)
    out["Dialogue"] = dialogue
    return out, resets


def load_human_days(raw_dir, tokenize, clean=True, unroll_resets=True, log=print):
    from data.adapters import werewolf as ww
    from data.convert import ConvertConfig

    cfg = ConvertConfig(permute_agents=False, pause_threshold_seconds=1.0, pause_quantum_seconds=1.0,
                        max_pause_columns=8, clean_timed_overlaps=clean, werewolf_overlap_keep_tokens=3,
                        clean_inter_turn_gap_seconds=0.05)
    days, bad = [], 0
    for collection, split, path in ww._iter_split_files(raw_dir):
        with open(path, "r", encoding="utf-8") as f:
            games = json.load(f)
        for game in games:
            if not isinstance(game, dict):
                continue
            resets = 0
            if unroll_resets:
                game, resets = unroll_clip_resets(game)
            conv = ww._to_conversation(game, split)
            if conv is None:
                continue
            cols, ok = human_day_columns(conv, tokenize, cfg)
            bad += not ok
            days.append({
                "game_id": conv.meta["conversation_id"], "collection": collection,
                "split": conv.meta["dataset_split"], "columns": cols, "names": list(conv.speakers),
                "players": list(range(len(conv.speakers))), "clip_resets": resets,
                "raw_onsets_same_second": _same_second_share(game),
            })
    if bad:
        log(f"[info] {bad} games have public turns timestamped inside the prelude; rendered without it")
    return days, bad


def _same_second_share(game):
    ts = [d.get("timestamp") for d in game.get("Dialogue") or []]
    return sum(a == b for a, b in zip(ts, ts[1:])) / max(1, len(ts) - 1)


# ----------------------------------------------------------------------------
# Model games -> columns
# ----------------------------------------------------------------------------
def load_overlay_days(directory, log=print):
    days = []
    files = sorted(glob.glob(os.path.join(directory, "*.pt")) + glob.glob(os.path.join(directory, "*.json")))
    for path in files:
        try:
            if path.endswith(".pt"):
                import torch
                result = torch.load(path, map_location="cpu", weights_only=False)
            else:
                with open(path, "r", encoding="utf-8") as f:
                    result = json.load(f)
        except Exception as exc:
            log(f"[warn] overlay: could not read {path}: {exc}")
            continue
        if isinstance(result, dict) and "rollout" in result:
            game_days = cm.days_from_game_result(result)
        elif isinstance(result, dict) and "days" in result:
            names = list(result.get("names") or [])
            game_days = [{"columns": cm.normalize_columns(d["columns"]),
                          "players": d.get("players") or (list(range(len(names))) if names else None),
                          "names": d.get("names", names), "day": d.get("day", i + 1)}
                         for i, d in enumerate(result["days"])]
        else:
            log(f"[warn] overlay: {os.path.basename(path)} has no rollout/columns (transcript-only); skipped")
            continue
        for d in game_days:
            d["game_id"] = f"{os.path.basename(path)}#day{d.get('day')}"
            days.append(d)
    return days, len(files)


# ----------------------------------------------------------------------------
# Measurement
# ----------------------------------------------------------------------------
def measure(days, decode, exclude_names=()):
    """Flatten per-day metrics into ``{metric: [values]}`` (plus day tags)."""
    cfg = cm.MetricConfig(exclude_names=tuple(exclude_names))
    vals: Dict[str, List] = {k: [] for k in METRICS}
    per_day = []
    for d in days:
        m = cm.day_metrics(d["columns"], decode, names=d.get("names"), players=d.get("players"), cfg=cfg)
        g, players = m["game"], m["players"]
        tagged = {k: [] for k in METRICS}
        tagged["utterance_words"] = [u["words"] for u in m["utterances"]]
        tagged["utterance_tokens"] = [u["tokens"] for u in m["utterances"]]
        tagged["overlap_length"] = list(m["overlap_lengths"])
        tagged["silence_gap"] = list(m["silence_gaps"])
        tagged["own_gap"] = [x for gaps in m["own_gaps"].values() for x in gaps]
        for key, src in (("player_mean_utterance_words", "mean_utterance_words"),
                         ("short_utterance_share", "short_utterance_share"),
                         ("overlap_rate", "overlap_rate"), ("interruption_rate", "interruption_rate"),
                         ("player_mean_own_gap", "mean_own_gap"),
                         ("distinct_2", "distinct_2"), ("filler_share", "filler_share"),
                         ("name_mention_rate", "name_mention_rate"),
                         ("name_mentions_per_100_words", "name_mentions_per_100_words"),
                         ("self_repetition", "self_repetition")):
            tagged[key] = [p.get(src) for p in players.values() if p.get(src) is not None]
        tagged["speaking_share"] = [p["speaking_share"] for p in players.values() if p["speaking_share"] is not None]
        tagged["relative_share"] = [p["relative_share"] for p in players.values() if p["relative_share"] is not None]
        for key, src in (("speaking_gini", "speaking_gini"), ("day_length", "day_length"),
                         ("silence_fraction", "silence_fraction"),
                         ("game_mean_utterance_words", "mean_utterance_words"),
                         ("game_overlap_rate", "overlap_rate"), ("game_interruption_rate", "interruption_rate"),
                         ("game_n_utterances", "n_utterances")):
            if g.get(src) is not None:
                tagged[key] = [g[src]]
        for k in METRICS:
            vals[k].extend(tagged[k])
        per_day.append({"game_id": d.get("game_id"), "collection": d.get("collection"), "split": d.get("split"),
                        "tagged": tagged, "game": g})
    return vals, per_day


def _subset(per_day, pred):
    out = {k: [] for k in METRICS}
    for d in per_day:
        if pred(d):
            for k in METRICS:
                out[k].extend(d["tagged"][k])
    return out


def _brief(values, space, bounds):
    s = cm.summarize(values, space=space, bounds=bounds)
    return {k: s.get(k) for k in ("n", "mean", "std", "band_k1", "band_k2")} | {
        "p10": s.get("percentiles", {}).get("10"), "p50": s.get("percentiles", {}).get("50"),
        "p90": s.get("percentiles", {}).get("90")}


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def _hist_ax(ax, key, human, summary, overlay=None, overlay_label="model", compact=False):
    import numpy as np

    level, space, _bounds, label = METRICS[key]
    h = np.asarray([v for v in human if v is not None], dtype=float)
    o = np.asarray([v for v in (overlay or []) if v is not None], dtype=float)
    log_axis = space == "log"
    if log_axis:
        h, o = h[h > 0], o[o > 0]
    allv = np.concatenate([h, o]) if o.size else h
    if allv.size == 0:
        return
    lo, hi = allv.min(), allv.max()
    integer = np.allclose(allv, np.round(allv))
    if log_axis and integer:
        bins = np.unique(np.round(np.geomspace(max(lo, 1), hi + 1, 36))) - 0.5
        bins = np.append(bins, bins[-1] + 1)
    elif log_axis:
        bins = np.geomspace(max(lo, 1e-3) * 0.95, hi * 1.05, 36)
    elif integer and hi - lo <= 60:
        bins = np.arange(lo - 0.5, hi + 1.5)
    else:
        bins = np.linspace(lo, hi if hi > lo else lo + 1e-3, 40)
    ax.hist(h, bins=bins, weights=np.full(h.size, 1.0 / h.size), color="tab:blue", alpha=0.55, label="human")
    if o.size:
        ax.hist(o, bins=bins, weights=np.full(o.size, 1.0 / o.size), histtype="step", lw=1.8,
                color="tab:orange", label=overlay_label)
    if log_axis:
        ax.set_xscale("log")
        center = math.exp(summary[f"{space}_mean"])
    else:
        center = summary["mean"]
    ax.axvline(center, color="k", lw=1.4, label="mean" if not log_axis else "geo. mean")
    for k, style in ((1, "--"), (2, ":")):
        lo_b, hi_b = summary[f"band_k{k}"]
        for x in (lo_b, hi_b):
            if not log_axis or x > 0:
                ax.axvline(x, color="crimson", ls=style, lw=1.2, label=f"\u00b1{k} SD" if x == lo_b else None)
    title = f"{key} [{space}]" if compact else f"{label}\n{key}: {level}-level, {space} space, n={summary['n']}"
    ax.set_title(title, fontsize=8 if compact else 10)
    ax.tick_params(labelsize=7 if compact else 9)
    if not compact:
        ax.set_xlabel(label)
        ax.set_ylabel("fraction per bin")
        ax.legend(fontsize=8)


def make_plots(out_dir, human_vals, summaries, overlay_vals=None, overlay_label="model", split="train"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    keys = [k for k in METRICS if summaries[k].get("n")]
    for key in keys:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        _hist_ax(ax, key, human_vals[key], summaries[key], (overlay_vals or {}).get(key), overlay_label)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, f"{key}.png"), dpi=120)
        plt.close(fig)
    cols = 5
    rows = math.ceil(len(keys) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 2.9 * rows))
    for ax, key in zip(axes.flat, keys):
        _hist_ax(ax, key, human_vals[key], summaries[key], (overlay_vals or {}).get(key), overlay_label, compact=True)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=9)
    fig.suptitle(f"Werewolf-Among-Us human bands ({split} split, column timeline, prelude excluded): "
                 "black = mean (geo. mean in log space), red dashed = \u00b11 SD, red dotted = \u00b12 SD",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(out_dir, "overview.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", default=os.path.expanduser("~/matrixchat/raw"))
    p.add_argument("--model_path", default=os.path.join(REPO, "models/Qwen3-4B-Instruct-2507"))
    p.add_argument("--out_dir", default=os.path.join(REPO, "diagnostics/human_bands"))
    p.add_argument("--split", default="train", choices=["train", "validation", "test", "all"],
                   help="Split the bands are computed on.")
    p.add_argument("--no_clean", action="store_true",
                   help="Measure without overlap cleaning (the clean-handoff training data uses cleaning, keep=3).")
    p.add_argument("--no_unroll_resets", action="store_true",
                   help="Keep Ego4D clip timestamp resets as the adapter renders them (clips superimposed, "
                        "as in the current training data) instead of playing the clips back to back.")
    p.add_argument("--skip_variants", action="store_true",
                   help="Skip the as-trained (resets kept) and uncleaned comparison summaries.")
    p.add_argument("--overlay", default=None, help="Directory of model game recordings to overlay.")
    p.add_argument("--overlay_label", default="SFT model")
    args = p.parse_args(argv)

    t0 = time.time()
    tok, tokenize = build_tokenize(args.model_path)
    decode = cm.as_decode(tok)
    clean = not args.no_clean
    unroll = not args.no_unroll_resets
    days, bad = load_human_days(args.raw_dir, tokenize, clean=clean, unroll_resets=unroll)
    print(f"loaded {len(days)} human games in {time.time() - t0:.0f}s (prelude mismatches: {bad})")
    _vals, per_day = measure(days, decode, exclude_names=ONUW_ROLE_WORDS)

    in_split = (lambda d: True) if args.split == "all" else (lambda d: d["split"] == args.split)
    human_vals = _subset(per_day, in_split)
    summaries = {}
    for key, (level, space, bounds, label) in METRICS.items():
        s = cm.summarize(human_vals[key], space=space, bounds=bounds)
        k, sides, why = SUGGESTIONS[key]
        s.update(level=level, label=label, suggested={"k": k, "sides": sides, "why": why})
        summaries[key] = s

    report = {
        "description": ("Human Werewolf-Among-Us reference distributions on the MatrixChat column timeline "
                        "(1 column = 1 token slot). Bands are mean +- k SD in the stated space; for "
                        "space=log the band is exp(log_mean +- k log_std) and the mean line is the geometric mean."),
        "source": {"raw_dir": args.raw_dir, "tokenizer": args.model_path, "split": args.split,
                   "converter": "data.adapters.werewolf -> data.overlap_cleaner.clean_timed_conversation "
                                "(keep=3 tokens, gap 0.05s) -> data.convert._render_timed_columns "
                                "(pause_threshold=1s, quantum=1s, max_pause_columns=8)",
                   "overlap_cleaning": clean, "prelude": "excluded",
                   "ego4d_clip_resets_unrolled": unroll,
                   "games_with_clip_resets": sum(d["clip_resets"] > 0 for d in days if in_split(d)),                   "n_games": sum(in_split(d) for d in per_day),
                   "n_games_by_collection": {c: sum(in_split(d) and d["collection"] == c for d in per_day)
                                             for c in ("Youtube", "Ego4D")},
                   "players_per_game": _count([len(d["players"]) for d in days if in_split(d)]),
                   "raw_same_second_onset_share": _mean([d["raw_onsets_same_second"] for d in days if in_split(d)]),
                   "prelude_mismatches": bad,
                   "name_mentions_exclude": list(ONUW_ROLE_WORDS)},
        "metrics": summaries,
        "by_split": {sp: {k: _brief(v, METRICS[k][1], METRICS[k][2])
                          for k, v in _subset(per_day, lambda d, sp=sp: d["split"] == sp).items()}
                     for sp in ("train", "validation", "test")},
        "by_collection": {c: {k: _brief(v, METRICS[k][1], METRICS[k][2])
                              for k, v in _subset(per_day, lambda d, c=c: in_split(d) and d["collection"] == c).items()}
                          for c in ("Youtube", "Ego4D")},
    }

    if not args.skip_variants:
        for name, kw in (("as_trained_timeline", dict(clean=True, unroll_resets=False)),
                         ("uncleaned_timeline", dict(clean=False, unroll_resets=unroll))):
            v_days, _ = load_human_days(args.raw_dir, tokenize, log=lambda *a: None, **kw)
            _vv, v_per_day = measure(v_days, decode, exclude_names=ONUW_ROLE_WORDS)
            report[name] = {k: _brief(v, METRICS[k][1], METRICS[k][2])
                            for k, v in _subset(v_per_day, in_split).items()}
            report[name]["_variant"] = kw

    overlay_vals = None
    if args.overlay:
        if os.path.isdir(args.overlay):
            o_days, n_files = load_overlay_days(args.overlay)
            print(f"overlay: {len(o_days)} days from {n_files} files in {args.overlay}")
            if o_days:
                overlay_vals, _ = measure(o_days, decode)
                report["overlay"] = {"dir": os.path.abspath(args.overlay), "label": args.overlay_label,
                                     "n_days": len(o_days), "metrics": {}}
                for key, (level, space, bounds, _l) in METRICS.items():
                    o = [v for v in overlay_vals[key] if v is not None]
                    s = cm.summarize(o, space=space, bounds=bounds)
                    entry = {k: s.get(k) for k in ("n", "mean", "std", "percentiles")}
                    for k in (1, 2):
                        band = summaries[key].get(f"band_k{k}")
                        if band and o:
                            entry[f"frac_outside_human_k{k}"] = sum(cm.band_violation(v, band) > 0 for v in o) / len(o)
                    report["overlay"]["metrics"][key] = entry
        else:
            print(f"[warn] overlay dir {args.overlay} does not exist; plotting human only")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "human_bands.json"), "w") as f:
        json.dump(report, f, indent=1)
    overview = make_plots(args.out_dir, human_vals, summaries, overlay_vals, args.overlay_label, args.split)
    print(f"wrote {os.path.join(args.out_dir, 'human_bands.json')} and {overview} in {time.time() - t0:.0f}s")
    _print_table(summaries)
    return report


def _count(xs):
    out: Dict[str, int] = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return dict(sorted(out.items()))


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _print_table(summaries):
    print(f"{'metric':32s} {'space':6s} {'n':>6s} {'mean':>8s} {'std':>8s} {'p10':>8s} {'p90':>8s}  k1 band            k2 band")
    for key, s in summaries.items():
        if not s.get("n"):
            continue
        p = s["percentiles"]
        b1, b2 = s["band_k1"], s["band_k2"]
        print(f"{key:32s} {s['space']:6s} {s['n']:6d} {s['mean']:8.3f} {s['std']:8.3f} {p['10']:8.3f} {p['90']:8.3f}"
              f"  [{b1[0]:.3f}, {b1[1]:.3f}]  [{b2[0]:.3f}, {b2[1]:.3f}]")


if __name__ == "__main__":
    main()

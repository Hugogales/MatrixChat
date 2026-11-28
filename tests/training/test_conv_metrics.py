"""Hand-built column grids for training.werewolf_rl.conv_metrics and the human-bands script."""

import json
import math
import os

import pytest

from training.werewolf_rl import conv_metrics as cm

VOCAB = {1: " I", 2: " think", 3: " Bob", 4: " is", 5: " the", 6: " wolf", 7: " no", 8: " Ann",
         9: " lies", 10: " yes", 11: " ok", 12: "."}
NAMES = ["Ann", "Bob", "Cid"]
LOOSE = cm.MetricConfig(min_bigrams_distinct=1, min_tokens_filler=1, min_ngrams_self_rep=1)


def decode(ids):
    return "".join(VOCAB[i] for i in ids)


def _cols(spec):
    """``spec``: list of strings like "0:1 1:7" (agent:token pairs), "" = silent column."""
    return [{int(a): int(t) for a, t in (p.split(":") for p in s.split())} for s in spec]


# A: "I think Bob is the wolf" | 2 silent | B: "no Ann lies." | 1 silent | A: "yes ok"
ALTERNATING = _cols(["0:1", "0:2", "0:3", "0:4", "0:5", "0:6", "", "",
                     "1:7", "1:8", "1:9", "1:12", "", "0:10", "0:11"])
# 1-token fragments, A and B alternating with no silence.
BURST = _cols(["0:10", "1:7", "0:11", "1:7", "0:10", "1:7", "0:11"])
# A talks c0-c7; C overlaps at c1; B barges in at c3 (A already 3 columns in)
# for 3 columns; silence at c8; B again c9-c10 with C joining at c10.
OVERLAP = _cols(["0:1", "0:2 2:10", "0:3", "0:4 1:7", "0:5 1:7", "0:6 1:7", "0:12", "0:11", "",
                 "1:10", "1:11 2:11"])


def test_alternating_conversation():
    m = cm.day_metrics(ALTERNATING, decode, names=NAMES[:2], cfg=LOOSE)
    a, b, g = m["players"][0], m["players"][1], m["game"]
    assert [(u["agent"], u["tokens"], u["words"]) for u in m["utterances"]] == [(0, 6, 6), (1, 4, 3), (0, 2, 2)]
    assert a["n_utterances"] == 2 and b["n_utterances"] == 1
    assert a["mean_utterance_words"] == 4 and a["mean_utterance_tokens"] == 4
    assert a["short_utterance_share"] == 0.5 and b["short_utterance_share"] == 0.0
    assert a["overlap_rate"] == 0 and a["interruption_rate"] == 0
    assert m["own_gaps"] == {0: [7], 1: []}
    assert a["mean_own_gap"] == 7 and b["mean_own_gap"] is None
    assert a["speaking_share"] == pytest.approx(8 / 12) and a["relative_share"] == pytest.approx(16 / 12)
    assert a["name_mention_rate"] == 0.5 and b["name_mention_rate"] == 1.0
    assert a["name_mentions_per_100_words"] == pytest.approx(12.5)
    assert a["distinct_2"] == 1.0 and a["filler_share"] == pytest.approx(1 / 8) and a["self_repetition"] == 0.0
    assert m["silence_gaps"] == [2, 1] and m["overlap_lengths"] == []
    assert g["day_length"] == 15 and g["silence_fraction"] == pytest.approx(3 / 15)
    assert g["speaking_gini"] == pytest.approx(1 / 6)
    assert g["overlap_rate"] == 0 and g["interruption_rate"] == 0


def test_burst_fragment_conversation():
    m = cm.day_metrics(BURST, decode, names=NAMES[:2], cfg=LOOSE)
    a, b = m["players"][0], m["players"][1]
    assert len(m["utterances"]) == 7 and all(u["tokens"] == 1 for u in m["utterances"])
    assert a["short_utterance_share"] == 1.0 and b["short_utterance_share"] == 1.0
    assert a["mean_utterance_words"] == 1.0
    assert m["own_gaps"] == {0: [1, 1, 1], 1: [1, 1]}
    assert m["silence_gaps"] == [] and m["game"]["silence_fraction"] == 0
    assert a["filler_share"] == 0.5 and b["filler_share"] == 1.0
    assert a["self_repetition"] == 0.0  # one 4-gram: (yes, ok, yes, ok)
    assert b["self_repetition"] is None  # 3 tokens, no 4-gram
    assert a["distinct_2"] is None  # no within-utterance bigrams
    assert m["game"]["speaking_gini"] == pytest.approx(1 / 14)
    assert a["name_mention_rate"] == 0.0


def test_heavy_overlap_conversation():
    m = cm.day_metrics(OVERLAP, decode, names=NAMES, cfg=LOOSE)
    p = m["players"]
    assert m["overlap_lengths"] == [1, 3, 1]
    assert p[0]["overlap_rate"] == 0.5 and p[1]["overlap_rate"] == 0.8 and p[2]["overlap_rate"] == 1.0
    assert p[1]["interruption_rate"] == 0.5  # c3 barge-in counts; c9 start (nobody talking) doesn't
    assert p[2]["interruption_rate"] == 0.0  # c1 (A only 1 col in) and c10 (B only 1 col in)
    assert p[0]["interruption_rate"] == 0.0
    flags = [(u["agent"], u["start"], u["interruption"]) for u in m["utterances"]]
    assert flags == [(0, 0, False), (2, 1, False), (1, 3, True), (1, 9, False), (2, 10, False)]
    assert m["silence_gaps"] == [1]
    assert m["game"]["overlap_rate"] == pytest.approx(10 / 15)
    assert m["game"]["overlap_columns_fraction"] == pytest.approx(5 / 11)
    assert m["game"]["interruption_rate"] == pytest.approx(1 / 5)
    # A stricter mid-utterance threshold drops the barge-in.
    strict = cm.MetricConfig(interrupt_min_run=4)
    assert cm.day_metrics(OVERLAP, decode, names=NAMES, cfg=strict)["players"][1]["interruption_rate"] == 0.0


def test_silent_player_counts_in_share_and_gini():
    m = cm.day_metrics(ALTERNATING, decode, names=NAMES, cfg=LOOSE)  # Cid never speaks
    assert m["players"][2] == {"n_utterances": 0, "speaking_columns": 0, "speaking_share": 0.0,
                               "relative_share": 0.0}
    # Gini over [0, 4, 8]
    assert m["game"]["speaking_gini"] == pytest.approx(4 / 9)
    assert m["game"]["n_players"] == 3


def test_self_repetition_and_name_exclusion():
    rep = _cols(["0:10", "0:11", "0:10", "0:11", "0:10", "0:11"])
    m = cm.day_metrics(rep, decode, names=["Ann", "Bob"], players=[0, 1], cfg=LOOSE)
    assert m["players"][0]["self_repetition"] == pytest.approx(1 / 3)
    assert m["players"][0]["distinct_2"] == pytest.approx(2 / 5)
    cfg = cm.MetricConfig(min_bigrams_distinct=1, min_tokens_filler=1, min_ngrams_self_rep=1, exclude_names=("Bob",))
    m = cm.day_metrics(ALTERNATING, decode, names=NAMES[:2], cfg=cfg)
    assert m["players"][0]["name_mention_rate"] is None  # its only other name is excluded
    # Minimum-text thresholds return None.
    assert cm.day_metrics(ALTERNATING, decode, names=NAMES[:2])["players"][0]["distinct_2"] is None


def test_input_formats_agree():
    torch = pytest.importorskip("torch")
    A, T = 3, len(OVERLAP)
    ids = torch.zeros(1, A, T, dtype=torch.long)
    act = torch.zeros(1, A, T, dtype=torch.bool)
    for c, col in enumerate(OVERLAP):
        for a, t in col.items():
            ids[0, a, c], act[0, a, c] = t, True
    assert cm.columns_from_matrix(ids, act) == OVERLAP
    assert cm.columns_from_matrix(ids[0].tolist(), act[0].tolist(), start=2, end=5) == OVERLAP[2:5]
    assert cm.columns_from_example({"input_ids": ids[0].tolist(), "input_activity_mask": act[0].int().tolist()}) == OVERLAP
    as_lists = [[col.get(a) for a in range(A)] for col in OVERLAP]
    assert cm.normalize_columns(as_lists) == OVERLAP
    result = _fake_game_result(torch)
    days = cm.days_from_game_result(result)
    assert len(days) == 1 and days[0]["columns"] == OVERLAP and days[0]["players"] == [0, 1, 2]


def test_summarize_bands():
    s = cm.summarize([1, 2, 3, 4], bounds=(0, 4.0))
    assert s["mean"] == 2.5 and s["std"] == pytest.approx(math.sqrt(5 / 3))
    assert s["band_k1"] == pytest.approx([2.5 - math.sqrt(5 / 3), 2.5 + math.sqrt(5 / 3)])
    assert s["band_k2"] == pytest.approx([0.0, 4.0])  # clipped both sides
    assert s["percentiles"]["50"] == 2.5 and s["percentiles"]["25"] == pytest.approx(1.75)
    s = cm.summarize([1, math.e, math.e ** 2], space="log")
    assert s["log_mean"] == pytest.approx(1) and s["log_std"] == pytest.approx(1)
    assert s["band_k1"] == pytest.approx([1, math.e ** 2])
    assert cm.band_violation(5, [1, 3]) == 2 and cm.band_violation(2, [1, 3]) == 0
    assert cm.gini([1, 1, 1]) == pytest.approx(0) and cm.gini([0, 0, 1]) == pytest.approx(2 / 3)


# ----------------------------------------------------------------------------
# Script: human rendering helpers and the --overlay path
# ----------------------------------------------------------------------------
def _fake_game_result(torch):
    pre = 4  # prelude columns before the discussion span
    A, T = 3, pre + len(OVERLAP) + 2
    ids = torch.zeros(1, A, T, dtype=torch.long)
    act = torch.zeros(1, A, T, dtype=torch.bool)
    for c in range(pre):
        ids[0, c % A, c], act[0, c % A, c] = 1, True
    for c, col in enumerate(OVERLAP):
        for a, t in col.items():
            ids[0, a, pre + c], act[0, a, pre + c] = t, True
    ids[0, 0, T - 1], act[0, 0, T - 1] = 7, True  # vote prompt after the span
    return {"names": NAMES, "rollout": {"input_ids": ids, "activity": act},
            "events": {"names": NAMES, "days": [{"day": 1, "alive": [0, 1, 2], "votes": []}],
                       "discussion_spans": [{"day": 1, "start": pre, "end": pre + len(OVERLAP),
                                             "opener": 0, "free": True}]}}


def test_unroll_clip_resets():
    from scripts.analysis.werewolf_human_bands import unroll_clip_resets

    game = {"Dialogue": [{"timestamp": t} for t in ("02:46", "02:50", "02:49", "04:19", "00:00", "00:05")]}
    out, resets = unroll_clip_resets(game)
    assert resets == 1
    assert [d["timestamp"] for d in out["Dialogue"]] == ["02:46", "02:50", "02:49", "04:19", "04:20", "04:25"]
    assert game["Dialogue"][4]["timestamp"] == "00:00"  # input untouched


def test_human_day_columns_drops_prelude():
    from data.adapters import werewolf as ww
    from data.convert import ConvertConfig
    from scripts.analysis.werewolf_human_bands import human_day_columns

    vocab = {}

    def tokenize(text):
        return [vocab.setdefault(w, len(vocab) + 1) for w in text.split()]

    game = {"YT_ID": "x", "Game_ID": "G1", "playerNames": ["P", "Q"], "startRoles": ["Werewolf", "Seer"],
            "Dialogue": [{"speaker": "P", "timestamp": "00:10", "utterance": "hello there"},
                         {"speaker": "Q", "timestamp": "00:13", "utterance": "hi"},
                         {"speaker": "P", "timestamp": "00:13", "utterance": "ok"}]}
    conv = ww._to_conversation(game, "train")
    cfg = ConvertConfig(permute_agents=False, clean_timed_overlaps=True, werewolf_overlap_keep_tokens=3)
    cols, ok = human_day_columns(conv, tokenize, cfg)
    w = {v: k for k, v in vocab.items()}
    named = [{a: w[t] for a, t in c.items()} for c in cols]
    # 3 s gap -> 2.6 s silence -> ceil(1.6) = 2 pause columns; the same-second pair overlaps.
    assert ok and named == [{0: "hello"}, {0: "there"}, {}, {}, {1: "hi", 0: "ok"}]


def test_overlay_path(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    from scripts.analysis import werewolf_human_bands as hb

    torch.save(_fake_game_result(torch), tmp_path / "v000001_host_gpu_1.pt")
    simple = {"names": NAMES[:2], "days": [{"columns": [{str(a): t for a, t in c.items()} for c in ALTERNATING]}]}
    (tmp_path / "simple.json").write_text(json.dumps(simple))
    (tmp_path / "transcript_only.json").write_text(json.dumps({"phases": []}))
    days, n_files = hb.load_overlay_days(str(tmp_path), log=lambda *a: None)
    assert n_files == 3 and len(days) == 2
    vals, _ = hb.measure(days, decode)
    assert sorted(vals["overlap_length"]) == [1, 1, 3]
    assert sorted(vals["day_length"]) == [11, 15]

    human, _ = hb.measure([{"columns": BURST, "names": NAMES[:2]}, {"columns": ALTERNATING, "names": NAMES[:2]}],
                          decode)
    summaries = {k: cm.summarize(human[k], space=sp, bounds=b) for k, (_l, sp, b, _x) in hb.METRICS.items()}
    out = tmp_path / "out"
    overview = hb.make_plots(str(out), human, summaries, vals, "toy model")
    assert os.path.isfile(overview)
    assert os.path.isfile(out / "plots" / "utterance_words.png")

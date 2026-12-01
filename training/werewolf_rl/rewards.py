"""The three reward/loss pillars of WEREWOLF_RL_PLAN.md, computed from one game.

Pillar 1 (conversation hygiene) is a penalty-only *differentiable* loss on the
activity head and the vocab head, so this module provides the per-action
realized floor state (non-differentiable counters from the game that was
actually played) plus :func:`floor_penalty`, which turns the policy's current
speak probabilities into the penalty.

Pillar 2 (good round) and Pillar 3 (good game) are scalar rewards from the
game's events: :func:`round_rewards`, :func:`game_rewards`, and
:func:`turn_step_rewards`, which places them on each agent's turns.

Where the plan leaves a detail open, the choice made here is documented on the
config field that controls it.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import torch

ROLE_WORDS = ("Werewolf", "Werewolves", "Seer", "Doctor", "Villager", "Villagers", "Minion", "vote",
              "votes", "voted", "Wolf", "wolf")


@dataclass
class RewardConfig:
    # Pillar 1: human-band direct speaking loss ("bands", run2 default) vs legacy "floor" (run1).
    conv_loss_mode: str = "bands"
    band_weight: float = 0.05
    band_overlap_hi: float = 0.185      # human overlap_rate k=2 upper (mean 0.048, sd 0.0685)
    band_overlap_sd: float = 0.0685
    band_interrupt_hi: float = 0.068    # human interruption_rate k=2 upper (mean 0.014, sd 0.027)
    band_interrupt_sd: float = 0.027
    band_utt_len_lo: float = 4.5        # human player_mean_utterance_words k=2 lower (~3.15w * 1.4)
    band_utt_len_hi: float = 22.0       # SFT p90=20.3 tokens; prevents monologues without pushing SFT
    band_utt_len_sd: float = 3.0
    band_short_hi: float = 0.45         # human short_utterance_share k=2 upper (mean 0.204, sd 0.122)
    band_short_sd: float = 0.122
    band_short_tokens: int = 3          # <=3 tokens (~<=2 words)
    band_rel_share_lo: float = 0.10     # human relative_share k=2 [0.10, 1.90] (mean 1.0, sd 0.45)
    band_rel_share_hi: float = 1.90
    band_rel_share_sd: float = 0.45
    band_rel_share_mode: str = "linear"  # "linear" (default) or "log" (symmetric push for silent players)
    band_max_utt_tokens: float = 35.0   # human utterance_tokens k=2 upper (35.1)
    band_max_utt_sd: float = 10.0
    band_silence_hi: float = 0.202      # human silence_fraction k=2 upper (mean 0.147, sd 0.028)
    band_silence_sd: float = 0.028
    # Unforced early-day consecutive-silence hinge: penalizes dead air (>= grace cols) only before
    # band_early_silence_cols so conversations stay alive organically without forced rescues (0 = off).
    band_early_silence_cols: int = 0
    band_early_silence_schedule: str = ""  # optional 'start:end:steps' ramp for band_early_silence_cols
    band_early_silence_grace: float = 2.0
    band_early_silence_weight: float = 1.0
    # Pool band_rel_share and band_interrupt across short days (< band_min_day_cols) to eliminate
    # small-denominator bias during early curriculum stages (0 = legacy per-day always).
    band_min_day_cols: int = 0
    band_filler_hi: float = 0.18        # human filler_share k=2=0.158 + headroom; crushes token spam
    band_filler_sd: float = 0.025
    lambda_filler: float = 0.03
    # Legacy Pillar 1 floor thresholds (plan section 4.1, used when conv_loss_mode="floor").
    overlap_grace: float = 5.0      # 1..5 tokens of overlap = 0 penalty
    overlap_tau: float = 4.0
    overlap_max_weight: float = 3.5
    speak_grace: float = 30.0       # 1..30 tokens per turn = 0 penalty
    speak_tau: float = 40.0
    monopoly_len_weight: float = 1.5
    share_cap: float = 0.45         # <=45% of the day's discussion tokens = 0 penalty
    share_weight: float = 2.0
    # Not in the plan: the round-share term only counts once the day's discussion
    # has this many spoken tokens. Without it the first speaker of every day holds
    # 100% share on token 1 and is penalized just for opening the floor.
    share_min_tokens: int = 30
    silence_grace: float = 3.0      # 1..3 silent columns = 0 penalty
    silence_tau: float = 8.0
    silence_max_weight: float = 1.5
    # Text penalties (unlikelihood on the vocab head). The plan names no weights;
    # 0.03 matches the SFT run's lambda_repetition_penalty.
    lambda_rep: float = 0.03
    lambda_echo: float = 0.03
    # Unlikelihood on off-table names (from RANDOM_NAME_POOL \ table_names) and
    # non-existent One-Night-Ultimate-Werewolf role words (Tanner, Robber, ...).
    # 0.0 = off (default for backward compatibility).
    lambda_invalid_vocab: float = 0.0
    # Self-repetition = continuing a 4-gram the agent already said this game
    # (the plan's "within-agent repeated 4-grams").
    self_rep_ngram: int = 4
    # Cross-agent echo = continuing a 2-token span another agent said in the
    # last 32 columns; player names and role words are exempt.
    echo_window: int = 32
    # Pillar 2 internal split (plan section 4.2).
    w_suspicion: float = 0.50
    w_vote: float = 0.50
    # Pillar 3 (ints, not bools, so they work as CLI flags).
    # 1 = each team splits its +-1 across its members, so S_win sums to 0 over the table.
    win_split: int = 0
    # 1 = a game decided by a lot drawn at its final vote scores the expected outcome over
    # the tied draws instead of the realized one (a pure coin flip scores 0).
    win_lot_expected: int = 0


# ----------------------------------------------------------------------------
# Pillars 2 and 3
# ----------------------------------------------------------------------------
def vote_score(roles, voter, target):
    """S_vote of one ballot: +1 for voting the other team, -1 for your own."""
    wolf_voter = roles[voter] == "Werewolf"
    wolf_target = roles[target] == "Werewolf"
    return 1.0 if wolf_voter != wolf_target else -1.0


def round_rewards(events, cfg: RewardConfig):
    """``{(seat, day): {"s_suspicion", "s_vote", "r_round"}}`` for every day ballot.

    Round d = Day d + Night d. S_suspicion is computed from the votes cast
    against the player in Day d's vote. The Seer's S_vote averages its day
    ballot with its Night-d look (+1 for a not-yet-checked player, -1 for a
    re-check).
    """
    roles = events["roles"]
    out = {}
    for day_ev in events["days"]:
        d = day_ev["day"]
        n_alive = len(day_ev["alive"])
        against = Counter(target for _, target in day_ev["votes"])
        for voter, target in day_ev["votes"]:
            s_susp = 1.0 - 2.0 * against[voter] / max(1, n_alive - 1)
            out[(voter, d)] = {"s_suspicion": s_susp, "s_vote": vote_score(roles, voter, target)}
    for night_ev in events["nights"]:
        if night_ev.get("seer"):
            seer, _target, new_info = night_ev["seer"]
            key = (seer, night_ev["night"])
            look = 1.0 if new_info else -1.0
            if key in out:
                out[key]["s_vote"] = 0.5 * (out[key]["s_vote"] + look)
    for vals in out.values():
        vals["r_round"] = cfg.w_suspicion * vals["s_suspicion"] + cfg.w_vote * vals["s_vote"]
    return out


def _team(role):
    return "Werewolves" if role == "Werewolf" else "Village"


def lot_win_probabilities(events):
    """``{team: P(win)}`` over the tied draws when the game's final vote was settled by lot
    and every possible draw would have ended the game; None otherwise (the realized
    outcome stands, e.g. when another draw would have let the game go on)."""
    from .game import check_winner

    days = events.get("days") or []
    if not days or events.get("winner") is None or not days[-1].get("tied"):
        return None
    last = days[-1]
    if events.get("nights") and events["nights"][-1].get("night", 0) >= last["day"]:
        return None  # the game ended after a later night, not at this vote
    rule = events.get("werewolves_win", "all_dead")
    outcomes = [check_winner([s for s in last["alive"] if s != c], events["roles"], rule) for c in last["tied"]]
    if any(w is None for w in outcomes):
        return None
    return {team: outcomes.count(team) / len(outcomes) for team in ("Village", "Werewolves")}


def game_rewards(events, cfg: RewardConfig | None = None):
    """S_win per seat: +1 if the seat's team won, -1 if it lost, 0 if nobody won.

    ``cfg.win_lot_expected`` replaces a lot-decided outcome by its expectation;
    ``cfg.win_split`` divides each seat's value by its team's size.
    """
    cfg = cfg or RewardConfig()
    winner = events["winner"]
    probs = lot_win_probabilities(events) if cfg.win_lot_expected else None
    if probs is None:
        probs = {} if winner is None else {winner: 1.0}
    teams = [_team(role) for role in events["roles"]]
    out = []
    for team in teams:
        other = "Village" if team == "Werewolves" else "Werewolves"
        s = probs.get(team, 0.0) - probs.get(other, 0.0)
        out.append(s / teams.count(team) if cfg.win_split else s)
    return out


def turn_step_rewards(turns, events, cfg: RewardConfig):
    """Per-turn step rewards ``(r_round_step, r_game_step)``, both lists over ``turns``.

    ``r_round`` for round d lands on the agent's last turn of round d; S_win
    lands on the agent's last turn of the game (plan section 5.2).
    """
    rounds = round_rewards(events, cfg)
    wins = game_rewards(events, cfg)
    r_round = [0.0] * len(turns)
    r_game = [0.0] * len(turns)
    last_in_round, last_overall = {}, {}
    for i, turn in enumerate(turns):
        a = turn["agent"]
        key = (a, turn["day"])
        if key not in last_in_round or turns[last_in_round[key]]["start"] < turn["start"]:
            last_in_round[key] = i
        if a not in last_overall or turns[last_overall[a]]["start"] < turn["start"]:
            last_overall[a] = i
    for key, i in last_in_round.items():
        if key in rounds:
            r_round[i] = rounds[key]["r_round"]
    for a, i in last_overall.items():
        r_game[i] = wins[a]
    return r_round, r_game


def discounted_gae(rewards, values, gamma, lam):
    """GAE over one agent's turn sequence; the value after the last turn is 0."""
    advantages = [0.0] * len(rewards)
    running = 0.0
    for u in reversed(range(len(rewards))):
        next_value = values[u + 1] if u + 1 < len(rewards) else 0.0
        delta = rewards[u] + gamma * next_value - values[u]
        running = delta + gamma * lam * running
        advantages[u] = running
    return advantages


# ----------------------------------------------------------------------------
# Pillar 1: floor state and penalty
# ----------------------------------------------------------------------------
def floor_states(activity, spans, speaks, cfg: RewardConfig):
    """Realized floor counters before each free-discussion speak decision.

    ``activity``: ``[A, T]`` bool matrix of the played game. ``spans``: the
    free-discussion column ranges. ``speaks``: recorded speak actions; one
    decided at ``src`` chooses column ``src + 1``, so it sees the state after
    column ``src``. Returns a dict of lists aligned with ``speaks``:

    * ``omega`` -- consecutive columns the agent has been overlapping without
      floor protection. The floor owner (the sole speaker before an overlap
      began) is protected while its own run is within ``speak_grace``.
    * ``run`` -- the agent's current consecutive speaking run (its turn length).
    * ``share`` -- its fraction of the day's discussion tokens so far (0 until
      ``share_min_tokens`` tokens have been spoken).
    * ``silence`` -- consecutive all-silent columns at the table.
    * ``not_last`` -- 1 unless the agent spoke in the most recent spoken column.
    """
    activity = activity.bool().cpu()
    num_agents = activity.shape[0]
    wanted = {}
    for i, s in enumerate(speaks):
        wanted.setdefault(s["src"], []).append(i)
    out = {k: [0.0] * len(speaks) for k in ("omega", "run", "share", "silence", "not_last", "other_mid",
                                             "other_forced", "any_forced", "forced_tok")}
    out["day"] = [-1.0] * len(speaks)

    free_day = 0
    for span in spans:
        if not span.get("free", True):
            continue
        day_id = float(free_day)
        free_day += 1
        run = [0] * num_agents
        omega = [0] * num_agents
        tokens = [0] * num_agents
        forced_count = [0] * num_agents
        day_decisions = [[] for _ in range(num_agents)]
        total = 0
        silence = 0
        owner = None
        last = {span.get("opener")}

        def emit(src):
            nxt = src + 1
            idxs = wanted.get(src, [])
            if nxt < span["end"]:
                speakers_next = [a for a in range(num_agents) if activity[a, nxt]]
                recorded_next = {speaks[i]["agent"] for i in idxs}
                forced_next = {a for a in speakers_next if a not in recorded_next}
                for a in forced_next:
                    forced_count[a] += 1
            else:
                forced_next = set()
            any_f = 1.0 if forced_next else 0.0
            for i in idxs:
                a = speaks[i]["agent"]
                out["omega"][i] = float(omega[a])
                out["run"][i] = float(run[a])
                out["share"][i] = tokens[a] / total if total >= cfg.share_min_tokens else 0.0
                out["silence"][i] = float(silence)
                out["not_last"][i] = 0.0 if a in last else 1.0
                out["other_mid"][i] = 1.0 if any(b != a and run[b] >= 3 for b in range(num_agents)) else 0.0
                out["other_forced"][i] = 1.0 if any(b != a for b in forced_next) else 0.0
                out["any_forced"][i] = any_f
                out["day"][i] = day_id
                day_decisions[a].append(i)

        emit(span["start"] - 1)
        for c in range(span["start"], span["end"]):
            speakers = [a for a in range(num_agents) if activity[a, c]]
            silence = 0 if speakers else silence + 1
            for a in range(num_agents):
                run[a] = run[a] + 1 if a in speakers else 0
            if len(speakers) == 1:
                owner = speakers[0]
            elif not speakers or owner not in speakers:
                owner = None  # silence, or a collision with no prior owner
            for a in range(num_agents):
                if len(speakers) > 1 and a in speakers:
                    protected = a == owner and run[a] <= cfg.speak_grace
                    omega[a] = 0 if protected else omega[a] + 1
                else:
                    omega[a] = 0
            for a in speakers:
                tokens[a] += 1
            total += len(speakers)
            if speakers:
                last = set(speakers)
            emit(c)
        for a in range(num_agents):
            if day_decisions[a] and forced_count[a]:
                per = float(forced_count[a]) / len(day_decisions[a])
                for i in day_decisions[a]:
                    out["forced_tok"][i] = per
    return out


def floor_penalty(q, p_other, state, cfg: RewardConfig):
    """Per-decision Pillar 1 floor penalty (>= 0), differentiable in ``q``.

    ``q``: the policy's P(speak) for each decision; ``p_other``: probability
    that some other living agent speaks in the same column (pass it detached,
    so the penalty is attributed only to the intruding agent); ``state``:
    tensors from :func:`floor_states`.
    """
    omega, run, share, silence, not_last = (state[k] for k in ("omega", "run", "share", "silence", "not_last"))
    relu = torch.relu
    overlap = cfg.overlap_max_weight * (1 - torch.exp(-relu(omega - cfg.overlap_grace) / cfg.overlap_tau))
    overlap = overlap * q * p_other
    monopoly = (cfg.monopoly_len_weight * (1 - torch.exp(-relu(run - cfg.speak_grace) / cfg.speak_tau))
                + cfg.share_weight * relu((share - cfg.share_cap) / 0.25)) * q
    silent = cfg.silence_max_weight * (1 - torch.exp(-relu(silence - cfg.silence_grace) / cfg.silence_tau))
    silent = silent * not_last * (1 - share) * (1 - q)
    return overlap + monopoly + silent


def band_hinge(val, lo, hi, scale, linear_at=3.0):
    """Differentiable hinge outside ``[lo, hi]`` in SD units: exact 0 inside, ``z^2`` up to
    ``linear_at`` SD past the edge, linear beyond so gradients stay bounded and nonzero."""
    below = torch.relu(lo - val) if lo is not None else torch.zeros_like(val)
    above = torch.relu(val - hi) if hi is not None else torch.zeros_like(val)
    z = (below + above) / max(scale, 1e-6)
    return torch.where(z <= linear_at, z * z, (2.0 * linear_at) * z - linear_at * linear_at)


def band_speaking_loss(q, p_other, spk_agent, spk_group, state, cfg: RewardConfig):
    """Human-band direct speaking loss (differentiable in ``q = P(speak)``), zero inside bands.

    Evaluates expected per-player-day speaking statistics from the current
    policy's ``q`` over the game's free-discussion columns:
      * overlap_rate (upper): allows human-level overlap and short backchannels
      * interruption_rate (upper): starting while another speaker has run >= 3
      * mean_utterance_tokens (both): catches 1-3-token burst gaming AND monologues
      * short_utterance_share (upper): allows occasional "I agree", catches burst spam
      * relative_share (both): prevents one player hogging or going silent
      * max_utt_tokens (upper): caps individual runaway turns past 35 tokens
      * silence_fraction (upper): prevents dead air without forcing artificial pauses

    Returns ``(loss_scalar, components_dict)`` where ``components_dict`` holds
    the unweighted mean hinge per band (for logging).
    """
    zero = q.new_zeros(())
    names = ("band_overlap", "band_interrupt", "band_utt_len", "band_short_share",
             "band_rel_share", "band_max_utt", "band_silence", "band_early_silence")
    if not q.numel() or "day" not in state:
        return zero, {k: 0.0 for k in names}
    day = state["day"]
    run = state["run"]
    other_mid = state["other_mid"]
    other_forced = state.get("other_forced")
    any_forced = state.get("any_forced")
    forced_tok = state.get("forced_tok")
    po_eff = torch.where(other_forced > 0.5, torch.ones_like(p_other), p_other) if other_forced is not None else p_other
    days = sorted(int(d) for d in day.unique().tolist() if d >= 0)
    if not days:
        return zero, {k: 0.0 for k in names}

    def _rel_share_hinge(rel_share):
        if cfg.band_rel_share_mode == "log":
            eps = 0.20
            val = torch.log(rel_share.clamp(min=0.0) + eps)
            lo = math.log(max(cfg.band_rel_share_lo, 0.25) + eps)
            hi = math.log(cfg.band_rel_share_hi + eps)
            return band_hinge(val, lo, hi, cfg.band_rel_share_sd)
        return band_hinge(rel_share, cfg.band_rel_share_lo, cfg.band_rel_share_hi, cfg.band_rel_share_sd)

    buckets = {k: [] for k in names}
    short_rel_spk, short_rel_eq = {}, {}
    short_int_num, short_int_den = [], []
    for d in days:
        m_d = day == float(d)
        agents = spk_agent[m_d].unique().tolist()
        if not agents:
            continue
        grps = spk_group[m_d]
        uniq_g, inv = torch.unique(grps, return_inverse=True)
        day_n_cols = int(uniq_g.numel())
        is_short_day = cfg.band_min_day_cols > 0 and day_n_cols < cfg.band_min_day_cols

        day_forced = forced_tok[m_d].sum() if forced_tok is not None else zero
        day_tot = (q[m_d].sum() + day_forced).detach()
        n_alive = len(agents)
        for a in agents:
            m = m_d & (spk_agent == a)
            qa, poa, runa = q[m], po_eff[m], run[m]
            ft_a = forced_tok[m].sum() if forced_tok is not None else zero
            exp_spk_rec = qa.sum()
            exp_spk_tot = exp_spk_rec + ft_a
            # Overlap rate (detached denominator so talking more cannot dilute overlap).
            ov_rate = (qa * poa).sum() / exp_spk_rec.detach().clamp(min=5.0)
            buckets["band_overlap"].append(band_hinge(ov_rate, None, cfg.band_overlap_hi, cfg.band_overlap_sd))
            # Mean utterance length & short-utterance share while speaking.
            spk = runa >= 1
            if int(spk.sum()) >= 3:
                p_stop = (1.0 - qa[spk]).mean().clamp(min=0.01)
                if float(ft_a) > 0.0:
                    # --turn_end sentence: stop decisions only happen at sentence boundaries, so
                    # multiply by average tokens per sentence segment.
                    seg_len = (int(spk.sum()) + float(ft_a)) / max(int(spk.sum()), 1)
                    exp_len = seg_len / p_stop
                else:
                    exp_len = 1.0 / p_stop
                buckets["band_utt_len"].append(
                    band_hinge(exp_len, cfg.band_utt_len_lo, cfg.band_utt_len_hi, cfg.band_utt_len_sd))
                tot_stops = (1.0 - qa[spk]).sum().detach().clamp(min=2.0)
                short_m = spk & (runa <= float(cfg.band_short_tokens))
                if short_m.any():
                    short_share = (1.0 - qa[short_m]).sum() / tot_stops
                    buckets["band_short_share"].append(
                        band_hinge(short_share, None, cfg.band_short_hi, cfg.band_short_sd))
            # Relative speaking share (player-count normalized: 1.0 = equal).
            if is_short_day:
                short_rel_spk[a] = short_rel_spk.get(a, zero) + exp_spk_tot
                short_rel_eq[a] = short_rel_eq.get(a, zero) + (day_tot / float(n_alive))
            elif float(day_tot) >= 20.0:
                rel_share = (n_alive * exp_spk_tot) / day_tot
                buckets["band_rel_share"].append(_rel_share_hinge(rel_share))
            # Single-utterance tail guard past human utterance_tokens k=2 upper (35 tokens).
            over = torch.relu(runa - cfg.band_max_utt_tokens) / max(cfg.band_max_utt_sd, 1e-6)
            if bool((over > 0).any()):
                buckets["band_max_utt"].append((over.clamp(max=3.0) * qa).mean())
            else:
                buckets["band_max_utt"].append(zero)

        # Day-level interruption rate: starts while another speaker is mid-turn (run >= 3).
        # Evaluated per day (~25-40 utterances, matching human_bands sample size) so one
        # backchannel ("I agree") by a player with 4 turns/day is not penalized as 25%.
        sil_d = m_d & (run == 0)
        if sil_d.any():
            if is_short_day:
                short_int_num.append((q[sil_d] * other_mid[sil_d]).sum())
                short_int_den.append(q[sil_d].sum())
            else:
                exp_starts = q[sil_d].sum().detach().clamp(min=5.0)
                int_rate = (q[sil_d] * other_mid[sil_d]).sum() / exp_starts
                buckets["band_interrupt"].append(
                    band_hinge(int_rate, None, cfg.band_interrupt_hi, cfg.band_interrupt_sd))

        # Day silence fraction: mean_c prod_{a in c} (1 - q_{a,c}), zeroed on columns with a
        # mid-sentence (unrecorded) speaker so --turn_end sentence doesn't hallucinate silence.
        log_q = torch.log1p(-q[m_d].clamp(0.0, 1.0 - 1e-6))
        col_log_quiet = torch.zeros(uniq_g.numel(), device=q.device, dtype=q.dtype).index_add_(0, inv, log_q)
        col_quiet = torch.exp(col_log_quiet)
        col_forced = None
        if any_forced is not None:
            col_forced = torch.zeros(uniq_g.numel(), device=q.device, dtype=q.dtype).index_add_(0, inv, any_forced[m_d])
            col_quiet = torch.where(col_forced > 0.5, torch.zeros_like(col_quiet), col_quiet)
        sil_frac = col_quiet.mean()
        buckets["band_silence"].append(band_hinge(sil_frac, None, cfg.band_silence_hi, cfg.band_silence_sd))

        # Unforced early-day consecutive-silence hinge: pushes P(speak) up ONLY during dead air
        # (>= band_early_silence_grace silent cols) before band_early_silence_cols, never during speech.
        if cfg.band_early_silence_cols > 0 and "silence" in state:
            col_idx = torch.arange(day_n_cols, device=q.device)
            col_sil = q.new_zeros(day_n_cols)
            col_sil[inv] = state["silence"][m_d]
            early_m = (col_idx < cfg.band_early_silence_cols) & (col_sil >= cfg.band_early_silence_grace)
            if col_forced is not None:
                early_m = early_m & (col_forced <= 0.5)
            if bool(early_m.any()):
                ramp = (col_sil[early_m] - cfg.band_early_silence_grace + 1.0).clamp(max=4.0) / 2.0
                denom = float(max(1, min(day_n_cols, cfg.band_early_silence_cols)))
                early_pen = (ramp * col_quiet[early_m] * col_quiet[early_m]).sum() / denom
                buckets["band_early_silence"].append(cfg.band_early_silence_weight * early_pen)
            else:
                buckets["band_early_silence"].append(zero)

    # Flush pooled short-day bands (eliminates small-sample distortion on short curriculum days).
    if short_rel_spk:
        for a, spk_sum in short_rel_spk.items():
            eq_sum = short_rel_eq[a]
            if float(eq_sum) >= 15.0:
                buckets["band_rel_share"].append(_rel_share_hinge(spk_sum / eq_sum))
    if short_int_num:
        pooled_den = torch.stack(short_int_den).sum().detach().clamp(min=5.0)
        pooled_rate = torch.stack(short_int_num).sum() / pooled_den
        buckets["band_interrupt"].append(
            band_hinge(pooled_rate, None, cfg.band_interrupt_hi, cfg.band_interrupt_sd))

    total = zero
    comp = {}
    for k in names:
        v = torch.stack(buckets[k]).mean() if buckets[k] else zero
        total = total + v
        comp[k] = float(v.detach())
    return cfg.band_weight * total, comp


def filler_penalty_targets(input_ids, activity, tokens, exempt, cfg: RewardConfig):
    """Per token action, ``(targets, weights)`` for over-represented filler tokens.

    If an agent speaks >= 20 tokens and its single most frequent non-exempt
    token exceeds ``cfg.band_filler_hi`` (human k=2 + headroom), returns that
    token as an unlikelihood target weighted by the human-band hinge. Zero
    whenever ``top_share <= cfg.band_filler_hi``.
    """
    input_ids = input_ids.cpu()
    activity = activity.bool().cpu()
    num_agents = activity.shape[0]
    overused = {}
    for a in range(num_agents):
        cols = activity[a].nonzero().flatten().tolist()
        if len(cols) < 20:
            continue
        toks = input_ids[a, cols].tolist()
        top_tok, count = Counter(toks).most_common(1)[0]
        share = count / len(toks)
        if share > cfg.band_filler_hi and top_tok not in exempt:
            z = (share - cfg.band_filler_hi) / max(cfg.band_filler_sd, 1e-6)
            w = z * z if z <= 3.0 else 6.0 * z - 9.0
            overused[a] = (top_tok, float(w))
    targets, weights = [], []
    for action in tokens:
        hit = overused.get(action["agent"])
        if hit is not None:
            targets.append([hit[0]])
            weights.append(hit[1])
        else:
            targets.append([])
            weights.append(0.0)
    return targets, weights


def exempt_token_ids(tokenizer, names):
    """Token ids of player names and role/game words, never counted as an echo."""
    ids = set()
    for word in list(names) + list(ROLE_WORDS):
        for variant in {word, word.lower(), word.capitalize()}:
            for text in (variant, " " + variant):
                ids.update(tokenizer(text, add_special_tokens=False)["input_ids"])
    return ids


def text_penalty_targets(input_ids, activity, tokens, exempt, cfg: RewardConfig):
    """Per token action, the token ids whose probability the text penalties push down.

    Returns ``(self_rep, echo)``, two lists of id lists aligned with ``tokens``:

    * self-repetition: tokens that would continue a ``self_rep_ngram``-gram the
      agent already said earlier in the game;
    * echo: tokens that would continue a 2-token span another agent said in
      the last ``echo_window`` columns (both tokens non-exempt).
    """
    input_ids = input_ids.cpu()
    activity = activity.bool().cpu()
    num_agents, num_cols = activity.shape
    # Each agent's spoken tokens with their columns, in order.
    spoken = []
    for a in range(num_agents):
        cols = activity[a].nonzero().flatten().tolist()
        spoken.append((cols, input_ids[a, cols].tolist()))
    n = cfg.self_rep_ngram
    self_rep, echo = [], []
    for action in tokens:
        a, src = action["agent"], action["src"]
        cols, toks = spoken[a]
        k = _count_upto(cols, src)
        hist = toks[:k]
        reps = set()
        if n > 1 and len(hist) >= n - 1:
            tail = tuple(hist[-(n - 1):])
            for i in range(len(hist) - n + 1):
                if tuple(hist[i:i + n - 1]) == tail:
                    reps.add(hist[i + n - 1])
        self_rep.append(sorted(reps))
        echoes = set()
        # Mid-utterance only: the agent's previous token must be in column src.
        if k and cols[k - 1] == src and hist[-1] not in exempt:
            prev = hist[-1]
            lo = src - cfg.echo_window
            for b in range(num_agents):
                if b == a:
                    continue
                bcols, btoks = spoken[b]
                first = max(1, _count_upto(bcols, lo) + 1)  # first j with bcols[j - 1] > lo
                for j in range(first, _count_upto(bcols, src)):
                    if (bcols[j] == bcols[j - 1] + 1 and btoks[j - 1] == prev
                            and btoks[j] not in exempt):
                        echoes.add(btoks[j])
        echo.append(sorted(echoes))
    return self_rep, echo


def _count_upto(sorted_cols, src):
    """Number of entries <= src in an ascending list."""
    lo, hi = 0, len(sorted_cols)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_cols[mid] <= src:
            lo = mid + 1
        else:
            hi = mid
    return lo


# Roles from One Night Ultimate Werewolf (present in the SFT dataset) that do NOT exist in
# classic Werewolf RL (Villager / Seer / Werewolf).
INVALID_ROLE_WORDS = (
    "Tanner", "Robber", "Troublemaker", "Insomniac", "Drunk", "Hunter",
    "Minion", "Mason", "Doppelganger", "Bodyguard", "Witch", "Cupid",
)
# Names in RANDOM_NAME_POOL that also occur as ordinary English words; never penalize these
# as off-table names so normal English speech is never distorted.
_ENGLISH_WORD_NAMES = frozenset({
    "Amber", "Art", "Autumn", "Bailey", "Bill", "Blake", "Brooke", "Chase", "Christian",
    "Clay", "Cole", "Crystal", "Daisy", "Dawn", "Dean", "Destiny", "Drew", "Earl", "Faith",
    "Frank", "Gene", "Grace", "Grant", "Harmony", "Hazel", "Holly", "Hope", "Iris", "Jack",
    "Jade", "Jasmine", "Joy", "June", "Justice", "King", "Lane", "Lily", "Major", "Mark",
    "Max", "May", "Melody", "Miles", "Olive", "Paige", "Parker", "Pat", "Penny", "Piper",
    "Prince", "Ray", "Reed", "Riley", "River", "Robin", "Rose", "Ruby", "Sage", "Savannah",
    "Scarlett", "Sky", "Sterling", "Sue", "Summer", "Trinity", "Victor", "Violet", "Wade",
    "Will", "Willow",
})
_INVALID_VOCAB_CACHE: dict = {}


def _invalid_vocab_lookup(tokenizer):
    """Cached per-tokenizer tokenization of pool names and ONUW role words."""
    key = id(tokenizer)
    cached = _INVALID_VOCAB_CACHE.get(key)
    if cached is not None:
        return cached
    from data.adapters._names import RANDOM_NAME_POOL

    def tok_ids(text):
        return tuple(tokenizer(text, add_special_tokens=False)["input_ids"])

    name_single = {}
    for nm in RANDOM_NAME_POOL:
        if nm in _ENGLISH_WORD_NAMES:
            continue
        ids = set()
        for form in (nm, " " + nm):
            seq = tok_ids(form)
            if len(seq) == 1:
                ids.add(seq[0])
        if ids:
            name_single[nm] = ids

    role_single = set()
    role_prefixes = {}  # tuple(prefix_ids) -> set(next_token_ids)
    for rw in INVALID_ROLE_WORDS:
        for variant in (rw, rw.lower()):
            for form in (variant, " " + variant):
                seq = tok_ids(form)
                if len(seq) == 1:
                    role_single.add(seq[0])
                elif len(seq) >= 2:
                    # Penalize the second token right after the first (e.g. ' Rob' -> 'ber',
                    # ' Dr' -> 'unk', ' trouble' -> 'maker') and the final token after its prefix.
                    role_prefixes.setdefault(seq[:1], set()).add(seq[1])
                    if len(seq) > 2:
                        role_prefixes.setdefault(seq[:-1], set()).add(seq[-1])

    cached = (name_single, role_single, role_prefixes)
    _INVALID_VOCAB_CACHE[key] = cached
    return cached


def invalid_vocab_targets(tokenizer, table_names, input_ids, activity, tokens):
    """Targets for off-table name + non-existent ONUW role unlikelihood.

    Returns ``(single_ids, multi_targets)``:
    * ``single_ids``: sorted list of single-token vocab ids penalized at every token step
      (unambiguous off-table names from ``RANDOM_NAME_POOL`` plus single-token ONUW roles,
      excluding any token id belonging to a current table name).
    * ``multi_targets``: list of token-id lists aligned with ``tokens`` for multi-token ONUW
      role continuations (e.g. ``' Rob' -> 'ber'``, ``' Dr' -> 'unk'``) when an agent's
      immediately preceding spoken tokens match the prefix.
    """
    name_single, role_single, role_prefixes = _invalid_vocab_lookup(tokenizer)
    table_set = set(table_names)
    table_ids = set()
    for nm in table_names:
        for form in (nm, " " + nm, nm.lower(), " " + nm.lower()):
            table_ids.update(tokenizer(form, add_special_tokens=False)["input_ids"])

    single = set(role_single)
    for nm, ids in name_single.items():
        if nm not in table_set:
            single.update(ids)
    single -= table_ids

    if not role_prefixes or not tokens:
        return sorted(single), [[] for _ in tokens]

    max_plen = max(len(p) for p in role_prefixes)
    input_ids = input_ids.cpu()
    activity = activity.bool().cpu()
    num_agents = activity.shape[0]
    spoken = []
    for a in range(num_agents):
        cols = activity[a].nonzero().flatten().tolist()
        spoken.append((cols, input_ids[a, cols].tolist()))

    multi = []
    for action in tokens:
        a, src = action["agent"], action["src"]
        cols, toks = spoken[a]
        k = _count_upto(cols, src)
        hits = set()
        if k and cols[k - 1] == src:
            hist = toks[:k]
            for plen in range(1, min(max_plen, len(hist)) + 1):
                # Require consecutive columns for multi-token prefix matches.
                if plen > 1 and cols[k - 1] - cols[k - plen] != plen - 1:
                    break
                nxt = role_prefixes.get(tuple(hist[-plen:]))
                if nxt:
                    hits.update(nxt)
        hits -= table_ids
        multi.append(sorted(hits))
    return sorted(single), multi

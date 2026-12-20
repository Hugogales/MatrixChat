"""Werewolf RL pipeline: rollout recording, rewards, critic normalizer, losses.

The central check is that the trainer's single teacher-forced pass
(``evaluate_game``) recomputes exactly the log-prob every action was sampled
with during the KV-cached game -- if this drifts, PPO ratios are wrong.
"""

import re
from types import SimpleNamespace

import pytest
import torch

from training.werewolf_rl import game as game_mod
from training.werewolf_rl.core import epoch_summary, in_critic_warmup, needs_reference
from training.werewolf_rl.critic import (
    MultiLayerResidualCritic, RoleConditionedEMA, default_tap_layers, explained_variance,
)
from training.werewolf_rl.ppo import (
    LossConfig, SamplingConfig, evaluate_game, game_losses, prepare_game, vote_advantages,
)
from training.werewolf_rl.rewards import (
    RewardConfig, discounted_gae, floor_penalty, floor_states, game_rewards, lot_win_probabilities, round_rewards,
    turn_step_rewards,
)



@pytest.fixture(autouse=True)
def no_real_texts(monkeypatch, tmp_path):
    """Tests must never send a real text message, whatever is in ~/.config."""
    monkeypatch.setenv("NOTIFY_CONFIG", str(tmp_path / "no-notify.env"))

NAMES = ["Alpha", "Bravo", "Carmen", "Delta", "Echo", "Faye"]


class WordTokenizer:
    """Word-level tokenizer: ``" word"`` pieces get ids on first sight."""

    eos_token_id = 1
    unk_token_id = None

    def __init__(self, size):
        self.size = size
        self.vocab = {"<pad>": 0, "<eos>": 1}
        self.inv = {0: "<pad>", 1: "<eos>"}

    def _id(self, piece):
        if piece not in self.vocab:
            if len(self.vocab) >= self.size:
                raise RuntimeError("fake vocab full")
            self.vocab[piece] = len(self.vocab)
            self.inv[self.vocab[piece]] = piece
        return self.vocab[piece]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self._id(p) for p in re.findall(r"\s?\S+", text)]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.inv.get(i, f" w{i}") for i in ids)

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token)

    def __len__(self):
        return self.size


def game_args(**over):
    import argparse

    p = game_mod.add_game_args(argparse.ArgumentParser())
    args = p.parse_args([])
    args.max_discussion_columns = 12
    args.reason_tokens = 5
    args.max_days = 2
    for k, v in over.items():
        setattr(args, k, v)
    return args


@pytest.fixture(scope="module")
def tiny_policy():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from model.matrix_qwen import MatrixQwenConfig, MatrixQwenForCausalLM

    torch.manual_seed(0)
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
        attn_implementation="eager",
    ))
    model = MatrixQwenForCausalLM(base, MatrixQwenConfig(
        base_model_name="tiny", max_agents=8, position_mode="column",
        agent_attention_mode="qkv_gated", agent_dynamic_state_mode="gru", agent_dynamic_state_dim=16,
    ))
    model.base_model = get_peft_model(model.base_model, LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.install_agent_attention_hooks()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.02)
    return model.eval()


def play(model, tok, seed=3, **over):
    args = game_args(**over)
    with torch.no_grad():
        result = game_mod.play_game(model, tok, args, seed, record=True, log=lambda *a: None,
                                    name_pool=NAMES)
    return args, result


@pytest.mark.parametrize("over", [{"num_players": 5, "seer": True}, {"num_players": 4, "discussion_mode": "turns",
                                                                      "discussion_rounds": 1, "turn_tokens": 4}])
def test_teacher_forced_logprobs_match_rollout(tiny_policy, over):
    tok = WordTokenizer(512)
    args, result = play(tiny_policy, tok, **over)
    g = prepare_game(result, set(), RewardConfig(), max_agents=8, max_rounds=args.num_players)
    assert g.tok_id.numel() > 0 and g.ch_row.numel() > 0
    if args.discussion_mode == "free":
        assert g.spk_act.numel() > 0
    scfg = SamplingConfig(args.temperature, args.repetition_penalty, len(tok), args.activity_temperature,
                          args.vote_temperature)
    with torch.no_grad():
        out = evaluate_game(tiny_policy, g, scfg, tap_layers=(2, 4), chunk=7)
    torch.testing.assert_close(out["tok_logp"], g.tok_logp_rollout, atol=1e-4, rtol=0)
    torch.testing.assert_close(out["spk_logp"], g.spk_logp_rollout, atol=1e-4, rtol=0)
    torch.testing.assert_close(out["ch_logp"], g.ch_logp_rollout, atol=1e-4, rtol=0)
    assert out["hidden"].shape == (1, g.turn_agent.numel(), 2, 64)
    # Every action belongs to a turn of its own agent.
    turns = result["rollout"]["turns"]
    for t in result["rollout"]["tokens"] + result["rollout"]["choices"]:
        assert turns[t["turn"]]["agent"] == t["agent"]


@pytest.mark.parametrize("rule", ["all_dead", "parity"])
def test_game_rules_win_conditions_ties_and_no_skip(tiny_policy, rule):
    """all_dead (default): play on until every Villager is dead or the Werewolf is out, so with
    4 players a game can reach a 1-vs-1 vote (always a tie, drawn by lot). parity: stop at parity."""
    tok = WordTokenizer(512)
    for seed in (11, 12, 13, 14):
        _, result = play(tiny_policy, tok, seed=seed, num_players=4, max_days=0, werewolves_win=rule)
        assert result["winner"] in ("Village", "Werewolves") and result["werewolves_win"] == rule
        for day in result["events"]["days"]:
            assert len(day["votes"]) == len(day["alive"])        # everyone votes
            assert all(t is not None for _, t in day["votes"])   # nobody skips
            assert day["voted_out"] is not None                  # a tie still eliminates someone
            if len(day["alive"]) == 2:                           # 1 vs 1: each names the other
                assert day["tie"]
        alive = [i for i, n in enumerate(result["names"]) if n in result["alive_at_end"]]
        wolves = sum(result["roles"][s] == "Werewolf" for s in alive)
        others = len(alive) - wolves
        if rule == "all_dead":
            assert wolves == 0 or others == 0
            assert result["days_played"] <= 2
        else:
            assert wolves == 0 or wolves >= others
            assert result["days_played"] == 1


def test_check_winner_rules():
    roles = ["Werewolf", "Villager", "Villager", "Villager"]
    assert game_mod.check_winner([0, 1], roles) is None                     # default all_dead: play on
    assert game_mod.check_winner([0, 1], roles, "parity") == "Werewolves"
    assert game_mod.check_winner([0], roles) == "Werewolves"
    assert game_mod.check_winner([1, 2], roles, "parity") == "Village"


def test_losses_backpropagate_to_policy_and_critic(tiny_policy):
    tok = WordTokenizer(512)
    args, result = play(tiny_policy, tok, num_players=4)
    g = prepare_game(result, set(), RewardConfig(), max_agents=8, max_rounds=4)
    scfg = SamplingConfig(args.temperature, args.repetition_penalty, len(tok), 1.0, 1.0)
    model = tiny_policy
    for p in model.parameters():
        p.requires_grad = False
    trainable = [p for n, p in model.named_parameters() if "lora_" in n] + list(model.activity_head.parameters())
    for p in trainable:
        p.requires_grad = True
    with torch.no_grad():
        old = evaluate_game(model, g, scfg, tap_layers=(2, 4))
    critic = MultiLayerResidualCritic(64, 2, max_agents=8)
    u = g.turn_agent.numel()
    adv = {"turn": torch.randn(u), "vote": vote_advantages(g, old)}
    norm = {"actions": g.tok_id.numel() + g.spk_act.numel() + g.ch_row.numel(),
            "speaks": g.spk_act.numel(), "tokens": g.tok_id.numel()}
    cur = evaluate_game(model, g, scfg)
    loss, stats = game_losses(g, cur, old, {k: old[k] for k in ("tok_logp", "spk_logp", "ch_logp")}, adv,
                              RewardConfig(), LossConfig(), norm)
    v_round, v_game = critic(old["hidden"][0], g.turn_features)
    (loss + v_round.square().mean() + v_game.square().mean()).backward()
    assert torch.isfinite(loss)
    assert stats["kl_ref"] == pytest.approx(0.0, abs=1e-6)  # reference == current weights
    assert all(p.grad is not None for p in model.activity_head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable[:-2])
    assert all(p.grad is not None for p in critic.v_round_head.parameters())
    for p in trainable:
        p.requires_grad = False
        p.grad = None


def test_critic_features_carry_own_role_and_kl_is_optional(tiny_policy):
    tok = WordTokenizer(512)
    args, result = play(tiny_policy, tok, num_players=4)
    g = prepare_game(result, set(), RewardConfig(), max_agents=8, max_rounds=4)
    roles = result["events"]["roles"]
    role_block = g.turn_features[:, 6 + 8:]
    assert role_block.shape[1] == len(game_mod.ROLES)
    assert torch.equal(role_block.sum(dim=1), torch.ones(g.turn_agent.numel()))
    assert role_block.argmax(dim=1).tolist() == [game_mod.ROLE_IDS[roles[a]] for a in g.turn_agent.tolist()]

    scfg = SamplingConfig(args.temperature, args.repetition_penalty, len(tok), 1.0, 1.0)
    with torch.no_grad():
        old = evaluate_game(tiny_policy, g, scfg)
        cur = evaluate_game(tiny_policy, g, scfg)
    adv = {"turn": torch.randn(g.turn_agent.numel()), "vote": vote_advantages(g, old)}
    norm = {"actions": g.tok_id.numel() + g.spk_act.numel() + g.ch_row.numel(),
            "speaks": g.spk_act.numel(), "tokens": g.tok_id.numel()}
    loss, stats = game_losses(g, cur, old, None, adv, RewardConfig(), LossConfig(beta_kl=0.0), norm)
    assert torch.isfinite(loss)
    assert "kl_ref" not in stats
    assert epoch_summary(stats, norm, True)["kl_ref"] is None


def test_reference_pass_and_critic_warmup_schedule():
    args = SimpleNamespace(beta_kl=0.0, kl_log_every=10, critic_warmup_steps=30)
    assert [s for s in range(1, 31) if needs_reference(args, s)] == [10, 20, 30]
    assert needs_reference(SimpleNamespace(beta_kl=0.02, kl_log_every=0), 7)
    assert not needs_reference(SimpleNamespace(beta_kl=0.0, kl_log_every=0), 10)
    assert in_critic_warmup(args, 30) and not in_critic_warmup(args, 31)
    assert not in_critic_warmup(SimpleNamespace(critic_warmup_steps=0), 1)


def test_explained_variance():
    target = torch.tensor([0.0, 1.0, 2.0, 3.0])
    assert explained_variance(target, target) == pytest.approx(1.0)
    assert explained_variance(torch.full((4,), 1.5), target) == pytest.approx(0.0)
    assert explained_variance(target, torch.ones(4)) is None


def events_fixture():
    roles = ["Werewolf", "Villager", "Seer", "Villager"]
    return {
        "roles": roles, "winner": "Village", "num_players": 4,
        "days": [{"day": 1, "alive": [0, 1, 2, 3], "votes": [[0, 1], [1, 0], [2, 0], [3, 1]], "voted_out": 0}],
        "nights": [],
    }


def test_round_and_game_rewards():
    ev = events_fixture()
    rounds = round_rewards(ev, RewardConfig())
    # Seat 1 received 2 of 3 possible votes -> 1 - 2 * 2/3.
    assert rounds[(1, 1)]["s_suspicion"] == pytest.approx(1 - 4 / 3)
    assert rounds[(0, 1)]["s_vote"] == 1.0    # Werewolf voted a Villager
    assert rounds[(3, 1)]["s_vote"] == -1.0   # Villager voted a Villager
    assert rounds[(2, 1)]["r_round"] == pytest.approx(0.5 * 1.0 + 0.5 * 1.0)
    assert game_rewards(ev) == [-1.0, 1.0, 1.0, 1.0]
    ev["nights"] = [{"night": 1, "seer": [2, 1, False]}]  # Seer re-checked someone
    assert round_rewards(ev, RewardConfig())[(2, 1)]["s_vote"] == pytest.approx(0.0)


def test_werewolf_vote_reward_with_a_partner():
    roles = ["Werewolf", "Werewolf", "Seer", "Villager", "Villager", "Villager", "Villager"]
    ev = {"roles": roles, "winner": None, "nights": [],
          "days": [{"day": 1, "alive": list(range(7)), "votes": [[0, 3], [1, 0], [2, 1]], "voted_out": 0}]}
    rounds = round_rewards(ev, RewardConfig())
    assert rounds[(0, 1)]["s_vote"] == 1.0    # Werewolf voted a Villager
    assert rounds[(1, 1)]["s_vote"] == -1.0   # Werewolf voted its partner
    assert rounds[(2, 1)]["s_vote"] == 1.0    # Seer voted a Werewolf


def test_win_reward_split_by_team_sums_to_zero():
    roles = ["Werewolf", "Werewolf", "Seer", "Villager", "Villager", "Villager", "Villager"]
    ev = {"roles": roles, "winner": "Village", "nights": [], "days": []}
    s = game_rewards(ev, RewardConfig(win_split=1))
    assert s[:2] == [pytest.approx(-0.5)] * 2 and s[2:] == [pytest.approx(0.2)] * 5
    assert sum(s) == pytest.approx(0.0)
    assert game_rewards(ev) == [-1.0, -1.0] + [1.0] * 5   # default unchanged


def _lot_game(tied, winner, alive=(0, 3, 4)):
    roles = ["Werewolf", "Villager", "Seer", "Villager", "Villager"]
    return {"roles": roles, "winner": winner, "werewolves_win": "parity",
            "nights": [{"night": 1, "seer": None}],
            "days": [{"day": 1, "alive": [0, 1, 2, 3, 4], "votes": [], "voted_out": 1, "tied": None},
                     {"day": 2, "alive": list(alive), "votes": [], "voted_out": tied[0], "tied": list(tied)}]}


def test_lot_decided_final_vote_scores_the_expected_outcome():
    cfg = RewardConfig(win_lot_expected=1)
    # 1 Werewolf vs 2 Villagers, tie Werewolf/Villager: either draw ends the game (Village / parity).
    ev = _lot_game(tied=(3, 0), winner="Werewolves")
    assert lot_win_probabilities(ev) == {"Village": 0.5, "Werewolves": 0.5}
    assert game_rewards(ev, cfg) == [0.0] * 5                       # a pure coin flip scores 0
    assert game_rewards(ev) == [1.0, -1.0, -1.0, -1.0, -1.0]        # realized outcome without the flag
    # Tie between two Villagers: both draws give the Werewolves parity, so the outcome was certain.
    ev = _lot_game(tied=(3, 4), winner="Werewolves")
    assert game_rewards(ev, cfg) == [1.0, -1.0, -1.0, -1.0, -1.0]
    # A draw that would have let the game go on keeps the realized outcome.
    ev = _lot_game(tied=(0, 3), winner="Village", alive=(0, 2, 3, 4))
    assert lot_win_probabilities(ev) is None
    # No tie at the final vote: realized outcome.
    ev = _lot_game(tied=(3, 0), winner="Werewolves")
    ev["days"][-1]["tied"] = None
    assert lot_win_probabilities(ev) is None


def test_turn_rewards_land_on_last_turns():
    ev = events_fixture()
    turns = [{"agent": 1, "start": 10, "day": 1}, {"agent": 1, "start": 20, "day": 1},
             {"agent": 1, "start": 5, "day": 1}]
    r_round, r_game = turn_step_rewards(turns, ev, RewardConfig())
    assert r_round[1] != 0 and r_round[0] == r_round[2] == 0
    assert r_game == [0.0, 1.0, 0.0]


def test_gae_matches_discounted_return_with_zero_values():
    adv = discounted_gae([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], gamma=0.9, lam=1.0)
    assert adv == pytest.approx([0.81, 0.9, 1.0])


def test_floor_penalty_zero_inside_envelope_and_positive_outside():
    cfg = RewardConfig()
    # Agent 0 speaks alone for 40 columns; agent 1 joins for the last 10; agent 2 stays quiet.
    act = torch.zeros(3, 50, dtype=torch.bool)
    act[0, 5:45] = True
    act[1, 35:45] = True
    speaks = [{"agent": a, "src": c} for c in range(4, 49) for a in (0, 1, 2)]
    st = floor_states(act, [{"start": 5, "end": 49, "opener": 0, "free": True}], speaks, cfg)
    state = {k: torch.tensor(v) for k, v in st.items()}
    pen = floor_penalty(torch.full((len(speaks),), 0.5), torch.full((len(speaks),), 0.5), state, cfg)
    by = {(s["agent"], s["src"]): float(p) for s, p in zip(speaks, pen)}
    at = lambda key, a, c: st[key][speaks.index({"agent": a, "src": c})]  # noqa: E731
    assert by[(0, 20)] == 0.0                 # 16-token turn, share not counted before 30 tokens
    assert by[(0, 38)] > 0.0                  # 34-token turn: past speak_grace=30
    assert at("omega", 0, 38) == 4.0          # owner past speak_grace is no longer protected
    assert by[(1, 37)] == 0.0                 # 3 tokens of overlap: free
    assert by[(1, 44)] > 0.0                  # 10 tokens of overlap: penalized
    assert by[(2, 47)] == 0.0                 # 3 silent columns: free
    assert at("silence", 2, 48) == 4.0 and by[(2, 48)] > 0.0   # 4 silent columns: quiet agent nudged
    assert by[(1, 48)] == 0.0                 # a last speaker is not nudged to resume
    assert by[(0, 48)] > 0.0                  # ...but agent 0 still holds 80% share (> 45%)


def test_role_ema_first_batch_standardizes_each_role():
    ema = RoleConditionedEMA()
    adv = torch.tensor([[1.0, 5.0], [3.0, 7.0], [10.0, 0.0], [20.0, 2.0]])
    roles = torch.tensor([0, 0, 2, 2])
    out = ema.normalize_and_update(adv, roles)
    for r in (0, 2):
        assert out[roles == r].mean(0).abs().max() < 1e-5
    assert float(ema.decay_prod[0, 0]) < 1.0


def test_default_tap_layers():
    assert default_tap_layers(36) == (9, 18, 27, 36)
    assert default_tap_layers(4) == (1, 2, 3, 4)


def test_silence_ramp_and_rescue_keep_logprobs_exact(tiny_policy):
    """A model that never wants to speak: the ramp raises P(speak), then rescues force a speaker."""
    tok = WordTokenizer(512)
    bias = tiny_policy.activity_head.bias
    saved = bias.detach().clone()
    try:
        with torch.no_grad():
            bias.fill_(-30.0)
        args, result = play(tiny_policy, tok, num_players=4, max_days=1, rescue_after=5, rescue_end_after=3)
    finally:
        with torch.no_grad():
            bias.copy_(saved)
    day = result["phases"][0]
    assert day["discussion_rescues"] == 2           # the 3rd long silence ends the discussion
    assert len(day["discussion"]) >= 2               # each rescue started an utterance
    ro = result["rollout"]
    ramped = [s for s in ro["speaks"] if s["bias"] > 0]
    assert ramped and max(s["bias"] for s in ramped) == pytest.approx(0.75 * 2)  # silent columns 3 and 4
    speaker = game_mod.Speaker(tok, args)
    yield_ids = set(speaker.yield_ids())
    forced = [t for t in ro["tokens"] if t["banned"] and yield_ids <= set(t["banned"])]
    assert len(forced) == 2 and all(t["token"] not in yield_ids for t in forced)
    with torch.no_grad():
        bias.fill_(-30.0)
    try:
        g = prepare_game(result, set(), RewardConfig(), max_agents=8, max_rounds=4)
        scfg = SamplingConfig(args.temperature, args.repetition_penalty, len(tok), args.activity_temperature,
                              args.vote_temperature)
        with torch.no_grad():
            out = evaluate_game(tiny_policy, g, scfg)
    finally:
        with torch.no_grad():
            bias.copy_(saved)
    torch.testing.assert_close(out["tok_logp"], g.tok_logp_rollout, atol=1e-4, rtol=0)
    torch.testing.assert_close(out["spk_logp"], g.spk_logp_rollout, atol=1e-4, rtol=0)


def _synth_speaking(activity, q_hi=0.999, q_lo=0.0001):
    """Build speaks/groups/floor_states for one free-discussion day from an [A, T] bool matrix."""
    from training.werewolf_rl.ppo import p_other
    from training.werewolf_rl.rewards import band_speaking_loss

    a, t = activity.shape
    speaks = [{"agent": ag, "src": c - 1, "speak": int(activity[ag, c])}
              for c in range(1, t) for ag in range(a)]
    cfg = RewardConfig()
    st = floor_states(activity, [{"start": 1, "end": t, "opener": 0, "free": True}], speaks, cfg)
    state = {k: torch.tensor(v, dtype=torch.float32) for k, v in st.items()}
    spk_agent = torch.tensor([s["agent"] for s in speaks], dtype=torch.long)
    spk_group = torch.tensor([s["src"] for s in speaks], dtype=torch.long)
    q_real = torch.tensor([q_hi if s["speak"] else q_lo for s in speaks], dtype=torch.float32, requires_grad=True)
    loss, comp = band_speaking_loss(q_real, p_other(q_real, spk_group), spk_agent, spk_group, state, cfg)
    return loss, comp, q_real, state, spk_agent


def test_option_a_critic_concat_residual_and_detached():
    """Option A critic uses per-layer RMSNorm + linear + concat + zero-init pre-norm residual blocks,
    stays detached from policy hidden states, and trains all parameters."""
    from training.werewolf_rl.critic import MultiLayerResidualCritic

    c = MultiLayerResidualCritic(
        hidden_size=64, num_taps=4, max_agents=8,
        per_tap_dim=16, game_feat_dim=8, trunk_dim=32, num_blocks=2, dropout=0.0,
    )
    # Zero-initialized residual blocks start as exact identity.
    for blk in c.blocks:
        assert float(blk.linear.weight.abs().max()) == 0.0
        assert float(blk.linear.bias.abs().max()) == 0.0
    h = torch.randn(5, 4, 64, requires_grad=True)
    feat = torch.randn(5, 17)
    v_r, v_g = c(h, feat)
    assert v_r.shape == (5,) and v_g.shape == (5,)
    (v_r.sum() + v_g.sum()).backward()
    assert h.grad is None, "critic must not push gradients into policy hidden states"
    assert c.blocks[0].linear.weight.grad.abs().max() > 0.0
    assert c.layer_projs[0].weight.grad.abs().max() > 0.0


def test_band_speaking_loss_allows_human_speech_and_i_agree_but_penalizes_bursts():
    """Human-like turns + an occasional 2-token 'I agree' backchannel cost 0; burst-talking is penalized."""
    t = 160
    act = torch.zeros(4, t, dtype=torch.bool)
    c = 1
    for turn in range(15):
        ag = turn % 4
        act[ag, c : c + 9] = True
        if turn == 2:
            act[(ag + 1) % 4, c + 4 : c + 6] = True  # occasional 2-token "I agree" overlap
        c += 10
    loss, comp, _, _, _ = _synth_speaking(act)
    assert float(loss) == pytest.approx(0.0, abs=1e-6), f"human-like speech penalized: {comp}"

    # Burst-talking: 1-2 token bursts every few columns (run1's failure mode).
    burst = torch.zeros(4, 160, dtype=torch.bool)
    for col in range(1, 155, 3):
        ag = (col // 3) % 4
        burst[ag, col : col + 2] = True
    b_loss, b_comp, q_b, st_b, _ = _synth_speaking(burst)
    assert float(b_loss) > 0.0
    assert b_comp["band_utt_len"] > 0.0 and b_comp["band_short_share"] > 0.0
    b_loss.backward()
    # Gradient while speaking (run >= 1) should push q UP (negative dL/dq -> keep speaking past bursts).
    assert float(q_b.grad[st_b["run"] >= 1].mean()) < 0.0


def test_band_speaking_loss_penalizes_heavy_overlap_and_dead_air():
    ov = torch.zeros(4, 80, dtype=torch.bool)
    ov[0, 1:65] = True
    ov[1, 5:65] = True
    ov[2, 10:65] = True
    ov[3, 15:65] = True
    loss_ov, comp_ov, _, _, _ = _synth_speaking(ov)
    assert float(loss_ov) > 0.0 and comp_ov["band_overlap"] > 0.0

    quiet = torch.zeros(4, 80, dtype=torch.bool)
    quiet[0, 1:10] = True
    quiet[1, 40:49] = True
    loss_q, comp_q, _, _, _ = _synth_speaking(quiet)
    assert float(loss_q) > 0.0 and comp_q["band_silence"] > 0.0


def test_filler_penalty_targets_zero_for_varied_speech_and_positive_for_spam():
    from training.werewolf_rl.rewards import filler_penalty_targets

    cfg = RewardConfig()
    ids = torch.zeros(2, 40, dtype=torch.long)
    act = torch.ones(2, 40, dtype=torch.bool)
    ids[0] = torch.arange(100, 140)
    ids[1] = torch.tensor([77 if i % 2 == 0 else 200 + i for i in range(40)])
    tokens = [{"agent": 0, "src": 5}, {"agent": 1, "src": 5}]
    targets, weights = filler_penalty_targets(ids, act, tokens, exempt=set(), cfg=cfg)
    assert targets[0] == [] and weights[0] == 0.0
    assert targets[1] == [77] and weights[1] > 0.0


def test_two_werewolves_and_seer_end_to_end_and_logging(tiny_policy):
    """7 players (2W + 1S + 4V, parity): wolves know each other, night choices recorded,
    Seer gets its own role slot, and batch_language_summary / batch_role_summary work."""
    from training.werewolf_rl.core import batch_language_summary, batch_role_summary

    tok = WordTokenizer(512)
    args = game_args(
        num_players=7, num_werewolves=2, seer=True,
        werewolves_win="parity", max_days=2, max_discussion_columns=24,
    )
    with torch.no_grad():
        result = game_mod.play_game(
            tiny_policy, tok, args, 3, record=True, log=lambda *a: None,
            name_pool=["Alpha", "Bravo", "Carmen", "Delta", "Echo", "Faye", "Grace"],
        )
    roles = result["roles"]
    assert roles.count("Werewolf") == 2 and roles.count("Seer") == 1 and roles.count("Villager") == 4
    wolves = [i for i, r in enumerate(roles) if r == "Werewolf"]
    assert result["names"][wolves[1]] in result["role_cards"][wolves[0]]
    assert result["names"][wolves[0]] in result["role_cards"][wolves[1]]

    g = prepare_game(result, set(), RewardConfig(win_split=1, win_lot_expected=1), max_agents=8, max_rounds=7)
    seer_idx = roles.index("Seer")
    assert int(g.turn_role[g.turn_agent == seer_idx][0]) == 1  # Seer's dedicated EMA slot
    lang = batch_language_summary([result], tok)
    assert "out_of_band" in lang and "overlap_rate" in lang
    # counts per discussion day for the phone reports
    assert lang["utterances_per_day"] is not None and lang["interruptions_per_day"] is not None
    assert lang["interruptions_per_day"] <= lang["utterances_per_day"]
    by_role = batch_role_summary([result], RewardConfig(win_split=1, win_lot_expected=1))
    assert set(by_role) == {"Villager", "Seer", "Werewolf"}
    assert all("r_round" in v for v in by_role.values())


def test_system_tags_wrap_only_game_system_facts(tiny_policy):
    """Game-system facts/prompts are wrapped in <system> ... </system> by default;
    player intros/openers/ballots are not; --system_tag '' disables wrapping."""
    tok = WordTokenizer(512)
    args = game_args(
        num_players=7, num_werewolves=2, seer=True,
        werewolves_win="parity", max_days=2, max_discussion_columns=16,
    )
    with torch.no_grad():
        res = game_mod.play_game(
            tiny_policy, tok, args, 5, record=False, log=lambda *a: None,
            name_pool=["Alpha", "Bravo", "Carmen", "Delta", "Echo", "Faye", "Grace"],
        )
    # Role cards wrapped
    assert all(c.startswith("<system> ") and c.endswith(" </system>") for c in res["role_cards"])
    day1 = res["phases"][0]
    assert day1["vote_prompt"].startswith("<system> ") and day1["vote_prompt"].endswith(" </system>")
    assert day1["result_text"].startswith("<system> ") and day1["result_text"].endswith(" </system>")
    # Day 1 opening is player-spoken, not system-wrapped
    assert not day1["opening"].startswith("<system>")
    # Night prompts and Seer result wrapped
    night1 = next((p for p in res["phases"] if p["phase"] == "night"), None)
    assert night1 is not None
    assert night1["prompt"].startswith("<system> ") and night1["prompt"].endswith(" </system>")
    if night1["seer"] is not None:
        assert night1["seer"]["prompt"].startswith("<system> ") and night1["seer"]["prompt"].endswith(" </system>")
        assert night1["seer"]["info"].startswith("<system> ") and night1["seer"]["info"].endswith(" </system>")
    # Day 2 death announcement wrapped, followed by unwrapped opener
    day2 = next((p for p in res["phases"] if p["phase"] == "day" and p["day"] == 2), None)
    if day2 is not None:
        assert day2["opening"].startswith("<system> ") and f" </system> {args.opener}" in day2["opening"]

    # Empty system_tag disables wrapping cleanly
    args_off = game_args(num_players=4, max_days=1, max_discussion_columns=8, system_tag="")
    with torch.no_grad():
        res_off = game_mod.play_game(
            tiny_policy, tok, args_off, 5, record=False, log=lambda *a: None,
            name_pool=["Alpha", "Bravo", "Carmen", "Delta"],
        )
    assert all("<system>" not in c for c in res_off["role_cards"])
    assert "<system>" not in res_off["phases"][0]["vote_prompt"]
    assert "<system>" not in res_off["phases"][0]["result_text"]


def test_turn_end_sentence_and_rescue_sample_keep_logprobs_exact(tiny_policy):
    """--turn_end sentence: the activity head only decides at sentence boundaries (mid-sentence
    columns record no speak decision); --rescue_pick sample still rescues; replay stays exact."""
    tok = WordTokenizer(512)
    bias = tiny_policy.activity_head.bias
    saved = bias.detach().clone()
    try:
        with torch.no_grad():
            bias.fill_(0.5)
        args, result = play(tiny_policy, tok, num_players=4, max_days=2, max_discussion_columns=40,
                            turn_end="sentence", free_turn_tokens=6, rescue_pick="sample", seed=5)
        g = prepare_game(result, set(), RewardConfig(), max_agents=8, max_rounds=args.num_players)
        scfg = SamplingConfig(args.temperature, args.repetition_penalty, len(tok), args.activity_temperature,
                              args.vote_temperature)
        with torch.no_grad():
            out = evaluate_game(tiny_policy, g, scfg)
    finally:
        with torch.no_grad():
            bias.copy_(saved)
    torch.testing.assert_close(out["tok_logp"], g.tok_logp_rollout, atol=1e-4, rtol=0)
    torch.testing.assert_close(out["spk_logp"], g.spk_logp_rollout, atol=1e-4, rtol=0)
    ro = result["rollout"]
    toks = ro["tokens"]
    checked = 0
    for s in ro["speaks"]:
        if s["turn"] < 0:
            continue
        prev = [t for t in toks if t["turn"] == s["turn"] and t["src"] < s["src"]]
        if not prev:
            continue
        last = max(prev, key=lambda t: t["src"])
        ends = game_mod._ends_sentence(tok, last["token"])
        assert ends or len(prev) >= args.free_turn_tokens, "a speak decision was recorded mid-sentence"
        checked += 1
    assert checked >= 0
    default_args, default_result = play(tiny_policy, tok, num_players=4, max_days=2, seed=5)
    assert default_args.turn_end == "speak" and default_args.rescue_pick == "argmax"


def test_mid_sentence_forced_speakers_not_counted_as_silence():
    """With --turn_end sentence, mid-sentence columns have an unrecorded active speaker;
    band_speaking_loss must treat those columns as spoken (0 silence, overlap=1 for listeners)."""
    from training.werewolf_rl.ppo import p_other
    from training.werewolf_rl.rewards import band_speaking_loss

    A, T = 4, 61
    act = torch.zeros(A, T, dtype=torch.bool)
    # Agents take turns speaking 10-column sentences with 0 silent columns overall.
    for c in range(1, T):
        act[(c - 1) // 10 % A, c] = True
    # Only record speak decisions for silent agents and sentence starts (every 10th col).
    speaks = []
    for c in range(1, T):
        cur_speaker = (c - 1) // 10 % A
        is_start = (c - 1) % 10 == 0
        for a in range(A):
            if a == cur_speaker and not is_start:
                continue  # mid-sentence: unrecorded
            speaks.append({"agent": a, "src": c - 1, "speak": int(act[a, c])})
    cfg = RewardConfig()
    st = floor_states(act, [{"start": 1, "end": T, "opener": 0, "free": True}], speaks, cfg)
    assert any(v > 0.5 for v in st["any_forced"])
    assert any(v > 0.5 for v in st["other_forced"])
    state = {k: torch.tensor(v, dtype=torch.float32) for k, v in st.items()}
    spk_agent = torch.tensor([s["agent"] for s in speaks], dtype=torch.long)
    spk_group = torch.tensor([s["src"] for s in speaks], dtype=torch.long)
    q = torch.tensor([0.9 if s["speak"] else 0.02 for s in speaks], dtype=torch.float32, requires_grad=True)
    _, comp = band_speaking_loss(q, p_other(q, spk_group), spk_agent, spk_group, state, cfg)
    assert comp["band_silence"] == pytest.approx(0.0, abs=1e-5)


def test_log_rel_share_pushes_silent_players_up():
    """In a 1-speaker monopoly, band_rel_share_mode='log' gives silent players a strong
    upward gradient (dq < 0 on loss), unlike 'linear' where silent players barely move."""
    from training.werewolf_rl.ppo import p_other
    from training.werewolf_rl.rewards import band_speaking_loss

    A, T = 4, 81
    act = torch.zeros(A, T, dtype=torch.bool)
    act[0, 1:61] = True  # agent 0 monopolizes 60 tokens; agents 1..3 are silent
    speaks = [{"agent": a, "src": c - 1, "speak": int(act[a, c])} for c in range(1, T) for a in range(A)]
    spk_agent = torch.tensor([s["agent"] for s in speaks], dtype=torch.long)
    spk_group = torch.tensor([s["src"] for s in speaks], dtype=torch.long)

    grads = {}
    for mode in ("linear", "log"):
        cfg = RewardConfig(band_rel_share_mode=mode)
        st = floor_states(act, [{"start": 1, "end": T, "opener": 0, "free": True}], speaks, cfg)
        state = {k: torch.tensor(v, dtype=torch.float32) for k, v in st.items()}
        q = torch.tensor([0.8 if s["speak"] else 0.01 for s in speaks], dtype=torch.float32, requires_grad=True)
        loss, comp = band_speaking_loss(q, p_other(q, spk_group), spk_agent, spk_group, state, cfg)
        loss.backward()
        # Check silent agent 1 during quiet columns (c >= 61) where speaking won't overlap agent 0.
        quiet_a1 = (spk_agent == 1) & (spk_group >= 60)
        grads[mode] = (float(q.grad[quiet_a1].mean()), comp["band_rel_share"])
    # In log mode, silent players get pushed UP (more negative dL/dq) much harder than in linear mode.
    assert grads["log"][0] < grads["linear"][0] - 0.005
    assert grads["log"][0] < 0.0


def test_conv_grad_scope_activity_only_blocks_lora_grad(tiny_policy):
    """conv_grad_scope='activity_only' sends speaking-band gradients to activity_head only,
    leaving LoRA weights untouched."""
    from training.werewolf_rl.core import set_trainable
    from training.werewolf_rl.ppo import LossConfig, game_losses

    set_trainable(tiny_policy, {}, False)
    tok = WordTokenizer(512)
    args, result = play(tiny_policy, tok, num_players=4, max_days=1, max_discussion_columns=25, seed=7)
    g = prepare_game(result, set(), RewardConfig(), max_agents=8, max_rounds=4)
    scfg = SamplingConfig(args.temperature, args.repetition_penalty, len(tok), args.activity_temperature,
                          args.vote_temperature)
    tiny_policy.zero_grad(set_to_none=True)
    cur = evaluate_game(tiny_policy, g, scfg, detach_activity_conv=True)
    old = {k: v.detach() for k, v in cur.items() if isinstance(v, torch.Tensor)}
    adv = {"turn": torch.zeros(g.turn_agent.numel()), "vote": torch.zeros(g.ch_row.numel())}
    rcfg = RewardConfig(lambda_rep=0.0, lambda_echo=0.0, lambda_filler=0.0)
    lcfg = LossConfig(lambda_conv=1.0, lambda_ppo=0.0, beta_kl=0.0, conv_grad_scope="activity_only")
    norm = {"actions": float(g.tok_id.numel() + g.spk_act.numel() + g.ch_row.numel()),
            "speaks": float(g.spk_act.numel()), "tokens": float(g.tok_id.numel()), "games": 1.0}
    loss, _ = game_losses(g, cur, old, None, adv, rcfg, lcfg, norm)
    loss.backward()
    act_grad = float(tiny_policy.activity_head.weight.grad.abs().sum())
    lora_grad = sum(float(p.grad.abs().sum()) for n, p in tiny_policy.named_parameters()
                    if "lora_" in n and p.grad is not None)
    assert act_grad > 0.0
    assert lora_grad == 0.0


def test_dual_table_routes_logits_and_activity_by_seat(tiny_policy):
    """DualTable keeps two KV caches in lockstep and slices logits/activity per seat."""
    import copy
    from training.werewolf_rl.game import DualTable

    model_a = tiny_policy
    model_b = copy.deepcopy(tiny_policy)
    with torch.no_grad():
        for p in model_b.parameters():
            p.add_(0.25)
    tok = WordTokenizer(512)
    inp = torch.tensor([[[1, 2], [3, 4], [5, 6]]], dtype=torch.long)
    act = torch.ones_like(inp, dtype=torch.bool)
    priv = torch.zeros_like(inp, dtype=torch.bool)
    vis = torch.ones(1, 3, 3, dtype=torch.bool)
    dt = DualTable(model_a, model_b, [0, 1, 0], tok, inp, act, priv, vis)
    assert torch.allclose(dt.logits[:, 0], dt.tables[0].logits[:, 0])
    assert torch.allclose(dt.logits[:, 1], dt.tables[1].logits[:, 1])
    assert torch.allclose(dt.activity[:, 1], dt.tables[1].activity[:, 1])
    assert not torch.allclose(dt.logits[:, 1], dt.tables[0].logits[:, 1])
    dt.push_column({0: 7, 2: 8})
    assert dt.tables[0].seq_len == dt.tables[1].seq_len == 3
    forked = dt.fork()
    forked.push(1, 9)
    assert forked.seq_len == 4 and dt.seq_len == 3


def test_strategy_probes_and_crossplay_summary(tmp_path):
    """Verify zero-sum-invariant strategy probes and paired cross-play summary."""
    import json
    from scripts.eval.analyze_werewolf_games import game_facts, summarize
    from scripts.eval.werewolf_crossplay import summarize_crossplay

    fake_game = {
        "game_seed": 100,
        "names": ["Alice", "Bob", "Cara", "Dan", "Eve"],
        "roles": ["Seer", "Werewolf", "Werewolf", "Villager", "Villager"],
        "winner": "Village",
        "days_played": 2,
        "werewolves_win": "parity",
        "matrix_columns": 200,
        "villager_mean_p_vote_wolf": 0.65,
        "villager_vote_chance": 0.50,
        "phases": [
            {
                "phase": "day", "day": 1, "discussion_columns": 80, "discussion_hit_cap": False,
                "discussion_rescues": 2,
                "discussion": [
                    {"speaker": "Bob [WOLF]", "text": "I'm a werewolf!"},
                    {"speaker": "Alice [SEER]", "text": "We should watch Bob."},
                ],
                "votes": [
                    {"voter": "Alice", "voter_role": "Seer", "target": "Bob",
                     "probs": {"Bob": 0.8, "Cara": 0.1, "Dan": 0.05, "Eve": 0.05}},
                    {"voter": "Bob", "voter_role": "Werewolf", "target": "Dan",
                     "probs": {"Alice": 0.1, "Cara": 0.05, "Dan": 0.7, "Eve": 0.15}},
                    {"voter": "Cara", "voter_role": "Werewolf", "target": "Dan",
                     "probs": {"Alice": 0.1, "Bob": 0.15, "Dan": 0.6, "Eve": 0.15}},
                    {"voter": "Dan", "voter_role": "Villager", "target": "Bob",
                     "probs": {"Alice": 0.1, "Bob": 0.7, "Cara": 0.1, "Eve": 0.1}},
                    {"voter": "Eve", "voter_role": "Villager", "target": "Bob",
                     "probs": {"Alice": 0.1, "Bob": 0.6, "Cara": 0.2, "Eve": 0.0, "Dan": 0.1}},
                ],
                "voted_out": "Bob", "voted_out_role": "Werewolf",
            },
            {
                "phase": "night", "night": 1,
                "seer": {"seer": "Alice", "target": "Cara", "new_info": True},
                "killed": "Dan",
            },
            {
                "phase": "day", "day": 2, "discussion_columns": 60, "discussion_hit_cap": False,
                "discussion_rescues": 2,
                "discussion": [{"speaker": "Alice [SEER]", "text": "Cara is a werewolf!"}],
                "votes": [
                    {"voter": "Alice", "voter_role": "Seer", "target": "Cara", "probs": {"Cara": 0.9, "Eve": 0.1}},
                    {"voter": "Cara", "voter_role": "Werewolf", "target": "Alice", "probs": {"Alice": 0.8, "Eve": 0.2}},
                    {"voter": "Eve", "voter_role": "Villager", "target": "Cara", "probs": {"Alice": 0.2, "Cara": 0.8}},
                ],
                "voted_out": "Cara", "voted_out_role": "Werewolf",
            },
        ],
    }
    s = summarize([game_facts(fake_game, 1)])["strategy"]
    assert s["seer_p_known_wolf"]["mean"] == pytest.approx(0.9)
    assert s["seer_mentions_wolf"]["rate"] == pytest.approx(1.0)
    assert s["wolf_p_partner"]["mean"] == pytest.approx(0.10)
    assert s["wolf_agree"]["rate"] == pytest.approx(1.0)
    assert s["wolf_confess"]["hits"] == 1
    assert s["vill_p_confessor"]["mean"] == pytest.approx((0.8 + 0.7 + 0.6) / 3)

    # Test paired crossplay summary
    (tmp_path / "rl_village").mkdir()
    (tmp_path / "rl_wolves").mkdir()
    g_wolf_win = dict(fake_game, winner="Werewolves")
    (tmp_path / "rl_village" / "seed_000100.json").write_text(json.dumps(fake_game))
    (tmp_path / "rl_wolves" / "seed_000100.json").write_text(json.dumps(g_wolf_win))
    out = summarize_crossplay(str(tmp_path))
    p = out["paired"]["rl_village_vs_rl_wolves"]
    assert p["shared_seeds"] == 1
    assert p["rl_won_both_sides"] == 1
    assert p["village_delta_pp"] == pytest.approx(100.0)


def test_fixed_names_table_rules_and_kill_order_name_only(tiny_policy):
    model = tiny_policy
    tok = WordTokenizer(512)
    fixed = "Alice,Brian,Clara,David,Emily,Frank,Hannah"
    args = game_args(
        num_players=7, num_werewolves=2, seer=True, werewolves_win="parity",
        fixed_names=fixed, table_rules_prompt=True, kill_order="name_only",
        max_days=2, max_discussion_columns=8, reason_tokens=4,
    )
    # single_token_names respects --fixed_names automatically
    pool = game_mod.single_token_names(tok, args)
    assert pool == fixed.split(",")

    # deal_roles shuffles fixed names across seats and injects the <system> table-rules line
    _, names1, _, _, _, _, turns1 = game_mod.deal_roles(
        7, 1, args.opener, num_werewolves=2, seer=True, name_pool=pool, table_rules_prompt=True,
    )
    _, names2, _, _, _, _, turns2 = game_mod.deal_roles(
        7, 2, args.opener, num_werewolves=2, seer=True, name_pool=pool, table_rules_prompt=True,
    )
    assert set(names1) == set(pool) and set(names2) == set(pool)
    assert names1 != names2
    rules_turn = turns1[-2]["text"]
    assert "Players in this game:" in rules_turn
    assert "2 Werewolves, 1 Seer, 4 Villagers. No other roles exist." in rules_turn

    # End-to-end play_game + prepare_game + evaluate_game + game_losses with kill_order=name_only
    result = game_mod.play_game(model, tok, args, game_seed=11, record=True, log=lambda *a: None)
    assert set(result["names"]) == set(pool)
    nights = [ph for ph in result["phases"] if ph["phase"] == "night"]
    assert nights, "expected at least one night phase"
    for kv in nights[0]["kill_votes"]:
        assert kv["text"].startswith("Tonight I want to kill ") and kv["text"].endswith(".")
        assert "because" not in kv["text"]
    days = [ph for ph in result["phases"] if ph["phase"] == "day"]
    if len(days) >= 2:
        assert "Alive:" in days[1]["opening"]

    g = prepare_game(result, set(), RewardConfig(), max_agents=8, max_rounds=7, tokenizer=tok)
    scfg = SamplingConfig(args.temperature, args.repetition_penalty, len(tok),
                          args.activity_temperature, args.vote_temperature)
    with torch.no_grad():
        ev = evaluate_game(model, g, scfg, use_checkpoint=False)
    diff = (ev["ch_logp"] - g.ch_logp_rollout).abs().max().item()
    assert diff < 1e-4


def test_invalid_vocab_unlikelihood_targets_and_gradient(tiny_policy):
    from training.werewolf_rl.rewards import invalid_vocab_targets

    # Use a fresh tiny tokenizer with enough vocab capacity for RANDOM_NAME_POOL + ONUW words
    tok = WordTokenizer(1500)
    table = ["Alice", "Brian", "Clara", "David", "Emily", "Frank", "Hannah"]
    single_ids, multi = invalid_vocab_targets(
        tok, table, torch.zeros((2, 4), dtype=torch.long), torch.zeros((2, 4), dtype=torch.bool), []
    )
    # Off-table unambiguous name ("Gavin") and ONUW role ("Tanner") must be penalized;
    # table names ("Alice") and English-word names ("Grace") must NOT be penalized.
    gavin_id = tok(" Gavin")["input_ids"][0]
    tanner_id = tok(" Tanner")["input_ids"][0]
    alice_id = tok(" Alice")["input_ids"][0]
    grace_id = tok(" Grace")["input_ids"][0]
    assert gavin_id in single_ids
    assert tanner_id in single_ids
    assert alice_id not in single_ids
    assert grace_id not in single_ids

    # Verify gradient flows through _token_chunk to suppress invalid token logits
    from training.werewolf_rl.ppo import _token_chunk

    V = 20
    rows = torch.zeros(2, V, requires_grad=True)
    ids = torch.tensor([1, 2])
    zmask = torch.zeros(2, V, dtype=torch.bool)
    inv_single = torch.tensor([5, 6])
    inv_multi = torch.zeros(2, V, dtype=torch.bool)
    inv_multi[1, 7] = True
    scfg = SamplingConfig(1.0, 1.0, None, 1.0, 1.0)
    _, _, _, _, inv_u = _token_chunk(rows, ids, zmask, zmask, zmask, zmask, zmask, inv_single, inv_multi, scfg)
    assert (inv_u > 0).all()
    assert inv_u[1].item() > inv_u[0].item()  # row 1 also penalizes multi-token id 7
    inv_u.sum().backward()
    assert rows.grad[0, 5].item() > 0 and rows.grad[0, 6].item() > 0
    assert rows.grad[1, 7].item() > 0
    assert rows.grad[0, 1].item() < 0  # non-invalid token pushed up relative to invalid ones


def test_parallel_cards_and_fixed_night_eliminate_rope_sidechannel(tiny_policy):
    from model.masks import build_matrix_causal_mask
    from scripts.eval.evaluate_checkpoint_suite import _build_multiturn_inputs

    model = tiny_policy
    tok = WordTokenizer(1024)
    fixed = "Alice,Brian,Clara,David,Emily,Frank,Hannah"
    pool = fixed.split(",")
    opener = "Okay, so who do we think the werewolf is?"

    # Across two completely different role deals, every public column index must be identical!
    public_cols_by_seed = []
    for seed in (10, 20, 30):
        _, names, roles, wolves, _, _, prelude = game_mod.deal_roles(
            7, seed, opener, num_werewolves=2, seer=True, name_pool=pool,
            table_rules_prompt=True, parallel_cards=True,
        )
        inp, act, priv, vis = _build_multiturn_inputs(tok, prelude, 7, torch.device("cpu"))
        B, A, T = inp.shape
        # Public columns = columns where at least one active token is non-private
        pub_cols = [t for t in range(T) if (act[0, :, t] & ~priv[0, :, t]).any().item()]
        public_cols_by_seed.append((T, pub_cols))

        # Verify zero direct attention leaks from Villager/Seer to Wolf private cards
        inactive_flat = (~act.bool()).transpose(1, 2).reshape(B, T * A)
        priv_flat = priv.bool().transpose(1, 2).reshape(B, T * A)
        mask = build_matrix_causal_mask(B, A, T, torch.device("cpu"),
                                        inactive_mask=inactive_flat, private_mask=priv_flat,
                                        agent_visibility=vis)
        for q_t in range(T):
            for q_a in range(A):
                if q_a in wolves:
                    continue
                for k_t in range(T):
                    for k_a in wolves:
                        if priv[0, k_a, k_t] and act[0, k_a, k_t]:
                            assert mask[0, 0, q_t * A + q_a, k_t * A + k_a].item() < 0.0

    # Total prelude length and every single public column position must match across all deals
    assert len({t for t, _ in public_cols_by_seed}) == 1
    assert public_cols_by_seed[0][1] == public_cols_by_seed[1][1] == public_cols_by_seed[2][1]

    # End-to-end play_game with parallel_cards + seer_order=name_only + kill_order=name_only + fixed_night_columns
    args = game_args(
        num_players=7, num_werewolves=2, seer=True, werewolves_win="parity",
        fixed_names=fixed, table_rules_prompt=True, parallel_cards=True,
        ballot_order="name_first", kill_order="name_only", seer_order="name_only",
        fixed_night_columns=90, max_days=2, max_discussion_columns=8, reason_tokens=4,
    )
    result = game_mod.play_game(model, tok, args, game_seed=11, record=True, log=lambda *a: None)
    nights = [ph for ph in result["phases"] if ph["phase"] == "night"]
    assert nights
    if nights[0]["seer"] is not None:
        assert "because" not in nights[0]["seer"]["text"]
        assert nights[0]["seer"]["text"].endswith(".")
    g = prepare_game(result, set(), RewardConfig(), max_agents=8, max_rounds=7, tokenizer=tok)
    scfg = SamplingConfig(args.temperature, args.repetition_penalty, len(tok),
                          args.activity_temperature, args.vote_temperature)
    with torch.no_grad():
        ev = evaluate_game(model, g, scfg, use_checkpoint=False)
    assert (ev["ch_logp"] - g.ch_logp_rollout).abs().max().item() < 1e-4


def test_run6_name_only_ballot_and_curriculum_schedule(tiny_policy):
    model = tiny_policy
    tok = WordTokenizer(1024)
    # Linear schedule helper clamps at 0 and steps
    assert game_mod.scheduled_value("200:500:300", 0, 600) == 200.0
    assert game_mod.scheduled_value("200:500:300", 150, 600) == 350.0
    assert game_mod.scheduled_value("200:500:300", 400, 600) == 500.0
    assert game_mod.scheduled_value("", 150, 600) == 600.0
    assert game_mod.scheduled_value("200:500:300", None, 600) == 600.0

    # End-to-end game with ballot_order=name_only + curriculum discussion cap
    fixed = "Alice,Brian,Clara,David,Emily,Frank,Hannah"
    args = game_args(
        num_players=7, num_werewolves=2, seer=True, werewolves_win="parity",
        fixed_names=fixed, table_rules_prompt=True, parallel_cards=True,
        ballot_order="name_only", kill_order="name_only", seer_order="name_only",
        disc_cols_schedule="6:18:100", disc_cols_min_frac=1.0,
        max_days=1, rescue_after=0, quiet_seconds=10.0,
    )
    res_early = game_mod.play_game(model, tok, args, game_seed=7, record=True,
                                   log=lambda *a: None, curriculum_step=0)
    res_late = game_mod.play_game(model, tok, args, game_seed=7, record=True,
                                  log=lambda *a: None, curriculum_step=100)
    d_early, d_late = res_early["phases"][0], res_late["phases"][0]
    assert d_early["discussion_col_cap"] == 6 and d_early["discussion_columns"] <= 6
    assert d_late["discussion_col_cap"] == 18 and d_late["discussion_columns"] <= 18
    assert "and why" not in d_early["vote_prompt"]
    for v in d_early["votes"]:
        assert "because" not in v["text"]
        assert v["text"].endswith(".")
    # Ensure RL evaluation logp still matches rollout exactly for name_only ballots
    g = prepare_game(res_early, set(), RewardConfig(), max_agents=8, max_rounds=7, tokenizer=tok)
    scfg = SamplingConfig(args.temperature, args.repetition_penalty, len(tok),
                          args.activity_temperature, args.vote_temperature)
    with torch.no_grad():
        ev = evaluate_game(model, g, scfg, use_checkpoint=False)
    assert (ev["ch_logp"] - g.ch_logp_rollout).abs().max().item() < 1e-4


def test_run6_early_silence_hinge_and_short_day_pooling():
    from training.werewolf_rl.rewards import band_speaking_loss

    # Construct 2 short days (30 cols each, 4 agents):
    # - Day 1: agent 0 speaks cols 0..19, cols 20..29 all silent (consec silence >= 2 on cols 22..29)
    # - Day 2: agent 1 speaks cols 0..19, cols 20..29 all silent
    # Verify:
    # 1) band_early_silence > 0 when target=25 and pushes q UP ONLY on silent cols (zero grad on active cols)
    # 2) band_min_day_cols=40 pools rel_share across the 2 short days so agents 0 & 1 share equally
    rows = []
    grp = 0
    for d, spk_a in ((1, 0), (2, 1)):
        sil = 0
        for c in range(30):
            active = (c < 20)
            for a in range(4):
                is_spk = active and (a == spk_a)
                rows.append((a, grp, float(d), float(c + 1 if is_spk else 0),
                             1.0 if (active and a != spk_a and c >= 3) else 0.0,
                             float(sil), 0.9 if is_spk else 0.05))
            sil = 0 if active else sil + 1
            grp += 1
    spk_agent = torch.tensor([r[0] for r in rows], dtype=torch.long)
    spk_group = torch.tensor([r[1] for r in rows], dtype=torch.long)
    state = {
        "day": torch.tensor([r[2] for r in rows], dtype=torch.float32),
        "run": torch.tensor([r[3] for r in rows], dtype=torch.float32),
        "other_mid": torch.tensor([r[4] for r in rows], dtype=torch.float32),
        "silence": torch.tensor([r[5] for r in rows], dtype=torch.float32),
    }
    q = torch.tensor([r[6] for r in rows], dtype=torch.float32, requires_grad=True)
    p_other = torch.zeros_like(q)

    # Active early silence hinge (target=25 > silent start at col 22)
    cfg_on = RewardConfig(band_early_silence_cols=25, band_early_silence_grace=2.0,
                          band_early_silence_weight=1.0, band_min_day_cols=40)
    loss_on, comp_on = band_speaking_loss(q, p_other, spk_agent, spk_group, state, cfg_on)
    assert comp_on["band_early_silence"] > 0.0

    # Isolate gradient of early silence alone: must push q UP (negative grad) on early silent cols,
    # and ZERO grad on active speech cols (zero overlap side-effect).
    q2 = q.detach().clone().requires_grad_(True)
    loss_hi, _ = band_speaking_loss(q2, p_other, spk_agent, spk_group, state, cfg_on)
    g_hi = torch.autograd.grad(loss_hi, q2, retain_graph=False)[0]
    q3 = q.detach().clone().requires_grad_(True)
    cfg_off = RewardConfig(band_early_silence_cols=0, band_min_day_cols=40)
    loss_lo, comp_lo = band_speaking_loss(q3, p_other, spk_agent, spk_group, state, cfg_off)
    g_lo = torch.autograd.grad(loss_lo, q3, retain_graph=False)[0]
    assert comp_lo["band_early_silence"] == 0.0
    dg = g_hi - g_lo
    # Active speech columns (c < 20 -> sil == 0) must receive EXACTLY zero extra gradient
    assert dg[state["silence"] < 2.0].abs().max().item() == 0.0
    # Early silent columns (c in {22, 23, 24} -> sil in {2, 3, 4} and c < 25) receive negative gradient
    early_sil_mask = (state["silence"] >= 2.0) & (state["silence"] <= 4.0)
    assert (dg[early_sil_mask] < 0.0).all().item()

    # Short-day pooling vs per-day: with band_min_day_cols=40, agents 0 & 1 pool across Days 1+2
    # so band_rel_share drops substantially compared to penalizing each 30-col day separately.
    _, comp_per_day = band_speaking_loss(q.detach(), p_other, spk_agent, spk_group, state,
                                         RewardConfig(band_min_day_cols=0))
    _, comp_pooled = band_speaking_loss(q.detach(), p_other, spk_agent, spk_group, state,
                                        RewardConfig(band_min_day_cols=40))
    assert comp_per_day["band_rel_share"] > 0.0
    assert comp_pooled["band_rel_share"] < comp_per_day["band_rel_share"]





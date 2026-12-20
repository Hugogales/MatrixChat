"""Pieces shared by the single-job RL trainer and the always-on distributed trainer.

Model setup (which parameters train, the KL reference, dtype), checkpointing,
and the advantage computation (turn-level GAE -> per-role EMA normalization ->
50/50 mix) so both trainers compute exactly the same thing.
"""

from __future__ import annotations

import os
import shutil
import time
from types import SimpleNamespace

import torch
import torch.nn as nn

from . import conv_metrics as cm
from .game import ROLES
from .rewards import RewardConfig, discounted_gae, game_rewards, round_rewards

INTERFACE_MODULES = ("agent_embeddings", "agent_attention", "agent_same_attention_bias", "agent_relation_bias",
                     "agent_dynamic_state", "channel_embeddings", "inactive_embedding", "activity_head")


def add_rl_args(p):
    """Optimization, loss-balance and reward flags (shared by both trainers)."""
    p.add_argument("--ppo_epochs", type=int, default=2)
    p.add_argument("--lora_lr", type=float, default=1e-5)
    p.add_argument("--interface_lr", type=float, default=1e-5)
    p.add_argument("--activity_lr", type=float, default=0.0,
                   help="Optional separate LR for activity_head (0 = use --interface_lr). Useful with "
                        "--conv_grad_scope activity_only so the 2.6k-param linear head moves at a normal pace.")
    p.add_argument("--base_lr", type=float, default=1e-6)
    p.add_argument("--critic_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--token_chunk", type=int, default=128, help="Word-token rows per vocab-logit chunk.")
    # Loss balance (plan section 6.2).
    p.add_argument("--lambda_conv", type=float, default=1.0)
    p.add_argument("--lambda_ppo", type=float, default=0.25)
    p.add_argument("--beta_kl", type=float, default=0.02)
    p.add_argument("--kl_reference", choices=["sft", "qwen"], default="sft")
    p.add_argument("--kl_speak", type=int, default=1,
                   help="1 = the KL term also covers speak/stop decisions (run2 behaviour); 0 = KL only on "
                        "text tokens and name choices, so it anchors the words without fighting the "
                        "human-band speaking loss. kl_text / kl_speak are logged either way.")
    p.add_argument("--conv_grad_scope", choices=["all", "activity_only"], default="all",
                   help="all = speaking band gradients flow into LoRA + interface + activity_head; "
                        "activity_only = detach the hidden state before activity_head for L_conv (and clip "
                        "activity_head separately) so speaking penalties cannot distort LoRA or squash PPO.")
    p.add_argument("--kl_log_every", type=int, default=10,
                   help="With --beta_kl 0 the reference pass is skipped; still run it every this many steps "
                        "so KL to the reference is logged as a drift warning (0 = never).")
    p.add_argument("--critic_warmup_steps", type=int, default=0,
                   help="First this many steps train only the critic (policy frozen, no new weights published).")
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--w_round_adv", type=float, default=0.5)
    p.add_argument("--w_game_adv", type=float, default=0.5)
    p.add_argument("--gamma_round", type=float, default=0.95)
    p.add_argument("--lambda_round", type=float, default=0.95)
    p.add_argument("--gamma_game", type=float, default=0.97)
    p.add_argument("--lambda_game", type=float, default=0.95)
    p.add_argument("--huber_delta", type=float, default=1.0)
    p.add_argument("--adv_clip", type=float, default=5.0,
                   help="Clip per-role-normalized advantages to +-this (0 = off). Guards against a role "
                        "whose running variance is still tiny early on (e.g. a batch with no winner).")
    # Pillar weights (defaults = RewardConfig = the plan).
    for name, default in vars(RewardConfig()).items():
        p.add_argument(f"--{name}", type=type(default), default=default)
    return p


def pick_dtype(name, device):
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32" or device.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def set_trainable(model, saved, train_base_layers):
    """LoRA + matrix-interface modules (+ the SFT-unfrozen base layers). Returns those layers' names."""
    for p in model.parameters():
        p.requires_grad = False
    named = dict(model.named_parameters())
    for name, p in named.items():
        if "lora_" in name:
            p.requires_grad = True
    for module_name in INTERFACE_MODULES:
        module = getattr(model, module_name, None)
        if module is not None:
            for p in module.parameters():
                p.requires_grad = True
    base_keys = []
    for key in (saved.get("unfrozen_base_parameters") or {}):
        full = "base_model." + key
        if full in named:
            base_keys.append(full)
            named[full].requires_grad = train_base_layers
    return base_keys


def optimizer_groups(model, critic, args):
    act_lr = getattr(args, "activity_lr", 0.0) or 0.0
    act_ids = ({id(p) for p in model.activity_head.parameters()}
               if act_lr > 0 and getattr(model, "activity_head", None) is not None else set())
    interface_ids = {id(p) for name in INTERFACE_MODULES for m in [getattr(model, name, None)]
                     if m is not None for p in m.parameters()} - act_ids
    groups = {"activity": [], "interface": [], "lora": [], "base": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in act_ids:
            key = "activity"
        elif id(p) in interface_ids:
            key = "interface"
        elif "lora_" in name:
            key = "lora"
        else:
            key = "base"
        groups[key].append(p)
    lrs = {"activity": act_lr, "interface": args.interface_lr, "lora": args.lora_lr, "base": args.base_lr}
    out = [{"params": ps, "lr": lrs[k], "group_name": k} for k, ps in groups.items() if ps]
    out.append({"params": list(critic.parameters()), "lr": args.critic_lr, "group_name": "critic"})
    return out


def reference_state(model, kind, base_keys):
    """Parameter values of the KL reference, keyed by model parameter name."""
    named = dict(model.named_parameters())
    if kind == "sft":  # only what training changes; frozen weights already equal the reference
        return {n: p.detach().clone() for n, p in named.items() if p.requires_grad}
    ref = {}
    for n, p in named.items():
        if "lora_B" in n:
            ref[n] = torch.zeros_like(p)  # LoRA delta = B @ A = 0
        elif n.startswith(("agent_embeddings.", "agent_dynamic_state.output_proj.")):
            ref[n] = torch.zeros_like(p)
        elif n.startswith("agent_attention.") and n.rsplit(".", 2)[-2] in ("q", "k", "v"):
            ref[n] = torch.zeros_like(p)
    for key, value in getattr(model, "pretrained_unfrozen", {}).items():
        full = "base_model." + key
        if full in named:
            ref[full] = value.to(device=named[full].device, dtype=named[full].dtype)
    return ref


class SwapParams:
    """Temporarily point parameters at other tensors (no copies)."""

    def __init__(self, model, state):
        self.named = dict(model.named_parameters())
        self.state = state
        self.saved = {}

    def __enter__(self):
        for n, t in self.state.items():
            self.saved[n] = self.named[n].data
            self.named[n].data = t
        return self

    def __exit__(self, *exc):
        for n, t in self.saved.items():
            self.named[n].data = t


def disable_dropout(module):
    """PPO ratios must not depend on dropout noise."""
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0


def save_checkpoint(step_dir, model, critic, ema, optimizer, scaler, saved_cfg, base_keys, step, args,
                    version=None, keep_last=0):
    """Write an inference checkpoint (loadable by werewolf_game.py) plus ``rl_state.pt`` for resuming.

    Returns the seconds it took.
    """
    from training.checkpoint import build_checkpoint_payload

    t0 = time.time()
    os.makedirs(step_dir, exist_ok=True)
    cfg = SimpleNamespace(**{**saved_cfg, "lora_enable": True})
    payload = build_checkpoint_payload(model, cfg, metadata={"werewolf_rl_step": step, "args": vars(args)})
    named = dict(model.named_parameters())
    payload["unfrozen_base_parameters"] = {k[len("base_model."):]: named[k].detach().cpu().clone()
                                           for k in base_keys} or None
    torch.save(payload, os.path.join(step_dir, "model_state.pt"))
    model.base_model.save_pretrained(os.path.join(step_dir, "lora_adapters"))
    torch.save({
        "step": step,
        "trainable": {n: p.detach().cpu() for n, p in named.items() if p.requires_grad},
        "critic": critic.state_dict(), "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict() if scaler else None,
        "version": step if version is None else version,
    }, os.path.join(step_dir, "rl_state.pt.tmp"))
    os.replace(os.path.join(step_dir, "rl_state.pt.tmp"), os.path.join(step_dir, "rl_state.pt"))
    print(f"[info] saved {step_dir}", flush=True)
    if keep_last > 0:
        root = os.path.dirname(step_dir)
        steps = sorted(d for d in os.listdir(root) if d.startswith("step_") and os.path.isdir(os.path.join(root, d)))
        for old in steps[:-keep_last]:
            shutil.rmtree(os.path.join(root, old), ignore_errors=True)
            print(f"[info] removed old checkpoint {old}", flush=True)
    return time.time() - t0


def load_rl_state(path, model, critic, ema, optimizer, scaler=None):
    """Restore a ``rl_state.pt``; returns ``(step, version)``."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    named = dict(model.named_parameters())
    with torch.no_grad():
        for n, t in state["trainable"].items():
            named[n].data.copy_(t.to(named[n].device, named[n].dtype))
    critic.load_state_dict(state["critic"])
    ema.load_state_dict(state["ema"])
    optimizer.load_state_dict(state["optimizer"])
    if scaler and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    return state["step"], state.get("version", state["step"])


def needs_reference(args, step):
    """Whether this step needs the reference pass: always when KL is in the loss, else only to log it."""
    if args.beta_kl > 0:
        return True
    return args.kl_log_every > 0 and step % args.kl_log_every == 0


def in_critic_warmup(args, step):
    return step <= args.critic_warmup_steps


def turn_advantages(g, v_round, v_game, args):
    """Per-agent turn-level GAE for both heads. Returns ``(adv [U, 2], targets [U, 2])`` on CPU."""
    rr, rg = g.turn_r_round.cpu().tolist(), g.turn_r_game.cpu().tolist()
    a_round, a_game = [0.0] * len(rr), [0.0] * len(rr)
    for seq in g.agent_turns:
        if not seq:
            continue
        ar = discounted_gae([rr[u] for u in seq], [v_round[u] for u in seq], args.gamma_round, args.lambda_round)
        ag = discounted_gae([rg[u] for u in seq], [v_game[u] for u in seq], args.gamma_game, args.lambda_game)
        for u, x, y in zip(seq, ar, ag):
            a_round[u], a_game[u] = x, y
    adv = torch.tensor([a_round, a_game]).t()
    return adv, adv + torch.tensor([v_round, v_game]).t()


def mix_advantages(normed, args):
    """Clip the per-role-normalized ``[U, 2]`` advantages and mix them into one per turn."""
    if args.adv_clip > 0:
        normed = normed.clamp(-args.adv_clip, args.adv_clip)
    return args.w_round_adv * normed[:, 0] + args.w_game_adv * normed[:, 1]


def epoch_summary(totals, norm, kl_on_speak, conv_loss_mode="bands"):
    """Per-action / per-game means from summed ``game_losses`` stats."""
    kl_count = max(norm["actions"] - (0 if kl_on_speak else norm["speaks"]), 1)
    n_games = max(float(norm.get("games", 1.0)), 1.0)
    floor_denom = n_games if conv_loss_mode == "bands" else max(norm["speaks"], 1)
    out = {
        "ppo_loss": totals.get("ppo_loss", 0.0),
        "conv_loss": totals.get("conv_loss", 0.0),
        "ppo_clip_frac": totals.get("clip_frac", 0.0) / max(norm["actions"], 1),
        "approx_kl_old": totals.get("approx_kl_old", 0.0) / max(norm["actions"], 1),
        "kl_ref": totals["kl_ref"] / kl_count if "kl_ref" in totals else None,
        "kl_text": (totals["kl_text_sum"] / max(norm["actions"] - norm["speaks"], 1)
                    if "kl_text_sum" in totals else None),
        "kl_speak": (totals["kl_speak_sum"] / max(norm["speaks"], 1) if "kl_speak_sum" in totals else None),
        "floor_penalty": totals.get("floor", 0.0) / floor_denom,
        "self_rep": totals.get("self_rep", 0.0) / max(norm["tokens"], 1),
        "echo": totals.get("echo", 0.0) / max(norm["tokens"], 1),
        "filler": totals.get("filler", 0.0) / max(norm["tokens"], 1),
        "invalid_vocab": totals.get("invalid_vocab", 0.0) / max(norm["tokens"], 1),
    }
    bands = {k: totals[k] / n_games for k in totals if k.startswith("band_")}
    if bands:
        out["bands"] = bands
    return out


HUMAN_K2_BANDS = {
    "overlap_rate": (None, 0.185),
    "interruption_rate": (None, 0.068),
    "silence_fraction": (None, 0.202),
    "mean_utterance_words": (3.15, 11.27),
    "short_utterance_share": (None, 0.448),
    "filler_share": (None, 0.158),
    "distinct_2": (0.767, None),
    "self_repetition": (None, 0.076),
    "speaking_gini": (None, 0.397),
}


def batch_language_summary(results, tokenizer=None):
    """Concise language/turn-taking metrics averaged over a batch's discussion days, with
    ``out_of_band`` flags against the human Werewolf k=2 bands."""
    keys = ("overlap_rate", "interruption_rate", "silence_fraction", "mean_utterance_words",
            "mean_utterance_tokens", "short_utterance_share", "filler_share", "distinct_2",
            "self_repetition", "speaking_gini", "name_mention_rate")
    # Counts per discussion day (the phone reports show "how many", not only rates).
    counts = ("utterances_per_day", "interruptions_per_day")
    vals = {k: [] for k in keys + counts}
    for r in results:
        if "rollout" not in r:
            continue
        for day in cm.days_from_game_result(r):
            if not day["columns"]:
                continue
            m = cm.day_metrics(day["columns"], decode=tokenizer, names=day["names"], players=day["players"])
            g = m["game"]
            for k in keys:
                if g.get(k) is not None:
                    vals[k].append(float(g[k]))
            vals["utterances_per_day"].append(float(g.get("n_utterances") or 0))
            vals["interruptions_per_day"].append(float(sum(bool(u.get("interruption")) for u in m["utterances"])))
    summary = {k: (round(sum(v) / len(v), 4) if v else None) for k, v in vals.items()}
    oob = []
    for k, (lo, hi) in HUMAN_K2_BANDS.items():
        v = summary.get(k)
        if v is None:
            continue
        if lo is not None and v < lo:
            oob.append(f"{k}<{lo}")
        if hi is not None and v > hi:
            oob.append(f"{k}>{hi}")
    summary["out_of_band"] = oob
    return summary


def batch_role_summary(results, reward_cfg: RewardConfig, critic_fit=None):
    """Per-role table (Villager / Seer / Werewolf): win rate, mean S_vote, S_suspicion, r_round
    (the round reward per ballot: w_suspicion * S_suspicion + w_vote * S_vote), S_win, and critic
    explained variance."""
    acc = {role: {"wins": [], "s_vote": [], "s_susp": [], "s_win": [], "r_round": []} for role in ROLES}
    for r in results:
        ev = r["events"]
        roles = ev["roles"]
        winner = ev.get("winner")
        wins = game_rewards(ev, reward_cfg)
        rounds = round_rewards(ev, reward_cfg)
        for seat, role in enumerate(roles):
            if role not in acc:
                continue
            team = "Werewolves" if role == "Werewolf" else "Village"
            if winner is not None:
                acc[role]["wins"].append(1.0 if winner == team else 0.0)
            acc[role]["s_win"].append(float(wins[seat]))
        for (seat, _day), rv in rounds.items():
            role = roles[seat]
            if role in acc:
                acc[role]["s_vote"].append(float(rv["s_vote"]))
                acc[role]["s_susp"].append(float(rv["s_suspicion"]))
                if rv.get("r_round") is not None:
                    acc[role]["r_round"].append(float(rv["r_round"]))
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None  # noqa: E731
    ev_r = (critic_fit or {}).get("ev_round_by_role", {})
    ev_g = (critic_fit or {}).get("ev_game_by_role", {})
    out = {}
    for role in ROLES:
        row = acc[role]
        if not row["s_win"] and not row["s_vote"]:
            continue
        out[role] = {
            "win_rate": mean(row["wins"]),
            "s_vote": mean(row["s_vote"]),
            "s_suspicion": mean(row["s_susp"]),
            "r_round": mean(row["r_round"]),
            "s_win": mean(row["s_win"]),
            "ev_round": round(ev_r[role], 4) if ev_r.get(role) is not None else None,
            "ev_game": round(ev_g[role], 4) if ev_g.get(role) is not None else None,
        }
    return out

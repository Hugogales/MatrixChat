"""Paired cross-play evaluation for MatrixChat Werewolf RL checkpoints.

Plays identical deals (same seeds, names, role assignments) across modes:
  * ``rl_village``: RL controls Villagers + Seer; opponent (default: SFT v0) controls Werewolves.
  * ``rl_wolves``:  RL controls Werewolves; opponent controls Villagers + Seer.
  * ``sft_vs_sft``: opponent self-play (optional paired control on identical deals).
  * ``rl_vs_rl``:   RL self-play (optional paired control on identical deals).

Example (single GPU or multi-GPU sharded):
    python scripts/eval/werewolf_crossplay.py \
        --run_dir checkpoints/werewolf_rl/continuous/run3 \
        --rl_weights checkpoints/werewolf_rl/continuous/run3/milestones/policy_v000100.pt \
        --out_dir diagnostics/werewolf_crossplay/run3_v100_vs_sft \
        --num_seeds 64 --shard_id 0 --num_shards 8

Summarize all finished shards (CPU-only):
    python scripts/eval/werewolf_crossplay.py \
        --out_dir diagnostics/werewolf_crossplay/run3_v100_vs_sft --summarize_only
"""

import argparse
import gc
import json
import math
import os
import sys
import time
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from scripts.eval.analyze_werewolf_games import game_facts, summarize  # noqa: E402


VALID_MODES = ("rl_village", "rl_wolves", "sft_vs_sft", "rl_vs_rl")


def _apply_policy_weights(model, weights_path):
    import torch

    state = torch.load(weights_path, map_location="cpu", weights_only=False)
    named = dict(model.named_parameters())
    missing = [n for n in state if n not in named]
    if missing:
        raise KeyError(f"{weights_path} has {len(missing)} unknown parameter(s), e.g. {missing[:3]}")
    with torch.no_grad():
        for n, t in state.items():
            named[n].data.copy_(t.to(device=named[n].device, dtype=named[n].dtype))


def _load_run_defaults(run_dir):
    cfg = {}
    if not run_dir:
        return cfg
    lj = os.path.join(run_dir, "launch.json")
    if os.path.isfile(lj):
        with open(lj) as f:
            launch = json.load(f)
        env = launch.get("env", {})
        for k in ("CHECKPOINT_DIR", "HYPERPARAMETERS", "MODEL_PATH"):
            if env.get(k):
                cfg[k.lower()] = env[k]
    gc_path = os.path.join(run_dir, "game_config.json")
    if os.path.isfile(gc_path):
        with open(gc_path) as f:
            cfg["game_config"] = json.load(f)
    return cfg


def _build_game_args(game_cfg):
    from training.werewolf_rl.game import add_game_args

    ap = argparse.ArgumentParser()
    add_game_args(ap)
    defaults = vars(ap.parse_args([]))
    defaults.update(game_cfg or {})
    return SimpleNamespace(**defaults)


def _two_sided_binom_p(k, n):
    """Exact two-sided binomial test p-value for k successes in n trials (p=0.5)."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _mode_stats(games):
    if not games:
        return None
    facts = [game_facts(g, i + 1) for i, g in enumerate(games)]
    s = summarize(facts)
    n = s["games"]
    vw = s["village_wins"]
    vwr = s["village_win_rate"]
    se = math.sqrt(vwr * (1.0 - vwr) / n) if n else 0.0
    p_wolf = [g["villager_mean_p_vote_wolf"] for g in games if g.get("villager_mean_p_vote_wolf") is not None]
    ch = [g["villager_vote_chance"] for g in games if g.get("villager_vote_chance") is not None]
    cols = [g.get("matrix_columns", 0) for g in games]
    days = [g.get("days_played", 0) for g in games]
    return {
        "games": n,
        "village_wins": vw,
        "village_win_rate": vwr,
        "village_win_se": se,
        "wolf_win_rate": 1.0 - vwr,
        "mean_p_vote_wolf": sum(p_wolf) / len(p_wolf) if p_wolf else None,
        "mean_chance": sum(ch) / len(ch) if ch else None,
        "mean_days": sum(days) / len(days) if days else None,
        "mean_columns": sum(cols) / len(cols) if cols else None,
        "strategy": s.get("strategy", {}),
    }


def summarize_crossplay(out_dir):
    by_mode = {}
    for mode in VALID_MODES:
        mdir = os.path.join(out_dir, mode)
        if not os.path.isdir(mdir):
            continue
        games = []
        for fn in sorted(os.listdir(mdir)):
            if not fn.endswith(".json"):
                continue
            try:
                with open(os.path.join(mdir, fn)) as f:
                    games.append(json.load(f))
            except (OSError, json.JSONDecodeError):
                continue
        if games:
            by_mode[mode] = games

    summary = {"out_dir": out_dir, "modes": {}}
    for mode, games in by_mode.items():
        summary["modes"][mode] = _mode_stats(games)

    # Paired comparisons on shared seeds
    paired = {}
    if "rl_village" in by_mode and "rl_wolves" in by_mode:
        rv = {g["game_seed"]: g for g in by_mode["rl_village"]}
        rw = {g["game_seed"]: g for g in by_mode["rl_wolves"]}
        shared = sorted(set(rv) & set(rw))
        if shared:
            # For each shared seed: RL Village win (1/0) vs RL Wolves facing SFT Village (SFT Village win = 1/0)
            # Net RL advantage across the pair: (+1 if RL wins both, 0 if split, -1 if SFT wins both)
            rl_wins_v = sum(rv[s]["winner"] == "Village" for s in shared)
            sft_wins_v = sum(rw[s]["winner"] == "Village" for s in shared)
            rl_both = sum(rv[s]["winner"] == "Village" and rw[s]["winner"] == "Werewolves" for s in shared)
            sft_both = sum(rv[s]["winner"] == "Werewolves" and rw[s]["winner"] == "Village" for s in shared)
            discordant = rl_both + sft_both
            paired["rl_village_vs_rl_wolves"] = {
                "shared_seeds": len(shared),
                "rl_village_win_rate": rl_wins_v / len(shared),
                "sft_village_win_rate": sft_wins_v / len(shared),
                "village_delta_pp": 100.0 * (rl_wins_v - sft_wins_v) / len(shared),
                "rl_won_both_sides": rl_both,
                "sft_won_both_sides": sft_both,
                "split_pairs": len(shared) - discordant,
                "mcnemar_p_two_sided": _two_sided_binom_p(rl_both, discordant),
            }

    for mode, baseline_key in (("rl_village", "sft_vs_sft"), ("rl_wolves", "sft_vs_sft")):
        if mode in by_mode and baseline_key in by_mode:
            a = {g["game_seed"]: g for g in by_mode[mode]}
            b = {g["game_seed"]: g for g in by_mode[baseline_key]}
            shared = sorted(set(a) & set(b))
            if shared:
                a_vw = sum(a[s]["winner"] == "Village" for s in shared)
                b_vw = sum(b[s]["winner"] == "Village" for s in shared)
                a_only = sum(a[s]["winner"] == "Village" and b[s]["winner"] != "Village" for s in shared)
                b_only = sum(a[s]["winner"] != "Village" and b[s]["winner"] == "Village" for s in shared)
                paired[f"{mode}_vs_{baseline_key}"] = {
                    "shared_seeds": len(shared),
                    f"{mode}_village_win_rate": a_vw / len(shared),
                    f"{baseline_key}_village_win_rate": b_vw / len(shared),
                    "village_delta_pp": 100.0 * (a_vw - b_vw) / len(shared),
                    "mcnemar_p_two_sided": _two_sided_binom_p(a_only, a_only + b_only),
                }

    summary["paired"] = paired
    out_json = os.path.join(out_dir, "summary.json")
    with open(out_json + ".tmp", "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(out_json + ".tmp", out_json)

    print(f"=== Cross-Play Summary: {out_dir} ===")
    for mode, st in summary["modes"].items():
        if not st:
            continue
        pw = f"{st['mean_p_vote_wolf']:.3f} (ch {st['mean_chance']:.3f})" if st["mean_p_vote_wolf"] is not None else "n/a"
        print(
            f"  {mode:12s} (n={st['games']:3d}): Village win {st['village_win_rate']:.3f} (+-{st['village_win_se']:.3f}) | "
            f"Wolf win {st['wolf_win_rate']:.3f} | p_vote_wolf {pw} | days {st['mean_days']:.2f} | cols {st['mean_columns']:.0f}"
        )
        sp = st.get("strategy", {})
        if sp:
            skw = sp.get("seer_p_known_wolf", {})
            skv = sp.get("seer_p_known_vill", {})
            wp = sp.get("wolf_p_partner", {})
            wa = sp.get("wolf_agree", {})
            print(
                f"               strategy: Seer P(wolf)={skw.get('mean') or 0:.3f} (n={skw.get('n',0)}) "
                f"Seer P(vill)={skv.get('mean') or 0:.3f} (n={skv.get('n',0)}) | "
                f"Wolf P(partner)={wp.get('mean') or 0:.3f} (n={wp.get('n',0)}) "
                f"Wolves agree={100*(wa.get('rate') or 0):.1f}% ({wa.get('hits',0)}/{wa.get('total',0)})"
            )
    if paired:
        print("\n=== Paired Comparisons (identical deals) ===")
        for name, p in paired.items():
            print(f"  {name}: {json.dumps(p)}")
    print(f"\nWrote {out_json}")
    return summary


def run_eval(args):
    import torch
    from training.werewolf_rl.game import load_game_model, play_game, single_token_names

    os.makedirs(args.out_dir, exist_ok=True)
    if args.summarize_only:
        summarize_crossplay(args.out_dir)
        return

    run_defaults = _load_run_defaults(args.run_dir)
    ckpt_dir = args.checkpoint_dir or run_defaults.get("checkpoint_dir")
    hparams = args.hyperparameters or run_defaults.get("hyperparameters")
    model_path = args.model_path or run_defaults.get("model_path")
    if not (ckpt_dir and hparams and model_path):
        raise SystemExit("Need --run_dir (with launch.json) or explicit --checkpoint_dir/--hyperparameters/--model_path")
    if not args.rl_weights:
        raise SystemExit("Need --rl_weights (path to policy_v*.pt)")

    game_args = _build_game_args(run_defaults.get("game_config"))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in VALID_MODES:
            raise SystemExit(f"Unknown mode {m!r}; expected subset of {VALID_MODES}")

    device = torch.device(args.device)
    opp_device = torch.device(args.opp_device) if args.opp_device else device
    if args.dtype == "auto":
        # V100 (sm_70) reports bf16 supported via slow software emulation; use native fp16 unless sm_80+.
        use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
        dtype = torch.bfloat16 if use_bf16 else torch.float16
    elif args.dtype == "bf16":
        dtype = torch.bfloat16
    elif args.dtype == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    # Build job list: interleave modes per seed so partial runs stay balanced across modes.
    all_jobs = [(seed, mode) for seed in range(args.seed_start, args.seed_start + args.num_seeds) for mode in modes]
    my_jobs = [job for idx, job in enumerate(all_jobs) if idx % args.num_shards == args.shard_id]

    pending = []
    for seed, mode in my_jobs:
        mdir = os.path.join(args.out_dir, mode)
        os.makedirs(mdir, exist_ok=True)
        out_path = os.path.join(mdir, f"seed_{seed:06d}.json")
        if not os.path.isfile(out_path):
            pending.append((seed, mode, out_path))

    print(
        f"[shard {args.shard_id}/{args.num_shards}] device={device} dtype={dtype} "
        f"total_assigned={len(my_jobs)} pending={len(pending)} rl_weights={args.rl_weights}"
    )
    if not pending:
        print(f"[shard {args.shard_id}] all assigned games already exist; done.")
        if args.shard_id == 0:
            summarize_crossplay(args.out_dir)
        return

    need_rl = any(m in ("rl_village", "rl_wolves", "rl_vs_rl") for _, m, _ in pending)
    need_opp = any(m in ("rl_village", "rl_wolves", "sft_vs_sft") for _, m, _ in pending)

    rl_model = opp_model = tokenizer = None
    if need_rl:
        rl_model, tokenizer, _, _ = load_game_model(
            model_path, ckpt_dir, game_args.num_players, "auto", device, dtype, hyperparameters=hparams
        )
        _apply_policy_weights(rl_model, args.rl_weights)
        rl_model.eval()
        print(f"[shard {args.shard_id}] loaded RL model ({args.rl_weights}) on {device}", flush=True)
    if need_opp:
        opp_model, tok2, _, _ = load_game_model(
            model_path, ckpt_dir, game_args.num_players, "auto", opp_device, dtype, hyperparameters=hparams
        )
        if tokenizer is None:
            tokenizer = tok2
        if args.opp_weights:
            _apply_policy_weights(opp_model, args.opp_weights)
            print(f"[shard {args.shard_id}] loaded opponent model ({args.opp_weights}) on {opp_device}", flush=True)
        else:
            print(f"[shard {args.shard_id}] loaded SFT v0 opponent model ({ckpt_dir}) on {opp_device}", flush=True)
        opp_model.eval()

    name_pool = single_token_names(tokenizer, game_args) if game_args.name_pool == "single_token" else None

    for i, (seed, mode, out_path) in enumerate(pending, 1):
        t0 = time.time()
        with torch.inference_mode():
            if mode == "rl_village":
                res = play_game(
                    rl_model, tokenizer, game_args, seed,
                    record=False, log=lambda *_: None, name_pool=name_pool,
                    opponent_model=opp_model, opponent_roles=("Werewolf",),
                )
            elif mode == "rl_wolves":
                res = play_game(
                    rl_model, tokenizer, game_args, seed,
                    record=False, log=lambda *_: None, name_pool=name_pool,
                    opponent_model=opp_model, opponent_roles=("Villager", "Seer"),
                )
            elif mode == "sft_vs_sft":
                res = play_game(
                    opp_model, tokenizer, game_args, seed,
                    record=False, log=lambda *_: None, name_pool=name_pool,
                )
            else:  # rl_vs_rl
                res = play_game(
                    rl_model, tokenizer, game_args, seed,
                    record=False, log=lambda *_: None, name_pool=name_pool,
                )
        dt = time.time() - t0
        res["crossplay"] = {
            "mode": mode,
            "rl_weights": args.rl_weights,
            "opp_weights": args.opp_weights or "sft_v0",
            "seconds": round(dt, 2),
        }
        tmp = out_path + f".tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, out_path)
        print(
            f"[shard {args.shard_id}] ({i}/{len(pending)}) seed={seed} mode={mode:10s} "
            f"winner={res['winner']:10s} days={res['days_played']} cols={res['matrix_columns']} ({dt:.1f}s)",
            flush=True,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.num_shards == 1 or args.shard_id == 0:
        summarize_crossplay(args.out_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run_dir", default="", help="continuous run dir (reads game_config.json and launch.json)")
    ap.add_argument("--checkpoint_dir", default="", help="override SFT checkpoint dir")
    ap.add_argument("--hyperparameters", default="", help="override hyperparameters json")
    ap.add_argument("--model_path", default="", help="override base Qwen model path")
    ap.add_argument("--rl_weights", default="", help="path to RL policy_v*.pt weights")
    ap.add_argument("--opp_weights", default="", help="optional opponent policy_v*.pt (default: SFT v0)")
    ap.add_argument("--out_dir", required=True, help="directory to store games and summary.json")
    ap.add_argument("--num_seeds", type=int, default=64, help="number of paired deals/seeds")
    ap.add_argument("--seed_start", type=int, default=100000, help="first game seed")
    ap.add_argument("--modes", default="rl_village,rl_wolves", help="comma-separated subset of rl_village,rl_wolves,sft_vs_sft,rl_vs_rl")
    ap.add_argument("--shard_id", type=int, default=0, help="worker shard index [0..num_shards-1]")
    ap.add_argument("--num_shards", type=int, default=1, help="total parallel worker shards")
    ap.add_argument("--device", default="cuda:0", help="torch device for RL model")
    ap.add_argument("--opp_device", default="", help="optional separate torch device for opponent model")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--summarize_only", action="store_true", help="only aggregate finished games on CPU")
    run_eval(ap.parse_args(argv))


if __name__ == "__main__":
    main()

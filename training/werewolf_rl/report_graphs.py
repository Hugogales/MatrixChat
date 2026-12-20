"""Reward and loss graphs for the Werewolf RL phone reports (hourly and daily).

``make_graphs`` draws two small PNGs from ``learner/metrics.jsonl`` rows (``run_report.dated_steps``):

* **rewards**: team win rates, and per role (Villager / Seer / Werewolf) the round reward per
  ballot, vote accuracy, suspicion score and game reward (S_win), plus the round reward per turn;
* **losses**: PPO loss, conversation loss, critic loss, KL to SFT (text / speak), gradient norm,
  and the PPO clip fraction with the approximate KL to the previous policy.

Each panel shows a rolling mean of the per-step values (single-line panels also show the raw
values, faint). Dashed lines are the SFT reference batch, and the report's own period is shaded.

The files are small on purpose: anonymous ntfy.sh allows 2 MB per attachment and 20 MB stored
at a time, so each figure is quantized to a 64-colour palette PNG (~50-150 KB, 800x900 px). This
is still sharp for line art. Without matplotlib (e.g. a node's python lacks it) ``make_graphs``
returns ``[]`` and the reports go out as text only.
"""

from __future__ import annotations

import datetime as _dt
import os
import warnings

ROLE_COLOR = {"Villager": "#2a9d8f", "Seer": "#7b5ea7", "Werewolf": "#d1495b"}
TEAM_COLOR = {"Village": "#3a6ea5", "Werewolves": "#d1495b"}
LINE = "#264653"
LINE2 = "#e76f51"
SHADE = "#f4d35e"
PALETTE_COLORS = 64
FIG_SIZE = (8.0, 9.0)   # inches; at DPI this is 800x900 px
DPI = 100


def _last_epoch(r):
    eps = r.get("epochs") or []
    return eps[-1] if eps and not r.get("critic_warmup") else {}


def _role(r, role, key):
    return ((r.get("by_role") or {}).get(role) or {}).get(key)


def _vote_acc(v):
    return None if v is None else (v + 1) / 2


def rolling(values, window):
    """Trailing mean over the last ``window`` non-missing values (``None`` stays ``None``)."""
    out, buf = [], []
    for v in values:
        if v is None:
            out.append(None)
            continue
        buf.append(v)
        if len(buf) > window:
            buf.pop(0)
        out.append(sum(buf) / len(buf))
    return out


def _series(rows, fn):
    return [fn(r) for r in rows]


def _plot(ax, x, ys, window, labels=None, colors=None, refs=None, raw=False, pct=False):
    """Draw one panel: rolling means (and faint raw values for a single line), dashed SFT refs."""
    labels = labels or [None] * len(ys)
    colors = colors or [LINE, LINE2, "#8ab17d", "#e9c46a"][:len(ys)]
    scale = 100.0 if pct else 1.0
    drawn = False
    for y, label, color in zip(ys, labels, colors):
        pts = [(xi, v * scale) for xi, v in zip(x, y) if v is not None]
        if not pts:
            continue
        drawn = True
        if raw:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, alpha=0.22, lw=0.7)
        sm = rolling([v for v in y], window)
        spts = [(xi, v * scale) for xi, v in zip(x, sm) if v is not None]
        ax.plot([p[0] for p in spts], [p[1] for p in spts], color=color, lw=1.6, label=label)
    for ref, color in zip(refs or [], colors):
        if ref is not None and drawn:
            ax.axhline(ref * scale, color=color, ls="--", lw=1.0, alpha=0.8)
    if not drawn:
        ax.text(0.5, 0.5, "no data yet", transform=ax.transAxes, ha="center", va="center", color="#888888")
    if drawn and any(lbl for lbl in labels):
        ax.legend(fontsize=7, loc="best", frameon=False, ncol=len(ys) if len(ys) <= 3 else 2)
    if pct:
        ax.set_ylabel("%", fontsize=8)


def _figure(title, panels, x, window, shade, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=FIG_SIZE, dpi=DPI, sharex=True)
    for ax, (name, kw) in zip(axes.flat, panels):
        ax.set_title(name, fontsize=9, loc="left")
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        if shade and shade[1] > shade[0]:
            ax.axvspan(shade[0], shade[1], color=SHADE, alpha=0.25, lw=0)
        _plot(ax, x, window=window, **kw)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    loc = mdates.AutoDateLocator(minticks=3, maxticks=6)
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    fig.suptitle(title, fontsize=10)
    fig.text(0.5, 0.005, "solid: rolling mean per training step; dashed: SFT reference; shaded: this report's period",
             ha="center", fontsize=7, color="#555555")
    with warnings.catch_warnings():   # AutoDateLocator warns on uneven spans (e.g. a gap between jobs)
        warnings.simplefilter("ignore", UserWarning)
        fig.tight_layout(rect=(0, 0.015, 1, 0.97))
        fig.savefig(path, dpi=DPI)
    plt.close(fig)
    _shrink(path)


def _shrink(path):
    """Rewrite ``path`` as a 64-colour palette PNG (line art stays sharp, the file ~5x smaller)."""
    try:
        from PIL import Image
    except ImportError:
        return
    with Image.open(path) as im:
        small = im.convert("RGB").quantize(colors=PALETTE_COLORS, dither=Image.Dither.NONE)
    small.save(path, optimize=True)


def make_graphs(rows, out_dir, stem, title, t_from=None, shade=None, ref=None):
    """Draw ``<stem>_rewards.png`` and ``<stem>_losses.png`` in ``out_dir``.

    ``rows``: dated metrics rows (each with ``t``); only those after ``t_from`` are drawn.
    ``shade``: ``(t0, t1)`` epoch seconds of the report's period. ``ref``: the SFT reference
    summary (``run_report.reference_summary``). Returns ``[(path, what)]``, ``[]`` when there is
    nothing to draw or matplotlib is missing.
    """
    rows = [r for r in rows if t_from is None or r["t"] > t_from]
    if not rows:
        return []
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return []
    import matplotlib.dates as mdates

    os.makedirs(out_dir, exist_ok=True)
    x = [mdates.date2num(_dt.datetime.fromtimestamp(r["t"])) for r in rows]
    window = max(5, len(rows) // 25)
    sh = None
    if shade:
        sh = tuple(mdates.date2num(_dt.datetime.fromtimestamp(t)) for t in shade)
    ref = ref or {}
    rr = ref.get("by_role") or {}
    roles = ("Villager", "Seer", "Werewolf")
    rcolors = [ROLE_COLOR[r] for r in roles]

    def by_role(key, conv=None):
        conv = conv or (lambda v: v)
        return {"ys": [_series(rows, lambda r, ro=ro: conv(_role(r, ro, key))) for ro in roles],
                "labels": list(roles), "colors": rcolors,
                "refs": [conv((rr.get(ro) or {}).get(key)) for ro in roles]}

    wolf_ref = ref.get("werewolf_win_rate")
    if wolf_ref is None and ref.get("village_win_rate") is not None:
        wolf_ref = 1 - ref["village_win_rate"]
    rewards = [
        ("Win rate (team)", {"ys": [_series(rows, lambda r: r.get("village_win_rate")),
                                    _series(rows, lambda r: r.get("werewolf_win_rate",
                                                                  None if r.get("village_win_rate") is None
                                                                  else 1 - r["village_win_rate"]))],
                             "labels": ["Village", "Werewolves"],
                             "colors": [TEAM_COLOR["Village"], TEAM_COLOR["Werewolves"]],
                             "refs": [ref.get("village_win_rate"), wolf_ref], "pct": True}),
        ("Round reward per ballot (by role)", by_role("r_round")),
        ("Vote accuracy (by role)", dict(by_role("s_vote", _vote_acc), pct=True)),
        ("Suspicion score (by role)", by_role("s_suspicion")),
        ("Game reward S_win (by role)", by_role("s_win")),
        ("Round reward per turn (all seats)", {"ys": [_series(rows, lambda r: r.get("mean_round_reward_per_turn"))],
                                               "raw": True}),
    ]
    ep = lambda key: _series(rows, lambda r: _last_epoch(r).get(key))  # noqa: E731
    losses = [
        ("PPO loss", {"ys": [ep("ppo_loss")], "raw": True}),
        ("Conversation loss", {"ys": [ep("conv_loss")], "raw": True}),
        ("Critic loss", {"ys": [_series(rows, lambda r: (r.get("critic") or {}).get("loss"))], "raw": True}),
        ("KL to SFT", {"ys": [ep("kl_text"), ep("kl_speak")], "labels": ["text", "speak"]}),
        ("Gradient norm", {"ys": [ep("grad_norm"), ep("activity_grad_norm")], "labels": ["policy", "activity"]}),
        ("PPO clip fraction / approx KL vs old", {"ys": [ep("ppo_clip_frac"), ep("approx_kl_old")],
                                                  "labels": ["clip frac", "approx KL"]}),
    ]
    out = []
    for what, panels in (("rewards", rewards), ("losses", losses)):
        path = os.path.join(out_dir, f"{stem}_{what}.png")
        _figure(f"{title}: {what}", panels, x, window, sh, path)
        out.append((path, what))
    return out

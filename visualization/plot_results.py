# -*- coding: utf-8 -*-
"""结果可视化与汇总（读取 results/<算法>/ 下的训练、验证和评估记录）。

在仓库根目录运行：
    python -m visualization.plot_results
    python -m visualization.plot_results --results-dir results --out results/figures

输出（默认 results/figures/）：
    training_curves.png      训练奖励、通行率（三个训练种子均值 ± 标准差）
    training_failures.png    训练中每 100 回合的超时 / 错过车道 / 碰撞计数
    validation_curves.png    验证集通行率与被选中的最佳 checkpoint
    test_comparison.png      测试通行率（含各训练种子散点）、通行时间、换道次数
    failure_breakdown.png    测试结局构成，以及失败按算法和目标出口的分布
    scenario_comparison.png  方法 x 密度 x 路线 通行率热力图
    comparison.csv / per_training_seed.csv / per_scenario.csv / failures.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
ALGOS = ["rule_based", "q_learning", "dqn", "double_dqn"]
LEARN = ["q_learning", "dqn", "double_dqn"]
NAME = {"rule_based": "Rule-based", "q_learning": "Q-learning", "dqn": "DQN", "double_dqn": "Double DQN"}
COLOR = {"rule_based": "#7f7f7f", "q_learning": "#4c78a8", "dqn": "#f58518", "double_dqn": "#54a24b"}
OUTCOMES = ["passed", "missed_lane", "timeout", "collision", "red_light", "teleport"]
OUT_COLOR = {"passed": "#54a24b", "missed_lane": "#e45756", "timeout": "#f58518",
             "collision": "#b279a2", "red_light": "#9d755d", "teleport": "#bab0ac"}
ROUTE_ORDER = ["straight", "left", "right"]
DENS_ORDER = ["low", "medium", "high"]


def setup_font() -> None:
    avail = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Micro Hei"):
        if name in avail:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, encoding="utf-8-sig")


def classify(df: pd.DataFrame) -> pd.Series:
    out = df["outcome"].astype(str).copy()
    known = out.isin(["passed", "missed_lane", "timeout"])
    out[~known & (df["collision"] == 1)] = "collision"
    out[~known & (out != "collision") & (df["red_light_violation"] == 1)] = "red_light"
    out[~known & ~out.isin(["collision", "red_light"]) & (df["teleported"] == 1)] = "teleport"
    out[~out.isin(OUTCOMES)] = "timeout"
    return out


def load_tests(rd: Path) -> pd.DataFrame:
    frames = []
    for a in LEARN:
        for p in sorted((rd / a).glob("seed_*/evaluation_episodes.csv")):
            d = read(p)
            d["method"], d["train_seed"] = a, int(p.parent.name.split("_")[1])
            frames.append(d)
    p = rd / "rule_based" / "evaluation_episodes.csv"
    if p.exists():
        d = read(p)
        d["method"], d["train_seed"] = "rule_based", 0
        frames.append(d)
    if not frames:
        raise SystemExit(f"未在 {rd} 找到评估结果；请先运行评估命令。")
    df = pd.concat(frames, ignore_index=True)
    df["result"] = classify(df)
    df["ok"] = (df["result"] == "passed").astype(float)
    return df


def load_logs(rd: Path, kind: str) -> dict:
    res = {}
    for a in LEARN:
        res[a] = {}
        for p in sorted((rd / a).glob(f"seed_*/{kind}_log.csv")):
            res[a][int(p.parent.name.split("_")[1])] = read(p)
    return res


def smooth(x, w):
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


def band(ax, curves, color, label, w):
    n = min(len(c) for c in curves)
    arr = np.vstack([smooth(c[:n], w) for c in curves])
    m = arr.mean(0)
    s = arr.std(0, ddof=1) if len(curves) > 1 else np.zeros(n)
    x = np.arange(1, n + 1)
    ax.plot(x, m, color=color, label=label, lw=1.8)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)


def fig_training(tr, out, w):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    for a in LEARN:
        logs = list(tr[a].values())
        if not logs:
            continue
        band(axs[0], [l["reward"].to_numpy() for l in logs], COLOR[a], NAME[a], w)
        band(axs[1], [l["passed_intersection"].to_numpy() for l in logs], COLOR[a], NAME[a], w)
    axs[0].set(title=f"训练回合奖励（{w} 回合滑动平均，均值 ± 标准差）", xlabel="训练回合", ylabel="奖励")
    axs[1].set(title=f"训练通行比例（{w} 回合滑动平均，含探索）", xlabel="训练回合", ylabel="通行比例", ylim=(0, 1.02))
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=160)
    plt.close(fig)


def fig_train_fail(tr, out, bin_=100):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, a in zip(axs, LEARN):
        logs = list(tr[a].values())
        rows = []
        for l in logs:
            ok = l["passed_intersection"] == 1
            col = (l["collision"] == 1) | (l["red_light_violation"] == 1)
            to = (l["truncated"] == 1) & ~ok
            miss = ~ok & ~col & ~to
            g = np.arange(len(l)) // bin_
            rows.append(pd.DataFrame({"g": g, "超时": to, "错过车道": miss, "碰撞/闯红灯": col}).groupby("g").sum())
        m = sum(rows) / len(rows)
        x = np.arange(len(m)) * bin_ + bin_ / 2
        bottom = np.zeros(len(m))
        for c, colr in zip(["错过车道", "超时", "碰撞/闯红灯"],
                           [OUT_COLOR["missed_lane"], OUT_COLOR["timeout"], OUT_COLOR["collision"]]):
            ax.bar(x, m[c].to_numpy(), width=bin_ * 0.8, bottom=bottom, color=colr, label=c)
            bottom += m[c].to_numpy()
        ax.set_title(f"{NAME[a]}（{len(logs)} 个种子均值）")
        ax.set_xlabel("训练回合")
    axs[0].set_ylabel(f"每 {bin_} 回合失败次数")
    axs[0].legend(frameon=False)
    fig.suptitle("训练中的失败类型：超时基本消失，剩余失败以错过车道为主", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "training_failures.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_validation(va, out):
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, a in zip(axs, LEARN):
        for s, l in sorted(va[a].items()):
            ax.plot(l["episode"], l["pass_rate"], marker="o", ms=3, lw=1.2, label=f"seed {s}")
            b = l[l["is_best"] == 1]
            if len(b):
                last = b.iloc[-1]
                ax.scatter([last["episode"]], [last["pass_rate"]], marker="*", s=120, zorder=5, color="k")
        ax.set(title=NAME[a], xlabel="训练回合", ylim=(0, 1.05))
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axs[0].set_ylabel("验证通行率")
    fig.suptitle("验证集通行率（黑色星标为最终选中的最佳 checkpoint）", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "validation_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_test(df, per_seed, out):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    x = np.arange(len(ALGOS))
    g = df.groupby("method")
    rate = g.ok.mean().reindex(ALGOS)
    n = g.size().reindex(ALGOS)
    ci = np.array([wilson(int(round(r * k)), int(k)) for r, k in zip(rate, n)])
    axs[0].bar(x, rate, color=[COLOR[a] for a in ALGOS], yerr=[rate - ci[:, 0], ci[:, 1] - rate], capsize=4, width=0.6)
    for i, a in enumerate(ALGOS):
        ps = per_seed[per_seed.method == a].safe_pass_rate
        if a != "rule_based":
            axs[0].scatter(np.full(len(ps), i) + np.linspace(-0.12, 0.12, len(ps)), ps, color="k", s=14, zorder=5)
        axs[0].text(i, 1.035, f"{rate[a] * 100:.1f}%", ha="center", fontsize=9)
    axs[0].set(title="测试安全通行率（柱=合并，点=各训练种子，须=Wilson 95%）", ylim=(0, 1.1))
    t = df[df.ok == 1].groupby("method").pass_time_s.mean().reindex(ALGOS)
    axs[1].bar(x, t, color=[COLOR[a] for a in ALGOS], width=0.6)
    axs[1].set_title("成功回合平均通行时间 / 秒")
    lc = g.lane_changes_completed.mean().reindex(ALGOS)
    axs[2].bar(x, lc, color=[COLOR[a] for a in ALGOS], width=0.6)
    axs[2].set_title("每回合完成换道次数")
    for ax in axs:
        ax.set_xticks(x, [NAME[a] for a in ALGOS], rotation=15)
    axs[0].title.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(out / "test_comparison.png", dpi=160)
    plt.close(fig)


def fig_failure(df, out):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ct = df.groupby(["method", "result"]).size().unstack(fill_value=0).reindex(ALGOS).fillna(0)
    ct = ct.reindex(columns=[c for c in OUTCOMES if c in ct.columns])
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    left = np.zeros(len(ALGOS))
    for c in pct.columns:
        axs[0].barh([NAME[a] for a in ALGOS], pct[c], left=left, color=OUT_COLOR[c], label=c)
        for i, v in enumerate(pct[c]):
            if v >= 4:
                axs[0].text(left[i] + v / 2, i, f"{v:.1f}%", ha="center", va="center", fontsize=8, color="white")
        left += pct[c].to_numpy()
    axs[0].invert_yaxis()
    axs[0].set(title="测试结局构成（%）", xlim=(0, 100))
    axs[0].legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fail = df[df.ok == 0]
    piv = (fail.groupby(["method", "ego_route"]).size().unstack(fill_value=0)
           .reindex(index=LEARN, columns=ROUTE_ORDER, fill_value=0))
    xx = np.arange(len(LEARN))
    for k, r in enumerate(ROUTE_ORDER):
        axs[1].bar(xx + (k - 1) * 0.27, piv[r], 0.27, label=r)
        for i, v in enumerate(piv[r]):
            axs[1].text(i + (k - 1) * 0.27, v + 0.3, str(int(v)), ha="center", fontsize=8)
    axs[1].set_xticks(xx, [NAME[a] for a in LEARN])
    axs[1].set(title="失败次数：算法 x 目标出口")
    axs[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "failure_breakdown.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_scenario(df, out):
    cols = [(d, r) for d in DENS_ORDER for r in ROUTE_ORDER]
    mat = np.full((len(ALGOS), len(cols)), np.nan)
    for i, a in enumerate(ALGOS):
        for j, (d, r) in enumerate(cols):
            g = df[(df.method == a) & (df.density == d) & (df.ego_route == r)]
            if len(g):
                mat[i, j] = g.ok.mean()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(mat, vmin=0.5, vmax=1.0, cmap="YlGn", aspect="auto")
    ax.set_xticks(range(len(cols)), [f"{d}\n{r}" for d, r in cols], fontsize=8)
    ax.set_yticks(range(len(ALGOS)), [NAME[a] for a in ALGOS])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j] * 100:.0f}", ha="center", va="center", fontsize=9)
    ax.set_title("分场景安全通行率 / %（密度 x 目标出口；色阶下限 50%）")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(out / "scenario_comparison.png", dpi=160)
    plt.close(fig)


def tables(df, out):
    cnt = lambda r: (lambda s: int((s == r).sum()))
    ps = df.groupby(["method", "train_seed"]).agg(
        episodes=("ok", "size"), safe_pass_rate=("ok", "mean"),
        missed_lane=("result", cnt("missed_lane")), timeout=("result", cnt("timeout")),
        mean_reward=("reward", "mean"), lane_changes=("lane_changes_completed", "mean")).reset_index()
    ps.to_csv(out / "per_training_seed.csv", index=False, encoding="utf-8-sig")
    rows = []
    for a in ALGOS:
        g = df[df.method == a]
        k, n = int(g.ok.sum()), len(g)
        lo, hi = wilson(k, n)
        sub = ps[ps.method == a].safe_pass_rate
        rows.append({"method": a, "episodes": n, "safe_pass": k, "safe_pass_rate": k / n,
                     "ci95_low": lo, "ci95_high": hi,
                     "seed_mean": sub.mean(), "seed_std": sub.std(ddof=1) if len(sub) > 1 else np.nan,
                     "missed_lane": int((g.result == "missed_lane").sum()),
                     "timeout": int((g.result == "timeout").sum()),
                     "collision": int((g.result == "collision").sum()),
                     "red_light": int((g.result == "red_light").sum()),
                     "teleport": int((g.result == "teleport").sum()),
                     "mean_reward": g.reward.mean(),
                     "mean_pass_time_s": g[g.ok == 1].pass_time_s.mean(),
                     "lane_changes": g.lane_changes_completed.mean()})
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")
    df.groupby(["method", "density", "ego_route"]).agg(
        episodes=("ok", "size"), safe_pass_rate=("ok", "mean"),
        missed_lane=("result", cnt("missed_lane")), timeout=("result", cnt("timeout")),
        mean_reward=("reward", "mean")).reset_index().to_csv(out / "per_scenario.csv", index=False, encoding="utf-8-sig")
    keep = [c for c in ["method", "train_seed", "density", "ego_route", "episode", "seed", "outcome", "steps",
                        "end_remaining_m", "lane_change_attempts", "lane_changes_completed"] if c in df.columns]
    df[df.ok == 0][keep].to_csv(out / "failures.csv", index=False, encoding="utf-8-sig")
    return comp, ps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--out", default=None, help="默认 <results-dir>/figures")
    ap.add_argument("--smooth-window", type=int, default=50)
    a = ap.parse_args()
    rd = Path(a.results_dir)
    out = Path(a.out) if a.out else rd / "figures"
    out.mkdir(parents=True, exist_ok=True)
    setup_font()
    df = load_tests(rd)
    comp, ps = tables(df, out)
    fig_test(df, ps, out)
    fig_failure(df, out)
    fig_scenario(df, out)
    tr, va = load_logs(rd, "training"), load_logs(rd, "validation")
    fig_training(tr, out, a.smooth_window)
    fig_train_fail(tr, out)
    fig_validation(va, out)
    print(comp.round(4).to_string(index=False))
    print(f"图表和 CSV 已写入 {out}")


if __name__ == "__main__":
    main()

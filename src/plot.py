"""results/daily.csv로 헤지 오차와 누적 손익 그림을 그린다."""
import matplotlib.pyplot as plt
import pandas as pd

d = pd.read_csv("results/daily.csv", parse_dates=["date"])
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)

seeds = [m for m in d["model"].unique() if m != "black_scholes"]
for model in seeds + ["black_scholes"]:
    r = d[d["model"] == model].set_index("date")
    bs = model == "black_scholes"
    style = {"color": "#2a78d6" if bs else "#eb6834", "lw": 1.6 if bs else 1.0, "alpha": 1 if bs else 0.7}
    label = "Black-Scholes" if bs else "Diffusion (3 seeds)" if model == seeds[0] else None
    error = r.loc[r["cycle_day"] > 1, "hedge_error"]
    top.plot((error**2).rolling(60).mean() ** 0.5, label=label, **style)
    bottom.plot(r["pnl"].cumsum() / 1000, **style)

top.set_title("Hedge error, 60-day RMSE ($)", loc="left", fontsize=11)
bottom.set_title("Cumulative PnL (thousand $)", loc="left", fontsize=11)
bottom.axhline(0, color="#52514e", lw=0.8)
for ax in (top, bottom):
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    ax.set_axisbelow(True)
# 시드 43은 2020년 3월에 축을 벗어난다
top.set_ylim(0, 25_000)
bottom.set_ylim(-300, 150)
top.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("figures/hedge_comparison.png", dpi=200)

"""Black-Scholes와 Diffusion Greeks를 같은 헤지 계획으로 비교한다."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from backtest import build_schedule, metrics, run
from data import END, load_calls, load_market
from greeks import diffusion_greeks

FIRST_DAY = "2010-03-31"  # 조건으로 쓸 60일 수익률이 처음 갖춰지는 날
SEEDS = [42, 43, 44]
KEY = ["date", "expiration", "strike"]


def needed_quotes(calls, schedule):
    """백테스트가 실제로 들여다보는 계약만 남긴다."""
    old_hedge = schedule["hedge_strike"].ffill().shift()
    wanted = pd.concat([
        pd.DataFrame({"expiration": e, "strike": k}, index=schedule.index)
        for e, k in [
            (schedule["expiry"], schedule["strike"]),
            (schedule["expiry"], schedule["hedge_strike"]),
            (schedule["expiry"], old_hedge),
            (schedule["new_expiry"], schedule["new_strike"]),
        ]
    ]).dropna().reset_index().drop_duplicates()
    wanted["expiration"] = pd.to_datetime(wanted["expiration"])
    wanted["strike"] = wanted["strike"].astype(float)
    return calls.merge(wanted, on=KEY).set_index(KEY).sort_index()


def one_year(args):
    torch.set_num_threads(1)
    seed, year, quotes, market = args
    return diffusion_greeks(quotes, market, seed * 10_000 + year)


if __name__ == "__main__":
    calls, market = load_calls(), load_market()
    schedule = build_schedule(calls, market.loc[FIRST_DAY:END].index)
    quotes = needed_quotes(calls, schedule)
    years = quotes.index.get_level_values("date").year

    results = {"black_scholes": run(schedule, quotes, market)}
    with ProcessPoolExecutor() as pool:
        for seed in SEEDS:
            jobs = [(seed, y, quotes[years == y], market) for y in years.unique()]
            greeks = pd.concat(pool.map(one_year, jobs))
            greeks.to_pickle(f"data/greeks_{seed}.pkl")
            results[f"diffusion_{seed}"] = run(schedule, greeks, market)

    table = pd.DataFrame({k: metrics(r) for k, r in results.items()}).T
    table.round(4).rename_axis("model").to_csv("results/summary.csv")
    pd.concat(results, names=["model"]).reset_index("model").to_csv("results/daily.csv", index=False, float_format="%.2f")
    print(table.T.round(3))

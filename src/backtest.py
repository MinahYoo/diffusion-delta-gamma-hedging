"""SPY 단기 콜 매도 포지션의 델타-감마 헤지 백테스트."""
import numpy as np
import pandas as pd

CONTRACTS = 100          # 매도하는 콜 계약 수
MULTIPLIER = 100
OPTION_FEE = 0.50        # 계약당 달러
STOCK_FEE = 1e-4         # 거래대금의 1bp
MIN_OPEN_DTE = 20        # 새로 팔 옵션의 최소 만기 (거래일)
ROLL_DTE = 5             # 만기가 이만큼 남으면 다음 만기로 교체
HEDGE_DELTA = (0.15, 0.60)
MIN_OPEN_INTEREST = 100
MAX_SPREAD = 0.10
EPS = 1e-7


def trading_days(T):
    return int(round(T * 252))


def pick_target(chain, after=None):
    """만기가 20거래일 이상 남은 가장 가까운 월물에서 델타 0.5에 가장 가까운 콜"""
    for expiry, calls in chain.groupby("expiration", sort=True):
        if (after is None or expiry > after) and trading_days(calls["T"].iloc[0]) >= MIN_OPEN_DTE:
            return expiry, calls.iloc[(calls["delta"] - 0.5).abs().to_numpy().argmin()]
    return None, None


def build_schedule(calls, dates):
    """날마다 매도할 콜과 헤지용 콜을 정한다. 모든 전략이 이 계획을 같이 쓴다."""
    chains = {d: g for d, g in calls.groupby("date")}
    rows, expiry, strike = [], None, None
    for d in dates:
        chain = chains.get(d)
        if chain is None:
            rows.append((d, expiry, strike, np.nan, None, None, False))
            continue
        held = chain[(chain["expiration"] == expiry) & (chain["strike"] == strike)]
        roll = expiry is None or held.empty or trading_days(held["T"].iloc[0]) <= ROLL_DTE
        if roll:
            new_expiry, new = pick_target(chain, expiry)
            rows.append((d, expiry, strike, np.nan, new_expiry, new["strike"], True))
            expiry, strike = new_expiry, new["strike"]
            continue
        c = chain[(chain["expiration"] == expiry) & (chain["strike"] > strike)]
        c = c[c["delta"].between(*HEDGE_DELTA) & (c["open_interest"] >= MIN_OPEN_INTEREST) & (c["spread_pct"] <= MAX_SPREAD)]
        hedge = np.nan
        if len(c):
            dist = (c["delta"] - sum(HEDGE_DELTA) / 2).abs()
            hedge = c.assign(dist=dist).sort_values(["dist", "open_interest"], ascending=[True, False])["strike"].iloc[0]
        rows.append((d, expiry, strike, hedge, None, None, False))
    cols = ["date", "expiry", "strike", "hedge_strike", "new_expiry", "new_strike", "roll"]
    return pd.DataFrame(rows, columns=cols).set_index("date")


def run(schedule, quotes, market):
    """quotes: (date, expiration, strike) 색인에 mid, delta, gamma 열을 가진 표"""
    book = {k: v for k, v in zip(quotes.index, quotes[["mid", "delta", "gamma"]].to_numpy())}
    qty = CONTRACTS * MULTIPLIER
    records = []
    cash = stock = hedge = 0.0
    hedge_strike = np.nan
    target_mid = hedge_mid = spot_prev = 0.0
    day, vix_open = 0, np.nan

    for d, p in schedule.iterrows():
        spot, dividend, rate, vix = market.loc[d, ["spot", "dividend", "rate", "vix"]]
        fee = error = interest = 0.0

        if pd.notna(p["expiry"]):
            # 전날 포지션의 하루 손익. 호가가 없으면 전날 가격을 그대로 쓴다.
            target = book.get((d, p["expiry"], p["strike"]))
            old = book.get((d, p["expiry"], hedge_strike))
            new_target_mid = target[0] if target is not None else target_mid
            old_hedge_mid = old[0] if old is not None else hedge_mid
            interest = cash * (np.exp(rate / 252) - 1)
            error = (
                -qty * (new_target_mid - target_mid)
                + hedge * MULTIPLIER * (old_hedge_mid - hedge_mid)
                + stock * (spot - spot_prev + dividend)
            )
            cash += interest + stock * dividend
            target_mid, hedge_mid = new_target_mid, old_hedge_mid

        if p["roll"]:
            if pd.notna(p["expiry"]):
                close_fee = (CONTRACTS + abs(hedge)) * OPTION_FEE
                cash += -qty * target_mid + hedge * MULTIPLIER * hedge_mid - close_fee
                records.append((d, day, vix_open, error, interest, close_fee))
            mid, delta, _ = book[(d, p["new_expiry"], p["new_strike"])]
            trade = qty * delta - stock
            fee = abs(trade) * spot * STOCK_FEE + (CONTRACTS * OPTION_FEE if pd.notna(p["expiry"]) else 0)
            cash += qty * mid - trade * spot - fee
            stock, hedge, hedge_strike = qty * delta, 0.0, np.nan
            target_mid, hedge_mid, day, vix_open = mid, 0.0, 0, vix
            records.append((d, day, vix_open, 0.0, 0.0, fee))
        elif target is not None and np.isfinite(target[1]):
            pick = book.get((d, p["expiry"], p["hedge_strike"]))
            if pick is not None:
                mid, h_delta, h_gamma = pick
                size = CONTRACTS * target[2] / h_gamma if abs(h_gamma) > EPS else hedge
                changed = p["hedge_strike"] != hedge_strike
                traded = abs(hedge) + abs(size) if changed else abs(size - hedge)
                fee += traded * OPTION_FEE
                cash += hedge * MULTIPLIER * hedge_mid - size * MULTIPLIER * mid
                hedge, hedge_strike, hedge_mid = size, p["hedge_strike"], mid
            else:
                h_delta = old[1] if old is not None and np.isfinite(old[1]) else 0.0
            trade = qty * target[1] - hedge * MULTIPLIER * h_delta - stock
            fee += abs(trade) * spot * STOCK_FEE
            cash -= trade * spot + fee
            stock += trade
            records.append((d, day, vix_open, error, interest, fee))
        else:
            # 호가나 Greeks가 없는 날은 포지션을 그대로 둔다
            records.append((d, day, vix_open, error, interest, 0.0))
        spot_prev = spot
        day += 1

    r = pd.DataFrame(records, columns=["date", "cycle_day", "vix", "hedge_error", "interest", "fee"])
    r["pnl"] = r["hedge_error"] + r["interest"] - r["fee"]
    r["regime"] = np.select([r["vix"] < 20, r["vix"] <= 30], ["low", "transition"], "stress")
    return r


def metrics(r):
    error = r.loc[r["cycle_day"] > 1, "hedge_error"]
    daily = r.loc[r["cycle_day"] > 0, "pnl"]
    cum = r["pnl"].cumsum()
    return pd.Series({
        "rmse": np.sqrt((error**2).mean()),
        "mshe": (error**2).mean(),
        "median_abs_error": error.abs().median(),
        "cvar_5": -daily[daily <= daily.quantile(0.05)].mean(),
        "cum_pnl": cum.iloc[-1],
        "max_drawdown": (cum - cum.cummax()).min(),
        "sharpe": daily.mean() / daily.std() * np.sqrt(252),
        "fee": r["fee"].sum(),
    })

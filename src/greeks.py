"""Diffusion 경로로 콜옵션의 델타와 감마를 구한다."""
import numpy as np
import pandas as pd
import torch

from backtest import trading_days
from diffusion import COND_LEN, Diffusion
from train import training_returns

N_PATHS, BUMP = 1000, 0.001


def call_greeks(growth, spot, strikes, discount):
    """같은 경로에서 현재가만 위아래로 0.1% 움직여 차분한다."""
    h = BUMP * spot
    up, mid, down = (
        discount * np.maximum(s * growth[:, None] - strikes, 0).mean(axis=0) for s in (spot + h, spot, spot - h)
    )
    return (up - down) / (2 * h), (up - 2 * mid + down) / h**2


def diffusion_greeks(quotes, market, seed):
    """quotes와 같은 표에서 delta, gamma만 Diffusion 값으로 바꾼다. (날짜, 만기)마다 경로를 한 번 뽑는다."""
    torch.manual_seed(seed)
    _, mu, sd = training_returns(market)
    model = Diffusion()
    model.load_state_dict(torch.load("models/diffusion.pt", weights_only=True))
    model.eval()

    out = []
    for (date, _), q in quotes.groupby(level=["date", "expiration"]):
        past = market.loc[:date, "log_return"].to_numpy()[-COND_LEN:]
        past = torch.tensor((past - mu) / sd, dtype=torch.float32).expand(N_PATHS, -1)
        days = max(1, trading_days(q["T"].iloc[0]))
        with torch.autocast("cpu", torch.bfloat16):
            total = model.sample_total_return(past, days)
        # 정규화한 수익률의 합을 원래 단위로 되돌린다
        growth = np.exp(total.numpy() * sd + mu * days)
        spot, rate = market.loc[date, ["spot", "rate"]]
        strikes = q.index.get_level_values("strike").to_numpy()
        delta, gamma = call_greeks(growth, spot, strikes, np.exp(-rate * days / 252))
        out.append(q.assign(delta=delta, gamma=gamma))
    out = pd.concat(out)
    out.loc[quotes["delta"].isna(), ["delta", "gamma"]] = np.nan  # Black-Scholes가 쉬는 날은 같이 쉰다
    return out

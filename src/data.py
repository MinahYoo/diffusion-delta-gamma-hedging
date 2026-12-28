"""옵션 체인과 시장 자료를 읽는다."""
import numpy as np
import pandas as pd

START, END = "2010-01-01", "2024-12-31"
COLUMNS = ["date", "expiration", "strike", "type", "bid", "ask", "delta", "gamma", "open_interest"]


def load_market():
    """SPY 종가(배당 미조정), 배당, VIX, 무위험금리, 로그수익률"""
    m = pd.read_csv("data/market.csv", index_col="date", parse_dates=True)
    m["log_return"] = np.log(m["adj"] / m["adj"].shift())
    return m


def load_calls(max_days=100):
    """data/spy/options_YYYY.parquet에서 만기 100일 이내 콜옵션만 읽는다."""
    years = range(int(START[:4]), int(END[:4]) + 1)
    parts = []
    for y in years:
        df = pd.read_parquet(f"data/spy/options_{y}.parquet", columns=COLUMNS, filters=[("type", "==", "call")])
        df[["date", "expiration"]] = df[["date", "expiration"]].apply(pd.to_datetime)
        parts.append(df[(df["expiration"] - df["date"]).dt.days.between(0, max_days)].drop(columns="type"))
    df = pd.concat(parts, ignore_index=True)
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["spread_pct"] = (df["ask"] - df["bid"]) / df["mid"]
    df["T"] = (df["expiration"] - df["date"]).dt.days / 365
    # 델타가 0~1을 벗어난 콜은 원자료 오류다 (2019-02-14 하루). 가격은 쓰고 Greeks만 비운다.
    df.loc[~df["delta"].between(0, 1), ["delta", "gamma"]] = np.nan
    return df.sort_values(["date", "expiration", "strike"], ignore_index=True)

"""Yahoo Finance에서 SPY, VIX, 단기 국채 금리를 받아 data/market.csv로 저장한다."""
import json
import urllib.request

import pandas as pd

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?period1=946598400&period2=1735776000&interval=1d&events=div"


def chart(symbol):
    req = urllib.request.Request(URL.format(symbol), headers={"User-Agent": "Mozilla/5.0"})
    r = json.load(urllib.request.urlopen(req))["chart"]["result"][0]
    day = lambda ts: pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    df = pd.DataFrame(
        {"close": r["indicators"]["quote"][0]["close"], "adj": r["indicators"]["adjclose"][0]["adjclose"]},
        index=day(r["timestamp"]),
    )
    div = pd.Series({day(int(k)): v["amount"] for k, v in r.get("events", {}).get("dividends", {}).items()}, dtype=float)
    return df, div


if __name__ == "__main__":
    spy, div = chart("SPY")
    out = spy.rename(columns={"close": "spot"})
    out["dividend"] = div.reindex(out.index).fillna(0)
    out["vix"] = chart("%5EVIX")[0]["close"]
    out["rate"] = chart("%5EIRX")[0]["close"] / 100
    out[["vix", "rate"]] = out[["vix", "rate"]].ffill()
    out.rename_axis("date").to_csv("data/market.csv")

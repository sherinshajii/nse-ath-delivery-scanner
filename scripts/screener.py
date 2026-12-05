import datetime as dt
import io
import json
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

# --- Configurable Thresholds ---
MIN_DELIVERY_QTY = 10_000          # Delivery Quantity above 10,000
MIN_DELIVERY_RATIO = 4.0           # Delivery times above 4x (change to 5.0 if needed)
MIN_PCT_CHANGE = 0.0               # Percentage change strictly greater than 0%
MIN_MARKET_CAP_CR = 100.0          # Market cap above 100 Cr (₹100,00,00,000)

OUTPUT_PATH = Path("docs/data.json")
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        r = session.get("https://www.nseindia.com/", timeout=10)
        print(f"Session warmup -> status {r.status_code}")
        time.sleep(1.2)
    except Exception as exc:
        print(f"Session warmup skipped ({exc})")
    return session


def fetch_bhavcopy_for_date(
    session: requests.Session, date_obj: dt.date, verbose: bool = False
) -> pd.DataFrame | None:
    """Fetches NSE sec_bhavdata_full CSV and verifies the actual DATE1 inside the file."""
    dmy = date_obj.strftime("%d%m%Y")
    url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dmy}.csv"

    try:
        resp = session.get(url, timeout=20)
        text = resp.text.strip()
        if verbose:
            print(f"[{date_obj}] GET {url} -> status={resp.status_code}, len={len(text)}")

        if resp.status_code != 200 or not text:
            return None

        if "<html" in text.lower() or "<!doctype" in text.lower():
            if verbose:
                print(f"[{date_obj}] Non-CSV/HTML response received.")
            return None

        df = pd.read_csv(io.StringIO(text), dtype=str)
        df.columns = [c.strip() for c in df.columns]
        for col in df.columns:
            df[col] = df[col].str.strip()

        required_cols = {"SYMBOL", "SERIES", "DATE1", "PREV_CLOSE", "HIGH_PRICE", "CLOSE_PRICE", "DELIV_QTY"}
        if not required_cols.issubset(df.columns):
            return None

        df = df[df["SERIES"] == "EQ"].copy()
        if df.empty:
            return None

        # Verify DATE1 inside the file matches the requested trading date
        sample_date_str = str(df["DATE1"].iloc[0]).strip()
        parsed_date = pd.to_datetime(sample_date_str, format="%d-%b-%Y", errors="coerce")
        if pd.isna(parsed_date) or parsed_date.date() != date_obj:
            if verbose:
                print(f"[{date_obj}] DATE1 mismatch: {sample_date_str!r}")
            return None

        for col in ["PREV_CLOSE", "HIGH_PRICE", "CLOSE_PRICE", "DELIV_QTY", "DELIV_PER"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df["TRADE_DATE"] = date_obj.isoformat()
        cleaned = df.dropna(subset=["SYMBOL", "PREV_CLOSE", "HIGH_PRICE", "CLOSE_PRICE", "DELIV_QTY"])
        return cleaned if not cleaned.empty else None
    except Exception as exc:
        if verbose:
            print(f"[{date_obj}] Error: {exc}")
        return None


def get_recent_delivery_data(lookback_calendar_days: int = 21) -> tuple[list[str], pd.DataFrame]:
    """Walks backward across weekdays to collect 6 valid trading days (1 latest + 5 prior)."""
    session = build_session()
    today = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).date()
    frames = []
    valid_dates = []
    checked = 0

    for offset in range(lookback_calendar_days):
        d = today - dt.timedelta(days=offset)
        if d.weekday() >= 5:
            continue
        checked += 1
        df = fetch_bhavcopy_for_date(session, d, verbose=(checked <= 2))
        if df is not None and not df.empty:
            frames.append(df)
            valid_dates.append(d.isoformat())
            print(f"Loaded {d.isoformat()} ({len(df)} EQ stocks)")
        time.sleep(1.2)
        if len(valid_dates) >= 6:
            break

    if len(valid_dates) < 6:
        raise RuntimeError(
            f"Only found {len(valid_dates)} trading days of NSE data (need 6). "
            "If NSE blocks GitHub runner IPs, run this script in Google Colab and push docs/data.json."
        )

    valid_dates.sort()
    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined["TRADE_DATE"].isin(valid_dates)]
    return valid_dates, combined


def check_mcap_and_ath(symbol: str, latest_high: float) -> tuple[bool, float, float]:
    """Checks Market Cap > MIN_MARKET_CAP_CR and latest_high >= prior all-time high."""
    ticker = yf.Ticker(f"{symbol}.NS")

    try:
        mcap_raw = ticker.fast_info.get("market_cap")
        if mcap_raw is None:
            return False, 0.0, 0.0
        mcap_cr = float(mcap_raw) / 1e7
        if mcap_cr <= MIN_MARKET_CAP_CR:
            return False, mcap_cr, 0.0
    except Exception:
        return False, 0.0, 0.0

    hist = ticker.history(period="max", interval="1d", auto_adjust=False)
    if hist is None or hist.empty or len(hist) < 2:
        return False, mcap_cr, 0.0

    high_series = hist["High"].dropna()
    if len(high_series) < 2:
        return False, mcap_cr, 0.0

    prev_ath = float(high_series.iloc[:-1].max())
    return (latest_high >= prev_ath), mcap_cr, prev_ath


def run_screener() -> None:
    trading_dates, df = get_recent_delivery_data()
    latest_date = trading_dates[-1]
    prior_5_dates = trading_dates[-6:-1]

    latest_df = df[df["TRADE_DATE"] == latest_date].set_index("SYMBOL")
    prior_5_df = df[df["TRADE_DATE"].isin(prior_5_dates)]

    counts = prior_5_df.groupby("SYMBOL")["DELIV_QTY"].count()
    eligible_symbols = counts[counts == 5].index.tolist()
    avg_5d_deliv = prior_5_df.groupby("SYMBOL")["DELIV_QTY"].mean()

    candidates = []
    for sym in eligible_symbols:
        if sym not in latest_df.index:
            continue
        row = latest_df.loc[sym]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        prev_close = float(row["PREV_CLOSE"])
        latest_close = float(row["CLOSE_PRICE"])
        latest_high = float(row["HIGH_PRICE"])
        latest_deliv = float(row["DELIV_QTY"])
        avg_deliv = float(avg_5d_deliv.loc[sym])

        if prev_close <= 0 or avg_deliv <= 0:
            continue

        pct_change = ((latest_close - prev_close) / prev_close) * 100.0
        delivery_ratio = latest_deliv / avg_deliv

        if pct_change <= MIN_PCT_CHANGE:
            continue
        if latest_deliv <= MIN_DELIVERY_QTY:
            continue
        if delivery_ratio <= MIN_DELIVERY_RATIO:
            continue

        passed, mcap_cr, prev_ath = check_mcap_and_ath(sym, latest_high)
        if passed:
            candidates.append(
                {
                    "symbol": sym,
                    "market_cap_cr": round(mcap_cr, 2),
                    "pct_change": round(pct_change, 2),
                    "latest_close": round(latest_close, 2),
                    "latest_high": round(latest_high, 2),
                    "prev_all_time_high": round(prev_ath, 2),
                    "latest_delivery_qty": int(latest_deliv),
                    "avg_5d_delivery_qty": int(round(avg_deliv)),
                    "delivery_ratio": round(delivery_ratio, 2),
                }
            )
        time.sleep(0.2)

    candidates.sort(key=lambda x: x["delivery_ratio"], reverse=True)

    payload = {
        "updated_at_ist": dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime(
            "%Y-%m-%d %H:%M:%S IST"
        ),
        "trade_date": latest_date,
        "prior_5_days": prior_5_dates,
        "filters": {
            "min_market_cap_cr": MIN_MARKET_CAP_CR,
            "min_pct_change": MIN_PCT_CHANGE,
            "min_delivery_qty": MIN_DELIVERY_QTY,
            "min_delivery_ratio": MIN_DELIVERY_RATIO,
            "all_time_high": True,
        },
        "count": len(candidates),
        "stocks": candidates,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Found {len(candidates)} matching stocks for {latest_date}.")


if __name__ == "__main__":
    run_screener()

import datetime as dt
import io
import json
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

# --- Configurable Thresholds ---
SCAN_TRADING_DAYS = 5              # Scan the last 5 trading days (1 full week)
LOOKBACK_AVG_DAYS = 5              # 5-day average delivery window prior to each scanned day
MIN_DELIVERY_QTY = 10_000          # Delivery Quantity above 10,000
MIN_DELIVERY_RATIO = 4.0           # Delivery times above 4x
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
        session.get("https://www.nseindia.com/", timeout=10)
        time.sleep(1.0)
    except Exception:
        pass
    return session


def fetch_bhavcopy_for_date(session: requests.Session, date_obj: dt.date) -> pd.DataFrame | None:
    """Fetches NSE sec_bhavdata_full CSV and verifies the internal DATE1."""
    dmy = date_obj.strftime("%d%m%Y")
    url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dmy}.csv"

    try:
        resp = session.get(url, timeout=20)
        text = resp.text.strip()
        if resp.status_code != 200 or not text:
            return None
        if "<html" in text.lower() or "<!doctype" in text.lower():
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

        sample_date_str = str(df["DATE1"].iloc[0]).strip()
        parsed_date = pd.to_datetime(sample_date_str, format="%d-%b-%Y", errors="coerce")
        if pd.isna(parsed_date) or parsed_date.date() != date_obj:
            return None

        for col in ["PREV_CLOSE", "HIGH_PRICE", "CLOSE_PRICE", "DELIV_QTY", "DELIV_PER"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df["TRADE_DATE"] = date_obj.isoformat()
        cleaned = df.dropna(subset=["SYMBOL", "PREV_CLOSE", "HIGH_PRICE", "CLOSE_PRICE", "DELIV_QTY"])
        return cleaned if not cleaned.empty else None
    except Exception:
        return None


def get_recent_delivery_data(total_needed_days: int = 10, lookback_calendar_days: int = 30) -> tuple[list[str], pd.DataFrame]:
    """Collects 10 trading days (5 days to scan + 5 prior days for rolling 5D delivery averages)."""
    session = build_session()
    today = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).date()
    frames = []
    valid_dates = []

    for offset in range(lookback_calendar_days):
        d = today - dt.timedelta(days=offset)
        if d.weekday() >= 5:
            continue
        df = fetch_bhavcopy_for_date(session, d)
        if df is not None and not df.empty:
            frames.append(df)
            valid_dates.append(d.isoformat())
            print(f"Loaded {d.isoformat()} ({len(df)} EQ stocks)")
        time.sleep(1.0)
        if len(valid_dates) >= total_needed_days:
            break

    if len(valid_dates) < total_needed_days:
        raise RuntimeError(
            f"Only found {len(valid_dates)} trading days of NSE data (need {total_needed_days})."
        )

    valid_dates.sort()
    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined["TRADE_DATE"].isin(valid_dates)]
    return valid_dates, combined


def fetch_symbol_history(symbol: str) -> tuple[float | None, pd.Series | None]:
    """Fetches market cap (in Cr) and daily High series once per candidate symbol."""
    ticker = yf.Ticker(f"{symbol}.NS")
    mcap_cr = None
    try:
        mcap_raw = ticker.fast_info.get("market_cap")
        if mcap_raw is not None:
            mcap_cr = float(mcap_raw) / 1e7
    except Exception:
        mcap_cr = None

    hist = ticker.history(period="max", interval="1d", auto_adjust=False)
    if hist is None or hist.empty or len(hist) < 2:
        return mcap_cr, None

    high_series = hist["High"].dropna()
    if high_series.empty:
        return mcap_cr, None

    high_series.index = pd.to_datetime(high_series.index).strftime("%Y-%m-%d")
    return mcap_cr, high_series


def run_screener() -> None:
    needed = SCAN_TRADING_DAYS + LOOKBACK_AVG_DAYS
    trading_dates, df = get_recent_delivery_data(total_needed_days=needed)
    target_dates = trading_dates[-SCAN_TRADING_DAYS:]

    high_delivery_rows = []
    ath_candidates = []

    for idx in range(LOOKBACK_AVG_DAYS, len(trading_dates)):
        scan_date = trading_dates[idx]
        prior_5_dates = trading_dates[idx - LOOKBACK_AVG_DAYS : idx]

        day_df = df[df["TRADE_DATE"] == scan_date].set_index("SYMBOL")
        prior_df = df[df["TRADE_DATE"].isin(prior_5_dates)]

        counts = prior_df.groupby("SYMBOL")["DELIV_QTY"].count()
        eligible_syms = counts[counts == LOOKBACK_AVG_DAYS].index.tolist()
        avg_5d = prior_df.groupby("SYMBOL")["DELIV_QTY"].mean()

        for sym in eligible_syms:
            if sym not in day_df.index:
                continue
            row = day_df.loc[sym]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]

            prev_close = float(row["PREV_CLOSE"])
            close_price = float(row["CLOSE_PRICE"])
            high_price = float(row["HIGH_PRICE"])
            deliv_qty = float(row["DELIV_QTY"])
            avg_deliv = float(avg_5d.loc[sym])

            if prev_close <= 0 or avg_deliv <= 0:
                continue

            pct_change = ((close_price - prev_close) / prev_close) * 100.0
            delivery_ratio = deliv_qty / avg_deliv
            is_high_deliv = (
                pct_change > MIN_PCT_CHANGE
                and deliv_qty > MIN_DELIVERY_QTY
                and delivery_ratio > MIN_DELIVERY_RATIO
            )

            base_record = {
                "trade_date": scan_date,
                "symbol": sym,
                "market_cap_cr": None,
                "pct_change": round(pct_change, 2),
                "latest_close": round(close_price, 2),
                "latest_high": round(high_price, 2),
                "prev_all_time_high": None,
                "latest_delivery_qty": int(deliv_qty),
                "avg_5d_delivery_qty": int(round(avg_deliv)),
                "delivery_ratio": round(delivery_ratio, 2),
                "is_high_delivery": is_high_deliv,
                "is_ath": False,
            }

            if is_high_deliv:
                high_delivery_rows.append(dict(base_record))

            # Check ATH candidates (positive % change and meaningful delivery > 10,000)
            if pct_change > MIN_PCT_CHANGE and deliv_qty > MIN_DELIVERY_QTY:
                ath_candidates.append(base_record)

    # Fetch yfinance history once per ATH candidate symbol
    ath_symbols = sorted({c["symbol"] for c in ath_candidates})
    print(f"Checking Market Cap & ATH on {len(ath_symbols)} candidate symbols...")
    history_cache: dict[str, tuple[float | None, pd.Series | None]] = {}
    for sym in ath_symbols:
        history_cache[sym] = fetch_symbol_history(sym)
        time.sleep(0.2)

    ath_rows = []
    for item in ath_candidates:
        sym = item["symbol"]
        scan_date = item["trade_date"]
        mcap_cr, high_series = history_cache.get(sym, (None, None))
        if mcap_cr is None or mcap_cr <= MIN_MARKET_CAP_CR or high_series is None:
            continue

        prior_highs = high_series[high_series.index < scan_date]
        if prior_highs.empty:
            continue

        prev_ath = float(prior_highs.max())
        if item["latest_high"] >= prev_ath:
            item["market_cap_cr"] = round(mcap_cr, 2)
            item["prev_all_time_high"] = round(prev_ath, 2)
            item["is_ath"] = True
            ath_rows.append(item)

    combined_rows = [r for r in ath_rows if r["is_high_delivery"]]

    ath_rows.sort(key=lambda x: (x["trade_date"], x["pct_change"]), reverse=True)
    high_delivery_rows.sort(key=lambda x: (x["trade_date"], x["delivery_ratio"]), reverse=True)
    combined_rows.sort(key=lambda x: (x["trade_date"], x["delivery_ratio"]), reverse=True)

    payload = {
        "updated_at_ist": dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime(
            "%Y-%m-%d %H:%M:%S IST"
        ),
        "week_start": target_dates[0],
        "week_end": target_dates[-1],
        "scanned_dates": target_dates,
        "ath_stocks": ath_rows,
        "high_delivery_stocks": high_delivery_rows,
        "combined_stocks": combined_rows,
        # Keep top-level count & stocks for backward compatibility
        "count": len(combined_rows),
        "stocks": combined_rows,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Saved weekly scan ({target_dates[0]} to {target_dates[-1]}): "
        f"ATH={len(ath_rows)}, HighDelivery={len(high_delivery_rows)}, Combined={len(combined_rows)}."
    )


if __name__ == "__main__":
    run_screener()

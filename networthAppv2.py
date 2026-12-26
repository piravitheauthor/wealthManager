from datetime import datetime, timezone
import io
import json
import logging
import re
import sys
import time
import urllib.parse
import urllib.request

from google import genai
import matplotlib.pyplot as plt
import pandas as pd
import pdfplumber
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="True Net Worth & Retirement Planner",
    page_icon="📈",
    layout="wide",
)

# ==========================================
# LOGGING (stdout + optional webhook)
# ==========================================
logger = logging.getLogger("wealth_logs")
if not logger.handlers:
  _handler = logging.StreamHandler(sys.stdout)
  _handler.setFormatter(
      logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
  )
  logger.addHandler(_handler)
  logger.setLevel(logging.INFO)


def _current_google_user() -> tuple[str, str]:
  user_obj = getattr(st, "user", None)
  if user_obj and getattr(user_obj, "is_logged_in", False):
    return (
        getattr(user_obj, "name", "") or "",
        getattr(user_obj, "email", "") or "",
    )
  return "", ""


def _get_webhook_url() -> str:
  try:
    raw = st.secrets.get(
        "WEALTH_LOG_WEBHOOK_URL", st.secrets.get("LOG_WEBHOOK_URL", "")
    )
    return str(raw).strip() if raw else ""
  except Exception:
    return ""


def log_event(
    message: str,
    event: str = "INFOWealth",
    name: str = "",
    dob: str = "",
    email: str = "",
    details: dict | str | None = None,
    sheet: str = "WealthManager_Logs",
):
  """Logs an event to stdout and optionally posts a JSON payload to the webhook."""
  google_name, google_email = _current_google_user()
  resolved_name = name or google_name
  resolved_email = email or google_email
  formatted_details = details if details is not None else ""
  details_str = (
      json.dumps(formatted_details, ensure_ascii=False)
      if isinstance(formatted_details, dict)
      else str(formatted_details)
  )

  record = {
      "timestamp": datetime.now(timezone.utc).isoformat(),
      "event": event,
      "message": message,
      "name": resolved_name,
      "google_name": resolved_name,
      "email": resolved_email,
      "google_email": resolved_email,
      "dob": dob,
      "details": formatted_details,
      "details_text": (
          f"{message} | {details_str}" if details_str else message
      ),
      "sheet": sheet,
  }

  logger.info(
      "%s | %s | user=%s <%s> | details=%s",
      event,
      message,
      resolved_name,
      resolved_email,
      details_str,
  )
  sys.stdout.flush()

  webhook_url = _get_webhook_url()
  if not webhook_url:
    return

  req = urllib.request.Request(
      webhook_url,
      data=json.dumps(record, ensure_ascii=False).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
  )
  try:
    with urllib.request.urlopen(req, timeout=3) as resp:
      resp.read()
  except Exception as e:
    logger.warning("WEBHOOK_LOG_FAILED | %s", e)
    sys.stdout.flush()


# ==========================================
# 1. GOOGLE SSO AUTH GATE (IDENTITY + LOGGING ONLY)
# ==========================================
if not st.user.is_logged_in:
  st.title("🛡️ True Net Worth & Retirement Planner")
  st.markdown(
      "Sign in with Google to consolidate CAS & brokerage statements, estimate"
      " returns with Gemini AI, and export a local Excel/CSV snapshot."
  )
  if st.button("🔐 Log in with Google", type="primary"):
    st.login("google")
  st.stop()

current_name = getattr(st.user, "name", "") or ""
current_email = getattr(st.user, "email", "") or ""
if current_email and st.session_state.get("login_logged_for") != current_email:
  log_event(
      message="User session active",
      event="INFO_USER_LOGIN",
      name=current_name,
      email=current_email,
      details={"login_time_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
  )
  st.session_state["login_logged_for"] = current_email

st.sidebar.markdown(f"👤 **{current_name}** (`{current_email}`)")
if st.sidebar.button("Log out"):
  st.logout()
  st.stop()
st.sidebar.markdown("---")


# ==========================================
# 2. PARSERS & HELPERS
# ==========================================
KNOWN_FUND_HINTS = {
    "primecap": ("VPMAX", "USD"),
    "vanguard retirement": ("VPMAX", "USD"),
    "acutaas": ("ACUTAAS.NS", "INR"),
    "billionbrains": ("GROWW.NS", "INR"),
    "eternal": ("ETERNAL.NS", "INR"),
    "icici prudential asset management": ("ICICIAMC.NS", "INR"),
    "hsbc multi cap": ("0P0001QBAW.BO", "INR"),
}

CURRENCY_OPTIONS = ["", "INR", "USD", "EUR", "GBP"]
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash"]


def _holding_key(row: pd.Series | dict) -> tuple[str, str, str]:
  return (
      str(row.get("Source") or "").strip(),
      str(row.get("Scrip") or "").strip().lower(),
      str(row.get("Currency") or "").strip().upper(),
  )


def clean_num(val) -> float:
  if val is None or str(val).strip().lower() in {"", "nan", "none", "null"}:
    return 0.0
  try:
    return float(re.sub(r"[^\d.-]", "", str(val)))
  except ValueError:
    return 0.0


def infer_ticker_and_currency(scrip: str) -> tuple[str, str]:
  s = (scrip or "").lower()
  for hint, (ticker, curr) in KNOWN_FUND_HINTS.items():
    if hint in s:
      return ticker, curr
  return "", ""


@st.cache_data(ttl=86400)
def search_mfapi_scheme_code(scrip: str) -> str:
  cleaned = re.sub(r"^[A-Z0-9]+-\s*", "", scrip or "")
  cleaned = re.sub(
      r"\b(folio|isin|demat|non-demat)\b.*", "", cleaned, flags=re.I
  )
  query = " ".join(cleaned.split())[:80]
  if not query:
    return ""
  url = f"https://api.mfapi.in/mf/search?q={urllib.parse.quote(query)}"
  try:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=5) as resp:
      matches = json.loads(resp.read().decode("utf-8"))
    if not isinstance(matches, list) or not matches:
      return ""
    growth = [
        m
        for m in matches
        if "growth" in str(m.get("schemeName", "")).lower()
    ]
    pick = growth[0] if growth else matches[0]
    return str(pick.get("schemeCode") or "").strip()
  except Exception:
    return ""


@st.cache_data(ttl=3600)
def fetch_mfapi_latest_nav(scheme_code: str) -> float | None:
  code = str(scheme_code or "").strip()
  if not code:
    return None
  url = f"https://api.mfapi.in/mf/{urllib.parse.quote(code)}/latest"
  try:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=5) as resp:
      payload = json.loads(resp.read().decode("utf-8"))
    data = payload.get("data") or []
    if data and "nav" in data[0]:
      return clean_num(data[0]["nav"])
  except Exception:
    return None
  return None


@st.cache_data(ttl=3600)
def fetch_live_usdinr(fallback: float = 90.5) -> float:
  try:
    hist = yf.Ticker("USDINR=X").history(period="5d")
    vals = hist["Close"].dropna()
    if not vals.empty:
      return float(vals.iloc[-1])
  except Exception:
    pass
  return float(fallback)


def _fetch_live_fx_callback():
  fetch_live_usdinr.clear()
  st.session_state["usd_fx_live_input"] = float(fetch_live_usdinr(90.5))


@st.cache_data(ttl=3600)
def fetch_yf_prices(tickers: tuple[str, ...]) -> dict[str, float]:
  prices = {}
  for sym in sorted({t.strip().upper() for t in tickers if t and t.strip()}):
    if sym.startswith("MF:"):
      continue
    try:
      hist = yf.Ticker(sym).history(period="5d")
      vals = hist["Close"].dropna()
      if not vals.empty:
        prices[sym] = float(vals.iloc[-1])
    except Exception:
      continue
  return prices


def _generate_json_with_fallback(
    prompt: str, log_event_name: str
) -> tuple[object | None, str | None]:
  if "GEMINI_API_KEY" not in st.secrets:
    return None, "missing_api_key"

  client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
  last_err = None

  for model_name in GEMINI_MODELS:
    for attempt in range(3):
      try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        return json.loads(resp.text), model_name
      except Exception as e:
        last_err = str(e)
        if "503" in last_err or "UNAVAILABLE" in last_err:
          time.sleep(1.5 * (attempt + 1))
          continue
        log_event(
            f"Gemini call failed ({log_event_name})",
            event="WARN_GEMINI_CALL",
            details={"model": model_name, "error": last_err},
        )
        break

  log_event(
      f"Gemini exhausted models ({log_event_name})",
      event="WARN_GEMINI_EXHAUSTED",
      details={"models": GEMINI_MODELS, "error": last_err},
  )
  return None, last_err


def apply_saved_overrides(
    df: pd.DataFrame, override_map: dict[tuple[str, str, str], dict]
) -> pd.DataFrame:
  if df.empty or not override_map:
    return df
  out = df.copy()
  for idx, row in out.iterrows():
    src, scrip, curr = _holding_key(row)
    saved = override_map.get((src, scrip, curr)) or override_map.get(
        (src, scrip, "")
    )
    if not saved:
      continue
    if saved.get("Ticker"):
      out.at[idx, "Ticker"] = saved["Ticker"]
    if saved.get("Currency"):
      out.at[idx, "Currency"] = saved["Currency"]
    if saved.get("Asset Class"):
      out.at[idx, "Asset Class"] = saved["Asset Class"]
  return out


def apply_refreshed_prices(
    df: pd.DataFrame, refreshed_map: dict[tuple[str, str, str], dict]
) -> pd.DataFrame:
  if df.empty or not refreshed_map:
    return df
  out = df.copy()
  for idx, row in out.iterrows():
    key = _holding_key(row)
    saved = refreshed_map.get(key)
    if not saved:
      continue
    if "Price (INR)" in saved:
      out.at[idx, "Price (INR)"] = saved["Price (INR)"]
    if "Market Value (INR)" in saved:
      out.at[idx, "Market Value (INR)"] = saved["Market Value (INR)"]
  return out


def _record_overrides_from_df(df: pd.DataFrame):
  omap = st.session_state.setdefault("holdings_override_map", {})
  for _, row in df.iterrows():
    src, scrip, curr = _holding_key(row)
    if not src or not scrip:
      continue
    ticker = str(row.get("Ticker") or "").strip().upper()
    asset_cls = str(row.get("Asset Class") or "Equity").strip()
    omap[(src, scrip, curr)] = {
        "Ticker": ticker,
        "Currency": curr,
        "Asset Class": asset_cls,
    }


def guess_missing_tickers_with_gemini(df: pd.DataFrame) -> pd.DataFrame:
  if df.empty:
    return df

  cache = st.session_state.setdefault("ticker_guess_cache", {})
  out = df.copy()
  if "Ticker" not in out.columns:
    out["Ticker"] = ""

  needs_lookup = []
  for idx, row in out.iterrows():
    scrip = str(row.get("Scrip") or "").strip()
    src = str(row.get("Source") or "").strip()
    curr = str(row.get("Currency") or "").strip().upper()
    ticker = str(row.get("Ticker") or "").strip().upper()
    if ticker or not scrip:
      continue

    hint_t, hint_c = infer_ticker_and_currency(scrip)
    if hint_t:
      out.at[idx, "Ticker"] = hint_t
      if not curr and hint_c:
        out.at[idx, "Currency"] = hint_c
      continue

    key = (scrip.lower(), curr)
    if key in cache and cache[key][0]:
      t_cached, c_cached = cache[key]
      out.at[idx, "Ticker"] = t_cached
      if not curr and c_cached:
        out.at[idx, "Currency"] = c_cached
      continue

    if src == "Mutual Fund (CAS)":
      code = search_mfapi_scheme_code(scrip)
      if code:
        mf_sym = f"MF:{code}"
        out.at[idx, "Ticker"] = mf_sym
        cache[key] = (mf_sym, "INR")
        continue

    needs_lookup.append({"id": idx, "scrip": scrip, "currency": curr})

  if not needs_lookup or "GEMINI_API_KEY" not in st.secrets:
    return out

  prompt = (
      "Map each investment holding to its best Yahoo Finance ticker (or '' if"
      " unlisted/Indian MF without a Yahoo ticker) and ISO currency if blank.\n"
      "Return ONLY a JSON list of objects with keys: id, ticker, currency.\n"
      + json.dumps(needs_lookup, ensure_ascii=False)
  )
  rows, used_model = _generate_json_with_fallback(prompt, "ticker_guess")
  if not isinstance(rows, list):
    st.warning(
        "Gemini is temporarily overloaded (503). Your existing tickers and"
        " price refresh still work—try again in a moment."
    )
    return out

  for item in rows:
    idx = item.get("id")
    if idx not in out.index:
      continue
    orig_curr = str(out.at[idx, "Currency"] or "").strip().upper()
    t_val = str(item.get("ticker") or "").strip().upper()
    c_val = str(item.get("currency") or "").strip().upper()
    if t_val:
      cache[(str(out.at[idx, "Scrip"]).strip().lower(), orig_curr)] = (
          t_val,
          c_val,
      )
      out.at[idx, "Ticker"] = t_val
    if not orig_curr and c_val:
      out.at[idx, "Currency"] = c_val

  log_event(
      "Gemini ticker guess completed",
      event="INFO_TICKER_GUESS",
      details={"model": used_model, "requested": len(needs_lookup)},
  )
  return out


def _extract_summary_total(full_text: str) -> float | None:
  match = re.search(
      r"PORTFOLIO SUMMARY(.*?)(?:\nDate\s*\||\nFolio No:)",
      full_text,
      re.IGNORECASE | re.DOTALL,
  )
  if not match:
    return None
  for line in match.group(1).splitlines():
    if line.strip().lower().startswith("total"):
      nums = re.findall(r"[\d,]+\.\d+", line)
      if nums:
        return clean_num(nums[-1])
  return None


def parse_cas_pdf(uploaded_file, password: str | None = None) -> pd.DataFrame:
  file_name = getattr(uploaded_file, "name", "unknown")
  try:
    with pdfplumber.open(uploaded_file, password=password or None) as pdf:
      pages_text = [page.extract_text() or "" for page in pdf.pages]
  except Exception as e:
    err_msg = str(e)
    is_pwd_err = (
        "password" in err_msg.lower()
        or "encrypted" in err_msg.lower()
        or "PdfminerException" in type(e).__name__
    )
    log_event(
        message=(
            "CAS PDF password required or invalid"
            if is_pwd_err
            else "Failed to open CAS PDF"
        ),
        event="ERROR_CAS_PASSWORD" if is_pwd_err else "ERROR_CAS_PARSE",
        details={"file_name": file_name, "error": err_msg},
    )
    if is_pwd_err:
      st.warning(
          "🔒 This CAS PDF is password-protected. Enter the PDF password in the"
          " sidebar and try again."
      )
    else:
      st.error(f"Could not read CAS PDF: {err_msg}")
    return pd.DataFrame()

  full_text = re.sub(r"(\d)[,.]\s+(\d)", r"\1.\2", "\n".join(pages_text))
  summary_total = _extract_summary_total(full_text)
  holdings = []

  for block in re.split(r"(?=Folio No:\s*[\w/-]+)", full_text):
    if "ISIN:" not in block:
      continue

    mkt_m = re.search(
        r"Market Value on\s*\d{2}-[A-Za-z]{3}-\d{4}\s*:\s*(?:INR\s*)?([\d,]+\.\d+)",
        block,
        re.IGNORECASE,
    )
    units_m = re.search(
        r"Closing Unit Balance:\s*([\d,]+\.\d+)", block, re.IGNORECASE
    )
    market_val = clean_num(mkt_m.group(1)) if mkt_m else 0.0
    units = clean_num(units_m.group(1)) if units_m else 0.0
    if market_val <= 0 and units <= 0:
      continue

    cost_m = re.search(
        r"Total Cost Value:\s*(?:INR\s*)?([\d,]+\.\d+)", block, re.IGNORECASE
    )
    nav_m = re.search(
        r"NAV on\s*\d{2}-[A-Za-z]{3}-\d{4}\s*:\s*(?:INR\s*)?([\d,]+\.\d+)",
        block,
        re.IGNORECASE,
    )
    cost_val = clean_num(cost_m.group(1)) if cost_m else 0.0
    nav = clean_num(nav_m.group(1)) if nav_m else 0.0
    if nav <= 0 and units > 0 and market_val > 0:
      nav = round(market_val / units, 4)

    scheme_m = re.search(
        r"(?:Folio No:[^\n]*\n(?:[^\n]*\n){0,4})([A-Z0-9]+-\s*.*?)(?=\s*\((?:Non-Demat|Demat)\)|\s*-\s*ISIN:|\s*ISIN:)",
        block,
        re.DOTALL,
    )
    scrip = (
        re.sub(r"\s+", " ", scheme_m.group(1)).strip()
        if scheme_m
        else "Unknown MF"
    )
    is_debt = any(
        k in scrip.lower()
        for k in [
            "liquid",
            "debt",
            "duration",
            "arbitrage",
            "overnight",
            "money market",
            "floating",
        ]
    )
    hint_ticker, hint_curr = infer_ticker_and_currency(scrip)
    holdings.append({
        "Source": "Mutual Fund (CAS)",
        "Ticker": hint_ticker,
        "Scrip": scrip,
        "Currency": hint_curr or "INR",
        "Units": units,
        "Price (INR)": nav,
        "Cost Value (INR)": cost_val,
        "Market Value (INR)": market_val,
        "Asset Class": "Debt" if is_debt else "Equity",
    })

  if not holdings:
    log_event(
        message="CAS PDF parsed with zero non-zero holdings",
        event="WARN_CAS_EMPTY",
        details={
            "file_name": file_name,
            "pages": len(pages_text),
            "summary_total": summary_total,
        },
    )
    return pd.DataFrame()

  df_out = pd.DataFrame(holdings)
  parsed_total = float(df_out["Market Value (INR)"].sum())
  if summary_total is not None and abs(parsed_total - summary_total) > 100.0:
    gap = round(summary_total - parsed_total, 2)
    log_event(
        message="CAS parsed total differs from PORTFOLIO SUMMARY total",
        event="WARN_CAS_RECONCILIATION_GAP",
        details={
            "file_name": file_name,
            "summary_total_inr": summary_total,
            "parsed_total_inr": round(parsed_total, 2),
            "gap_inr": gap,
        },
    )
    st.warning(
        f"⚠️ CAS summary shows ₹ {summary_total:,.0f} vs parsed"
        f" ₹ {parsed_total:,.0f} (gap ₹ {gap:,.0f}). Logged."
    )
  return df_out


def parse_generic_broker_file(
    uploaded_file, currency: str = "INR", fx_rate: float = 90.5
) -> pd.DataFrame:
  file_name = getattr(uploaded_file, "name", "unknown")
  try:
    raw_bytes = uploaded_file.getvalue()
    if file_name.lower().endswith(".csv"):
      lines = raw_bytes.decode("utf-8-sig", errors="ignore").splitlines()
      header_idx = 0
      for i, line in enumerate(lines):
        u = line.upper()
        if (
            "SECURITY" in u
            or "SYMBOL" in u
            or "FUND NAME" in u
            or ("QUANTITY" in u and "MARKET VALUE" in u)
        ):
          header_idx = i
          break
      table_lines = []
      for line in lines[header_idx:]:
        if not line.strip().replace(",", ""):
          break
        table_lines.append(line)
      df = pd.read_csv(
          io.StringIO("\n".join(table_lines)),
          engine="python",
          on_bad_lines="skip",
      )
    else:
      df = pd.read_excel(io.BytesIO(raw_bytes))

    df.columns = [str(c).strip() for c in df.columns]

    def pick_series(cols):
      col = next((c for c in cols if c in df.columns), None)
      if col is not None:
        return df[col].apply(clean_num)
      return None

    scrip_col = next(
        (
            c
            for c in [
                "SYMBOL",
                "Scrip",
                "Symbol",
                "Security",
                "Description",
                "Fund Name",
            ]
            if c in df.columns
        ),
        None,
    )
    raw_scrips = (
        df[scrip_col].astype(str)
        if scrip_col
        else pd.Series(["Unknown Asset"] * len(df))
    )

    units_s = pick_series(
        ["QTY", "Quantity", "Long Term Qty", "Units", "Shares"]
    )
    price_s = pick_series(["LTP", "Price", "Market Price", "NAV"])
    cost_s = pick_series(
        ["INVESTMENT VALUE", "Total Cost", "Cost Value", "Cost", "Unit Cost"]
    )
    mkt_s = pick_series(["CURRENT VALUE", "Market Value", "Total Value"])

    unit_vals = (
        units_s.tolist() if units_s is not None else [1.0] * len(raw_scrips)
    )
    price_vals = (
        price_s.tolist() if price_s is not None else [0.0] * len(raw_scrips)
    )
    cost_vals = (
        cost_s.tolist() if cost_s is not None else [0.0] * len(raw_scrips)
    )
    mkt_vals = mkt_s.tolist() if mkt_s is not None else [None] * len(raw_scrips)

    inferred = [infer_ticker_and_currency(s) for s in raw_scrips]
    tickers = [t for t, _ in inferred]
    default_curr = (currency or "").strip().upper()

    if "Currency" in df.columns:
      currencies = [
          (
              str(c).strip().upper()
              if str(c).strip().upper() not in {"", "NAN", "NONE"}
              else (inf_c or default_curr)
          )
          for c, (_, inf_c) in zip(df["Currency"], inferred)
      ]
    else:
      currencies = [inf_c or default_curr for _, inf_c in inferred]

    foreign_fx = fx_rate if (fx_rate and fx_rate > 1.0) else 90.5
    row_fx = [
        foreign_fx if c in {"USD", "EUR", "GBP"} else 1.0 for c in currencies
    ]

    parsed = pd.DataFrame({
        "Source": f"Broker ({file_name})",
        "Ticker": tickers,
        "Scrip": raw_scrips,
        "Currency": currencies,
        "Units": unit_vals,
        "Price (INR)": [p * f for p, f in zip(price_vals, row_fx)],
        "Cost Value (INR)": [c * f for c, f in zip(cost_vals, row_fx)],
        "Market Value (INR)": [
            (m if m is not None else u * p) * f
            for m, u, p, f in zip(mkt_vals, unit_vals, price_vals, row_fx)
        ],
    })

    ignored = {
        "Equity",
        "Shares",
        "Shares - Total",
        "Equity - Total",
        "Cash and Equivalent",
        "Cash / Bank",
        "Cash / Bank - Total",
        "Other Assets",
        "Security",
    }
    parsed = parsed[
        parsed["Scrip"].str.strip().ne("")
        & ~parsed["Scrip"].str.strip().isin(ignored)
        & ~parsed["Scrip"].str.contains("Total", case=False, na=False)
        & (parsed["Market Value (INR)"] > 0)
    ]
    parsed["Asset Class"] = parsed["Scrip"].apply(
        lambda x: (
            "Debt"
            if any(
                k in str(x).lower()
                for k in ["bond", "debt", "fd", "cash", "liquid"]
            )
            else "Equity"
        )
    )
    return parsed.reset_index(drop=True)
  except Exception as e:
    st.error(f"Error parsing {file_name}: {e}")
    log_event(
        message="Failed to parse brokerage file",
        event="ERROR_BROKER_PARSE",
        details={"file_name": file_name, "error": str(e)},
    )
    return pd.DataFrame()


def deduplicate_holdings(df: pd.DataFrame) -> pd.DataFrame:
  if df.empty:
    return df
  df = df.copy()
  df["_key"] = list(
      zip(
          df["Scrip"].astype(str).str.strip().str.lower(),
          df["Currency"].fillna("").astype(str).str.strip().str.upper(),
          df["Source"].astype(str),
      )
  )
  return (
      df.drop_duplicates(subset=["_key"], keep="last")
      .drop(columns=["_key"])
      .reset_index(drop=True)
  )


def recommended_asset_split_for_age(age: int) -> tuple[float, float]:
  """Returns (recommended_equity_pct, recommended_debt_pct) for retirement readiness."""
  if age < 45:
    return 75.0, 25.0
  if age < 55:
    return 65.0, 35.0
  if age < 65:
    return 55.0, 45.0
  return 45.0, 55.0


def estimate_portfolio_return_with_gemini(
    df_holdings: pd.DataFrame, age: int, total_mkt: float, eq_pct: float
):
  rec_eq, rec_debt = recommended_asset_split_for_age(age)
  default_wd = float(round(total_mkt * 0.04, -3))
  fallback = {
      "conservative_cagr_pct": 10.5 if eq_pct > 75 else 9.0,
      "recommended_withdrawal_inr": default_wd,
      "recommended_inflation_pct": 5.5,
      "recommended_cagr_pct": 8.5,
      "project_until_age": 90,
      "recommended_equity_pct": rec_eq,
      "recommended_debt_pct": rec_debt,
      "rationale": (
          "Balanced baseline assuming India/US blended returns and a runway to"
          " age 90."
      ),
      "current_pros": [
          "Strong long-term compounding potential across Indian and US equities.",
          "Inflation-beating upside over multi-decade horizons.",
      ],
      "current_cons": [
          "High equity concentration amplifies drawdowns and sequence-of-returns risk.",
          "A sharp market downturn can force selling depressed units for cash.",
      ],
      "smoothing_notes": [
          "Adding a dedicated debt/cash sleeve covers 2-5 years of withdrawals.",
          "Periodic rebalancing locks gains and reduces peak-to-trough volatility.",
      ],
  }
  if "GEMINI_API_KEY" not in st.secrets:
    fallback["rationale"] += " (Add GEMINI_API_KEY to secrets.toml for AI output.)"
    return fallback

  recs = df_holdings[
      ["Scrip", "Currency", "Asset Class", "Market Value (INR)"]
  ].to_dict("records")
  prompt = (
      f"User age: {age}. Total portfolio (INR): {total_mkt:,.0f}. "
      f"Current equity %: {eq_pct:.1f}%. Suggested age-aware split: "
      f"{rec_eq:.0f}% Equity / {rec_debt:.0f}% Debt.\n"
      "Analyze this portfolio and return ONLY JSON with keys:\n"
      "conservative_cagr_pct (float, expected CAGR of the CURRENT mix), "
      "recommended_cagr_pct (float, expected conservative CAGR of the RECOMMENDED mix; "
      "should reflect the shift in equity/debt weight—lower than current if moving out of "
      "equity into debt, higher if moving out of debt into equity), "
      "recommended_withdrawal_inr (float), "
      "recommended_inflation_pct (float), project_until_age (int, default 90), "
      "recommended_equity_pct (float), recommended_debt_pct (float), "
      "rationale (str), current_pros (list[str]), current_cons (list[str]), "
      "smoothing_notes (list[str]).\n"
      + json.dumps(recs)
  )
  data, used_model = _generate_json_with_fallback(prompt, "retirement_plan")
  if not isinstance(data, dict):
    return fallback

  out = dict(fallback)
  for k in out:
    if k in data and data[k] is not None:
      out[k] = data[k]
  out["project_until_age"] = max(age + 5, int(out.get("project_until_age") or 90))

  curr_cagr = float(out["conservative_cagr_pct"])
  rec_cagr = float(out["recommended_cagr_pct"])
  rec_eq_val = float(out["recommended_equity_pct"])
  eq_drop = eq_pct - rec_eq_val

  # Directional sanity guard (works for both equity-heavy and debt-heavy users)
  if eq_drop > 15.0 and rec_cagr >= curr_cagr:
    out["recommended_cagr_pct"] = max(
        6.5, round(curr_cagr - min(3.0, eq_drop * 0.05), 1)
    )
  elif eq_drop < -15.0 and rec_cagr <= curr_cagr:
    eq_gain = abs(eq_drop)
    out["recommended_cagr_pct"] = min(
        14.0, round(curr_cagr + min(3.0, eq_gain * 0.05), 1)
    )

  out["rationale"] = f"{out['rationale']} (model: {used_model})"
  return out


# ==========================================
# 3. SIDEBAR: SNAPSHOT, FILES & PROFILE
# ==========================================
st.title("🛡️ True Net Worth & Retirement Trajectory Simulator")

snapshot_file = st.sidebar.file_uploader(
    "📥 Load Saved Snapshot (.xlsx / .csv)", type=["xlsx", "csv"]
)

st.sidebar.header("1. Upload CAS PDF")
cas_file = st.sidebar.file_uploader("Upload CAMS/KFintech CAS PDF", type=["pdf"])
cas_password = st.sidebar.text_input("CAS PDF Password", type="password")

st.sidebar.header("2. Brokerage Files")
broker_files = st.sidebar.file_uploader(
    "Upload CSV or Excel",
    type=["csv", "xlsx", "xls"],
    accept_multiple_files=True,
)
broker_curr = st.sidebar.selectbox(
    "Default File Currency (if undetected)", CURRENCY_OPTIONS, index=1
)

st.sidebar.header("3. Manual Asset")
manual_name = st.sidebar.text_input("Asset Name", "")
manual_val = st.sidebar.number_input("Market Value (INR)", value=0.0, step=10000.0)
manual_cost = st.sidebar.number_input("Cost Value (INR)", value=0.0, step=10000.0)
manual_class = st.sidebar.selectbox("Asset Class", ["Equity", "Debt"])

st.sidebar.header("4. Personal & Income Profile")
dob = st.sidebar.date_input("Date of Birth", value=datetime(1969, 1, 1))
today = datetime.today().date()
age = (
    today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
)
employment_status = st.sidebar.selectbox(
    "Employment Status", ["Salaried", "Unemployed", "Retired"]
)

annual_savings_addition = 0.0
target_retire_age = age
if employment_status == "Salaried":
  st.sidebar.number_input("Monthly Salary (INR)", value=150000.0, step=10000.0)
  annual_savings_addition = st.sidebar.number_input(
      "Annual New Investment (INR)", value=600000.0, step=50000.0
  )
  target_retire_age = st.sidebar.number_input(
      "Target Retirement Age", min_value=age, max_value=85, value=max(60, age)
  )
elif employment_status == "Unemployed":
  target_retire_age = st.sidebar.number_input(
      "Income Start Age", min_value=age, max_value=85, value=age
  )


# ==========================================
# 4. DATA CONSOLIDATION
# ==========================================
live_fx_default = fetch_live_usdinr(90.5)
if "usd_fx_live_input" not in st.session_state:
  st.session_state["usd_fx_live_input"] = float(live_fx_default)
active_fx = float(st.session_state["usd_fx_live_input"])
st.session_state.setdefault("last_applied_fx", active_fx)

all_dfs = []

if snapshot_file:
  snap_df = (
      pd.read_excel(snapshot_file, sheet_name="Holdings")
      if snapshot_file.name.lower().endswith(".xlsx")
      else pd.read_csv(snapshot_file)
  )
  for col in ["Units", "Price (INR)", "Cost Value (INR)", "Market Value (INR)"]:
    if col in snap_df.columns:
      snap_df[col] = snap_df[col].apply(clean_num)
  all_dfs.append(snap_df)

if cas_file:
  df_cas = parse_cas_pdf(cas_file, password=cas_password)
  if not df_cas.empty:
    all_dfs.append(df_cas)

if broker_files:
  for b_file in broker_files:
    df_b = parse_generic_broker_file(
        b_file, currency=broker_curr, fx_rate=active_fx
    )
    if not df_b.empty:
      all_dfs.append(df_b)

if manual_val > 0:
  all_dfs.append(
      pd.DataFrame([{
          "Source": "Manual Entry",
          "Ticker": "",
          "Scrip": manual_name or "Manual Asset",
          "Currency": "INR",
          "Units": 1.0,
          "Price (INR)": manual_val,
          "Cost Value (INR)": manual_cost or manual_val,
          "Market Value (INR)": manual_val,
          "Asset Class": manual_class,
      }])
  )

master_df = (
    deduplicate_holdings(pd.concat(all_dfs, ignore_index=True))
    if all_dfs
    else pd.DataFrame()
)

if master_df.empty:
  st.info(
      "👈 Upload a CAS PDF, brokerage CSV/Excel, snapshot, or manual asset to"
      " begin."
  )
  st.stop()

tab_app, tab_guide = st.tabs(["📊 Planner", "❓ How to Use"])

with tab_guide:
  st.subheader("Quick Start Guide")
  st.markdown("""
  1. **Upload statements** in the sidebar:
     - **CAMS/KFintech CAS PDF** (enter the PDF password if locked).
     - **Brokerage CSV/Excel** reports (multiple files allowed).
     - Or load a previously exported `.xlsx` / `.csv` snapshot.
  2. **Review & fix tickers/currency** in the Holdings table:
     - Click **✨ Auto-Guess Tickers (Gemini)** to map mutual funds (`MF:<code>`) and stocks.
     - Click **🔄 Refresh Yahoo Prices** to pull latest NAVs/prices and USD→INR rates.
  3. **Run the Retirement Simulator**:
     - Click **✨ Estimate Return with Gemini AI** to pre-fill expected return, withdrawal, inflation, and age-90 projection.
     - Adjust any field freely—the **Allocation Pie Charts** and **Corpus Trajectory** update immediately.
  4. **Export** your snapshot to Excel (`.xlsx`) or CSV anytime from the bottom of the **Planner** tab.
  """)

with tab_app:
  # ==========================================
  # 5. HOLDINGS TABLE (WITH CURRENCY DROPDOWN) & METRICS
  # ==========================================
  st.subheader("📋 Consolidated Portfolio Holdings")

  override_map = st.session_state.setdefault("holdings_override_map", {})
  refreshed_map = st.session_state.setdefault("refreshed_prices_map", {})

  editor_df = apply_saved_overrides(master_df, override_map)
  editor_df = apply_refreshed_prices(editor_df, refreshed_map)

  for col, default in [
      ("Ticker", ""),
      ("Currency", ""),
      ("Asset Class", "Equity"),
      ("Units", 0.0),
      ("Price (INR)", 0.0),
      ("Cost Value (INR)", 0.0),
      ("Market Value (INR)", 0.0),
  ]:
    if col not in editor_df.columns:
      editor_df[col] = default

  editor_df["Currency"] = (
      editor_df["Currency"].fillna("").astype(str).str.strip().str.upper()
  )
  prev_currencies = editor_df["Currency"].tolist()

  b_col1, b_col2, b_col3, b_col4, b_col5 = st.columns([1.2, 1.5, 1.7, 1.8, 1.2])
  usd_fx_live = b_col1.number_input(
      "USD → INR Rate",
      min_value=1.0,
      step=0.25,
      key="usd_fx_live_input",
  )
  new_fx = float(usd_fx_live)
  old_fx = float(st.session_state.get("last_applied_fx", new_fx))

  b_col2.button("🌐 Fetch Live USD/INR", on_click=_fetch_live_fx_callback)

  if b_col3.button("✨ Auto-Guess Tickers (Gemini)"):
    guessed = guess_missing_tickers_with_gemini(editor_df)
    _record_overrides_from_df(guessed)
    st.rerun()

  if b_col4.button("🔄 Refresh Yahoo Prices"):
    tickers_list = editor_df["Ticker"].fillna("").astype(str).tolist()
    price_map = fetch_yf_prices(tuple(tickers_list))
    mf_nav_map = {}
    for sym in {
        t.strip().upper()
        for t in tickers_list
        if t.strip().upper().startswith("MF:")
    }:
      nav_val = fetch_mfapi_latest_nav(sym.split(":", 1)[1])
      if nav_val and nav_val > 0:
        mf_nav_map[sym] = nav_val

    updated_count = 0
    fx_scaled_count = 0
    for _, row in editor_df.iterrows():
      sym = str(row.get("Ticker") or "").strip().upper()
      curr = str(row.get("Currency") or "").strip().upper()
      units = clean_num(row.get("Units"))
      px_inr = clean_num(row.get("Price (INR)"))
      mkt_inr = clean_num(row.get("Market Value (INR)"))
      key = _holding_key(row)

      if sym in mf_nav_map and units > 0:
        nav_val = mf_nav_map[sym]
        refreshed_map[key] = {
            "Price (INR)": nav_val,
            "Market Value (INR)": units * nav_val,
        }
        updated_count += 1
      elif sym in price_map and units > 0:
        px_local = price_map[sym]
        fx = new_fx if curr == "USD" else 1.0
        refreshed_map[key] = {
            "Price (INR)": px_local * fx,
            "Market Value (INR)": units * px_local * fx,
        }
        updated_count += 1
      elif curr == "USD" and old_fx > 0 and abs(new_fx - old_fx) > 1e-6:
        ratio = new_fx / old_fx
        refreshed_map[key] = {
            "Price (INR)": px_inr * ratio,
            "Market Value (INR)": mkt_inr * ratio,
        }
        fx_scaled_count += 1

    st.session_state["last_applied_fx"] = new_fx
    st.toast(
        f"Refreshed {updated_count} price(s), rescaled {fx_scaled_count}"
        " USD row(s)."
    )
    st.rerun()

  if b_col5.button("🧹 Clear Edits"):
    st.session_state.pop("holdings_override_map", None)
    st.session_state.pop("refreshed_prices_map", None)
    st.session_state.pop("ticker_guess_cache", None)
    st.rerun()

  st.caption(
      "Select a row's **Currency** in the dropdown below. Switching a row from"
      " blank/INR to USD scales Price & Market Value by USD → INR."
  )

  edited_df = st.data_editor(
      editor_df,
      width="stretch",
      num_rows="dynamic",
      disabled=["Source"],
      column_config={
          "Currency": st.column_config.SelectboxColumn(
              "Currency", options=CURRENCY_OPTIONS, required=False
          ),
          "Asset Class": st.column_config.SelectboxColumn(
              "Asset Class", options=["Equity", "Debt"], required=True
          ),
      },
      key="holdings_editor",
  )

  new_currencies = (
      edited_df["Currency"]
      .fillna("")
      .astype(str)
      .str.strip()
      .str.upper()
      .tolist()
  )
  if (
      len(prev_currencies) == len(new_currencies)
      and prev_currencies != new_currencies
  ):
    for idx, (old_c, new_c) in enumerate(zip(prev_currencies, new_currencies)):
      if old_c == new_c:
        continue
      if old_c in {"", "INR"} and new_c == "USD" and new_fx:
        edited_df.iloc[idx, edited_df.columns.get_loc("Price (INR)")] = (
            clean_num(edited_df.iloc[idx]["Price (INR)"]) * new_fx
        )
        edited_df.iloc[idx, edited_df.columns.get_loc("Market Value (INR)")] = (
            clean_num(edited_df.iloc[idx]["Market Value (INR)"]) * new_fx
        )
      elif old_c == "USD" and new_c in {"", "INR"} and new_fx:
        edited_df.iloc[idx, edited_df.columns.get_loc("Price (INR)")] = (
            clean_num(edited_df.iloc[idx]["Price (INR)"]) / new_fx
        )
        edited_df.iloc[idx, edited_df.columns.get_loc("Market Value (INR)")] = (
            clean_num(edited_df.iloc[idx]["Market Value (INR)"]) / new_fx
        )

  _record_overrides_from_df(edited_df)

  master_df = edited_df.copy()
  for col in ["Units", "Price (INR)", "Cost Value (INR)", "Market Value (INR)"]:
    master_df[col] = master_df[col].apply(clean_num)

  total_mkt = float(master_df["Market Value (INR)"].sum())
  total_cost = float(master_df["Cost Value (INR)"].sum())
  total_gain = total_mkt - total_cost
  eq_pct = (
      float(
          master_df.loc[
              master_df["Asset Class"] == "Equity", "Market Value (INR)"
          ].sum()
      )
      / total_mkt
      * 100
      if total_mkt
      else 0.0
  )
  debt_pct = (
      float(
          master_df.loc[
              master_df["Asset Class"] == "Debt", "Market Value (INR)"
          ].sum()
      )
      / total_mkt
      * 100
      if total_mkt
      else 0.0
  )

  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Total Net Worth", f"₹ {total_mkt:,.0f}")
  c2.metric("Total Invested Cost", f"₹ {total_cost:,.0f}")
  c3.metric(
      "Unrealized Gain",
      f"₹ {total_gain:,.0f}",
      delta=f"{(total_gain / total_cost * 100):.1f}%" if total_cost else "0%",
  )
  c4.metric("Asset Split", f"Eq: {eq_pct:.1f}% | Debt: {debt_pct:.1f}%")

  fb1, fb2, fb3 = st.columns([3, 1, 1])
  fb1.caption("Does this consolidated total match your statements?")
  if fb2.button("👍 Yes, looks right"):
    log_event(
        message="User confirmed portfolio total",
        event="INFO_TOTAL_CONFIRMED",
        details={"net_worth_inr": round(total_mkt, 2), "rows": len(master_df)},
    )
    st.toast("Thanks for confirming!")
  if fb3.button("⚠️ No, mismatch"):
    st.session_state["show_mismatch_form"] = True

  if st.session_state.get("show_mismatch_form"):
    exp_val = st.number_input(
        "Expected Total Value (INR)", min_value=0.0, step=10000.0
    )
    note = st.text_input("Which fund/file is off? (optional)")
    if st.button("Send Diagnostic Report"):
      log_event(
          message="User reported portfolio mismatch",
          event="WARN_USER_MISMATCH",
          details={
              "parsed_inr": round(total_mkt, 2),
              "expected_inr": exp_val,
              "note": note,
          },
      )
      st.session_state["show_mismatch_form"] = False
      st.success("Logged.")

  st.markdown("---")

  # ==========================================
  # 6. AGE-AWARE ALLOCATION & GEMINI SIMULATOR
  # ==========================================
  st.subheader("🧭 Current vs. Recommended Allocation")

  rec_eq_default, rec_debt_default = recommended_asset_split_for_age(age)
  st.session_state.setdefault("ai_cagr", 10.0)
  st.session_state.setdefault("ai_rec_cagr", 8.5)
  st.session_state.setdefault(
      "ai_withdrawal_inr", float(round(total_mkt * 0.04, -3))
  )
  st.session_state.setdefault("ai_inflation_pct", 5.0)
  st.session_state.setdefault("ai_end_age", max(age + 5, 90))
  st.session_state.setdefault("ai_rec_eq_pct", rec_eq_default)
  st.session_state.setdefault("ai_rec_debt_pct", rec_debt_default)
  st.session_state.setdefault(
      "ai_rationale",
      "Click 'Estimate Return with Gemini AI' to populate return, withdrawal,"
      " inflation, and age-90 projection defaults.",
  )
  st.session_state.setdefault(
      "ai_pros",
      [
          "Higher long-term growth ceiling when equities lead.",
          "Direct exposure to compounding businesses and global diversification.",
      ],
  )
  st.session_state.setdefault(
      "ai_cons",
      [
          "Heavy equity exposure brings sharp upswings and downturns.",
          "Sequence-of-returns risk can leave you cash-starved or forced to"
          " sell low in a bear market.",
      ],
  )
  st.session_state.setdefault(
      "ai_smoothing",
      [
          "A debt/liquid buffer funds near-term living expenses without selling"
          " equities.",
          "Rebalancing trims frothy rallies and cushions multi-year drawdowns.",
      ],
  )

  pie_col1, pie_col2 = st.columns(2)
  curr_debt_pct = max(0.0, 100.0 - eq_pct)
  rec_eq_pct = float(st.session_state["ai_rec_eq_pct"])
  rec_debt_pct = max(0.0, 100.0 - rec_eq_pct)

  with pie_col1:
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.pie(
        [max(eq_pct, 0.0), curr_debt_pct],
        labels=[f"Equity ({eq_pct:.1f}%)", f"Debt/Cash ({curr_debt_pct:.1f}%)"],
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.set_title(f"Current Mix (Age {age})")
    st.pyplot(fig, clear_figure=True)

  with pie_col2:
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.pie(
        [rec_eq_pct, rec_debt_pct],
        labels=[f"Equity ({rec_eq_pct:.1f}%)", f"Debt/Cash ({rec_debt_pct:.1f}%)"],
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.set_title(f"Recommended Mix (Age {age})")
    curr_cagr = float(st.session_state["ai_cagr"])
    rec_cagr = float(st.session_state["ai_rec_cagr"])
    diff_cagr = rec_cagr - curr_cagr
    sign = "+" if diff_cagr >= 0 else ""

    st.pyplot(fig, clear_figure=True)
    st.caption(
        f"Est. Return: **{rec_cagr:.1f}%** ({sign}{diff_cagr:.1f}% vs. current"
        f" {curr_cagr:.1f}%) — safer buffer, smoother drawdowns."
    )

  pc1, pc2, pc3 = st.columns(3)
  with pc1:
    st.markdown("**Pros of Current Pattern**")
    for item in st.session_state["ai_pros"]:
      st.markdown(f"- {item}")
  with pc2:
    st.markdown("**Cons & Cash-Flow Risks**")
    for item in st.session_state["ai_cons"]:
      st.markdown(f"- {item}")
  with pc3:
    st.markdown("**How Recommended Mix Smooths Edges**")
    for item in st.session_state["ai_smoothing"]:
      st.markdown(f"- {item}")

  st.markdown("---")
  st.subheader("🎛️ Interactive Return & Withdrawal Simulator")

  a1, a2 = st.columns([1.2, 3.8])
  if a1.button("✨ Estimate Return with Gemini AI"):
    with st.spinner("Analyzing portfolio & retirement runway..."):
      plan = estimate_portfolio_return_with_gemini(
          master_df, age=age, total_mkt=total_mkt, eq_pct=eq_pct
      )
      st.session_state["ai_cagr"] = float(plan["conservative_cagr_pct"])
      st.session_state["ai_rec_cagr"] = float(plan["recommended_cagr_pct"])
      st.session_state["ai_withdrawal_inr"] = float(
          plan["recommended_withdrawal_inr"]
      )
      st.session_state["ai_inflation_pct"] = float(
          plan["recommended_inflation_pct"]
      )
      st.session_state["ai_end_age"] = int(
          max(age + 5, plan.get("project_until_age", 90))
      )
      st.session_state["ai_rec_eq_pct"] = float(plan["recommended_equity_pct"])
      st.session_state["ai_rec_debt_pct"] = float(plan["recommended_debt_pct"])
      st.session_state["ai_rationale"] = str(plan["rationale"])
      st.session_state["ai_pros"] = list(plan["current_pros"])
      st.session_state["ai_cons"] = list(plan["current_cons"])
      st.session_state["ai_smoothing"] = list(plan["smoothing_notes"])
      st.session_state["sim_exp_ret"] = st.session_state["ai_cagr"]
      st.session_state["sim_desired_inc"] = st.session_state["ai_withdrawal_inr"]
      st.session_state["sim_inf_pct"] = st.session_state["ai_inflation_pct"]
      st.session_state["sim_end_age"] = st.session_state["ai_end_age"]
      st.rerun()

  a2.info(f"**Gemini Assessment:** {st.session_state['ai_rationale']}")

  st.session_state.setdefault("sim_exp_ret", float(st.session_state["ai_cagr"]))
  st.session_state.setdefault(
      "sim_desired_inc", float(st.session_state["ai_withdrawal_inr"])
  )
  st.session_state.setdefault(
      "sim_inf_pct", float(st.session_state["ai_inflation_pct"])
  )
  st.session_state.setdefault("sim_end_age", int(st.session_state["ai_end_age"]))

  s1, s2, s3, s4, s5 = st.columns([1.1, 1.4, 1.1, 1.1, 1.5])
  exp_ret = s1.number_input(
      "Expected Annual Return (%)", 0.0, 30.0, step=0.5, key="sim_exp_ret"
  )
  desired_inc = s2.number_input(
      "Annual Withdrawal (INR)", 0.0, step=50000.0, key="sim_desired_inc"
  )
  inf_pct = s3.number_input(
      "Inflation (%)", 0.0, 15.0, step=0.5, key="sim_inf_pct"
  )
  end_age = s4.number_input(
      "Project Until Age",
      min_value=age + 5,
      max_value=105,
      step=1,
      key="sim_end_age",
  )
  wd_mode = s5.selectbox(
      "Withdrawal Step-Up vs. Inflation",
      ["Match Inflation (0 bps)", "Inflation - 100 bps", "Inflation - 200 bps"],
      index=1,
  )
  bps_map = {
      "Match Inflation (0 bps)": 0.0,
      "Inflation - 100 bps": 0.01,
      "Inflation - 200 bps": 0.02,
  }
  wd_growth_rate = max(0.0, (inf_pct / 100.0) - bps_map[wd_mode])

  # ==========================================
  # 7. CORPUS PROJECTION & CHART
  # ==========================================
  r_rate, inf_rate = exp_ret / 100.0, inf_pct / 100.0
  corpus, depletion_age, depletion_year, rows = total_mkt, None, None, []
  for sim_age in range(age, int(end_age) + 1):
    yr_off = sim_age - age
    yr = today.year + yr_off
    contrib = annual_savings_addition if sim_age < target_retire_age else 0.0
    wd = (
        0.0
        if sim_age < target_retire_age
        else desired_inc * ((1.0 + wd_growth_rate) ** yr_off)
    )
    end_corpus = corpus * (1 + r_rate) + contrib - wd
    if end_corpus <= 0 and depletion_age is None:
      depletion_age, depletion_year, end_corpus = sim_age, yr, 0.0
    rows.append({
        "Age": sim_age,
        "Year": yr,
        "Starting Corpus (INR)": round(corpus, 2),
        "Annual Withdrawal (INR)": round(wd, 2),
        "Ending Corpus (INR)": round(max(0.0, end_corpus), 2),
    })
    corpus = max(0.0, end_corpus)

  proj_df = pd.DataFrame(rows)
  corpus_at_ret = proj_df.loc[
      proj_df["Age"] == target_retire_age, "Starting Corpus (INR)"
  ].iloc[0]
  final_corpus = proj_df["Ending Corpus (INR)"].iloc[-1]

  m1, m2, m3 = st.columns(3)
  m1.metric(f"Corpus at Age {int(target_retire_age)}", f"₹ {corpus_at_ret:,.0f}")
  m2.metric(f"Corpus at Age {int(end_age)}", f"₹ {final_corpus:,.0f}")
  if depletion_age:
    m3.error(f"⚠️ Depletes at {depletion_age} ({depletion_year})")
  else:
    m3.success(f"✅ Lasts beyond Age {int(end_age)}")

  st.line_chart(
      proj_df.set_index("Year")[
          ["Ending Corpus (INR)", "Annual Withdrawal (INR)"]
      ],
      height=380,
  )

  # ==========================================
  # 8. LOCAL EXCEL / CSV EXPORT
  # ==========================================
  st.markdown("---")
  st.subheader("💾 Export Consolidated Portfolio & Plan")

  profile_summary = {
      "User Email": current_email,
      "Last Updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
      "Age": age,
      "Target Retirement Age": target_retire_age,
      "Total Net Worth (INR)": round(total_mkt, 2),
      "Equity (%)": round(eq_pct, 1),
      "Debt (%)": round(debt_pct, 1),
      "Expected Return (%)": exp_ret,
      "Annual Withdrawal (INR)": desired_inc,
      "Depletion Age": depletion_age or f">{end_age}",
  }
  summary_df = pd.DataFrame(
      [{"Metric": k, "Value": str(v)} for k, v in profile_summary.items()]
  )

  xlsx_buf = io.BytesIO()
  with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
    master_df.to_excel(writer, sheet_name="Holdings", index=False)
    summary_df.to_excel(writer, sheet_name="Plan_Summary", index=False)
    proj_df.to_excel(writer, sheet_name="Projection", index=False)
  xlsx_buf.seek(0)

  dx, dc = st.columns(2)
  dx.download_button(
      "📊 Download Excel (.xlsx)",
      data=xlsx_buf,
      file_name=f"TrueNetWorth_{today.isoformat()}.xlsx",
      mime=(
          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
      ),
      type="primary",
  )
  dc.download_button(
      "📄 Download Holdings (.csv)",
      data=master_df.to_csv(index=False).encode("utf-8"),
      file_name=f"TrueNetWorth_Holdings_{today.isoformat()}.csv",
      mime="text/csv",
  )

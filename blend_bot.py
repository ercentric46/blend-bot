#!/usr/bin/env python3
"""
1/3 blend paper-trading bot for Alpaca:
  1/3  QQQ buy & hold (held overnight)
  1/3  ORB ensemble: 80 opening-range-breakout variants (flat at close)
  1/3  Noise-area intraday momentum, Zarattini/Aziz/Barbon (flat at close)
All sleeves trade QQQ and are netted into ONE position, reconciled once a minute.

The bot is stateless: every minute it rebuilds today's decisions from today's 1-minute bars,
so it can be stopped and restarted mid-day (needed for GitHub Actions' 6-hour job limit).

Env:  APCA_API_KEY_ID, APCA_API_SECRET_KEY   (use a DEDICATED paper account: the bot assumes
      it owns the whole QQQ position)
      APCA_BASE_URL   default https://paper-api.alpaca.markets
Run:  python blend_bot.py                    trade today (waits for the open, exits after the close)
      python blend_bot.py --max-minutes 340  exit after N minutes WITHOUT flattening (resume later)
      python blend_bot.py --dry-run          log decisions, send no orders
Kill switch: create a file named STOP next to this script -> intraday sleeves go flat, no new
      intraday trades (the QQQ hold sleeve is left alone).
Not financial advice. Paper trade first.
"""
import argparse, csv, datetime as dt, itertools, os, sys, time
from zoneinfo import ZoneInfo
import numpy as np
import requests

ET = ZoneInfo("America/New_York")
SYM = os.environ.get("BOT_SYMBOL", "QQQ")
TRADE = os.environ.get("APCA_BASE_URL", "https://paper-api.alpaca.markets").rstrip("/")
DATA = "https://data.alpaca.markets"
HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(HERE, "logs")

W_HOLD = W_ORB = W_NOISE = 1 / 3
RISK, ORB_LEV = 0.01, 4.0              # ORB: 1% risk per variant, 4x cap per variant
NOISE_TGT, NOISE_LEV = 0.02, 4.0       # noise: 2% daily vol target, 4x cap
MAX_GROSS = 3.5                        # hard cap: |position| <= 3.5 x equity
DAILY_STOP = -0.05                     # account down 5% on the day -> intraday sleeves flat
CK = list(range(30, 390, 30))          # noise checkpoints 10:00, 10:30 .. 15:30
GRID = [dict(m=m, stop=s[0], frac=s[1], tgt=t) for m, s, t in itertools.product(
    (1, 5, 15, 30), (("or", None), ("atr", .05), ("atr", .10), ("atr", .15), ("atr", .25)),
    (None, 3.0, 5.0, 10.0))]


# =====================================================================  strategy (pure)
def day_array(bars, open_utc, n_max=390):
    """bars: list of Alpaca bar dicts for one session -> (n,4) o,h,l,c per minute since the
    open, forward-filled. None if the 9:30 bar is missing."""
    rows = {}
    for b in bars:
        t = dt.datetime.fromisoformat(b["t"].replace("Z", "+00:00"))
        k = int((t - open_utc).total_seconds() // 60)
        if 0 <= k < n_max:                                  # regular session only
            rows[k] = (b["o"], b["h"], b["l"], b["c"])
    if 0 not in rows:
        return None
    n = max(rows) + 1
    x = np.empty((n, 4))
    last = rows[0][3]
    for k in range(n):
        if k in rows:
            x[k] = rows[k]; last = rows[k][3]
        else:
            x[k] = (last, last, last, last)
    return x


def context(prior):
    """prior: list of full-day arrays, oldest first, yesterday last (>= 15 days)."""
    H = np.array([d[:, 1].max() for d in prior]); L = np.array([d[:, 2].min() for d in prior])
    C = np.array([d[-1, 3] for d in prior])
    tr = np.fmax(H[1:] - L[1:], np.fmax(abs(H[1:] - C[:-1]), abs(L[1:] - C[:-1])))
    rets = C[1:] / C[:-1] - 1
    mv = np.full((14, 390), np.nan)
    for i, d in enumerate(prior[-14:]):
        n = min(len(d), 390); mv[i, :n] = np.abs(d[:n, 3] / d[0, 0] - 1)
    cnt = (~np.isnan(mv)).sum(0)
    sigma = np.where(cnt >= 10, np.nanmean(np.where(np.isnan(mv), np.nan, mv), 0), np.nan)
    return dict(atr=tr[-14:].mean(), pc=C[-1], dvol=rets[-14:].std(ddof=1), sigma=sigma)


def orb_variant(x, g, atr, extra=None):
    """Shares per $1 of variant capital held after len(x) completed bars (signed).
    extra: live prices from the current, unfinished minute (only used to detect exits)."""
    m, n = g["m"], len(x)
    if n < m:
        return 0.0
    o0, c0 = x[0, 0], x[m - 1, 3]
    if c0 == o0:
        return 0.0
    side = 1 if c0 > o0 else -1
    e = x[m - 1, 3]                                        # we enter right after bar m-1 closes
    sp = (x[:m, 2].min() if side == 1 else x[:m, 1].max()) if g["stop"] == "or" \
        else e - side * g["frac"] * atr
    R = side * (e - sp)
    if R <= 0:
        return 0.0
    tp = None if g["tgt"] is None else e + side * g["tgt"] * R
    y = x[m:n]
    if len(y):
        hit_s = (y[:, 2] <= sp) if side == 1 else (y[:, 1] >= sp)
        hit_t = np.zeros(len(y), bool) if tp is None else ((y[:, 1] >= tp) if side == 1 else (y[:, 2] <= tp))
        if hit_s.any() or hit_t.any():
            return 0.0                                     # stopped out or target reached
    if extra is not None and len(extra) and n >= m:
        ex = np.asarray(extra)
        if ((ex <= sp) if side == 1 else (ex >= sp)).any():
            return 0.0
        if tp is not None and ((ex >= tp) if side == 1 else (ex <= tp)).any():
            return 0.0
    return side * min(RISK / R, ORB_LEV / e)


def noise_pos(x, ctx):
    """Shares per $1 of sleeve capital held after len(x) completed bars (signed)."""
    n, sig = len(x), ctx["sigma"]
    O, P = x[0, 0], ctx["pc"]
    vwap = np.cumsum(x[:, 1:4].mean(1)) / np.arange(1, n + 1)   # TWAP proxy, as in the backtest
    pos = 0
    for k in CK:
        if k > n or np.isnan(sig[k - 1]):
            break
        px = x[k - 1, 3]
        up, dn = max(O, P) * (1 + sig[k - 1]), min(O, P) * (1 - sig[k - 1])
        new = pos
        if pos == 1 and px < max(up, vwap[k - 1]): new = 0
        if pos == -1 and px > min(dn, vwap[k - 1]): new = 0
        if new == 0:
            new = 1 if px > up else (-1 if px < dn else 0)
        pos = new
    return pos * min(NOISE_LEV, NOISE_TGT / ctx["dvol"]) / O


def intraday_shares(x, ctx, equity, extra=None):
    orb = sum(orb_variant(x, g, ctx["atr"], extra) for g in GRID) * W_ORB * equity / len(GRID)
    noi = noise_pos(x, ctx) * W_NOISE * equity
    return orb, noi


# =====================================================================  Alpaca I/O
class Alpaca:
    def __init__(self):
        k, s = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
        if not k or not s:
            sys.exit("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY")
        self.h = {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s}

    def req(self, method, url, **kw):
        for a in range(6):
            try:
                r = requests.request(method, url, headers=self.h, timeout=30, **kw)
            except requests.exceptions.RequestException:
                time.sleep(2 ** a); continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** a); continue
            return r
        raise RuntimeError(f"{method} {url} failed after retries")

    def get(self, path, base=TRADE, **params):
        r = self.req("GET", base + path, params=params)
        r.raise_for_status(); return r.json()

    def bars(self, start, end):
        out, tok = [], None
        while True:
            p = dict(timeframe="1Min", start=start, end=end, feed="iex", adjustment="raw",
                     limit=10000, sort="asc")
            if tok: p["page_token"] = tok
            j = self.get(f"/v2/stocks/{SYM}/bars", base=DATA, **p)
            out += j.get("bars") or []
            tok = j.get("next_page_token")
            if not tok: return out

    def last_price(self):
        return float(self.get(f"/v2/stocks/{SYM}/trades/latest", base=DATA, feed="iex")["trade"]["p"])

    def position(self):
        r = self.req("GET", f"{TRADE}/v2/positions/{SYM}")
        if r.status_code == 404: return 0
        r.raise_for_status(); return int(float(r.json()["qty"]))

    def cancel_open(self):
        for o in self.get("/v2/orders", status="open", symbols=SYM):
            self.req("DELETE", f"{TRADE}/v2/orders/{o['id']}")

    def market(self, qty, side):
        r = self.req("POST", f"{TRADE}/v2/orders", json=dict(
            symbol=SYM, qty=str(qty), side=side, type="market", time_in_force="day"))
        if r.status_code >= 300:
            raise RuntimeError(f"order rejected: {r.status_code} {r.text}")
        oid = r.json()["id"]
        for _ in range(20):                                   # wait up to ~10 s for the fill
            st = self.get(f"/v2/orders/{oid}")
            if st["status"] in ("filled", "canceled", "rejected", "expired"):
                return st
            time.sleep(0.5)
        return st


def reconcile(api, target, log):
    """Bring the QQQ position to target. Never raises: a failed order is logged and
    retried at the next check, so one rejection can't stop the bot mid-session."""
    try:
        return _reconcile(api, target, log)
    except Exception as e:
        log(f"reconcile failed, will retry next check: {e}")
        try:
            return api.position()
        except Exception:
            return None


def _reconcile(api, target, log):
    api.cancel_open()
    for _ in range(20):                                       # wait until cancels have cleared,
        if not api.get("/v2/orders", status="open", symbols=SYM):   # or shares stay "held" and a
            break                                             # new sell is rejected
        time.sleep(0.5)
    cur = api.position()
    if cur == target:
        return cur
    if cur and target and np.sign(cur) != np.sign(target):    # flip: close first, then open
        st = api.market(abs(cur), "sell" if cur > 0 else "buy"); log(f"close {cur}: {st['status']}")
        cur = api.position()
    d = target - cur
    if d:
        st = api.market(abs(d), "buy" if d > 0 else "sell")
        log(f"order {d:+d} -> {st['status']} @ {st.get('filled_avg_price')}")
    return api.position()


# =====================================================================  Telegram
def tg(text):
    """Send a Telegram message if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set. Never raises."""
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      json=dict(chat_id=chat, text=text), timeout=10)
    except Exception:
        pass


# =====================================================================  main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=600)
    a = ap.parse_args()
    t_end = time.time() + a.max_minutes * 60
    api = Alpaca()
    os.makedirs(LOGDIR, exist_ok=True)
    today = dt.datetime.now(ET).date()
    logf = os.path.join(LOGDIR, f"{today}-run{os.environ.get('GITHUB_RUN_NUMBER', 'local')}.csv")  # one file per run: no git clashes
    def log(msg):
        print(f"{dt.datetime.now(ET):%H:%M:%S} {msg}", flush=True)

    cal = api.get("/v2/calendar", start=str(today), end=str(today))
    if not cal or cal[0]["date"] != str(today):
        log("market closed today"); return
    o_et = dt.datetime.combine(today, dt.time.fromisoformat(cal[0]["open"]), ET)
    c_et = dt.datetime.combine(today, dt.time.fromisoformat(cal[0]["close"]), ET)
    o_utc = o_et.astimezone(dt.timezone.utc)
    if dt.datetime.now(ET) > c_et + dt.timedelta(minutes=3):
        log("after the close, nothing to do"); return

    # --- context from the previous ~15 sessions (IEX minute bars, same as the backtest)
    hist_cal = api.get("/v2/calendar", start=str(today - dt.timedelta(days=40)),
                       end=str(today - dt.timedelta(days=1)))[-20:]
    hb = api.bars(dt.datetime.combine(dt.date.fromisoformat(hist_cal[0]["date"]), dt.time(0), ET)
                  .astimezone(dt.timezone.utc).isoformat(), o_utc.isoformat())
    by_day = {}
    for b in hb:
        by_day.setdefault(dt.datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(ET).date(), []).append(b)
    prior = []
    for c in hist_cal:
        d = dt.date.fromisoformat(c["date"])
        ou = dt.datetime.combine(d, dt.time.fromisoformat(c["open"]), ET).astimezone(dt.timezone.utc)
        cu = dt.datetime.combine(d, dt.time.fromisoformat(c["close"]), ET).astimezone(dt.timezone.utc)
        x = day_array(by_day.get(d, []), ou, int((cu - ou).total_seconds() // 60))
        if x is not None and len(x) >= 200:
            prior.append(x)
    if len(prior) < 15:
        log(f"only {len(prior)} usable prior days, need 15 -> hold sleeve only")
    ctx = context(prior) if len(prior) >= 15 else None
    acct = api.get("/v2/account")
    E = float(acct["last_equity"])
    hold = int(W_HOLD * E / (ctx["pc"] if ctx else float(prior[-1][-1, 3])))
    log(f"equity {E:,.0f}  hold {hold} sh  " + (f"ATR {ctx['atr']:.2f} dvol {ctx['dvol']:.4f}" if ctx else ""))

    start_sent = False
    new_file = not os.path.exists(logf)
    with open(logf, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["time_et", "bars", "price", "hold", "orb_sh", "noise_sh", "target", "position", "equity", "note"])
        while True:
          try:
            now = dt.datetime.now(ET)
            if time.time() > t_end:
                log("max-minutes reached, exiting without flattening (next run resumes)"); break
            first = o_et + dt.timedelta(minutes=1, seconds=5)
            if now < first:
                time.sleep(min(60, (first - now).total_seconds())); continue
            minute = now.replace(second=0, microsecond=0)
            flat_at = c_et - dt.timedelta(minutes=1)
            note = ""
            bars = [b for b in api.bars(o_utc.isoformat(), minute.astimezone(dt.timezone.utc).isoformat())
                    if dt.datetime.fromisoformat(b["t"].replace("Z", "+00:00")) < minute]
            x = day_array(bars, o_utc, int((c_et - o_et).total_seconds() // 60))
            equity = float(api.get("/v2/account")["equity"])
            orb = noi = 0.0
            if os.path.exists(os.path.join(HERE, "STOP")):
                note = "STOP file"
            elif os.path.exists(os.path.join(LOGDIR, f"{today}.halt")):
                note = "halted"
            elif equity / E - 1 < DAILY_STOP:
                open(os.path.join(LOGDIR, f"{today}.halt"), "w").write(f"{now}\n"); note = "daily stop hit"
            elif now >= flat_at:
                note = "close"
            elif ctx is None or x is None:
                note = "no context / no 9:30 bar"
            else:
                orb, noi = intraday_shares(x, ctx, E)
            px = float(x[-1, 3]) if x is not None else float("nan")
            target = int(round(hold + orb + noi))
            if x is not None and abs(target) * px > MAX_GROSS * E:
                target = int(np.sign(target) * MAX_GROSS * E // px); note += " gross-capped"
            pos = api.position() if a.dry_run else reconcile(api, target, log)
            w.writerow([f"{now:%H:%M:%S}", 0 if x is None else len(x), round(px, 2), hold,
                        round(orb, 1), round(noi, 1), target, pos, round(equity, 2), note.strip()])
            fh.flush()
            if not start_sent and now < o_et + dt.timedelta(minutes=10):
                start_sent = True
                tg(f"blend-bot: session started {today}\n"
                   f"QQQ {px:.2f} | equity ${E:,.0f}\n"
                   f"hold {hold} sh, ORB {orb:+.0f} sh, noise {noi:+.0f} sh -> target {target}")
            log(f"px {px:.2f} orb {orb:+.1f} noise {noi:+.1f} target {target} pos {pos} {note}")
            if now >= flat_at:
                pnl = equity - E
                q0 = float(x[0, 0]) if x is not None else float("nan")
                tg(f"blend-bot: session closed {today}\n"
                   f"day P&L {pnl:+,.0f} USD ({pnl / E * 100:+.2f}%) | equity ${equity:,.0f}\n"
                   f"QQQ {q0:.2f} -> {px:.2f} ({(px / q0 - 1) * 100:+.2f}%)\n"
                   f"overnight position {pos} sh (hold {hold})")
                log("done for the day"); break
            nxt = minute + dt.timedelta(minutes=1, seconds=5)
            # --- between minute decisions: poll the last trade every ~10 s so ORB stops/targets
            #     exit close to their price instead of waiting for the bar to finish
            extra = []
            while ctx is not None and x is not None and not note and orb != 0 \
                    and dt.datetime.now(ET) < nxt - dt.timedelta(seconds=12):
                time.sleep(10)
                try:
                    extra.append(api.last_price())
                except Exception as e:
                    log(f"last trade failed: {e}"); continue
                orb2, _ = intraday_shares(x, ctx, E, extra)
                t2 = int(round(hold + orb2 + noi))
                if t2 != target:
                    pos = api.position() if a.dry_run else reconcile(api, t2, log)
                    w.writerow([f"{dt.datetime.now(ET):%H:%M:%S}", len(x), extra[-1], hold, round(orb2, 1),
                                round(noi, 1), t2, pos, "", "intra-minute exit"]); fh.flush()
                    log(f"intra-minute exit: px {extra[-1]:.2f} target {target} -> {t2}")
                    target, orb = t2, orb2
            time.sleep(max(1, (nxt - dt.datetime.now(ET)).total_seconds()))
          except Exception as e:                              # log, wait for the next minute, carry on
            log(f"error this minute, continuing: {e!r}")
            nxt = dt.datetime.now(ET).replace(second=0, microsecond=0) + dt.timedelta(minutes=1, seconds=5)
            time.sleep(max(1, (nxt - dt.datetime.now(ET)).total_seconds()))


if __name__ == "__main__":
    main()

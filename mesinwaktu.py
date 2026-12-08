import time
import numpy as np
import pandas as pd
import bot

# ticker Yahoo dan perkiraan spread (satuan harga). Ubah sesuai brokermu.
PAIRS = {"XAUUSD": ("GC=F", 0.35), "BTCUSD": ("BTC-USD", 25.0)}
M5 = bot.M5
M15 = pd.Timedelta(minutes=15)
M30 = bot.M30
H1 = bot.H1
H4 = pd.Timedelta(hours=4)
PEND = 72      # candle M5 menunggu limit terisi (6 jam)
RUNMAX = 864   # candle M5 setelah terisi (72 jam)

VARIANTS = [
    ("Dasar (seperti bot sekarang)", {}),
    ("SL lebih lebar 0,5 ATR", {"buf": 0.5}),
    ("SL lebih lebar 1,0 ATR", {"buf": 1.0}),
    ("TP 1:1", {"rr": 1.0}),
    ("TP 1:1,5", {"rr": 1.5}),
    ("TP 1:3", {"rr": 3.0}),
    ("+ H4 searah", {"h4": 1}),
    ("+ tren kuat (ADX H1 di atas 20)", {"adx": 1}),
    ("+ volume tidak sepi", {"rv": 1}),
    ("+ hanya jam ramai", {"kz": 1}),
    ("+ zona premium/discount tepat", {"pd": 1}),
    ("+ geser SL ke entry setelah 1R", {"be": 1}),
    ("KETAT: H4+ADX+volume+zona, SL 0,5", {"buf": 0.5, "h4": 1, "adx": 1, "rv": 1, "pd": 1}),
    ("KETAT + geser SL, SL 1,0", {"buf": 1.0, "h4": 1, "adx": 1, "rv": 1, "pd": 1, "be": 1}),
    ("KETAT + jam ramai, SL 0,5, TP 1:1,5", {"buf": 0.5, "h4": 1, "adx": 1, "rv": 1, "pd": 1, "kz": 1, "rr": 1.5}),
]
BASE = {"buf": 0.2, "rr": 2.0, "h4": 0, "adx": 0, "rv": 0, "kz": 0, "pd": 0, "be": 0}


def ns(ix):
    return np.asarray(ix.tz_convert("UTC").tz_localize(None), dtype="datetime64[ns]")


def ns1(t):
    return np.datetime64(t.tz_convert("UTC").tz_localize(None), "ns")


def at(times, vals, T, default=0):
    i = np.searchsorted(times, T, side="right") - 1
    return vals[i] if i >= 0 else default


def wilder(x, n):
    return x.ewm(alpha=1.0 / n, adjust=False).mean()


def adx_series(df):
    h, l, c = df.h, df.l, df.c
    pc = c.shift()
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    a = wilder(tr, 14)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi, mdi = 100 * wilder(pdm, 14) / a, 100 * wilder(mdm, 14) / a
        dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return wilder(dx.fillna(0), 14)


def complete(m5, rule, dl):
    df = bot.rs(m5, rule)
    return df[df.index + dl <= m5.index[-1] + M5]


def trend_arr(df, k, dl):
    _, ev = bot.structure(df, k)
    return (np.array([ns1(df.index[e[0]] + dl) for e in ev], dtype="datetime64[ns]"),
            np.array([e[2] for e in ev]))


def prepare(m5):
    h1, m30, h4 = complete(m5, "1h", H1), complete(m5, "30min", M30), complete(m5, "4h", H4)
    v = h1.v if "v" in h1.columns else pd.Series(1.0, index=h1.index)
    base = v.shift(1).rolling(48).median()
    with np.errstate(divide="ignore", invalid="ignore"):
        rv = (v / base).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    return {"t1": trend_arr(h1, 3, H1), "t30": trend_arr(m30, 2, M30), "t4": trend_arr(h4, 3, H4),
            "end": ns(h1.index + H1), "adx": adx_series(h1).values, "rv": rv.values,
            "hi": h1.h.rolling(120).max().values, "lo": h1.l.rolling(120).min().values,
            "a1": bot.atr(h1).values}


def candidates(e, dl, ctx):
    """Sinyal mode lanjutan BOS pada timeframe entri e (M5 atau M15), tanpa melihat masa depan."""
    _, ev = bot.structure(e, 2)
    a, h, l, c = bot.atr(e).values, e.h.values, e.l.values, e.c.values
    n, out = len(e), []
    for t, kind, d, level, opp in ev:
        if kind != "BOS" or opp is None or t < 20:
            continue
        for i in range(t, min(t + 3, n)):
            if np.isnan(a[i]):
                break
            best = None
            for j in range(max(t, 2), i + 1):
                if d == 1 and l[j] > h[j - 2] and l[j] - h[j - 2] >= 0.1 * a[i]:
                    if not (c[j + 1:i + 1] < h[j - 2]).any():
                        best = (h[j - 2], l[j])
                elif d == -1 and h[j] < l[j - 2] and l[j - 2] - h[j] >= 0.1 * a[i]:
                    if not (c[j + 1:i + 1] > l[j - 2]).any():
                        best = (h[j], l[j - 2])
            if not best:
                continue
            entry = (best[0] + best[1]) / 2
            if not ((d == 1 and c[i] > entry) or (d == -1 and c[i] < entry)):
                continue
            T = e.index[i] + dl
            T64 = ns1(T)
            hi, lo = at(ctx["end"], ctx["hi"], T64, np.nan), at(ctx["end"], ctx["lo"], T64, np.nan)
            pct = (c[i] - lo) / (hi - lo) * 100 if hi == hi and hi > lo else 50.0
            hr = T.hour + T.minute / 60
            out.append({"T": T, "d": d, "entry": entry, "opp": opp, "ae": a[i], "hourkey": T.floor("1h"),
                        "t1": at(*ctx["t1"], T64), "t30": at(*ctx["t30"], T64), "t4": at(*ctx["t4"], T64),
                        "adx": at(ctx["end"], ctx["adx"], T64, np.nan), "rv": at(ctx["end"], ctx["rv"], T64, 1.0),
                        "a1": at(ctx["end"], ctx["a1"], T64, np.nan), "pct": pct,
                        "kz": 7 <= hr < 10 or 12 <= hr < 15})
            break
    return out


def simulate(M, start, d, entry, sl, tp, be):
    H, L, C = M
    risk = abs(entry - sl)
    one = entry + d * risk
    filled, be_on, cur = -1, False, sl
    for k in range(start, len(H)):
        h, l = H[k], L[k]
        if filled < 0:
            if (d == 1 and h >= tp and l > entry) or (d == -1 and l <= tp and h < entry):
                return "terlewat", None
            if (l <= entry) if d == 1 else (h >= entry):
                filled = k
                if (d == 1 and l <= sl) or (d == -1 and h >= sl):
                    return "SL", -1.0
                continue
            if k - start > PEND:
                return "kedaluwarsa", None
        else:
            if (d == 1 and l <= cur) or (d == -1 and h >= cur):
                return ("BE", 0.0) if be_on else ("SL", -1.0)
            if (d == 1 and h >= tp) or (d == -1 and l <= tp):
                return "TP", abs(tp - entry) / risk
            if be and not be_on and ((d == 1 and h >= one) or (d == -1 and l <= one)):
                be_on, cur = True, entry
            if k - filled > RUNMAX:
                return "habis waktu", d * (C[k] - entry) / risk
    return "berjalan", None


def run_variant(cands, v, M, tm, spread):
    seen, trades = set(), []
    for c in cands:
        d = c["d"]
        if c["t1"] != d or c["t30"] != d:
            continue
        if v["h4"] and c["t4"] != d:
            continue
        if v["adx"] and not (c["adx"] > 20):
            continue
        if v["rv"] and c["rv"] < 0.7:
            continue
        if v["kz"] and not c["kz"]:
            continue
        if v["pd"] and not ((d == -1 and c["pct"] >= 50) or (d == 1 and c["pct"] <= 50)):
            continue
        key = (d, c["hourkey"])
        if key in seen:
            continue
        sl = c["opp"] - d * v["buf"] * c["ae"]
        if not ((d == 1 and sl < c["entry"]) or (d == -1 and sl > c["entry"])):
            continue
        risk = abs(c["entry"] - sl)
        a1 = c["a1"]
        if risk <= 0 or (a1 == a1 and risk > 1.5 * a1):
            continue
        seen.add(key)
        tp = c["entry"] + d * v["rr"] * risk
        st, r = simulate(M, int(np.searchsorted(tm, ns1(c["T"]), side="left")), d, c["entry"], sl, tp, v["be"])
        if r is not None:
            r -= spread / risk
        trades.append((c["T"], st, r))
    return trades


def summarize(trades, split):
    done = [t for t in trades if t[2] is not None]
    cnt = lambda s: sum(1 for t in done if t[1] == s)
    tp, sl, be = cnt("TP"), cnt("SL"), cnt("BE")
    rs = [t[2] for t in done]
    sd = float(np.std(rs, ddof=1)) if len(rs) > 1 else 0.0
    tstat = float(np.mean(rs)) / (sd / np.sqrt(len(rs))) if sd > 0 else 0.0
    return {"n": len(done), "tp": tp, "sl": sl, "be": be, "t": tstat,
            "win": tp / (tp + sl) * 100 if tp + sl else None, "tot": sum(rs),
            "r1": sum(t[2] for t in done if t[0] < split), "r2": sum(t[2] for t in done if t[0] >= split)}


def fmt(name, s):
    if s["n"] == 0:
        return f"{name}: tidak ada trade"
    w = "-" if s["win"] is None else f"{s['win']:.0f}%"
    return (f"{name}: {s['n']} trade{'*' if s['n'] < 30 else ''} | TP {s['tp']}, SL {s['sl']}"
            f"{', BE ' + str(s['be']) if s['be'] else ''} | menang {w} | total {s['tot']:+.1f}R "
            f"(awal {s['r1']:+.1f}, akhir {s['r2']:+.1f})")


def study(pair, m5, spread):
    ctx = prepare(m5)
    M = (m5.h.values, m5.l.values, m5.c.values)
    tm = ns(m5.index)
    split = m5.index[len(m5) // 2]
    days = (m5.index[-1] - m5.index[0]).days
    msgs, best = [], []
    for etf, e, dl in (("M5", m5, M5), ("M15", complete(m5, "15min", M15), M15)):
        cands = candidates(e, dl, ctx)
        L = [f"MESIN WAKTU {pair}, entri {etf}",
             f"Mode lanjutan BOS, {days} hari data, {len(cands)} kandidat, spread {spread}"]
        for name, delta in VARIANTS:
            v = dict(BASE)
            v.update(delta)
            s = summarize(run_variant(cands, v, M, tm, spread), split)
            L.append(fmt(name, s))
            if s["n"] >= 40 and s["r1"] > 0 and s["r2"] > 0 and s["t"] >= 2.5:
                best.append((s["tot"], f"{pair} {etf}: {name} (total {s['tot']:+.1f}R, {s['n']} trade, kepastian t={s['t']:.1f})"))
        L.append("* = kurang dari 30 trade, belum bisa dipercaya. R = kelipatan risiko.")
        msgs.append("\n".join(L))
    return msgs, best


def main():
    allmsgs, best = [], []
    for pair, (ticker, spread) in PAIRS.items():
        try:
            m, b = study(pair, bot.load(ticker), spread)
            allmsgs += m
            best += b
        except Exception as e:
            allmsgs.append(f"Mesin Waktu {pair} gagal: {type(e).__name__} {str(e)[:100]}")
        time.sleep(1)
    best.sort(reverse=True)
    concl = ["KESIMPULAN MESIN WAKTU"]
    if best:
        concl.append("Variasi yang lolos uji ketat (minimal 40 trade, untung di kedua separuh data, kepastian statistik t di atas 2,5):")
        concl += ["- " + b[1] for b in best[:6]]
    else:
        concl.append("Belum ada variasi yang lolos uji ketat (minimal 40 trade, untung di kedua separuh data, kepastian statistik t di atas 2,5). Artinya belum ada bukti kuat bahwa satu pun variasi benar-benar punya keunggulan.")
    concl.append("Ini uji ulang pada data 59 hari terakhir, bukan jaminan hasil ke depan. "
                 "Karena puluhan variasi diuji sekaligus, ada yang terlihat bagus hanya karena kebetulan; itu sebabnya syaratnya ketat. Uji lagi setelah beberapa minggu.")
    allmsgs.append("\n".join(concl))
    for m in allmsgs:
        print(m + "\n")
        bot.send(m)


if __name__ == "__main__":
    main()

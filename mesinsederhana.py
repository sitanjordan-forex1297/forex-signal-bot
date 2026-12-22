import time
import numpy as np
import pandas as pd
import bot

# ticker Yahoo dan perkiraan spread (satuan harga). Ubah sesuai brokermu.
PAIRS = {"XAUUSD": ("GC=F", 0.35), "BTCUSD": ("BTC-USD", 25.0)}
H1 = pd.Timedelta(hours=1)
TFS = [("H1", None, 72), ("H4", "4h", 36)]   # nama, aturan resample, maksimal bar ditahan
TMIN, NMIN = 3.0, 40


def load_h1(ticker):
    err = None
    for _ in range(2):
        try:
            df = bot.yf.download(ticker, period="730d", interval="1h", progress=False, auto_adjust=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close"]].dropna()
            if df.empty:
                raise ValueError("data kosong")
            break
        except Exception as e:
            err = e
            time.sleep(3)
    else:
        raise err
    df.columns = ["o", "h", "l", "c"]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert("UTC")
    return df[df.index + H1 <= pd.Timestamp.now(tz="UTC")]


def ema(x, n):
    return x.ewm(span=n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    g, l = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 - 100 / (1 + g / l)


def fire(raw):
    """Hanya bar pertama saat sinyal muncul (bukan setiap bar)."""
    s = pd.Series(raw)
    return np.where((s != 0) & (s != s.shift()), s, 0)


def sig_cross(df, f, s):
    a, b = ema(df.c, f), ema(df.c, s)
    up, dn = (a > b) & (a.shift() <= b.shift()), (a < b) & (a.shift() >= b.shift())
    return np.where(up, 1, np.where(dn, -1, 0))


def sig_break(df, n):
    hi, lo = df.h.rolling(n).max().shift(1), df.l.rolling(n).min().shift(1)
    return fire(np.where(df.c > hi, 1, np.where(df.c < lo, -1, 0)))


def sig_rsi(df, lo, hi, trend=False):
    r = rsi(df.c)
    long, short = (r < lo) & (r.shift() >= lo), (r > hi) & (r.shift() <= hi)
    if trend:
        e = ema(df.c, 200)
        long, short = long & (df.c > e), short & (df.c < e)
    return np.where(long, 1, np.where(short, -1, 0))


# nama, fungsi sinyal, kelipatan ATR untuk SL, kelipatan ATR untuk TP (None = keluar lewat sinyal balik), fungsi sinyal keluar
VARIANTS = [
    ("EMA 10/30 silang, SL 1,5 ATR, TP 3 ATR", lambda d: sig_cross(d, 10, 30), 1.5, 3.0, None),
    ("EMA 10/30 silang, keluar saat silang balik", lambda d: sig_cross(d, 10, 30), 2.0, None, lambda d: sig_cross(d, 10, 30)),
    ("EMA 20/50 silang, SL 1,5 ATR, TP 3 ATR", lambda d: sig_cross(d, 20, 50), 1.5, 3.0, None),
    ("EMA 20/50 silang, keluar saat silang balik", lambda d: sig_cross(d, 20, 50), 2.0, None, lambda d: sig_cross(d, 20, 50)),
    ("EMA 50/200 silang, SL 1,5 ATR, TP 3 ATR", lambda d: sig_cross(d, 50, 200), 1.5, 3.0, None),
    ("EMA 50/200 silang, keluar saat silang balik", lambda d: sig_cross(d, 50, 200), 2.0, None, lambda d: sig_cross(d, 50, 200)),
    ("Breakout 20 bar, SL 1,5 ATR, TP 3 ATR", lambda d: sig_break(d, 20), 1.5, 3.0, None),
    ("Breakout 20 bar, keluar di kanal 10 bar", lambda d: sig_break(d, 20), 2.0, None, lambda d: sig_break(d, 10)),
    ("Breakout 55 bar, SL 1,5 ATR, TP 3 ATR", lambda d: sig_break(d, 55), 1.5, 3.0, None),
    ("Breakout 55 bar, keluar di kanal 20 bar", lambda d: sig_break(d, 55), 2.0, None, lambda d: sig_break(d, 20)),
    ("RSI 30/70, SL 1,5 ATR, TP 1,5 ATR", lambda d: sig_rsi(d, 30, 70), 1.5, 1.5, None),
    ("RSI 30/70, SL 1,5 ATR, TP 3 ATR", lambda d: sig_rsi(d, 30, 70), 1.5, 3.0, None),
    ("RSI 20/80, SL 1,5 ATR, TP 1,5 ATR", lambda d: sig_rsi(d, 20, 80), 1.5, 1.5, None),
    ("RSI 30/70 searah tren EMA200, TP 2,25 ATR", lambda d: sig_rsi(d, 30, 70, True), 1.5, 2.25, None),
]


def run(df, sig, kslr, tpm, maxbars, exitsig, spread):
    o, h, l, c = df.o.values, df.h.values, df.l.values, df.c.values
    a, n, trades, busy = bot.atr(df).values, len(df), [], -1
    for t in range(n - 2):
        if sig[t] == 0 or t <= busy or np.isnan(a[t]):
            continue
        d, entry, risk = int(sig[t]), o[t + 1], kslr * a[t]
        if risk <= 0:
            continue
        sl = entry - d * risk
        tp = entry + d * tpm * a[t] if tpm else None
        res, ex = None, None
        for k in range(t + 1, min(t + 1 + maxbars, n)):
            if exitsig is not None and k - 1 >= t + 1 and exitsig[k - 1] == -d:
                res, ex = d * (o[k] - entry) / risk, k
                break
            if (d == 1 and l[k] <= sl) or (d == -1 and h[k] >= sl):
                res, ex = -1.0, k
                break
            if tp is not None and ((d == 1 and h[k] >= tp) or (d == -1 and l[k] <= tp)):
                res, ex = tpm * a[t] / risk, k
                break
            if k == min(t + maxbars, n - 1):
                res, ex = d * (c[k] - entry) / risk, k
                break
        if res is None:
            continue
        trades.append((df.index[t + 1], res - spread / risk))
        busy = ex - 1
    return trades


def summ(trades, split):
    rs = [r for _, r in trades]
    n = len(rs)
    sd = float(np.std(rs, ddof=1)) if n > 1 else 0.0
    return {"n": n, "win": sum(1 for r in rs if r > 0) / n * 100 if n else None, "tot": sum(rs),
            "avg": float(np.mean(rs)) if n else 0.0, "t": float(np.mean(rs)) / (sd / np.sqrt(n)) if sd > 0 else 0.0,
            "r1": sum(r for T, r in trades if T < split), "r2": sum(r for T, r in trades if T >= split)}


def fmt(name, s):
    if s["n"] == 0:
        return f"{name}: tidak ada trade"
    return (f"{name}: {s['n']} trade{'*' if s['n'] < 30 else ''} | menang {s['win']:.0f}% | rata-rata {s['avg']:+.2f}R | "
            f"total {s['tot']:+.1f}R (awal {s['r1']:+.1f}, akhir {s['r2']:+.1f})")


def study(pair, h1, spread):
    days = (h1.index[-1] - h1.index[0]).days
    msgs, best = [], []
    for tf, rule, maxbars in TFS:
        df = h1 if rule is None else bot.rs(h1, rule)
        if rule is not None:
            df = df[df.index + pd.Timedelta(hours=4) <= h1.index[-1] + H1]
        split = df.index[len(df) // 2]
        L = [f"MESIN WAKTU ATURAN SEDERHANA {pair}, {tf}", f"{days} hari data, {len(df)} bar, spread {spread}"]
        for name, gen, k, m, ex in VARIANTS:
            s = summ(run(df, gen(df), k, m, maxbars, ex(df) if ex else None, spread), split)
            L.append(fmt(name, s))
            if s["n"] >= NMIN and s["r1"] > 0 and s["r2"] > 0 and s["t"] >= TMIN:
                best.append((s["tot"], f"{pair} {tf}: {name} (total {s['tot']:+.1f}R, {s['n']} trade, kepastian t={s['t']:.1f})"))
        L.append("* = kurang dari 30 trade. R = kelipatan risiko. Menang = trade berakhir untung setelah spread.")
        msgs.append("\n".join(L))
    return msgs, best


def main():
    allmsgs, best = [], []
    for pair, (ticker, spread) in PAIRS.items():
        try:
            m, b = study(pair, load_h1(ticker), spread)
            allmsgs += m
            best += b
        except Exception as e:
            allmsgs.append(f"Uji aturan sederhana {pair} gagal: {type(e).__name__} {str(e)[:100]}")
        time.sleep(1)
    best.sort(reverse=True)
    concl = ["KESIMPULAN UJI ATURAN SEDERHANA"]
    if best:
        concl.append(f"Aturan yang lolos uji ketat (minimal {NMIN} trade, untung di kedua separuh data, kepastian statistik t di atas {TMIN:g}):")
        concl += ["- " + b[1] for b in best[:6]]
    else:
        concl.append(f"Belum ada aturan yang lolos uji ketat (minimal {NMIN} trade, untung di kedua separuh data, kepastian statistik t di atas {TMIN:g}). Artinya belum ada bukti kuat bahwa aturan sederhana ini punya keunggulan pada data dua tahun terakhir.")
    concl.append("Ini uji pada data masa lalu, bukan jaminan hasil ke depan. Karena puluhan aturan diuji sekaligus, ada yang terlihat bagus hanya karena kebetulan; itu sebabnya syaratnya ketat.")
    allmsgs.append("\n".join(concl))
    for m in allmsgs:
        print(m + "\n")
        bot.send(m)


if __name__ == "__main__":
    main()

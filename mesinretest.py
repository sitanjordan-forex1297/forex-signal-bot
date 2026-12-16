import time
import numpy as np
import pandas as pd
import bot
import mesinwaktu as mw

TAP = np.timedelta64(4, "h")
M5, M15 = mw.M5, mw.M15
MINQ = bot.MIN_Q

VARIANTS = [
    ("Dasar (seperti bot sekarang)", {}),
    ("SL lebih lebar 0,5 ATR", {"buf": 0.5}),
    ("SL lebih lebar 1,0 ATR", {"buf": 1.0}),
    ("SL di balik area + 0,5 ATR", {"sl_mode": "area", "buf": 0.5}),
    ("TP 1:1", {"rr": 1.0}),
    ("TP 1:1,5", {"rr": 1.5}),
    ("TP 1:3", {"rr": 3.0}),
    ("+ H4 searah", {"h4": 1}),
    ("+ tren kuat (ADX H1 di atas 20)", {"adx": 1}),
    ("+ volume tidak sepi", {"rv": 1}),
    ("+ hanya jam ramai", {"kz": 1}),
    ("+ zona premium/discount tepat", {"pd": 1}),
    ("+ kualitas area minimal 70", {"q": 70}),
    ("+ kualitas area minimal 80", {"q": 80}),
    ("+ geser SL ke entry setelah 1R", {"be": 1}),
    ("KETAT: H4+ADX+volume+kualitas 70, SL area 0,5", {"h4": 1, "adx": 1, "rv": 1, "q": 70, "sl_mode": "area", "buf": 0.5}),
    ("KETAT + geser SL", {"h4": 1, "adx": 1, "rv": 1, "q": 70, "sl_mode": "area", "buf": 0.5, "be": 1}),
    ("KETAT + jam ramai, TP 1:1,5", {"h4": 1, "adx": 1, "rv": 1, "q": 70, "kz": 1, "sl_mode": "area", "buf": 0.5, "rr": 1.5}),
]
BASE = {"buf": 0.2, "rr": 2.0, "h4": 0, "adx": 0, "rv": 0, "kz": 0, "pd": 0, "be": 0, "q": MINQ, "sl_mode": "seg"}


def build_zones(h1):
    """Area H1 (supply, demand, FVG) dengan waktu mulai berlaku, tanpa melihat masa depan."""
    o, h, l, c = h1.o.values, h1.h.values, h1.l.values, h1.c.values
    a = bot.atr(h1).values
    n, out = len(h1), []
    for i in range(14, n - 2):
        A = a[i]
        if np.isnan(A) or abs(c[i] - o[i]) > 0.5 * A:
            continue
        body = c[i + 1] - o[i + 1]
        if abs(body) < 1.5 * A:
            continue
        if body > 0 and c[i + 1] > h[i]:
            lo, hi, d, kind = l[i], max(o[i], c[i]), 1, "demand"
        elif body < 0 and c[i + 1] < l[i]:
            lo, hi, d, kind = min(o[i], c[i]), h[i], -1, "supply"
        else:
            continue
        if hi - lo > 2 * A:
            continue
        fvg = (d == 1 and l[i + 2] > h[i]) or (d == -1 and h[i + 2] < l[i])
        s = slice(max(0, i - 10), i + 1)
        bos = c[i + 1] > h[s].max() if d == 1 else c[i + 1] < l[s].min()
        out.append({"d": d, "lo": lo, "hi": hi, "q": min(30, 15 * abs(body) / A) + (20 if fvg else 0) + (15 if bos else 0),
                    "t": h1.index[i + 2] + mw.H1})
    for i in range(2, n):
        A = a[i]
        if np.isnan(A):
            continue
        if l[i] > h[i - 2] and l[i] - h[i - 2] >= 0.2 * A:
            lo, hi, d = h[i - 2], l[i], 1
        elif h[i] < l[i - 2] and l[i - 2] - h[i] >= 0.2 * A:
            lo, hi, d = h[i], l[i - 2], -1
        else:
            continue
        if hi - lo > 2 * A:
            continue
        s = slice(max(0, i - 11), i - 1)
        bos = len(h[s]) > 0 and (c[i - 1] > h[s].max() if d == 1 else c[i - 1] < l[s].min())
        out.append({"d": d, "lo": lo, "hi": hi, "q": min(30, 15 * abs(c[i - 1] - o[i - 1]) / A) + 20 + (15 if bos else 0),
                    "t": h1.index[i] + mw.H1})
    return out


def link_zones(zones, M, tm):
    """Tambahkan indeks sentuh pertama dan indeks gugur (candle M5 menutup di luar sisi jauh)."""
    H, L, C = M
    out = []
    for z in zones:
        st = int(np.searchsorted(tm, mw.ns1(z["t"]), side="left"))
        if st >= len(H):
            continue
        if z["d"] == 1:
            touch, dead = L[st:] <= z["hi"], C[st:] < z["lo"]
        else:
            touch, dead = H[st:] >= z["lo"], C[st:] > z["hi"]
        if not touch.any():
            continue
        ti = int(np.argmax(touch))
        di = int(np.argmax(dead)) if dead.any() else None
        if di is not None and di < ti:
            continue
        z = dict(z)
        z["ti"] = st + ti
        z["di"] = None if di is None else st + di
        out.append(z)
    return out


def candidates(e, dl, ctx, zones, tm):
    _, ev = bot.structure(e, 2)
    a, h, l, c = bot.atr(e).values, e.h.values, e.l.values, e.c.values
    etm = mw.ns(e.index)
    evt = np.array([x[0] for x in ev])
    n_e = len(e)
    best = {}
    for z in zones:
        t_touch = tm[z["ti"]]
        lo_i = np.searchsorted(etm, t_touch, side="left")
        hi_i = np.searchsorted(etm, t_touch + TAP, side="right")
        k0, k1 = np.searchsorted(evt, lo_i, side="left"), np.searchsorted(evt, hi_i, side="left")
        for k in range(k0, k1):
            t, kind, d, level, opp = ev[k]
            if d != z["d"]:
                continue
            nxt = ev[k + 1][0] if k + 1 < len(ev) else n_e + 5
            for i in range(t, min(t + 3, n_e, nxt)):
                if np.isnan(a[i]):
                    break
                T = e.index[i] + dl
                T64 = mw.ns1(T)
                if z["di"] is not None and tm[z["di"]] + np.timedelta64(5, "m") <= T64:
                    break
                jmin = max(t, int(np.searchsorted(etm, t_touch, side="left")), 2)
                fv = None
                for j in range(jmin, i + 1):
                    if d == 1 and l[j] > h[j - 2] and l[j] - h[j - 2] >= 0.1 * a[i]:
                        if not (c[j + 1:i + 1] < h[j - 2]).any():
                            fv = (h[j - 2], l[j])
                    elif d == -1 and h[j] < l[j - 2] and l[j - 2] - h[j] >= 0.1 * a[i]:
                        if not (c[j + 1:i + 1] > l[j - 2]).any():
                            fv = (h[j], l[j - 2])
                if not fv:
                    continue
                entry = (fv[0] + fv[1]) / 2
                if not ((d == 1 and c[i] > entry) or (d == -1 and c[i] < entry)):
                    continue
                hi120, lo120 = mw.at(ctx["end"], ctx["hi"], T64, np.nan), mw.at(ctx["end"], ctx["lo"], T64, np.nan)
                ok = hi120 == hi120 and hi120 > lo120
                pz = ((z["lo"] + z["hi"]) / 2 - lo120) / (hi120 - lo120) if ok else 0.5
                q = z["q"] + 8 + (15 if ((d == 1 and pz <= 0.5) or (d == -1 and pz >= 0.5)) else 0)
                if q < MINQ:
                    break
                js = int(np.searchsorted(etm, t_touch - np.timedelta64(5, "m"), side="left"))
                ext = l[js:i + 1].min() if d == 1 else h[js:i + 1].max()
                pct = (c[i] - lo120) / (hi120 - lo120) * 100 if ok else 50.0
                hr = T.hour + T.minute / 60
                cand = {"T": T, "d": d, "entry": entry, "ext": ext, "far": z["lo"] if d == 1 else z["hi"], "ae": a[i], "q": q,
                        "t1": mw.at(*ctx["t1"], T64), "t30": mw.at(*ctx["t30"], T64), "t4": mw.at(*ctx["t4"], T64),
                        "adx": mw.at(ctx["end"], ctx["adx"], T64, np.nan), "rv": mw.at(ctx["end"], ctx["rv"], T64, 1.0),
                        "a1": mw.at(ctx["end"], ctx["a1"], T64, np.nan), "pct": pct, "kz": 7 <= hr < 10 or 12 <= hr < 15}
                if t not in best or q > best[t]["q"]:
                    best[t] = cand
                break
    return sorted(best.values(), key=lambda x: x["T"])


def run_variant(cands, v, M, tm, spread):
    trades = []
    for c in cands:
        d = c["d"]
        if c["t1"] != d or c["t30"] != d or c["q"] < v["q"]:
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
        anchor = c["far"] if v["sl_mode"] == "area" else c["ext"]
        sl = anchor - d * v["buf"] * c["ae"]
        if not ((d == 1 and sl < c["entry"]) or (d == -1 and sl > c["entry"])):
            continue
        risk = abs(c["entry"] - sl)
        a1 = c["a1"]
        if risk <= 0 or (a1 == a1 and risk > 1.5 * a1):
            continue
        tp = c["entry"] + d * v["rr"] * risk
        st, r = mw.simulate(M, int(np.searchsorted(tm, mw.ns1(c["T"]), side="left")), d, c["entry"], sl, tp, v["be"])
        if r is not None:
            r -= spread / risk
        trades.append((c["T"], st, r))
    return trades


def study(pair, m5, spread):
    ctx = mw.prepare(m5)
    M = (m5.h.values, m5.l.values, m5.c.values)
    tm = mw.ns(m5.index)
    zones = link_zones(build_zones(mw.complete(m5, "1h", mw.H1)), M, tm)
    split = m5.index[len(m5) // 2]
    days = (m5.index[-1] - m5.index[0]).days
    msgs, best = [], []
    for etf, e, dl in (("M5", m5, M5), ("M15", mw.complete(m5, "15min", M15), M15)):
        cands = candidates(e, dl, ctx, zones, tm)
        L = [f"MESIN WAKTU RETEST AREA {pair}, entri {etf}",
             f"{days} hari data, {len(zones)} area H1 tersentuh, {len(cands)} kandidat, spread {spread}"]
        for name, delta in VARIANTS:
            v = dict(BASE)
            v.update(delta)
            s = mw.summarize(run_variant(cands, v, M, tm, spread), split)
            L.append(mw.fmt(name, s))
            if s["n"] >= 40 and s["r1"] > 0 and s["r2"] > 0 and s["t"] >= 2.5:
                best.append((s["tot"], f"{pair} {etf}: {name} (total {s['tot']:+.1f}R, {s['n']} trade, kepastian t={s['t']:.1f})"))
        L.append("* = kurang dari 30 trade, belum bisa dipercaya. R = kelipatan risiko.")
        msgs.append("\n".join(L))
    return msgs, best


def main():
    allmsgs, best = [], []
    for pair, (ticker, spread) in mw.PAIRS.items():
        try:
            m, b = study(pair, bot.load(ticker), spread)
            allmsgs += m
            best += b
        except Exception as e:
            allmsgs.append(f"Uji retest {pair} gagal: {type(e).__name__} {str(e)[:100]}")
        time.sleep(1)
    best.sort(reverse=True)
    concl = ["KESIMPULAN UJI RETEST AREA"]
    if best:
        concl.append("Variasi yang lolos uji ketat (minimal 40 trade, untung di kedua separuh data, kepastian statistik t di atas 2,5):")
        concl += ["- " + b[1] for b in best[:6]]
    else:
        concl.append("Belum ada variasi yang lolos uji ketat (minimal 40 trade, untung di kedua separuh data, kepastian statistik t di atas 2,5). Artinya belum ada bukti kuat bahwa satu pun variasi benar-benar punya keunggulan.")
    concl.append("Ini uji ulang pada data 59 hari terakhir, bukan jaminan hasil ke depan. "
                 "Karena puluhan variasi diuji sekaligus, ada yang terlihat bagus hanya karena kebetulan; itu sebabnya syaratnya ketat.")
    allmsgs.append("\n".join(concl))
    for m in allmsgs:
        print(m + "\n")
        bot.send(m)


if __name__ == "__main__":
    main()

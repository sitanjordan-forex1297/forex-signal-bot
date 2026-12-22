import re
import bot
import situs  # memasang teknikal, riwayat, dan seluruh logika website

# Mode lanjutan BOS dimatikan: Mesin Waktu menunjukkan semua variasinya rugi.
bot.m5_continue = lambda *a, **k: None

_kirim = bot.send
CATATAN = ("Catatan: uji Mesin Waktu pada 59 hari terakhir belum menemukan bukti bahwa aturan ini untung. "
           "Pakai akun demo.")


def kirim(text):
    if text.startswith("SINYAL ") and CATATAN not in text:
        text += "\n" + CATATAN
    if text.startswith("RENCANA "):
        m = re.search(r"risiko sekitar \$([\d.]+) dari target \$([\d.]+)", text)
        if m and float(m.group(1)) > 1.5 * float(m.group(2)):
            text += ("\nPeringatan: lot minimum membuat risiko lebih besar dari target. "
                     "Modalmu terlalu kecil untuk trade ini, sebaiknya dilewati.")
    return _kirim(text)


bot.send = kirim

if __name__ == "__main__":
    import runpy
    runpy.run_module("situs", run_name="__main__")

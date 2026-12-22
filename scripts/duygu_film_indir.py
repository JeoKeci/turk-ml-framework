#!/usr/bin/env python3
"""SentiTurca film yorumlarını indirir, doğrular ve TÜRK'ün okuduğu CSV'ye çevirir.

Kullanım (depo kökünden, yalnız Python 3.8+ gerekir):

    python3 scripts/duygu_film_indir.py

Çıktı: data/duygu_film/{egitim,dogrulama,test}.csv  (sütunlar: metin, etiket)

Veri bu depoda yoktur ve MIT lisansı altında değildir: CC BY-SA 4.0.
Kaynak, atıf ve uyarılar: data/duygu_film/README.md
"""

import argparse
import csv
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

DEPO = "turkish-nlp-suite/SentiTurca"
# Sabit sürüm: kaynak değişse de aynı dosyalar iner.
SURUM = "1c60b26c0a2ec776b7fd7f9deba7f9f84cd296b8"
# çıktı adı -> (kaynaktaki dosya, bayt, Hugging Face'in bildirdiği özet)
# Büyük dosyada özet SHA-256, küçüklerde git blob kimliğidir (SHA-1).
DOSYALAR = {
    "egitim": (
        "train--00000-of-00001.jsonl",
        23613957,
        "9887b812ad387f266421f21e2778f77971af3afde1af7c93ae46ce6c7224f390",
    ),
    "dogrulama": (
        "validation--00000-of-00001.jsonl",
        3427764,
        "bf5888b2520e6dee9f8154a6fe3fc6acd95e8c20",
    ),
    "test": (
        "test--00000-of-00001.jsonl",
        3457878,
        "4a8243ff9d44b199a190a4af8d56443e4af367c9",
    ),
}
ETIKETLER = {"0": "olumsuz", "1": "olumlu"}


class VeriHatasi(Exception):
    """İnen dosya beklenen dosya değil."""


def dogrula(ad, veri, bayt, ozet):
    """Boyutu ve özeti tutmayan dosyayı reddeder."""
    if len(veri) != bayt:
        raise VeriHatasi(f"{ad}: {bayt} bayt bekleniyordu, {len(veri)} bayt geldi")
    if len(ozet) == 64:
        bulunan = hashlib.sha256(veri).hexdigest()
    else:
        bulunan = hashlib.sha1(b"blob %d\0" % len(veri) + veri).hexdigest()
    if bulunan != ozet:
        raise VeriHatasi(f"{ad}: özet tutmuyor (beklenen {ozet}, bulunan {bulunan})")


def satirlar(ad, veri):
    """JSONL baytlarını (metin, etiket) çiftlerine çevirir; tanımadığı satırda durur."""
    cikti = []
    # splitlines() değil: yorumların içindeki U+2028 gibi karakterler satır sonu sayılmamalı
    for no, satir in enumerate(veri.decode("utf-8").split("\n"), 1):
        if not satir.strip():
            continue
        kayit = json.loads(satir)
        etiket = ETIKETLER.get(str(kayit["label"]).strip().lower())
        if etiket is None:
            raise VeriHatasi(f"{ad}, satır {no}: bilinmeyen etiket {kayit['label']!r}")
        metin = " ".join(str(kayit["text"]).split())
        if metin:
            cikti.append((metin, etiket))
    return cikti


def yaz(yol, kayitlar):
    """Yarım dosya kalmasın diye önce geçici dosyaya yazar."""
    gecici = yol.with_suffix(".tmp")
    with open(gecici, "w", encoding="utf-8", newline="") as f:
        y = csv.writer(f, lineterminator="\n")
        y.writerow(["metin", "etiket"])
        y.writerows(kayitlar)
    gecici.replace(yol)


def indir(dosya):
    url = f"https://huggingface.co/datasets/{DEPO}/resolve/{SURUM}/movies/{dosya}"
    with urllib.request.urlopen(url, timeout=120) as yanit:
        return yanit.read()


def main():
    varsayilan = Path(__file__).resolve().parent.parent / "data" / "duygu_film"
    p = argparse.ArgumentParser(description="SentiTurca film yorumlarını indirir (CC BY-SA 4.0).")
    p.add_argument("--hedef", type=Path, default=varsayilan, help="çıktı klasörü")
    hedef = p.parse_args().hedef
    hedef.mkdir(parents=True, exist_ok=True)
    try:
        for ad, (dosya, bayt, ozet) in DOSYALAR.items():
            print(f"{dosya} indiriliyor ({bayt / 1e6:.1f} MB)...", flush=True)
            veri = indir(dosya)
            dogrula(dosya, veri, bayt, ozet)
            kayitlar = satirlar(dosya, veri)
            yaz(hedef / f"{ad}.csv", kayitlar)
            olumlu = sum(e == "olumlu" for _, e in kayitlar)
            print(f"  {ad}.csv: {len(kayitlar)} yorum, %{100 * olumlu / len(kayitlar):.1f} olumlu")
    except (OSError, ValueError, KeyError, VeriHatasi) as e:
        print(f"Hata: {e}", file=sys.stderr)
        return 1
    print("Lisans: CC BY-SA 4.0. Atıf için data/duygu_film/README.md dosyasına bakın.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

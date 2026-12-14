"""examples/veri/duygu.csv dosyasını üretir.

Veri seti iki parçadan oluşur:
  1. elle_yazilmis.tsv: TÜRK projesi için elle yazılmış 160 doğal yorum.
  2. Kalıplardan üretilen yorumlar: aynı duygu sözcüklerinin farklı konu,
     çekim ve olumsuzluk ("güzel değildi", "beğenmedim") biçimleriyle
     tekrar tekrar geçmesini sağlar. Böylece küçük bir model bile
     sözcük köklerini, olumsuzluk ekini ve "değil" ile anlamın tersine
     döndüğünü öğrenebilir.

Deterministiktir (tohum 42). Çalıştırma: python3 examples/veri/duygu_uret.py
"""

import csv
import os
import random

DIZIN = os.path.dirname(os.path.abspath(__file__))
rng = random.Random(42)

# (yalın, belirtme hâli)
KONULAR = [
    ("Ürün", "ürünü"), ("Film", "filmi"), ("Kitap", "kitabı"), ("Otel", "oteli"),
    ("Yemek", "yemeği"), ("Servis", "servisi"), ("Uygulama", "uygulamayı"),
    ("Telefon", "telefonu"), ("Restoran", "restoranı"), ("Dizi", "diziyi"),
    ("Konser", "konseri"), ("Kurs", "kursu"), ("Mağaza", "mağazayı"),
    ("Kulaklık", "kulaklığı"), ("Oyun", "oyunu"), ("Kahve", "kahveyi"),
]

# (yalın, geçmiş zaman)
OLUMLU_SIFAT = [
    ("güzel", "güzeldi"), ("harika", "harikaydı"), ("mükemmel", "mükemmeldi"),
    ("başarılı", "başarılıydı"), ("kaliteli", "kaliteliydi"), ("iyi", "iyiydi"),
    ("muhteşem", "muhteşemdi"), ("keyifli", "keyifliydi"),
]
OLUMSUZ_SIFAT = [
    ("kötü", "kötüydü"), ("berbat", "berbattı"), ("rezalet", "rezaletti"),
    ("başarısız", "başarısızdı"), ("kalitesiz", "kalitesizdi"), ("vasat", "vasattı"),
    ("sıkıcı", "sıkıcıydı"), ("özensiz", "özensizdi"),
]
VURGU = ["", "çok ", "gerçekten ", "son derece "]

OLUMLU_EYLEM = [
    "çok beğendim", "beğendim", "memnun kaldım", "herkese tavsiye ederim",
    "tekrar tercih ederim", "çok sevdim", "bayıldım",
]
OLUMSUZ_EYLEM = [
    "hiç beğenmedim", "beğenmedim", "memnun kalmadım", "kimseye tavsiye etmem",
    "bir daha tercih etmem", "hiç sevmedim", "pişman oldum",
]


def cumle(s):
    return s[0].upper() + s[1:]


def uret():
    olumlu, olumsuz = set(), set()
    for konu, konu_b in KONULAR:
        k = konu
        for v in VURGU:
            for _, gecmis in OLUMLU_SIFAT:
                olumlu.add(f"{k} {v}{gecmis}")
            for _, gecmis in OLUMSUZ_SIFAT:
                olumsuz.add(f"{k} {v}{gecmis}")
        # "değil" anlamı tersine çevirir
        for yalin, _ in OLUMLU_SIFAT:
            olumsuz.add(f"{k} hiç {yalin} değildi")
            olumsuz.add(f"{k} {yalin} değildi")
        for yalin, _ in OLUMSUZ_SIFAT:
            olumlu.add(f"{k} hiç de {yalin} değildi")
        for e in OLUMLU_EYLEM:
            olumlu.add(cumle(f"{konu_b} {e}"))
        for e in OLUMSUZ_EYLEM:
            olumsuz.add(cumle(f"{konu_b} {e}"))
        for (_, g), e in zip(OLUMLU_SIFAT, OLUMLU_EYLEM):
            olumlu.add(f"{k} {g}, {e}")
        for (_, g), e in zip(OLUMSUZ_SIFAT, OLUMSUZ_EYLEM):
            olumsuz.add(f"{k} {g}, {e}")
    return sorted(olumlu), sorted(olumsuz)


def main():
    elle = []
    with open(os.path.join(DIZIN, "elle_yazilmis.tsv"), encoding="utf-8") as f:
        for satir in f:
            satir = satir.rstrip("\n")
            if satir:
                metin, etiket = satir.split("\t")
                elle.append((metin, etiket))

    olumlu, olumsuz = uret()
    n = 220  # her sınıftan üretilen örnek
    satirlar = elle + [(m, "olumlu") for m in rng.sample(olumlu, n)]
    satirlar += [(m, "olumsuz") for m in rng.sample(olumsuz, n)]
    rng.shuffle(satirlar)

    with open(os.path.join(DIZIN, "duygu.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["metin", "etiket"])
        w.writerows(satirlar)
    print(f"{len(satirlar)} satır yazıldı")


if __name__ == "__main__":
    main()

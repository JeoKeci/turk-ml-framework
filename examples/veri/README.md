# Örnek veri setleri

## `duygu.csv` — Türkçe duygu analizi (600 yorum)

| sütun | açıklama |
|---|---|
| `metin` | kısa ürün / film / mekân yorumu |
| `etiket` | `olumlu` veya `olumsuz` (300 / 300) |

- **160 satır** (`elle_yazilmis.tsv`): TÜRK projesi için elle yazılmış doğal yorumlar.
  Her olumlu yorumun aynı konuda olumsuz bir karşılığı vardır; model konuya göre değil,
  duygu sözcüklerine göre karar vermek zorunda kalır.
- **440 satır**: `duygu_uret.py` ile kalıplardan üretilir. Aynı duygu sözcükleri farklı konu,
  zaman eki, olumsuzluk eki (`beğendim` / `beğenmedim`) ve `değil` ile
  (`güzel değildi`, `hiç de kötü değildi`) tekrar tekrar geçer. Bu, küçük bir
  modelin alt-sözcükleri ve sözcük sırasını öğrenebilmesi için gereklidir.

Yeniden üretmek için (deterministik):

```bash
python3 examples/veri/duygu_uret.py
```

Kullanan örnek: [`examples/duygu_analizi.turk`](../duygu_analizi.turk). Gömme + LSTM
modeli rastgele ayrılan doğrulama kümesinde ortalama **%87** dolayında doğruluk verir. Aynı
kalıplar iki kümeye de düştüğü için bu sayı iyimserdir: yalnız üretilen yorumlarla eğitilip
160 elle yazılmış yorumda sınanan modelin doğruluğu ortalama **%50,3**'tür (10 koşu).

Veri seti küçüktür ve gösterim amaçlıdır; gerçek bir duygu analizi modeli için
binlerce gerçek yorum gerekir. 60 bin gerçek film yorumuyla eğitilen örnek:
[`examples/duygu_film.turk`](../duygu_film.turk), verisi [`data/duygu_film/`](../../data/duygu_film/README.md).

## `ilceler.txt` — Türkiye'deki ilçe adları (934 ad)

Her satırda bir ad. [Ders 5](../../docs/egitim/05_metin_uretme.md) bu adlarla metin üreten küçük
bir model eğitir.

- **Kaynak:** Wikidata, 25 Aralık 2026. [Wikidata'nın yapılandırılmış verisi](https://www.wikidata.org/wiki/Wikidata:Licensing)
  CC0 ile kamu malıdır.
- **Sorgu** ([query.wikidata.org](https://query.wikidata.org/)): Türkiye'nin ilçesi (`Q1147395`)
  olarak işaretli ögelerin Türkçe etiketleri.

  ```sparql
  SELECT DISTINCT ?l WHERE { ?x wdt:P31 wd:Q1147395 ; rdfs:label ?l . FILTER(LANG(?l)="tr") }
  ```

- **Temizlik:** Gelen 1.012 etiketten parantezli ekler, `ilçesi` / `ilçe` sözcükleri ve `Merkez`
  kayıtları çıkarıldı; `â` → `a` yapıldı, birden çok sözcüklü adlar ve yinelenenler atıldı.

Resmî ilçe listesi değildir: Wikidata'daki eski ilçeler ve yazım hataları (ör. `Yahyal`) durur.
Harf dizilerini öğrenmek için yeterlidir, başka amaçla kullanmayın.

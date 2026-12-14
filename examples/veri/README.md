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
modeli doğrulama kümesinde çalıştırmaya göre yaklaşık **%83–93** doğruluk verir
(rastgele başlangıç ağırlıkları ve rastgele doğrulama bölmesi yüzünden sonuç değişir).

Veri seti küçüktür ve gösterim amaçlıdır; gerçek bir duygu analizi modeli için
binlerce gerçek yorum gerekir.

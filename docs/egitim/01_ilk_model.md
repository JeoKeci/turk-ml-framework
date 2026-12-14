# Ders 1 — İlk model: XOR

**Hedef:** Bir sinir ağı kurmak, eğitmek ve tahmin almak.

## Problem

XOR (özel veya) iki girdiden yalnızca biri 1 olduğunda 1 verir:

| a | b | a XOR b |
|---|---|---------|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Tek bir doğruyla iki sınıfı ayıramazsınız; bu yüzden XOR, gizli katmanlı bir
ağın neden gerektiğini gösteren klasik örnektir.

## Betik

[`examples/egitim/01_ilk_model.turk`](../../examples/egitim/01_ilk_model.turk):

```turk
model_olustur()
katman_ekle(yogun(2, 8, "relu"))
katman_ekle(yogun(8, 1, "sigmoid"))
derle(adam(0.05), ikili_capraz_entropi())

veri_yukle("xor")
egit(300, 4)

model_bilgisi()
tahmin([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
```

Satır satır:

- `model_olustur()` boş bir model başlatır; katmanlar sırayla eklenir.
- `yogun(2, 8, "relu")`: 2 girdiyi 8 nörona bağlayan **yoğun** (tam bağlantılı) katman.
  `relu` negatif değerleri sıfırlar; ağa doğrusal olmayan bir yetenek kazandırır.
- `yogun(8, 1, "sigmoid")`: tek çıktı; `sigmoid` sonucu 0–1 arasına sıkıştırır, bir olasılık gibi okunur.
- `derle(adam(0.05), ikili_capraz_entropi())`: ağırlıkları **Adam** optimizasyonuyla,
  0.05 öğrenme oranıyla günceller. İki sınıflı problemler için kayıp **ikili çapraz entropi**dir.
- `veri_yukle("xor")`: yerleşik XOR verisi (dosya gerekmez).
- `egit(300, 4)`: 300 **epoch** (verinin tamamının üzerinden geçiş), her adımda 4 örnek (**batch**).

## Çalıştırma

```bash
turk check examples/egitim/01_ilk_model.turk   # eğitmeden denetler
turk run   examples/egitim/01_ilk_model.turk
```

`check`, katman boyutlarının birbirine ve veriye uyup uymadığını eğitime başlamadan
söyler. Örneğin ikinci katmanı `yogun(4, 1, ...)` yapın: `check` hatayı satır
numarasıyla gösterir.

Beklenen çıktı (sayılar her çalıştırmada biraz değişir):

```text
[0.0, 0.0] → [0.0050]
[0.0, 1.0] → [0.9990]
[1.0, 0.0] → [0.9997]
[1.0, 1.0] → [0.0004]
```

## Etkileşimli kabuk

```bash
turk repl
```

Komutları tek tek yazıp sonuçlarını hemen görebilirsiniz.

## Deneyin

1. Gizli katmanı `yogun(2, 2, "relu")` yapın. Model her seferinde öğrenebiliyor mu?
2. Öğrenme oranını `0.5` ve `0.001` yapın. Ne değişti?
3. `relu` yerine `tanh` deneyin.

Sonraki ders: [Betik dili](02_betik.md)

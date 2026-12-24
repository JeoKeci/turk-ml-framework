# Ders 4 — Türkçe metin sınıflandırma

**Hedef:** Türkçe yorumları olumlu / olumsuz diye ayıran bir model eğitmek.

## Metin sayıya nasıl dönüşür?

Sinir ağları sayılarla çalışır. Metni sayıya çevirmek için önce **belirteçlere**
(token) bölüp her belirtece bir kimlik numarası veririz.

Türkçe eklemeli bir dildir: "evlerimizden" tek sözcükte kök ve dört ek taşır.
Sözcük düzeyinde bir sözlük "ev", "evler", "evlerimiz", "evlerimizden" sözcüklerini
dört ayrı ve ilgisiz kelime sayar; eğitimde görülmemiş her çekim "bilinmeyen" olur.

TÜRK'ün **alt-sözcük (BPE) tokenizer**'ı harflerden başlar ve metinlerde en sık yan
yana gelen parçaları adım adım birleştirir. Sonuç olarak:

- Sık geçen sözcükler tek birim olur.
- Seyrek ya da hiç görülmemiş çekimler, öğrenilmiş parçalarına ayrılır; hiçbir sözcük
  tamamen bilinmeyen kalmaz.

Bu dersteki duygu verisiyle (300 birim) öğrenilen sözlükte:

```text
beğenmedim    →  ▁beğenmedim                  (sık geçiyor: tek birim)
güzeldi       →  ▁güzeldi
evlerimizden  →  ▁e | v | l | erim | iz | d | en   (veride yok: parçalara ayrılıyor)
```

Ekleri çok tekrarlanan bir metinde ise ekler ayrı birimler olarak öğrenilir
(`▁ev | ler | imiz | den`); bu, `src/metin.rs` testlerinde denetlenir. Küçük harfe
çevirme Türkçe kurallarıyla yapılır (`I → ı`, `İ → i`).

## Betik

[`examples/egitim/04_turkce_metin.turk`](../../examples/egitim/04_turkce_metin.turk):

```turk
uzunluk = 16
sozluk = 300

metin_veri_yukle("examples/veri/duygu.csv", metin="metin", etiket="etiket", sozluk=sozluk, uzunluk=uzunluk, bolme=0.2)

model_olustur()
katman_ekle(gommeli(kelime=sozluk, boyut=16, sekans=uzunluk))
katman_ekle(gru(giris=16, gizli=16, sekans=uzunluk))
katman_ekle(yogun(16, 1, "sigmoid"))
derle(adam(0.01), ikili_capraz_entropi)

egit(12, 16)
yazdir("Doğrulama doğruluğu:", yuvarla(dogruluk() * 100, 1), "%")

tahmin_metin("Otel gerçekten keyifliydi", "Servis hiç başarılı değildi", "Uygulama hiç de kötü değildi")

sozluk_kaydet("egitim_duygu_sozluk.json")
kaydet("egitim_duygu_model.json")
```

1. **`metin_veri_yukle`** CSV'deki `metin` sütunundan 300 birimlik bir sözlük öğrenir ve
   her yorumu 16 kimliğe kodlar (kısa yorumlar soldan `0` ile doldurulur). Etiketler
   (`olumlu` / `olumsuz`) 0/1'e çevrilir.
2. **`gommeli`** (embedding) her kimliği 16 sayılık bir vektöre çevirir; benzer anlamlı
   birimler eğitimle birbirine yakın vektörler alır.
3. **`gru`** vektörleri soldan sağa sırayla okur ve bir "hafıza" taşır. Sözcük sırası
   önemlidir: "güzel değildi" ile "değildi güzel" aynı şey değildir.
4. **`tahmin_metin`** yeni cümleleri aynı sözlükle kodlayıp sınıflandırır.
5. **`sozluk_kaydet`**: sözlük modelin bir parçasıdır; modeli başka yerde kullanırken
   `sozluk_yukle` + `yukle` birlikte gerekir.

Örnek çıktı (doğruluk çalıştırmaya göre değişir). Bu doğruluk iyimserdir, çünkü yorumların çoğu
aynı kalıplardan üretilmiştir; model görmediği gerçek yorumlarda yazı tura düzeyinde kalır
([ayrıntı](../../examples/veri/README.md)):

```text
Doğrulama doğruluğu: 90 %
"Otel gerçekten keyifliydi" → olumlu (%89)
"Servis hiç başarılı değildi" → olumsuz (%92)
```

## Katman seçenekleri

| Katman | Ne zaman |
|--------|----------|
| `rnn(...)` | En basit tekrarlayan katman; kısa diziler |
| `lstm(...)` | Uzun bağımlılıklar; kapılarla neyi hatırlayıp unutacağını öğrenir |
| `gru(...)` | LSTM'e yakın başarı, daha az parametre |
| `dikkat(...)` | Her belirteç diğerlerine bakar; konum kodlaması ile sırayı da bilir |

Üst üste katman için alttakine `dizi_dondur=evet` verin:

```turk
katman_ekle(lstm(giris=16, gizli=32, sekans=uzunluk, dizi_dondur=evet))
katman_ekle(lstm(giris=32, gizli=16, sekans=uzunluk))
```

## Veri seti

`examples/veri/duygu.csv`: 600 yorum, 160'ı elle yazılmış, gerisi olumsuzluk içeren
kalıplardan üretilmiştir. Ayrıntı: [`examples/veri/README.md`](../../examples/veri/README.md).
Kendi verinizde `metin` ve `etiket` sütunları yeterlidir; ikiden fazla sınıf varsa
son katmanı `yogun(16, sinif_sayisi, "softmax")` ve kaybı `capraz_entropi` yapın.

## Deneyin

1. `gru` yerine `lstm` ve `dikkat(giris=16, sekans=uzunluk)` deneyin
   (bkz. `examples/duygu_analizi.turk`, `examples/duygu_dikkat.turk`).
2. `sozluk=100` ve `sozluk=600` ile doğruluk nasıl değişiyor?
3. Kendi cümlelerinizi `tahmin_metin` ile deneyin; modeli şaşırtan cümleleri bulun.

Sonraki ders: [Metin üreten model](05_metin_uretme.md)

# Ders 3 — Veri, doğrulama ve erken durdurma

**Hedef:** Modelin gerçekten öğrendiğini (ezberlemediğini) ölçmek ve en iyi modeli saklamak.

## Neden doğrulama kümesi?

Bir model eğitim örneklerini ezberleyebilir: eğitim kaybı sıfıra iner ama yeni
örneklerde başarısız olur (**aşırı öğrenme**). Bunu görmek için verinin bir kısmını
eğitimden ayırıp yalnızca ölçüm için kullanırız.

## Betik

[`examples/egitim/03_veri.turk`](../../examples/egitim/03_veri.turk):

```turk
veri_yukle("kume", bolme=0.25)

model_olustur()
katman_ekle(yogun(2, 16, "relu"))
katman_ekle(dropout(0.1))
katman_ekle(yogun(16, 1, "sigmoid"))
derle(adam(0.01), ikili_capraz_entropi())

kaydet("egitim_kume_model.json")
egit(200, 16, sabir=10)

yazdir("Doğrulama kaybı:", yuvarla(degerlendir(), 4))
yazdir("Doğrulama doğruluğu:", yuvarla(dogruluk() * 100, 1), "%")

kaydet("egitim_kume_model.json")
yukle("egitim_kume_model.json")
tahmin([[-1.5, -1.5], [1.5, 1.5]])
```

- `veri_yukle("kume", bolme=0.25)`: yerleşik iki-küme verisi (240 örnek); %25'i doğrulamaya ayrılır.
  Kendi verinizi `veri_yukle("dosya.csv", hedef_kolon="etiket", bolme=0.2)` ile yükleyin;
  hedef sütun verilmezse son sütun etikettir.
- `dropout(0.1)`: eğitim sırasında nöronların %10'unu rastgele kapatır, ezberlemeyi zorlaştırır.
- `kaydet(...)` eğitimden önce çağrılırsa, eğitim sırasında en iyi model
  `egitim_kume_model_en_iyi.json` dosyasına yazılır.
- `egit(200, 16, sabir=10)`: **erken durdurma** — doğrulama kaybı 10 epoch boyunca
  iyileşmezse eğitim durur ve en iyi ağırlıklar geri yüklenir.
- `degerlendir()` ve `dogruluk()` doğrulama kümesinde ölçer.
- `yukle(...)` kaydedilmiş modeli geri getirir; tahmin için yeniden eğitmek gerekmez.

## Kendi CSV'niz

```csv
boy,kilo,yas,etiket
1.72,68,25,0
1.85,90,41,1
```

```turk
veri_yukle("saglik.csv", hedef_kolon="etiket", bolme=0.2)
model_olustur()
katman_ekle(yogun(3, 16, "relu"))
...
```

İlk katmanın girdi sayısı (burada 3) CSV'deki özellik sütunu sayısıyla aynı olmalıdır;
`turk check` uyuşmazlığı eğitimden önce söyler.

## Deneyin

1. `bolme=0.5` yapın: daha az eğitim verisiyle doğruluk nasıl değişiyor?
2. `sabir=10` yerine `sabir=2` deneyin.
3. Kaydedilen JSON dosyasını açıp katmanların nasıl saklandığına bakın.

Sonraki ders: [Türkçe metin](04_turkce_metin.md)

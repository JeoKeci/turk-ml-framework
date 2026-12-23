# TÜRK — Türkçe Yapay Zeka Dili

`turk-ml`, yapay sinir ağlarını Türkçe komutlarla tanımlayıp eğitmenizi sağlayan
**TÜRK** dilinin komut satırı aracıdır. Wheel, Rust ile derlenmiş `turk` ikilisini
içerir; Rust kurmanız gerekmez.

```bash
pip install turk-ml
turk run xor.turk
turk check xor.turk
turk repl
```

```turk
# xor.turk
tohum(42)  # her çalıştırmada aynı sonuç
model_olustur()
katman_ekle(yogun(2, 8, "tanh"))
katman_ekle(yogun(8, 1, "sigmoid"))
derle(adam(0.05), ikili_capraz_entropi())
veri_yukle("xor")
egit(500, 4)
tahmin([[0.0, 1.0], [1.0, 1.0]])
```

Değişkenler, koşullar, döngüler, işlevler; yoğun, evrişim, LSTM/GRU ve öz-dikkat
katmanları; Türkçe alt-sözcük tokenizer ve `metin_veri_yukle` ile metin sınıflandırma.

- Dil referansı: https://github.com/SphereXLabs/turk-ml-framework/blob/main/docs/dil_referansi.md
- Eğitim serisi: https://github.com/SphereXLabs/turk-ml-framework/tree/main/docs/egitim
- Rust kütüphanesi: https://crates.io/crates/turk-ml

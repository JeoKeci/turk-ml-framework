# TÜRK ML Framework — Mimari

Bu belge, `turk` crate’inin güncel mimarisini özetler (`Float`, `Sequential`, `TurkDil`, ALPER).

## Genel bakış

```
.turk / CLI / GUI / WASM
        │
        ▼
   TurkDil (DSL)  ──►  Sequential  ──►  Katmanlar + Optimizer + Loss
        │                    │
        │                    ▼
        │              ndarray (+ Rayon / isteğe bağlı BLAS)
        ▼
   ALPER (masaüstü) / Kokpit WASM  — TF-IDF → MLP niyet beyni
```

| Bileşen | Konum | Rol |
|---------|--------|-----|
| `Float` | `src/dtype.rs` | Varsayılan `f64`; `--features f32` ile `f32` |
| `Sequential` | `src/model.rs` | Katman zinciri, `fit` / `predict`, JSON + TÜRK ikili biçimi |
| `TurkDil` | `src/dil.rs` | Türkçe DSL komutları (`model_olustur`, `egit`, …) |
| `KatmanKayit` | `src/katman_kayit.rs` | DSL → katman fabrikası |
| ALPER | `src/alper.rs`, `kokpit/` | Yerel niyet asistanı (harici LLM yok) |
| WASM | `src/wasm.rs`, `playground/` | Tarayıcıda eğitim / tahmin |

## Hassasiyet (`Float`)

- Varsayılan: `pub type Float = f64`
- `cargo build --features f32` → `Float = f32` (daha az bellek)
- Örnekler ve bench’ler `Float` kullanır; `f32` ile birlikte derlenebilir

## `Sequential`

- Katmanlar: `Dense`, `Dropout`, `BatchNormalization`, `Embedding`, `Conv1D`, `Conv2D`, `MaxPool2D`, `Flatten`
- Optimizer: `SGD`, `Adam`, `AdamW`, `RMSProp`
- Loss: `MSE`, `MAE`, `CrossEntropy`, `BinaryCrossentropy`, `Huber`, …
- Eğitim: `fit`, erken durdurma, checkpoint, epoch callback
- Serileştirme: JSON (`kaydet` / `yukle`) ve ikili (`src/ikili.rs`, imzalı ve sürümlü; eski bincode dosyalarını da okur) yolları

## `TurkDil`

1. `src/betik/sozcuk.rs` (lexer: konumlu sözcükler) → `src/betik/ayristirici.rs` (özyinelemeli
   iniş parser’ı) → konumlu deyim/ifade ağacı → `src/betik/mod.rs` yorumlayıcısı  
   `src/betik/nesne.rs`: model, katman, veri değerleri; `src/betik/modul.rs`: standart
   kütüphane modülleri (`kullan matematik`, …); `src/betik/cozumle.rs`: `turk denetle`'nin
   çalıştırmadan ad ve argüman denetimi; `src/betik/tip.rs`: tipler (`Sayı`, `Liste[T]`, …);
   `src/betik/tipdenetim.rs`: çalıştırmadan tip çıkarımı ve denetimi; `yapı` tanımları
   (`YapiTanimi`) ve nesneleri (`Deger::Yapi`, paylaşılan) `src/betik/mod.rs`'de  
   Model komutlarının argümanları `src/arguman.rs`'deki `Argumanlar` yapısıyla
   `TurkDil::argumanli_komut`'a ve `KatmanKayit::olustur`'a gider (metne çevrilmeden)  
2. `TurkDil::calistir` → model / veri / eğitim  
3. Yerleşik veri: `veri_yukle("xor")`, CSV, Model Zoo (native)

Örnek: `examples/xor.turk`, `cargo run --example dsl_ornek`

## ALPER

- Girdi: Türkçe metin → TF-IDF (uni+bigram) → `Sequential` MLP  
- Çıktı: niyet + güven + isteğe bağlı DSL / eğitim tetikleri  
- Masaüstü: `turk_gui` / `~/.turk/alper_brain.bin` önbellek  
- Tarayıcı: [Göktürk Kokpit](https://spherexlabs.github.io/turk-ml-framework/kokpit/)

## Modül haritası (`src/`)

| Modül | Açıklama |
|-------|----------|
| `aktivasyon`, `layer`, `cnn` | Aktivasyon ve katmanlar |
| `optimizer`, `loss`, `metrics` | Eğitim döngüsü |
| `model`, `dil`, `dsl_parser` | Sequential + DSL |
| `veri`, `preprocessing` | CSV / ölçekleme |
| `alper` | Yerli asistan (native) |
| `wasm` | Playground köprüsü |
| `asistan`, `otomasyon`, `ses` | Ayrı crate: `crates/turk-sistem` (Göktürk Kokpit) |

## Feature bayrakları

| Feature | Etki |
|---------|------|
| `csv` (default) | CSV + CLI binary |
| `f32` | `Float = f32` |
| `blas` | `ndarray/blas` (sistem BLAS gerekir) |
| `wasm` | `wasm-bindgen` köprüsü |
| `gui` | egui paneli (`turk_gui`) |

Sistem otomasyonu, yerel asistan ve ses: `crates/turk-sistem` (`cargo run -p turk-sistem`).

Detaylı kurulum: [INSTALL.md](INSTALL.md) · API: [docs.rs hedefi / GitHub Pages](https://spherexlabs.github.io/turk-ml-framework/turk/)

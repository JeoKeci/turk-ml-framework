# TÜRK Eğitim Serisi

Hiç yapay zeka deneyimi olmadan TÜRK diliyle sinir ağı kurmayı, eğitmeyi ve Türkçe
metin sınıflandırmayı adım adım öğrenin. Her dersin çalıştırılabilir bir betiği
`examples/egitim/` altındadır ve CI tarafından her değişiklikte denetlenir.

| Ders | Konu | Betik |
|------|------|-------|
| [1. İlk model](01_ilk_model.md) | Kurulum, ilk sinir ağı, `run` / `check` / `repl` | `01_ilk_model.turk` |
| [2. Betik dili](02_betik.md) | Değişkenler, döngüler, koşullar, işlevler | `02_betik.turk` |
| [3. Veri ve doğrulama](03_veri.md) | Doğrulama kümesi, aşırı öğrenme, erken durdurma, kaydetme | `03_veri.turk` |
| [4. Türkçe metin](04_turkce_metin.md) | Alt-sözcük tokenizer, gömme, GRU / LSTM / dikkat | `04_turkce_metin.turk` |

Kurulum:

```bash
git clone https://github.com/SphereXLabs/turk-ml-framework.git
cd turk-ml-framework
cargo install --path crates/turk-cli   # `turk` komutunu kurar
turk --help
```

Rust kurulumu ve öteki yollar: [INSTALL.md](../../INSTALL.md). Kurmadan denemek için `turk`
yerine `cargo run --release --` yazın.
Tüm komutlar ve katmanlar için: [Dil referansı](../dil_referansi.md).

# TÜRK yol haritası

Bu dosya yalnızca aşamaları listeler. Yapılacak işler, hatalar ve öneriler
[GitHub Issues](https://github.com/SphereXLabs/turk-ml-framework/issues)'ta tutulur
([ADR 0003](docs/adr/0003-backlog-ve-belge-yerlesimi.md)). Yol haritası etiketleri crate
sürümü değildir ([ADR 0001](docs/adr/0001-yol-haritasi-ve-crate-surumleri.md)).

## Tamamlanan aşamalar

- **Faz 0 — Sertleştirme:** loss seçimi, `model_bilgisi()`, eğitim/doğrulama bölmesi,
  erken durdurma, tembel CSV akışı, `turk check`.
- **Katman genişletme:** Conv2D, MaxPool2D, Flatten, BatchNorm; MNIST CNN örneği;
  ONNX JSON dışa aktarma; Python paketi; Model Zoo; GUI; WASM demosu.
- **Faz 3 — Türkçe NLP:** RNN / LSTM / GRU, tek başlıklı öz-dikkat, Türkçe BPE
  tokenizer, 600 yorumluk duygu veri seti (0.5.0 ile yayımlandı); 60 bin gerçek film
  yorumuyla eğitilip sabit test kümesinde ölçülen örnek (#57).
- **Donanım:** paralel CPU, CUDA (cuBLAS), taşınabilir GPU (wgpu: Vulkan / DX12 /
  Metal) ile çarpım, çıkarım ve eğitim; RX 6600'de ölçüldü.
- **0.7.0–0.7.3 — Gerçek bir dil:** lexer ve parser, model/katman/veri değerleri,
  sözlük, demet, `dene / yakala`, `kullan` ve standart kütüphane, `turk denetle`,
  isteğe bağlı tipler, `yapı` ve yöntemler.
- **0.7.4 — Araçlar (geliştirme tamam, kapanış belgeleri sürüyor):** `turk bicimle`
  biçimlendirici (#84), `turk denetle` uyarıları / linter kuralları (#85), VS Code
  eklentisinde `turk denetle` hatalarının gösterimi (#87, #88). Yayın değildir; kod
  `main` dalında, CHANGELOG `[Unreleased]` altında.

## Sıradaki aşamalar

- **0.8.0 — Niceleme:** Blok4Bit ve `model.nicele(...)`.
- **0.9.x — Servis ve ekosistem:** REST API ile servis etme, asenkron işlemler,
  paket yöneticisi, hata ayıklayıcı ve profiler, dil sunucusu (LSP).
- **1.0.0:** eski model komut biçimlerinin kaldırılması
  ([ADR 0006](docs/adr/0006-model-sozdizimi-ve-eski-bicimler.md)), kullanımdan
  kaldırılan genel API'nin silinmesi.

# TÜRK - Türkçe Yapay Zeka Dili

[![CI](https://github.com/SphereXLabs/turk-ml-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/SphereXLabs/turk-ml-framework/actions/workflows/ci.yml)
[![Docs / Pages](https://github.com/SphereXLabs/turk-ml-framework/actions/workflows/docs.yml/badge.svg)](https://spherexlabs.github.io/turk-ml-framework/turk/)
[![Rust](https://img.shields.io/badge/Rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

TÜRK, Türkçe kullanarak yapay sinir ağları oluşturmanızı, eğitmenizi ve değerlendirmenizi sağlayan açık kaynaklı bir yapay zeka kütüphanesi ve DSL (Domain Specific Language) projesidir.

> **Yayın durumu:** Son yayımlanan sürüm **[v0.4.0](https://github.com/SphereXLabs/turk-ml-framework/releases/tag/v0.4.0)**'dır (Linux ve Windows ikilileri). Paket manifestlerinde yazan `0.5.0` **yayımlanmadı**: `v0.5.0` Git etiketi, GitHub sürümü, crates.io ya da PyPI kaydı yok. LSTM / GRU / öz-dikkat katmanları, Türkçe alt-sözcük (BPE) tokenizer, `metin_veri_yukle`, 600 yorumluk duygu analizi örneği ve sonrasında gelen her şey şimdilik yalnızca kaynak koddan kurulabilir.
>
> Yol haritası etiketleri (0.7.x, 0.8.0, 1.0.0 …) bir iş planının aşamalarıdır, paket sürümü değildir ([ADR 0001](docs/adr/0001-yol-haritasi-ve-crate-surumleri.md), [TODO.md](TODO.md)).
>
> **Geliştirmede (yayınlanmadı):** TÜRK dili gerçek lexer/parser, model ve veri değerleri, `kullan` modülleri, `turk denetle`, isteğe bağlı tipler ve `yapı`; GPU'da (wgpu, AMD dahil) eğitim ve çıkarım. Ayrıntılar `CHANGELOG.md` `[Unreleased]`.

> [!IMPORTANT]
> ### Canlı Tarayıcı Demosu
>
> Kurulum olmadan Türkçe komutlarla eğitip tahmin edin — ALPER (yerel `turk` sinir beyni, harici LLM yok) + ML monitör:
>
> **[▶ Göktürk Kokpit (ALPER)](https://spherexlabs.github.io/turk-ml-framework/kokpit/)** &nbsp;·&nbsp; **[WASM Playground](https://spherexlabs.github.io/turk-ml-framework/playground/)** &nbsp;·&nbsp; **[API Docs (`turk`)](https://spherexlabs.github.io/turk-ml-framework/turk/)**

### Vitrin — Kokpit & Playground

| | Canlı deneyim |
|---|----------------|
| **[Göktürk Kokpit](https://spherexlabs.github.io/turk-ml-framework/kokpit/)** | **ALPER v0.4** — TF-IDF→MLP niyet, Softmax çubukları, `bilgi_bankasi.json` (≥150 kart) + Wikipedia, not/sayaç/birim araçları, canlı döviz. Harici LLM yok. |
| **[WASM Playground](https://spherexlabs.github.io/turk-ml-framework/playground/)** | Türkçe DSL ile XOR/MLP eğitimi · kayıp/doğruluk grafiği · canlı çıkarım · **2D karar sınırı** ısı haritası (`x0,x1 ∈ [0,1]`). |

```text
kokpit/                 →  ALPER sohbet + Softmax + araçlar + WASM panel
kokpit/bilgi_bankasi.json →  asenkron teknik bilgi kartları
playground/             →  .turk editör + grafik + decision boundary
```

Yerel deneme: `kokpit/index.html` ve `playground/index.html` (WASM için `playground/pkg/` gerekir).

## 🎯 Vizyon ve Felsefe

TÜRK projesi, Türkçe odaklı bir yapay zeka dili ve ekosistemi oluşturmayı hedefler:

1. **Kendi Dilimiz İle Geliştirme**: Python gibi diğer dillerin yapay zeka geliştirmede kullanıldığı gibi, biz de kendi Türkçe tabanlı programlama dilimizi bu alanda kullanmak istiyoruz.

2. **Kendi Yapay Zekamızı Kendi Dilimizle Eğitmek**: Geliştirdiğimiz dil modeliyle kendi yapay zeka modellerimizi oluşturmak ve eğitmek hedefimiz. Bu süreçte dilimizin gelişimi ve yapay zeka modellerimizin performansı birbirini besleyecek.

3. **Topluluk Odaklı Erişim**: Diğer insanların da bu dil ile kendi modellerini geliştirmesini, kendilerini geliştirmesini ve böylece Türkçe yapay zeka ekosistemine katkıda bulunmasını istiyoruz.

Bu vizyon doğrultusunda, TÜRK projesi yalnızca bir dil veya kütüphane değil, Türkçe konuşan topluluklar için kapsamlı bir yapay zeka geliştirme platformu olmayı amaçlar.

### Bugün neredeyiz?

| Vizyon | Bugün çalışan | Henüz olmayan |
|--------|---------------|---------------|
| Kendi dilimizle geliştirme | İşlev, yapı, isteğe bağlı tip, modül, hata yakalama; denetleyici, biçimlendirici, VS Code eklentisi | Dil sunucusu (LSP), paket yöneticisi |
| Kendi yapay zekamızı kendi dilimizle eğitmek | `.turk` ile baştan sona eğitilen sınıflandırıcılar (XOR, MNIST, küçük bir duygu modeli) | Gerçek Türkçe veriyle eğitilmiş model, metin üreten dil modeli |
| Topluluk odaklı erişim | Türkçe dersler, kurulum istemeyen tarayıcı demosu, açık kaynak | crates.io / PyPI paketi |

## 🌟 Kanıtlanmış yetenekler

Bu tabloda yalnız bugün çalışan ve nasıl sınandığı belli olan yetenekler var.

| Yetenek | Nasıl doğrulanıyor |
|---------|--------------------|
| **Türkçe programlama dili**: `işlev`, `yapı`, `eğer`, `her … için`, `dene / yakala`, `kullan`, isteğe bağlı tipler | Birim ve entegrasyon testleri, her değişiklikte CI'da |
| **`turk denetle` ve `turk bicimle`**: eğitmeden katman, veri, ad ve tip denetimi; tek biçim | CI çalışan bütün örnekleri denetler |
| **Katmanlar**: yoğun, evrişim (1D / 2D), gömme, RNN / LSTM / GRU, öz-dikkat, dropout, batch norm | Sonlu fark gradyan testleri; XOR ve MNIST eğitimi |
| **MNIST**: 5.000 örnekle yoğun ağ %93,7, CNN %87 doğrulama doğruluğu | 22 Aralık 2026'da 4 çekirdekli Linux makinede ölçüldü, eğitim 2 ve 6 saniye |
| **ONNX dışa aktarma** | 12 model ONNX Runtime ile karşılaştırılır (`scripts/onnx_dogrula.py`); en büyük fark 3,5 × 10⁻⁷ |
| **GPU** (`gpu` özelliği, wgpu) | Testler yazılımsal Vulkan ile koşar; RX 6600 ölçümleri [docs/performans.md](docs/performans.md) içinde |
| **Tarayıcıda eğitim** (Playground, web Kokpit) | WASM derlemesi CI'da; sayfaların yardımcı kodu JS testleriyle |
| **Masaüstü Kokpit**: Eğitim Stüdyosu, komut asistanı, Vekil | Windows ve Linux'ta testler ve release derlemesi CI'da |

**Bilinen sınırlar**

- Duygu modeli bir gösterimdir. Kalıplarla üretilmiş yorumlarda eğitilip eğitimde görmediği 160 elle
  yazılmış yorumda sınandığında doğruluğu ortalama **%50,3**, yani yazı tura düzeyindedir. Sorun
  veridir; gerçek Türkçe veri işi [#57](https://github.com/SphereXLabs/turk-ml-framework/issues/57)'dedir.
- ALPER ve masaüstü asistanı dil modeli değildir. Biri küçük bir niyet sınıflandırıcısı ve bilgi
  kartları, öteki kural tabanlı bir komut asistanıdır; tanımadıkları isteği uydurarak yanıtlamazlar.
- CUDA yolu gerçek bir NVIDIA kartında henüz doğrulanmadı.

Kütüphanede ayrıca SGD / Adam / AdamW / RMSProp, MSE / MAE / çapraz entropi kayıpları, doğruluk /
kesinlik / duyarlılık / F1 ölçütleri, Türkçe alt-sözcük (BPE) tokenizer, JSON ve ikili model kaydı,
`f32` / `f64` hassasiyet ve paralel CPU vardır.

## 🏗 Mimari Özet

| Katman | Ne işe yarar |
|--------|----------------|
| `turk` crate | Sequential MLP, Dense/Dropout/Embedding/Conv1D, Adam/SGD, JSON + TÜRK ikili biçimi |
| Türkçe DSL (`TurkDil`) | `model_olustur`, `katman_ekle`, `egit`, `tahmin` — `.turk` dosyaları |
| WASM / Playground | Tarayıcıda canlı eğitim ve tahmin (`--features wasm`) |
| ALPER Kokpit | TF-IDF (uni+bigram) → MLP niyet beyni; harici LLM yok |
| `turk_gui` · `crates/turk-sistem` | egui masaüstü panel; Göktürk Kokpit sistem otomasyonu ayrı crate'te (`cargo run -p turk-sistem`). Solda yedi çalışma alanı (Ana sayfa, Eğitim Stüdyosu, Asistan, Sistem, Notlar, Rehber, Ayarlar), `Ctrl+K` komut paleti, açık/koyu tema. İlk açılışta kısa bir tanıtım turu çıkar; tüm komutlar örnekleriyle Rehber ekranında ya da `rehber` komutunda |

Ağır modeller ve kullanıcı önbelleği `~/.turk/` altında tutulur (repoya commit edilmez).

## 📁 Proje Yapısı

| Yol | Açıklama |
|-----|----------|
| `src/` | Kütüphane çekirdeği (`Sequential`, DSL, ALPER, WASM, …) |
| `examples/` | XOR / MNIST / DSL örnekleri (`taslak/`: planlanan sözdizimi) |
| `benches/` | Criterion benchmark’ları |
| `tests/` | Entegrasyon testleri |
| `kokpit/` | ALPER tarayıcı demosu (statik + beyin JS) |
| `playground/` | WASM playground |
| `scripts/` | Windows yardımcı scriptler |
| `docs/` | Ek mimari / sayfa dokümanları |
| `python/` | `turk-py` sarmalayıcı |
| `editors/vscode-turk/` | VS Code sözdizimi renklendirme eklentisi |
| `model_zoo/` | Programa gömülü hazır `.turk` betikleri ve verileri |

## 🚀 Hızlı Başlangıç

### Kurulum

```bash
# Paket olarak: `turk-ml` henüz crates.io ve PyPI'da yayımlanmadı. Aşağıdaki iki
# komut ancak ilk paket yayınından sonra çalışır:
#   pip install turk-ml        # `turk` komut satırı aracı, Rust gerekmez
#   cargo install turk-ml      # aynı araç, kaynaktan derlenir
# Rust kütüphanesi şimdilik Git'ten: Cargo.toml →
#   turk-ml = { git = "https://github.com/SphereXLabs/turk-ml-framework" }  (kodda: use turk::...)

# Kaynak koddan (şu an tek kurulum yolu; hazır ikililer için v0.4.0 sürüm sayfası)
git clone https://github.com/SphereXLabs/turk-ml-framework.git
cd turk-ml-framework
cargo build --release      # target/release/turk (Windows: turk.exe)
cargo test

# Masaüstü Göktürk Kokpit (Rust 1.96+; Linux paketleri INSTALL.md'de)
cargo run --release -p turk-sistem

# Yardımcı scriptler: scripts/  ·  örnek .turk dosyaları: examples/
# Canlı Kokpit: https://spherexlabs.github.io/turk-ml-framework/kokpit/
```

Detaylı kurulum için [INSTALL.md](INSTALL.md).

### Cargo özellikler (`features`)

| Feature | Açıklama |
|---------|----------|
| *(varsayılan)* | `f64` hassasiyet + CSV veri akışı + `parallel` (Rayon ile `cihaz=paralel`) |
| `indir` | *(varsayılan)* `turk veri mnist` için HTTP + gzip (MNIST'i indirip CSV'ye çevirir) |
| `f32` | Tek hassasiyet (`Float = f32`) — daha az bellek, daha hızlı SIMD |
| `gpu` | `cihaz=gpu`: büyük matris çarpımları GPU'da, wgpu ile (Vulkan / DX12 / Metal; AMD, NVIDIA, Intel, Apple). GPU'da f32 hesaplanır, bkz. [docs/performans.md](docs/performans.md) |
| `cuda` | `cihaz=gpu` (NVIDIA): büyük matris çarpımları NVIDIA GPU'da (cuBLAS, çalışma anında yüklenir; derlemek için CUDA gerekmez). Gerçek GPU'da henüz doğrulanmadı, bkz. [docs/performans.md](docs/performans.md) |
| `blas` | **Şu an etkisiz** iskelet bayrak. Gerçek BLAS için kendi `Cargo.toml`'unuzda `ndarray/blas` + `blas-src` bağlayın (bkz. `Cargo.toml` notu). |
| `wasm` | Tarayıcı playground köprüsü (`wasm-bindgen`) |
| `gui` / `cli` / `full` | Arayüz ve yardımcı araç setleri |

```bash
# f32 hassasiyet
cargo build --release --features f32

# WASM playground paketi (disk I/O yok; sentetik xor / kume)
rustup target add wasm32-unknown-unknown
cargo check --target wasm32-unknown-unknown --no-default-features --features wasm
# veya wasm-pack:
# wasm-pack build --target web --out-dir playground/pkg -- --no-default-features --features wasm
```

### Çalışan örnek: XOR (DSL)

Ek veri indirmeden çalışır (`veri_yukle("xor")` yerleşiktir):

```rust
use turk::TurkDil;

fn main() -> turk::Result<()> {
    let mut dil = TurkDil::new();

    dil.calistir("model_olustur()")?;
    dil.calistir("katman_ekle(yogun(2, 8, \"relu\"))")?;
    dil.calistir("katman_ekle(yogun(8, 1, \"sigmoid\"))")?;
    dil.calistir("derle(adam(0.01), ikili_capraz_entropi())")?;
    dil.calistir("veri_yukle(\"xor\")")?;
    dil.calistir("egit(200, 4)")?;

    let tahmin = dil.calistir("tahmin([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])")?;
    println!("XOR tahminleri: {:?}", tahmin);
    Ok(())
}
```

Rust API örneği (XOR + BatchNorm):

```bash
cargo run --example dsl_ornek
```

`.turk` dosyası ile:

```bash
# examples/xor.turk — yerleşik xor verisi
turk calistir examples/xor.turk
```

### .turk Dosyası ile Çalışma

TÜRK dili ile doğrudan `.turk` uzantılı dosyalar yazabilir ve çalıştırabilirsiniz:

```
# model.turk — yerleşik "kume" veri setiyle ikili sınıflandırma
veri_yukle("kume", bolme=0.25)
model_olustur()
katman_ekle(yogun(2, 16, "relu"))
katman_ekle(dropout(0.2))
katman_ekle(yogun(16, 1, "sigmoid"))
derle(adam(0.01), ikili_capraz_entropi())
egit(50, 16)
model_bilgisi()
tahmin([[-1.5, -1.5], [1.5, 1.5]])
```

Bu dosyayı çalıştırmak için:

```bash
turk calistir model.turk   # ya da: turk run model.turk
turk denetle model.turk    # eğitmeden doğrula ve uyarıları göster (turk check; --kati: uyarı da hata)
turk bicimle model.turk    # girinti ve boşlukları düzenle (--denetle: yalnızca denetle)
turk zoo calistir xor      # programla gelen hazır betiği çalıştır (turk zoo list)
turk veri mnist mnist_train.csv 5000   # MNIST'i indirip CSV'ye çevir
```

Veya Rust kodundan:

```rust
use turk::TurkDil;
use std::fs;

fn main() -> turk::Result<()> {
    let mut dil = TurkDil::new();
    
    // Türkçe kodu dosyadan oku
    let kod = fs::read_to_string("model.turk")?;
    
    // Kodu satır satır çalıştır
    for (i, satir) in kod.lines().enumerate() {
        if satir.trim().is_empty() || satir.starts_with("//") {
            continue;
        }
        
        match dil.calistir(satir) {
            Ok(sonuc) => println!("Satır {}: {:?}", i + 1, sonuc),
            Err(e) => {
                eprintln!("Hata (satır {}): {}", i + 1, e);
                break;
            }
        }
    }
    
    Ok(())
}
```

## 📚 Türkçe DSL Sözdizimi

TÜRK dili, yapay zeka modelleri oluşturmak ve eğitmek için doğal Türkçe sözdizimi kullanır:

```
# Yorum satırları # ya da // ile başlar; her satır bir komuttur.

# Veri
veri_yukle("veri.csv", bolme=0.2)        # son sütun etiket; bolme = doğrulama oranı
veri_yukle("xor")                         # yerleşik veri setleri: xor, kume

# Model
model_olustur()
katman_ekle(yogun(girdi, cikti, "relu"))
katman_ekle(dropout(0.3))
katman_ekle(batch_norm(boyut))

# Derleme — optimizer ve isteğe bağlı kayıp
derle(adam)
derle(adam(0.001), ikili_capraz_entropi())
derle(sgd, loss=mse, ogrenme_orani=0.05)

# Eğitim
egit(epoch, batch)
egit(200, 4, sabir=15, min_delta=0.0001)  # erken durdurma

# Çıkarım, değerlendirme ve bilgi
tahmin([[0.0, 1.0], [1.0, 1.0]])
kayip = degerlendir()       # doğrulama (yoksa eğitim) kümesinde MSE
d = dogruluk()              # 0–1 arası doğruluk
model_bilgisi()

# Kaydetme ve yükleme
kaydet("model.json")
yukle("model.json")
```

Değişkenler, koşullar, döngüler ve işlevler de desteklenir:

```
işlev model_kur(gizli, oran) {
    model_olustur()
    katman_ekle(yogun(2, gizli, "relu"))
    katman_ekle(yogun(gizli, 1, "sigmoid"))
    derle(adam(oran), ikili_capraz_entropi())
}

veri_yukle("xor")
her oran için [0.1, 0.01] {
    model_kur(8, oran)
    kayip = egit(150, 4)
    eğer dogruluk() == 1 {
        yazdir("oran", oran, "XOR'u çözdü — kayıp:", yuvarla(kayip, 4))
    }
}
```

Tam liste: [docs/dil_referansi.md](docs/dil_referansi.md) · örnek: [`examples/hiperparametre_taramasi.turk`](examples/hiperparametre_taramasi.turk) · etkileşimli kabuk: `turk repl`. Planlanan blok model sözdizimi (`Model X { ... }`) örnekleri `examples/taslak/` altında.

Bu sözdizimi, makine öğrenimi kavramlarını Türkçe dilinin yapısına uygun şekilde ifade etmek için özel olarak tasarlanmıştır.

## 🧪 Örnekler

### Türkçe Duygu Analizi (LSTM)

```turk
# examples/duygu_analizi.turk
metin_veri_yukle("examples/veri/duygu.csv", sozluk=300, uzunluk=16, bolme=0.2)

model_olustur()
katman_ekle(gommeli(kelime=300, boyut=16, sekans=16))
katman_ekle(lstm(giris=16, gizli=16, sekans=16))
katman_ekle(yogun(16, 1, "sigmoid"))
derle(adam(0.01), ikili_capraz_entropi)
egit(12, 16)

yazdir("Doğrulama doğruluğu:", dogruluk())
tahmin_metin("Kitap hiç de kötü değildi", "Mağazayı hiç beğenmedim")
```

```text
"Kitap hiç de kötü değildi" → olumlu (%95)
"Mağazayı hiç beğenmedim" → olumsuz (%99)
```

Rastgele ayrılan doğrulama kümesinde doğruluk ortalama %87 dolayındadır. Bu sayı yanıltıcı olabilir:
600 yorumun 440'ı kalıplardan üretildiği için aynı kalıplar hem eğitimde hem doğrulamada bulunur.
Modelin görmediği elle yazılmış yorumlarda doğruluk %50,3'tür (10 koşunun ortalaması). Bu örnek
Türkçe metin hattının nasıl çalıştığını gösterir; gerçek yorumları sınıflandırmak için kullanmayın.
Öz-dikkat sürümü: `examples/duygu_dikkat.turk`.

### MNIST Sınıflandırıcı

TÜRK diliyle (`examples/turk_mnist.turk`):

```
# Önce: turk veri mnist mnist_train.csv 5000   (MNIST'i indirip CSV'ye çevirir)
veri_yukle("mnist_train.csv", bolme=0.2)
model_olustur()
katman_ekle(yogun(784, 128, "relu"))
katman_ekle(dropout(0.2))
katman_ekle(yogun(128, 64, "relu"))
katman_ekle(yogun(64, 10, "sigmoid"))
derle(adam(0.001), loss=mse)
egit(5, 32, sabir=2)
kayip = degerlendir()
yazdir("Doğrulama kaybı:", kayip, "doğruluk:", dogruluk())
kaydet("rakam_siniflandirici.json")
```

Rust API sürümü: [`examples/mnist_classifier.rs`](examples/mnist_classifier.rs)
(`cargo run --release --example mnist_classifier`). Daha fazla örnek için `examples/` dizinine bakın.

## 📋 Desteklenen Operasyonlar ve İşlevler

Kaynak: `src/lib.rs` re-export’ları + `KatmanKayit::varsayilan()` / `Activation` / `loss`.

### Katmanlar (`src/layer.rs`, `src/cnn.rs`, `src/rnn.rs`, `src/dikkat.rs`)

| DSL / Rust | Açıklama |
|------------|----------|
| `yogun` / `Dense` | Tam bağlantılı |
| `dropout` / `Dropout` | Dropout |
| `batch_norm` / `BatchNormalization` | Batch norm |
| `gommeli` / `Embedding` | Gömme |
| `evrisim1d` / `Conv1D` | 1D evrişim |
| `rnn` · `lstm` · `gru` / `rnn::Tekrarlayan` | Tekrarlayan katmanlar (BPTT) |
| `dikkat` / `dikkat::OzDikkat` | Tek başlıklı öz-dikkat |
| `conv2d` / `Conv2D` | 2D evrişim |
| `maxpool` / `MaxPool2D` | Maksimum havuzlama |
| `flatten` / `Flatten` | Düzleştirme |

### Aktivasyonlar (`src/aktivasyon.rs`)

`relu`, `leakyrelu`, `sigmoid`, `tanh`, `softmax`, `linear`, `elu`, `selu`, `swish`

### Optimizasyon (`src/optimizer.rs`)

`SGD`, `Adam`, `AdamW`, `RMSProp`

### Kayıp (`src/loss.rs`)

`MSE`, `MAE`, `CrossEntropy`, `BinaryCrossentropy`, `Huber`, `CategoricalCrossEntropy`, `SparseCategoricalCrossentropy`

### Metrikler (`src/metrics.rs`)

`Accuracy`, `Precision`, `Recall`, `F1` (+ regresyon: `MAE`, `MSE`, `RMSE`, `R2`)

### Ön işleme (`src/preprocessing.rs`)

`StandardScaler`, `MinMaxScaler`

## 🛠️ Temel Bileşenler

TÜRK projesi üç ana bileşenden oluşur:

1. **TÜRK Dili**: Yapay sinir ağları tanımlamak için Türkçe tabanlı DSL
2. **TÜRK Kütüphanesi**: Modellerin arka planda çalışmasını sağlayan Rust tabanlı kütüphane
3. **TÜRK Araçları**: Model geliştirme, eğitim ve değerlendirme için yardımcı araçlar

Bu bileşenler birlikte çalışarak, yapay zeka modellerinin Türkçe programlama dili kullanılarak geliştirilmesini sağlar.

## 📊 Performans (yerel `cargo bench`)

Ölçüm: Windows, `cargo bench` (Criterion, sample-size≈10). Ortanca süreler; makinenize göre değişir.

| Benchmark | Süre (ort.) |
|-----------|-------------|
| `dense_forward_64x256` | ~155 µs |
| `sequential_forward_32x64` | ~17.5 µs |
| `optimizer_update/sgd` (128×64) | ~29 µs |
| `optimizer_update/adam` | ~121 µs |
| `optimizer_update/adamw` | ~129 µs |
| `optimizer_update/rmsprop` | ~68 µs |
| XOR MLP 200 epoch (`examples/local_bench`, release) | ~4.8 ms |

```bash
cargo bench --bench layer_benchmarks --bench optimizer_benchmarks
cargo run --release --example local_bench
```

## 🤝 Topluluk ve Katkıda Bulunma

TÜRK projesi, topluluk odaklı gelişmeyi hedefler. Türkçe konuşan geliştiricilerin yapay zeka alanında kendi dillerinde çalışabilmeleri için bir platform oluşturmak istiyoruz.

Katkıda bulunmak için:

1. Bu repo'yu fork edin
2. Yeni bir dal oluşturun (`git checkout -b ozellik/yeni-ozellik`)
3. Değişikliklerinizi commit edin (`git commit -am 'Yeni özellik: X'`)
4. Dalınıza push yapın (`git push origin ozellik/yeni-ozellik`)
5. Pull Request gönderin

### Katkı Alanları

- **Dil Genişletmeleri**: TÜRK dilinin sözdizimini ve özelliklerini geliştirme
- **Model Ekosistemi**: Önceden eğitilmiş modeller ve uygulama örnekleri ekleme
- **Dokümantasyon**: Türkçe kaynak ve öğreticiler oluşturma
- **Eğitim Materyalleri**: Yapay zeka ve makine öğrenimi konularında Türkçe eğitim içerikleri
- **Topluluk Etkinlikleri**: Çalıştaylar, webinarlar ve görüşmeler düzenleme

Daha fazla bilgi için [CONTRIBUTING.md](CONTRIBUTING.md) dosyasına bakın.

## 🎓 Eğitim ve Öğrenme

TÜRK projesinin önemli bir hedefi, yapay zeka ve makine öğrenimi kavramlarını Türkçe öğretmektir. Bugün hazır olanlar:

- **[Dört ders](docs/egitim/README.md)**: ilk model, betik dili, veri ve doğrulama, Türkçe metin. Her dersin çalışan bir betiği var.
- **[Playground](https://spherexlabs.github.io/turk-ml-framework/playground/)**: kurulum yapmadan tarayıcıda deneyin.
- **[Dil başvurusu](docs/dil_referansi.md)**: bütün komutlar, tipler ve hata iletileri.
- **[İyi ilk görevler](docs/iyi_ilk_gorevler.md)**: katkıya başlamak isteyenler için.

## 📄 Lisans

Bu proje MIT Lisansı altında lisanslanmıştır - detaylar için [LICENSE](LICENSE) dosyasına bakın.

## 📧 İletişim

- **GitHub:** [SphereXLabs/turk-ml-framework](https://github.com/SphereXLabs/turk-ml-framework)
- **E-posta:** turkdilmodeli@gmail.com
- **Katkı:** [CONTRIBUTING.md](CONTRIBUTING.md)

## 🌐 İlgili Projeler

- [TensorFlow](https://www.tensorflow.org/)
- [PyTorch](https://pytorch.org/)
- [scikit-learn](https://scikit-learn.org/)
- [Rust-BLAS](https://github.com/blas-lapack-rs/blas)
- [Türkçe NLP Projeleri](https://github.com/topics/turkish-nlp)

---

Türkiye'de ❤️ ile geliştirilmiştir
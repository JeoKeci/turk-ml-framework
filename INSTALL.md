# TÜRK kurulum rehberi

Kurmadan denemek için: [WASM Playground](https://spherexlabs.github.io/turk-ml-framework/playground/).

## Hangi yol?

| Yol | Durum |
|-----|-------|
| `pip install turk-ml` | En kolayı. Python 3.8+ yeter, Rust gerekmez (Windows, Linux, macOS) |
| `cargo install --locked turk-ml` | Aynı `turk` komutu, makinenizde derlenir |
| [Hazır ikililer](https://github.com/SphereXLabs/turk-ml-framework/releases/latest) | Windows ve Linux (x64) |
| Kaynaktan derleme | GPU özellikleri, masaüstü Kokpit ve geliştirme için. Aşağıda anlatılıyor |

## Kaynaktan derleme gereksinimleri

- **Git**
- **Rust** ([rustup.rs](https://rustup.rs/)). Eski bir kurulumu `rustup update stable` ile güncelleyin.

  | Ne derliyorsunuz | En düşük Rust |
  |------------------|---------------|
  | `turk` komutu ve kütüphane | 1.85 |
  | `gpu` özelliğiyle | 1.90 |
  | Masaüstü Kokpit (`turk-sistem`, `turk_gui`) | 1.96 |

- **Bağlayıcı (linker)**
  - Windows: [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/), «C++ ile masaüstü geliştirme» iş yükü
  - macOS: `xcode-select --install`
  - Debian / Ubuntu: `sudo apt install build-essential`

OpenSSL gerekmez.

## `turk` komutunu kurma

```bash
git clone https://github.com/SphereXLabs/turk-ml-framework.git
cd turk-ml-framework
cargo install --locked --path crates/turk-cli
turk --surum
turk calistir examples/xor.turk
```

`cargo install`, komutu `~/.cargo/bin` altına koyar; rustup bu klasörü PATH'e ekler.
Kurmadan yalnız derlemek için `cargo build --release` yeterlidir: çıktı
`target/release/turk` (Windows'ta `target\release\turk.exe`) dosyasıdır.

`xor.turk` sonunda dört satırlık bir tahmin tablosu görürsünüz: `[0, 1]` ve `[1, 0]` için 1'e,
öteki ikisi için 0'a yakın değerler. Sonraki adım: [Ders 1](docs/egitim/01_ilk_model.md).

## Masaüstü Göktürk Kokpit

```bash
cargo run --release -p turk-sistem
```

Linux'ta önce şu paketler gerekir (Debian / Ubuntu adları):

```bash
sudo apt install pkg-config libgtk-3-dev libxdo-dev libasound2-dev libxkbcommon-x11-0
```

CI, Kokpit'i Windows ve Linux'ta sınar. macOS işi ayrı koşar ve sonucu garanti değildir.
Sesli komut isteğe bağlıdır; Windows'ta `scripts\whisper-kur.ps1` Whisper'ı kurar.

## GPU ve derleme seçenekleri

```bash
# Taşınabilir GPU (Vulkan / DX12 / Metal: AMD, NVIDIA, Intel, Apple)
cargo install --locked --path crates/turk-cli --features "gpu f32"
turk cihaz        # hesaplama cihazlarını listeler
turk cihaz olc    # hız ve doğruluk ölçer
```

Varsayılan derleme bütün CPU çekirdeklerini kullanabilir (`cihaz=paralel`). Öteki özellikler
README'deki [özellik tablosunda](README.md#cargo-özellikler-features), ölçümler
[docs/performans.md](docs/performans.md) içindedir.

## Ortam değişkenleri

| Değişken | Etkisi |
|----------|--------|
| `TURK_ZOO_DIR` | Model Zoo kaynak klasörü (varsayılan: programa gömülü dosyalar) |
| `TURK_MNIST_KAYNAK` | `turk veri mnist` için başka bir ayna ya da yerel klasör |
| `TURK_CALISMA_KOKU` | Kokpit'in dosya araçlarının yazabildiği çalışma klasörü |

TÜRK'ün yapılandırma dosyası yoktur. Kullanıcı verileri `~/.turk/` altında durur.

## Sorun giderme

| Belirti | Çözüm |
|---------|-------|
| `package … requires rustc 1.xx or newer` | `rustup update stable` |
| Windows: `linker 'link.exe' not found` | Visual Studio Build Tools'u «C++ ile masaüstü geliştirme» ile kurun, terminali yeniden açın |
| Linux: `cc: command not found` ya da `linker 'cc' not found` | `sudo apt install build-essential` |
| Kokpit derlenirken `gtk`, `xdo` ya da `alsa` bulunamıyor | Yukarıdaki Linux paketlerini kurun |
| `turk` komutu bulunamıyor | Terminali yeniden açın; `~/.cargo/bin` PATH'te olmalı |
| Betik eğitimden önce hata veriyor | `turk denetle dosya.turk` satır numarasıyla nedenini gösterir |

`Cargo.lock` dosyasını silmeyin; sınanmış bağımlılık sürümleri oradadır.

## Python'dan kullanma

[`python/`](python/README.md) klasöründeki küçük paket, derlenmiş `turk` komutunu Python'dan
çağırır. Yerel geliştirme içindir, PyPI'da yoktur.

---

Çözemediğiniz bir sorun için: [GitHub Issues](https://github.com/SphereXLabs/turk-ml-framework/issues).

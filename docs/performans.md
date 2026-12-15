# Performans

Bu dosyadaki eski yüzdelik iyileşme rakamları ("%10–60") hiçbir benchmark ile
ölçülmemişti; kaldırıldı. Performans iddiaları yalnızca ölçümle yapılır.

Ölçmek için:

```bash
cargo bench --bench optimizer_benchmarks
cargo bench --bench layer_benchmarks
cargo bench --bench model_benchmarks
cargo bench --bench tensor_benchmarks
```

Ölçülmüş sonuçlar `CHANGELOG.md` içinde, ilgili değişikliğin yanında verilir
(ör. durumsuz optimizer adımı: Adam 40.7 → 28.1 µs, 128×64).

## Cihazlar

| `cihaz=` | Ne yapar | Sonuç |
|----------|----------|-------|
| `cpu` | Tek iş parçacığı; matris çarpımı `matrixmultiply` ile (çalışma anında AVX/FMA seçen SIMD çekirdekleri) | Referans |
| `paralel` | Matris çarpımının satır blokları Rayon ile bütün çekirdeklere dağıtılır | `cpu` ile **bit bit aynı** (`tests/cihaz_esdegerligi.rs`) |
| `gpu` | Yalnızca GPU'lu derlemede ve gerçek GPU'da: büyük matris çarpımları GPU'da. `--features gpu` (wgpu: Vulkan / DX12 / Metal; AMD, NVIDIA, Intel, Apple) ya da `--features cuda` (NVIDIA cuBLAS) | wgpu f32 hesaplar: CPU'dan ~1e-6 göreli fark |

Neler bu cihazlardan yararlanır: Dense, Conv1D, Conv2D (im2col ile tek matris
çarpımı) ve öz-dikkat izdüşümleri. RNN/LSTM/GRU adımları, aktivasyonlar,
kayıplar ve optimizer güncellemeleri tek iş parçacığında CPU'da çalışır.

Kendi makinenizde ölçmek ve doğrulamak için:

```bash
turk cihaz olc 1024      # her cihazda matris çarpımı süresi ve CPU'dan fark
```

### GPU (wgpu: AMD, NVIDIA, Intel, Apple)

```bash
cargo install --path crates/turk-cli --features gpu    # ya da --features "gpu f32"
turk cihaz                                            # gpu satırı ✓ ve kartın adı
turk cihaz olc 2048                                   # GPU / CPU hız ve doğruluk
cargo test --features gpu --test cihaz_esdegerligi -- --include-ignored
cargo bench --features gpu --bench hesap_benchmarks
```

Test komutu üç şeyi doğrular: matris çarpımı CPU ile aynı (göreli 1e-4 içinde),
MLP / CNN / öz-dikkat eğitimi GPU'dan geçerek CPU ile aynı kayıp eğrisini veriyor
(göreli 1e-4) ve 2048³ çarpımda GPU CPU'dan hızlı.

WGSL'de f64 olmadığından GPU f32 hesaplar. Varsayılan `f64` derlemede veri f32'ye
çevrilir ve bunu bir kez uyarıyla söyler; tam f32 için `--features "gpu f32"`.

Yazılımsal sürücüler (Mesa llvmpipe/lavapipe gibi CPU'da çalışan Vulkan) gerçek
GPU sayılmaz ve reddedilir. Yalnızca test için `TURK_YAZILIM_GPU=1` ile kabul
edilir; cihaz adı o zaman "Yazılımsal GPU (test)" olur. CI, wgpu yolunu
(WGSL çekirdeği dahil) her PR'da bu yazılımsal sürücüyle çalıştırır.

Arka uç `WGPU_BACKEND` ortam değişkeniyle seçilebilir (`vulkan`, `dx12`, `metal`).
Seçilen arka uç `turk cihaz` çıktısında kartın adının yanında yazar. Arka uçlar
veriyi GPU'ya farklı bellek türleri üzerinden yükler. Örneğin Vulkan'da yükleme
tamponu ekran kartının kendi belleğinde olabilir; o zaman CPU'nun bu belleğe
yazması yavaştır.

Windows'ta DX12 arka ucu WGSL'i varsayılan olarak eski FXC derleyicisiyle derler.
`--features "gpu dxc"` DXC'yi programa gömer (derlemede önceden derlenmiş DXC
indirilir; yalnızca x86_64 Windows MSVC, Visual Studio 2022 17.11+ gerekir. ARM64
Windows ve GNU hedeflerinde DX12 FXC ile çalışmaya devam eder). Gömülü DXC,
Visual Studio'nun ATL kütüphanesine bağlanır: bağlama `LNK1104: atls.lib`
hatasıyla durursa Visual Studio Installer → Değiştir → Tek tek bileşenler'den
"C++ ATL for latest v143 build tools (x86 & x64)" kurulur.

DLL ile DXC (derleme özelliği gerekmez): [DirectXShaderCompiler
sürümlerinden](https://github.com/microsoft/DirectXShaderCompiler/releases)
`dxcompiler.dll` ve `dxil.dll` (v1.8.2502 ya da yenisi) `turk.exe`'nin yanına
konur ve `WGPU_DX12_COMPILER=dxc` ile çalıştırılır.

`turk cihaz olc` son GPU çarpımını iki saatle döker. "Son GPU çarpımı" satırı
CPU saatidir: hazırlık (eşleme + yazma), hesap (GPU işinin tamamı ve bekleme),
geri okuma. Kart zaman damgası destekliyorsa "GPU saati" satırı aynı işi GPU'nun
kendi saatiyle böler: yükleme kopyası, çekirdek (ve çekirdeğin GFLOPS'u), sonuç
kopyası. İki satır arasındaki fark, sürücünün işi başlatma ve bekleme maliyetidir.

RX 6600 (Windows, f32, 2048³) ölçümleri:

| Yuva / arka uç | Toplam | Yükleme kopyası | Çekirdek | Sonuç kopyası |
|---|---|---|---|---|
| PCIe x2 2.0, DX12 + DXC | 74.9 ms | 41.4 ms (0.8 GB/s) | — ¹ | 19.3 ms (0.8 GB/s) |
| PCIe x8 3.0, Vulkan | 30.0 ms | 0.4 ms ² | 14.4 ms (1191 GFLOPS) | 2.7 ms (6.0 GB/s) |
| PCIe x8 3.0, DX12 + FXC | 30.0 ms | 5.2 ms (6.5 GB/s) | 12.4 ms (1387 GFLOPS) | 2.5 ms (6.7 GB/s) |
| PCIe x8 3.0, DX12 + DXC | 28.7 ms | 5.2 ms (6.5 GB/s) | 11.3 ms (1518 GFLOPS) | 2.5 ms (6.7 GB/s) |

¹ Yavaş bağlantıda kopya ile çekirdek arasındaki zaman damgası sınırı güvenilir
değildi (3.7 ms gösterdi); toplamlar tutarlıdır.
² Vulkan'da yükleme tamponu ekran kartı belleğindedir: PCIe'yi geçen kısım CPU
"yazma" süresinde görünür (8.0 ms, Resizable BAR kapalı); GPU içindeki kopya 0.4 ms.

**Windows varsayılanı:** wgpu'nun kendi seçimi (Vulkan) korunur. Varsayılan
derlemede Vulkan (30.0 ms) ve DX12 + FXC (30.0 ms) eşit; DX12 + DXC %4 daha hızlı
(28.7 ms) ama `dxc` özelliği ve Visual Studio ATL gerektirir. En iyi sonuç için:
`--features "gpu dxc"` ve `WGPU_BACKEND=dx12`.

Kart önce anakartın chipset yuvasındaydı ve "x2 2.0" çalışıyordu: her yönde
0.8 GB/s. İşlemciye bağlı yuvaya taşınınca kopyalar 8 kat hızlandı ve GPU tek
çekirdekli CPU'dan 15.5 kat, 8 iş parçacıklı CPU'dan 4 kat hızlı oldu.
`turk cihaz olc` kopya hızı 2 GB/s'nin altına düşerse bunu uyarıyla söyler.

#### Kalıcı GPU tensörleriyle çıkarım

`cihaz=gpu` modelde `predict` / `evaluate` (ve doğrulama kaybı), modelin bütün
katmanları GPU'da çalışabiliyorsa veriyi katmanlar arasında GPU'da tutar:

- Girdi bir kez yüklenir, katmanlar tek komut kodlayıcısına dizilir, tek
  gönderimle çalışır ve yalnızca son çıktı okunur.
- Dense katmanında `x·W + b` ve aktivasyon tek çekirdektedir (ara sonuç belleğe
  yazılmaz). Bütün aktivasyonlar desteklenir; Softmax satır başına ayrı bir
  geçiştir. GELU'daki erf, Abramowitz & Stegun 7.1.26 yaklaşımıdır (hata < 1.5e-7).
- Ağırlıklar GPU'da kalır. Her çağrıda ağırlıkların değişip değişmediği içerik
  parmak iziyle denetlenir; `weights` alanı doğrudan değiştirilse bile bayat
  kopya kullanılmaz. Bu denetim CPU'da ağırlıkları bir kez okur (25 M parametre,
  f64, 4 çekirdek: ~20 ms). Eğitim GPU'ya taşınınca (0.6.3) ağırlıkların asıl
  kopyası GPU'da olacağından bu denetim kalkacak.
- GPU tamponları boyut sınıfına göre bir havuzda yeniden kullanılır.
- Dropout çıkarımda birim dönüşümdür. Desteklenmeyen bir katman (ör.
  BatchNormalization, Conv2D, LSTM) varsa model bir kez uyarır ve katman katman
  çalışır (matris çarpımları yine GPU'da).
- Bu yol, iş (`örnek × Σ girdi × çıktı`) GPU eşiğinin altındaysa kullanılmaz.

Ölçüm: `turk cihaz cikarim [örnek]` (varsayılan 256) 1024→4096→4096→1024→10
bir MLP'nin (~25 M parametre) `predict` süresini CPU, paralel CPU, katman katman
GPU ve kalıcı tensörlü GPU'da karşılaştırır ve ağırlık denetiminin süresini ayrıca
yazar.

RX 6600 (Windows, Vulkan, `--features "gpu f32"`, 256 örnek, PCIe x8 3.0,
arka planda başka uygulama yokken):

| Cihaz | Ortanca | Örnek/sn | CPU'ya göre | Fark |
|---|---|---|---|---|
| cpu | 367.3 ms | 697 | 1× | — |
| paralel (8 iş parçacığı) | 187.1 ms | 1368 | 2.0× | 0 |
| gpu, katman katman | 71.9 ms | 3558 | 5.1× | 9e-8 |
| gpu, kalıcı tensör | 20.7 ms | 12371 | 17.8× | 9e-8 |

Kalıcı tensörler katman katman GPU yolundan 3.5 kat hızlı. 20.7 ms'nin 5.2 ms'si
CPU'daki ağırlık denetimidir (parmak izi). İlk çağrı 116 ms sürer (25 M ağırlığın
ilk yüklemesi). Açık bir oyunla alınan ilk ölçümde CPU ve katman katman yol çok
daha yavaştı (518 ms ve 134 ms), kalıcı yol ise 16.4 ms'de kaldı: veri GPU'da
kaldığı için bu yol CPU'daki yükten en az etkilenen yoldur. Kısa GPU çağrıları
saat hızına duyarlı olduğundan ölçüm en az 1 s sürdürülür.

#### GPU'da eğitim

`cihaz=gpu` modelde `fit`, modelin bütün katmanları Dense, Conv1D, Conv2D,
MaxPool2D, Flatten ya da Dropout ise, kayıp
MSE, ikili ya da kategorik çapraz entropiyse ve optimizer SGD (momentum, Nesterov,
azalma dahil), Adam ya da AdamW ise bir epoch'u bütünüyle GPU'da çalıştırır:

- Epoch başında eğitim verisi, ağırlıklar ve optimizer durumu (momentum, Adam
  momentleri, adım sayaçları) GPU'ya yüklenir.
- Her batch GPU'da karıştırılmış sırayla toplanır; ileri geçiş, kayıp, geri
  yayılım, gradyan normu, gradyan kırpma ve optimizer adımı GPU'da yapılır. CPU
  hiçbir batch'i beklemez: batch kayıpları ve gradyan normları GPU'da bir diziye
  yazılır, epoch sonunda bir kez okunur.
- Epoch sonunda ağırlıklar ve optimizer durumu CPU'ya indirilir. Böylece
  doğrulama, checkpoint, erken durdurma, öğrenme oranı planı ve kayıt eskisi gibi
  çalışır; eğitime sonradan devam eden bir `fit` optimizer durumunu kaldığı
  yerden alır.
- Evrişim, CPU yolu gibi im2col ile yapılır: yamalar GPU'da toplanır,
  evrişim (örnek · konum, yama) × (yama, çıkış kanalı) bir çarpım olur. Yama
  gradyanları girdiye ters bir indeks tablosuyla, yarışsız ve CPU ile aynı
  sırada toplanır. Ağırlık gradyanının toplama ekseni (örnek · konum) uzun
  olduğu için parçalara bölünür (split-K) ve parçalar ayrıca toplanır.
- MaxPool2D en büyüğü CPU ile aynı kuralla seçer (penceredeki ilk en büyük);
  geri yayılımda indeks saklanmaz, pencere yeniden taranır.
- Karıştırma ve Dropout maskeleri CPU yoluyla aynı üreteçten, aynı sırayla
  alınır: aynı tohumla GPU ve CPU eğitimi aynı batch'leri ve maskeleri görür.
- Iraksama (kayıp ya da gradyan normu sonsuz) CPU yoluyla aynı hatayı verir; o
  epoch'un ağırlıkları modele yazılmaz.
- Desteklenmeyen bir katman, kayıp ya da optimizer varsa model bir kez uyarır ve
  katman katman eğitir (matris çarpımları yine GPU'da).
- `turk::hesap::gpu::gpu_egitim_ayarla(false)` bu yolu kapatır (ölçüm için).

Doğruluk (`tests/gpu_egitim.rs`, lavapipe, f64 ve f32): 6 optimizer ayarı, 3
kayıp, bütün aktivasyonlar, gradyan kırpma, dondurulmuş katman, iki ayrı
`fit` ile devam, Conv2D + MaxPool2D (kenarı havuza girmeyen) + Flatten +
Dropout'lu bir CNN ve adımlı Conv1D (dondurulmuş evrişim dahil); kayıp eğrisi CPU ile göreli 1e-4, ağırlıklar 1e-3 içinde. 50
epoch'luk eğitimde kayıp eğrisi f64 derlemede göreli 2e-6 içinde kaldı.

Adam'da ε çok küçükken (1e-8) gradyanı sıfıra çok yakın ağırlıkların adımı
m/√v oranının işaretine bağlıdır. Bu ağırlıklarda f32 ile f64 gradyanları
arasındaki en küçük fark farklı yönde ±lr'lik adımlara dönüşebilir; ağırlıklar
bu yüzden binde birkaç ayrışabilir, kayıp eğrisi etkilenmez.

Ölçüm: `turk cihaz egitim [örnek]` (varsayılan 8192) 784→512→512→10 bir MLP'nin
(~670 K parametre, Adam, kategorik çapraz entropi, batch 128) bir epoch'unu CPU,
paralel CPU, katman katman GPU ve bütünüyle GPU'da ölçer. `turk cihaz egitim cnn
[örnek]` (varsayılan 2048) aynı ölçümü 28×28×1 girdili bir CNN'de yapar: Conv2D
16 (3×3) → MaxPool 2 → Conv2D 32 (3×3) → MaxPool 2 → Flatten → Dense 10. Başlangıç ağırlıkları,
veri, karıştırma ve Dropout tohumludur: kayıp sütunu çalıştırmadan çalıştırmaya
aynıdır.

RX 6600 (Windows, Vulkan, `--features "gpu f32"`, 8192 örnek, 8 iş parçacıklı
CPU), iki ayrı çalıştırma:

| Yol                  | Ortanca epoch (1. / 2.) | Örnek/sn (2.) | Kayıp farkı (2.) |
|----------------------|-------------------------|---------------|------------------|
| cpu                  | 1401.5 / 1364.9 ms      | 6002          | 0                |
| paralel              | 937.4 / 858.7 ms        | 9540          | 0                |
| gpu (katman katman)  | 1143.9 / 1038.2 ms      | 7890          | 6.4e-8           |
| gpu (bütünüyle GPU)  | 92.6 / 82.0 ms          | 99855         | 1.1e-4           |

Bütünüyle GPU yolu paralel CPU'dan 10.1× / 10.5×, katman katman GPU yolundan
12.4× / 12.7× hızlıdır. Katman katman yol her batch'te veriyi taşıyıp CPU'yu
beklediği için paralel CPU'yu geçemez; 0.6.3'ün kazancı bu beklemelerin
kalkmasıdır. Kayıp farkı f32 hesabından gelir ve 1e-3 ölçütünün içindedir.
Bütünüyle GPU yolunun ilk epoch'u ilk çalıştırmada 1030 ms, ikincisinde 97 ms
sürdü: fark gölgelendirici derlemesidir ve sürücü bunu önbelleğe alır.

### GPU (CUDA, NVIDIA)

```bash
cargo install --path crates/turk-cli --features cuda   # CUDA kurulmadan derlenir
cargo test --features cuda --test cihaz_esdegerligi -- --include-ignored
```

Çalışma anında NVIDIA sürücüsü ve CUDA 12 cuBLAS kütüphanesi gerekir. İki özellik
birlikte derlenirse önce CUDA denenir. CUDA yolu henüz gerçek bir GPU'da
çalıştırılmadı.

GPU yoksa `cihaz=gpu` sebebini yazan bir hata verir; sessizce CPU'ya düşmez.
Kaydedilmiş bir `gpu` modeli GPU'suz makinede uyarıyla `paralel` cihazda açılır.

Bilinen sınırlar (bu sürüm):

- Ağırlıklar GPU'da kalıcı tutulmaz: her büyük çarpımda veri GPU'ya kopyalanıp
  geri alınır. Bu yüzden `m·k·n < 2²¹` olan çarpımlar CPU'da (paralel) yapılır
  (`hesap::GPU_ESIGI`, `hesap::gpu_esigini_ayarla` ile değişir). Küçük modellerde
  GPU hızlandırmaz. GPU tamponları (yükleme tamponu dahil) çağrılar arasında yeniden
  kullanılır; böylece her çarpımda yeni GPU belleği ayrılmaz.
- GPU tampon sınırını aşan tek bir çarpım (wgpu) CPU'da yapılır.
- RNN adımları, aktivasyonlar, kayıplar ve optimizer CPU'dadır.

## Ölçümler (Aşama 2)

4 vCPU'lu Linux bulut makinesi, f64, `cargo bench --bench hesap_benchmarks`
(ortanca). Paylaşımlı makinede ölçümler koşudan koşuya ±%20 oynar.

| Ölçüm | Önce | Sonra |
|-------|------|-------|
| Matris çarpımı 1024³, `cpu` | — | 49.7 ms |
| Matris çarpımı 1024³, `paralel` | 49.7 ms (paralel değildi) | 15.3 ms (3.2 kat) |
| Matris çarpımı 256³, `paralel` | — | 0.35 ms (`cpu` 0.74 ms) |
| Dense ileri+geri 128×784→256 | 5.64 ms | 3.82 ms |
| Conv2D ileri+geri 32×28×28×1, 16 filtre 3×3 | 30.7 ms | 3.4 ms (9 kat) |
| Conv1D ileri+geri 32×100×8, 32 filtre k=5 | 6.82 ms | 1.49 ms (4.6 kat) |
| MLP 784→512→256→10, 1 epoch 2048 örnek, `cpu` | 282 ms | 214 ms |
| Aynısı, `paralel` | 300 ms | 178 ms |

"Önce" sütununda `cihaz=paralel`'in `cpu`'dan yavaş olduğu görülüyor: eski
kodda paralel mod yalnızca Rayon iş parçacığı havuzunu kuruyordu, matris
çarpımı yine tek iş parçacığındaydı.

Bir değişikliği ölçmek için criterion taban çizgisi kullanın:

```bash
git stash; cargo bench --bench hesap_benchmarks -- --save-baseline once
git stash pop; cargo bench --bench hesap_benchmarks -- --baseline once
```

## Bellek

`turk::utils::bellek_kullanimi()` sürecin yerleşik bellek kullanımını (RSS, bayt) verir;
Linux'ta `/proc/self/statm` okunur, diğer sistemlerde `None` döner.

`tests/bellek.rs` uzun akışlı eğitimde sızıntı arar: 32→64→4 ağ (Adam, dropout, gradyan
kırpma) 3 epoch ısındıktan sonra 20 epoch daha (2000 batch) eğitilir ve RSS artışının
2 MiB altında kalması beklenir. Ölçülen artış 0.05 MiB; batch başına bilerek eklenen 2 KiB'lık
sızıntıyı ise test yakalar (4.4 MiB artış).

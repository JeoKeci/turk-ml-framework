# TÜRK ML Framework — Mimari

Bu belge kodun bugünkü haritasıdır: hangi parça nerede, ne yapar, neye bağlıdır. Kararların
gerekçeleri burada değil, [ADR'lerde](docs/adr/README.md) durur. Belge kodla çeliştiğinde kod
doğrudur; belge düzeltilir.

## Depo yapısı

Depo üç crate'lik bir Cargo çalışma alanıdır (`Cargo.toml` `[workspace]`):

| Crate | Konum | Rol |
|-------|-------|-----|
| `turk-ml` (kütüphane adı `turk`) | kök, `src/` | Dil, yorumlayıcı, sinir ağı çekirdeği, CPU/GPU hesap, CLI (`turk`) ve eski egui paneli (`turk_gui`) |
| `turk-sistem` | `crates/turk-sistem/` | Göktürk Kokpit masaüstü uygulaması: Eğitim Stüdyosu, asistan, sistem otomasyonu, ses. Yayınlanmaz |
| `turk-cli` | `crates/turk-cli/` | PyPI wheel'i için yalnızca `turk` ikilisini derleyen ince paket; kaynağı kökteki `src/main.rs` |

`cargo build` / `cargo test` varsayılan olarak yalnızca kök crate'i derler
(`default-members = ["."]`); Kokpit için `cargo run -p turk-sistem`.

Kod dışı klasörler: `kokpit/` ve `playground/` (tarayıcı sayfaları, WASM köprüsünü kullanır),
`python/` (`turk` ikilisini saran Python paketi), `editors/vscode-turk/` (sözdizimi
renklendirme), `model_zoo/` (hazır model betikleri ve `manifest.json`), `examples/`, `tests/`,
`benches/`, `scripts/`.

## Genel akış

```
 .turk dosyası / turk run · check · repl / Kokpit Stüdyosu / WASM
                         │
                         ▼
  betik: sozcuk (lexer) → ayristirici (parser) → AST
                         │
          ┌──────────────┼───────────────────────┐
          ▼              ▼                       ▼
     cozumle         tipdenetim           yorumlayıcı (betik/mod.rs)
  (ad/argüman)    (tip çıkarımı)          Deger: sayı, liste, Model, Veri, yapı …
                                                 │  model komutları ve yöntemleri
                                                 ▼
                                   TurkDil (dil.rs) ── Argumanlar (arguman.rs)
                                                 │
                                                 ▼
                     Sequential (model.rs) + KatmanKayit + Optimizer + Loss
                                                 │
                                                 ▼
                       hesap.rs: cpu │ paralel (Rayon) │ gpu (wgpu / CUDA)
```

## Dil ve yorumlayıcı (`src/betik/`)

`.turk` dosyaları satır satır değil, bütün olarak ayrıştırılır
([ADR 0005](docs/adr/0005-dil-mimarisi.md)).

| Dosya | Görev |
|-------|-------|
| `sozcuk.rs` | Lexer: kaynağı satır ve sütun bilgisi taşıyan sözcüklere böler |
| `ayristirici.rs` | Elle yazılmış özyinelemeli iniş parser'ı, tek AST üretir. İlk hatada durmaz, bir ayrıştırmada en çok 10 hata (`AZAMI_HATA`) toplar; derin özyinelemeye karşı derinlik sınırı vardır |
| `mod.rs` | AST üzerinde çalışan (tree-walking) yorumlayıcı: değişkenler, koşul, döngü, işlev, `dene / yakala`, `kullan`, `yapı` tanımları (`YapiTanimi`) ve örnekleri (`YapiNesnesi`). Değer türü `Deger`, oturum `Oturum` |
| `nesne.rs` | Model, katman tarifi, veri ve optimizer değerleri (`ModelNesnesi`, `KatmanTarifi`, `VeriNesnesi`, `OptimizerTarifi`) |
| `modul.rs` | Standart kütüphane modülleri: `kullan matematik`, `metin`, `dosya`, `zaman` |
| `cozumle.rs` | Çalıştırmadan anlamsal denetim (`turk denetle` / `turk check`): tanımsız ad, argüman sayısı, bilinmeyen anahtar argüman, yapı alanları; çalışmayacak dallarda ve `kullan` ile alınan dosyalarda da |
| `tip.rs`, `tipdenetim.rs` | İsteğe bağlı tipler (`Sayı`, `Metin`, `Liste[T]`, `Sözlük[K, V]`, `Model`, yapı adları …) ve çalıştırmadan tip çıkarımı/denetimi ([ADR 0008](docs/adr/0008-kademeli-tipleme.md)) |

### Değer modeli

`Deger` şu türleri taşır: `Sayi` (f64), `Metin`, `Mantiksal`, `Liste`, `Sozluk` (ekleme
sırasını korur), `Demet`, `Model`, `Katman`, `Veri`, `Optimizer`, `Modul`, `Yapi`, `Yok`.
Model, katman, veri ve optimizer da sıradan değerdir: değişkende tutulur, işleve verilir,
aynı betikte birden çok model yan yana eğitilebilir.

```turk
veri = veri_yukle("examples/veri/yorumlar.csv", bolme=0.2)
model = Model(Katman.Giris(100), Katman.Yogun(64, aktivasyon="relu"), Katman.Yogun(2, aktivasyon="softmax"))
model.derle(Adam(0.001), kayip="capraz_entropi")
gecmis = model.egit(veri, epoch=50)
```

### Yorumlayıcı ile model çekirdeği arasındaki köprü

Yorumlayıcı model işini kendisi yapmaz. Eski biçimli komutlar (`model_olustur()`,
`katman_ekle(...)`, `derle(...)`, `egit(...)`) ve `Model` değerlerinin yöntemleri aynı yoldan
`TurkDil`'e (`src/dil.rs`) gider: bir yöntem çağrısı süresince o `Model` değerinin
`Sequential`'ı `TurkDil`'in etkin modeli yapılır. Bu yüzden iki biçim aynı tohumla aynı sonucu
verir (`tests/dil_degerleri.rs`).

Argümanlar betikte değer olarak hesaplanır ve `src/arguman.rs`'deki `Argumanlar` yapısıyla
`TurkDil::argumanli_komut`'a ve `KatmanKayit`'a metne çevrilmeden geçer. Metin olarak gelen
eski biçimli komutlar (`TurkDil::calistir("egit(10, 4)")`) tek bir yerde çevrilir:
`src/dsl_parser.rs` komutu ayrıştırır, `Argumanlar::metinden` argümanları kurar. Eski
biçimlerin takvimi: [ADR 0006](docs/adr/0006-model-sozdizimi-ve-eski-bicimler.md).

Dil referansı: [docs/dil_referansi.md](docs/dil_referansi.md).

## Model çekirdeği

| Bileşen | Konum | Rol |
|---------|-------|-----|
| `Float` | `src/dtype.rs` | Varsayılan `f64`; `--features f32` ile `f32` |
| `Sequential` | `src/model.rs` | Katman zinciri, `fit` / `predict`, doğrulama, erken durdurma, checkpoint, epoch callback, global norm gradyan kırpma, modelin cihazı |
| `Layer` | `src/layer.rs` | Katman trait'i; `Dense`, `Dropout`, `BatchNormalization`, `Embedding`, `PReLU` |
| Evrişim | `src/cnn.rs` | `Conv1D`, `Conv2D`, `MaxPool2D`, `Flatten` |
| Tekrarlayan | `src/rnn.rs` | `Tekrarlayan` (`HucreTuru`: basit RNN, LSTM, GRU); `dizi_dondur` ile üst üste konabilir |
| Öz-dikkat | `src/dikkat.rs` | `OzDikkat`: ölçekli nokta çarpımı dikkati, sinüs/kosinüs konum kodlaması, çok başlık (`baslik=H`, boyut başlıklara bölünür, ayrı `Wo` yok) ve dolgu maskesi (`maske=evet`) |
| `KatmanKayit` | `src/katman_kayit.rs` | Katman fabrikası: DSL adı → katman ve JSON → katman. Kayıtlı katmanlar: Dense, Dropout, BatchNormalization, Conv2D, MaxPool2D, Flatten, Embedding, Conv1D, SimpleRNN, LSTM, GRU, SelfAttention, PReLU |
| Optimizer | `src/optimizer.rs` | `SGD` (momentum, Nesterov), `Adam`, `AdamW`, `RMSProp`, `Nadam`, `AdaGrad`; durumları `OptimizerKaydi` ile kaydedilir |
| Kayıp | `src/loss.rs` | `MSE`, `MAE`, `Huber`, ikili / kategorik / seyrek kategorik çapraz entropi, `KLDivergence`, `Hinge`, `FocalLoss` |
| Öğrenme oranı planı | `src/zamanlayici.rs` | Isınma, adım ve kosinüs azalması (`OgrenmePlani`); durumu model dosyasına yazılır, eğitime devam edilince kaldığı yerden sürer |
| Diğer | `aktivasyon.rs`, `initializers.rs`, `metrics.rs`, `preprocessing.rs`, `rastgele.rs` | Aktivasyonlar, ağırlık başlatıcılar, metrikler, ölçekleyiciler, paylaşılan tohumlu rastgele üreteç |

### Veri ve metin

| Konum | Rol |
|-------|-----|
| `src/veri/csv_akisi.rs` | Belleğe tamamen yüklemeden CSV okuma (`CsvVeriAkisi`, `CsvEpochOkuyucu`) |
| `src/veri/mnist.rs` | `turk veri mnist`: MNIST'i indirip CSV'ye çevirme (`indir` özelliği) |
| `src/metin.rs` | Türkçe küçük harfe çevirme, sözcüklere ayırma ve alt-sözcük (BPE) tokenizer (`AltSozcukTokenizer`) |
| `src/dil_modeli.rs` | Metin üreten model: "önceki birimler → sonraki birim" örnekleri (`ornekler`) ve sıcaklıkla birim seçimi (`sonraki_birim`) |
| `src/model_zoo.rs` | `model_zoo/manifest.json`'daki hazır modeller (`turk zoo liste / bilgi / indir / calistir`) |

### Kaydetme ve dışa aktarma

| Biçim | Konum | Not |
|-------|-------|-----|
| JSON | `src/model.rs` | `kaydet` / `yukle`; f64 ağırlıklar bit bit aynı geri okunur |
| TÜRK ikili | `src/ikili.rs` | `TURKIKL\0` imzası + sürüm; gövde eski `bincode` 1.x düzeniyle aynı olduğu için imzasız eski `.bin` dosyaları da okunur |
| Standart ONNX | `src/onnx_proto.rs` | Dosya adı `.onnx` ile bitiyorsa. Protobuf, IR 8, opset 13, elle yazılmış kodlayıcı. Dense (bütün aktivasyonlar), BatchNorm, PReLU; Dropout ve Flatten çıkarımda yazılmaz. Diğer katmanlar açık hata verir |
| ONNX JSON | `src/onnx.rs` | Dosya adı `.onnx.json` ise. Dense `Gemm` olarak, diğer bütün katmanlar `TurkCustom` düğümü olarak yazılır; TÜRK'e birebir geri yüklenir ama ONNX Runtime'da çalışmaz |

`import_onnx` iki biçimi de içerikten tanır. ONNX modülleri ve Model Zoo WASM derlemesinde yoktur.

## Hesaplama cihazları

Her `Sequential` bir `Cihaz` taşır (`src/cihaz.rs`): `Cpu`, `Paralel`, `Gpu`. `Sequential`
ileri ve geri yayılım boyunca iş parçacığının etkin cihazını modelin cihazına ayarlar;
katmanlar matris çarpımını `ndarray::dot` yerine `hesap::carp` ile yapar.

| Cihaz | Uygulama | Not |
|-------|----------|-----|
| `cpu` | `src/hesap.rs`, `matrixmultiply` SIMD çekirdekleri | Tek iş parçacığı |
| `paralel` | Aynı çekirdek, satır blokları Rayon ile dağıtılır | Sonuç `cpu` ile bit bit aynı; küçük çarpımlar (`PARALEL_ESIGI`) tek iş parçacığında kalır |
| `gpu` (wgpu) | `src/hesap_wgpu.rs` + `src/*.wgsl` | `--features gpu`. Vulkan / DX12 / Metal; GPU'da f32 hesaplanır. Küçük çarpımlar (`GPU_ESIGI`) CPU'da kalır |
| `gpu` (CUDA) | `src/hesap.rs` içindeki `cuda` modülü | `--features cuda`, NVIDIA cuBLAS (`cudarc`, dinamik yükleme). İkisi birden derlenmişse önce CUDA denenir |

wgpu yolunun yalnızca çarpımdan fazlasını yapan iki parçası vardır:

- **Kalıcı tensörlü çıkarım** (`src/hesap_gpu.rs`, `hesap::gpu`): `GpuOturum` girdiyi bir kez
  yükler, bütün katmanları tek komut kodlayıcısında çalıştırır, yalnızca son çıktıyı okur.
  Ağırlıklar `GpuTensor` olarak GPU'da kalır.
- **GPU'da eğitim** (`src/hesap_gpu_egitim.rs`, `hesap::gpu::egitim`): bir epoch'un bütün
  batch'leri GPU'da çalışır (ileri geçiş, kayıp, geri yayılım, gradyan normu, optimizer adımı).
  Desteklenenler: Dense, Conv1D, Conv2D, MaxPool2D, Flatten, Dropout; MSE, ikili ve kategorik
  çapraz entropi; SGD, Adam, AdamW. Desteklenmeyen bir katman, kayıp ya da optimizer varsa
  `Sequential::gpu_epoch` `None` döner ve eğitim katman katman yola düşer. Epoch sonunda
  ağırlıklar CPU'ya indirildiği için checkpoint, erken durdurma ve doğrulama değişmeden çalışır.
  Dropout maskeleri CPU üretecinden aynı sırayla alınır.

Yazılımsal sürücüler (lavapipe, WARP) gerçek GPU sayılmaz; yalnızca testte
`TURK_YAZILIM_GPU=1` ile kabul edilir. CPU/GPU eşdeğerlik testleri: `tests/cihaz_esdegerligi.rs`,
`tests/gpu_cikarim.rs`, `tests/gpu_egitim.rs`. Ayrıntı: [ADR 0010](docs/adr/0010-gpu-arka-uclari.md),
ölçümler: [docs/performans.md](docs/performans.md).

## Giriş noktaları

| Giriş | Konum | Ne yapar |
|-------|-------|----------|
| `turk` CLI | `src/main.rs` | `run` / `calistir`, `check` / `denetle`, `repl`, `export`, `cihaz` (`olc`, `cikarim`, `egitim`), `veri mnist`, `zoo` |
| WASM | `src/wasm.rs` (`wasm` özelliği) | `TurkWasmRunner`: disk erişimi olmadan betik çalıştırma, eğitim ve tahmin; `playground/` ve `kokpit/` sayfaları kullanır |
| `turk_gui` | `src/bin/turk_gui.rs` (`gui` özelliği) | Eski egui paneli: `TurkDil` ile eğitim ve ALPER |
| Göktürk Kokpit | `crates/turk-sistem/src/main.rs` | Masaüstü uygulaması (aşağıda) |
| Python | `python/`, `crates/turk-cli/` | `turk` ikilisini alt süreç olarak saran paket; wheel maturin ile `turk-cli`'dan derlenir |

### ALPER

`src/alper.rs` (yalnızca masaüstü): Türkçe metin → TF-IDF (unigram + bigram) → `Sequential`
MLP → niyet ve güven. Ağırlıklar `~/.turk/alper_brain.bin`'de önbelleğe alınır. Tarayıcıdaki
Kokpit sayfası kendi JavaScript niyet verisini (`kokpit/alper_beyin.js`,
`kokpit/bilgi_bankasi.json`) kullanır. Harici bir dil modeli çağrılmaz.

## Göktürk Kokpit (`crates/turk-sistem/`)

Çekirdeği ağır ve Windows'a özgü bağımlılıklardan (sysinfo, tokio, reqwest, cpal, windows-sys)
ayırmak için ayrı crate'tir. `turk`'e `gui` özelliğiyle bağımlıdır; `src/kokpit_ui.rs` dosyası
`#[path]` ile bu crate'e katılır.

| Konum | Rol |
|-------|-----|
| `main.rs` | Uygulama durumu ve arka plan işleri (eğitim, asistan, ses, Vekil) |
| `ekranlar.rs` | Üst çubuk, sol gezinme, yedi çalışma alanı, asistan paneli, komut paleti, onay pencereleri, tanıtım turu |
| `arayuz/` | Çizimden bağımsız, birim testli parçalar: çalışma alanları (`alan`), tasarım dili ve temalar (`tasarim`), kalıcı ayarlar (`ayarlar`, `~/.turk/sistem/ayarlar.json`), komut paleti (`palet`), Stüdyo mantığı (`studyo`) |
| `studyo.rs`, `studyo_ekrani.rs` | Eğitim Stüdyosu: betik editörü, denetim, çalıştırma. Betik ayrı bir işçi süreçte (`--studyo-isci`), betiğin dizininde çalışır |
| `rehber.rs` | Rehber içeriği; testler her aracın bir kartı olduğunu denetler |
| `asistan/` | `AsistanBeyni` (araç seçimi ve onay kararı), kural tabanlı beyin (`KuralTabanliBeyin`), semantik hafıza (`hafiza.rs`), çok adımlı araç zinciri (`otonom_zincir_planlayici.rs`) |
| `otomasyon/` | Araçlar ve sistem işleri (aşağıda) |
| `ses/` | Mikrofon kaydı (`kulak.rs`, cpal) ve yerel Whisper ile konuşmadan metne (`fisilda.rs`, whisper.cpp CLI) |

### Otomasyon araçları

`otomasyon/araclar.rs` 12 aracı `AracKomut` olarak tanımlar ve `arac_calistir` ile
çalıştırır. `AracKomut::onay_gerekir` aracın onay isteyip istemediğini söyler (dosya listeleme,
sistem durumu, not arama ve web araması onaysız; terminal, derleme, dosya yazma/oluşturma, kod
yazma, otonom derleme ve proje refaktörü onaylı). Onay kararını `AsistanBeyni` verir;
`arac_calistir` onay gerektiren araçların buraya onaydan sonra geldiğini varsayar.

| Dosya | Rol |
|-------|-----|
| `guvenlik.rs` | Yazma yollarının izinli çalışma kökleri altında olması, üzerine yazmadan önce yedek, komut zaman aşımı, denetim kaydı |
| `sistem.rs` | Dosya, süreç ve sistem metrikleri; terminal komutu ve `cargo` çalıştırma |
| `kod_ustasi.rs` | Proje dosyası okuma, yazma ve kod enjeksiyonu (`kod_yaz_uygula`) |
| `refaktor.rs` | Çok dosyalı refaktör (`proje_refaktor_yurut`): kaynak dosyayı değiştirir, bağımlı dosyaları sembol ve modül yolu metin aramasıyla bulur, derleme zincirini çalıştırır |
| `derleyici.rs` | `cargo check` JSON çıktısını okuma ve derleme döngüsü |
| `vekil.rs` | Vekil: arka planda sistem izleme ve süreç sonlandırma önerileri |
| `notlar.rs`, `web.rs`, `win_cpu.rs` | Not arşivi taraması, hava durumu ve web sorgusu, Windows CPU ölçümü |

Bu bölüm davranışı anlatır; güvenlik sınırının nasıl olması gerektiği
[SECURITY.md](SECURITY.md) ve [ADR 0004](docs/adr/0004-onay-politikasi.md) konusudur.

## Özellik bayrakları (kök crate)

| Özellik | Etki |
|---------|------|
| `csv` (varsayılan) | CSV okuma ve `turk` CLI ikilisi |
| `parallel` (varsayılan) | `cihaz=paralel` (Rayon; WASM'da yok) |
| `indir` (varsayılan) | `turk veri mnist` için HTTP + gzip |
| `f32` | `Float = f32` |
| `gpu` | wgpu arka ucu, `cihaz=gpu` |
| `cuda` | NVIDIA cuBLAS arka ucu, `cihaz=gpu` |
| `dxc` | `gpu` + Windows DX12'de WGSL'i DXC ile derleme (x86_64 MSVC) |
| `wasm` | `wasm-bindgen` köprüsü |
| `gui` | egui paneli (`turk_gui`); `turk-sistem` de bunu açar |
| `full`, `cli` | CLI/GUI ortak yardımcıları (chrono) |
| `blas` | Şu an etkisiz; `Cargo.toml`'daki yoruma bakın |

WASM derlemesi `--no-default-features` ile yapılır; `onnx`, `model_zoo`, `alper` ve disk
erişen yollar orada derlenmez.

Kurulum: [INSTALL.md](INSTALL.md) · API: [GitHub Pages](https://spherexlabs.github.io/turk-ml-framework/turk/) ·
Mühendislik süreci: [docs/muhendislik/](docs/muhendislik/README.md)

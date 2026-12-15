//! Kalıcı GPU tensörleri ve tek gönderimde çıkarım (wgpu).
//!
//! [`crate::hesap::carp`] her çarpımda veriyi GPU'ya kopyalayıp sonucu geri
//! okur. Bir modelin bütün katmanları GPU'da çalışabiliyorsa bu gidiş dönüş
//! gereksizdir: [`GpuOturum`] girdiyi bir kez yükler, katmanları tek bir komut
//! kodlayıcısına sıralar, tek `submit` ile çalıştırır ve yalnızca son çıktıyı
//! okur. Ağırlıklar [`GpuTensor`] olarak GPU belleğinde kalır (Dense katmanı
//! bunları içerik parmak iziyle önbelleğe alır).
//!
//! GPU tamponları boyut sınıfına (2'nin kuvveti) göre bir havuzda tutulur;
//! düşürülen tensörün tamponu havuza döner ve sonraki ayırmada yeniden
//! kullanılır (wgpu'nun her yeni tamponu sıfırlama maliyeti olmaz).
//!
//! Hesap f32'dir (bkz. [`crate::hesap`]); `Float = f64` derlemesinde veri
//! yüklenirken f32'ye, okunurken geri f64'e çevrilir.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use super::wgpu_arka::{baglam, Baglam};
use crate::aktivasyon::Activation;
use crate::dtype::Float;
use crate::error::{Result, TurkError};

fn hata(e: impl std::fmt::Display) -> TurkError {
    TurkError::RuntimeError(format!("GPU hatası: {e}"))
}

fn bg() -> Result<&'static Baglam> {
    baglam().map_err(|e| TurkError::RuntimeError(format!("GPU kullanılamıyor: {e}")))
}

// ---------------------------------------------------------------------------
// Tampon havuzu
// ---------------------------------------------------------------------------

/// Bir boyut sınıfında havuzda bekletilecek en fazla tampon.
const SINIF_BASINA_EN_FAZLA: usize = 8;

/// Tensör tamponları: depolama + iki yönde kopya.
const TENSOR_KULLANIMI: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

/// Boyut sınıfına göre boşta bekleyen GPU tamponları.
#[derive(Default)]
struct TamponHavuzu {
    bos: HashMap<u64, Vec<wgpu::Buffer>>,
}

static HAVUZ: Mutex<Option<TamponHavuzu>> = Mutex::new(None);

/// `bayt` için kullanılacak boyut sınıfı (en az 256 bayt, 2'nin kuvveti).
fn sinif(bayt: u64) -> u64 {
    bayt.max(256).next_power_of_two()
}

fn havuzdan_al(bg: &Baglam, bayt: u64) -> Result<wgpu::Buffer> {
    if bayt > bg.en_buyuk_tampon {
        return Err(hata(format!(
            "{} MB'lık tensör GPU tampon sınırını ({} MB) aşıyor",
            bayt >> 20,
            bg.en_buyuk_tampon >> 20
        )));
    }
    let s = sinif(bayt);
    if let Some(t) = HAVUZ
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(TamponHavuzu::default)
        .bos
        .get_mut(&s)
        .and_then(Vec::pop)
    {
        return Ok(t);
    }
    // Sınıf boyutu cihaz sınırını aşıyorsa tam boyut ayrılır (havuza yine
    // aynı sınıfla döner; sınıftaki her tampon en az `bayt` kadardır).
    let boyut = if s <= bg.en_buyuk_tampon { s } else { bayt };
    Ok(bg.cihaz.create_buffer(&wgpu::BufferDescriptor {
        label: Some("turk_tensor"),
        size: boyut,
        usage: TENSOR_KULLANIMI,
        mapped_at_creation: false,
    }))
}

/// Havuzdaki toplam boş tampon sayısı (test ve tanı için).
pub fn havuzdaki_tampon_sayisi() -> usize {
    HAVUZ
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |h| h.bos.values().map(Vec::len).sum())
}

/// Havuzdaki boş tamponları serbest bırakır.
pub fn havuzu_bosalt() {
    if let Some(h) = HAVUZ.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        h.bos.clear();
    }
}

struct HavuzTamponu {
    tampon: Option<wgpu::Buffer>,
    sinif: u64,
}

impl Drop for HavuzTamponu {
    fn drop(&mut self) {
        let Some(t) = self.tampon.take() else { return };
        let mut kilit = HAVUZ.lock().unwrap_or_else(|e| e.into_inner());
        let liste = kilit
            .get_or_insert_with(TamponHavuzu::default)
            .bos
            .entry(self.sinif)
            .or_default();
        if liste.len() < SINIF_BASINA_EN_FAZLA {
            liste.push(t);
        }
    }
}

// ---------------------------------------------------------------------------
// GpuTensor
// ---------------------------------------------------------------------------

/// GPU belleğinde duran, satır öncelikli `satir × sutun` f32 matris.
///
/// Kopyalamak ucuzdur (aynı GPU tamponunu paylaşır). Son kopya düşünce tampon
/// havuza döner.
#[derive(Clone)]
pub struct GpuTensor {
    tampon: Arc<HavuzTamponu>,
    satir: usize,
    sutun: usize,
}

impl std::fmt::Debug for GpuTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuTensor({}x{})", self.satir, self.sutun)
    }
}

impl GpuTensor {
    /// Havuzdan ilk değeri belirsiz bir tensör ayırır.
    fn ayir(bg: &Baglam, satir: usize, sutun: usize) -> Result<Self> {
        let bayt = Self::bayt_hesapla(satir, sutun)?;
        let tampon = havuzdan_al(bg, bayt)?;
        Ok(Self {
            tampon: Arc::new(HavuzTamponu {
                tampon: Some(tampon),
                sinif: sinif(bayt),
            }),
            satir,
            sutun,
        })
    }

    fn bayt_hesapla(satir: usize, sutun: usize) -> Result<u64> {
        satir
            .checked_mul(sutun)
            .and_then(|n| n.checked_mul(4))
            .map(|b| b as u64)
            .ok_or_else(|| hata("tensör boyutu taşıyor"))
    }

    /// Matrisi f32'ye çevirip GPU'ya yükler.
    pub fn yukle(x: &ArrayView2<Float>) -> Result<Self> {
        let bg = bg()?;
        let (satir, sutun) = x.dim();
        let t = Self::ayir(bg, satir.max(1), sutun.max(1))?;
        let t = Self { satir, sutun, ..t };
        if satir * sutun > 0 {
            let x = x.as_standard_layout();
            let dilim = x.as_slice().ok_or_else(|| hata("matris bitişik değil"))?;
            #[allow(clippy::unnecessary_cast)] // f32 derlemesinde dönüşüm etkisiz
            let veri: Vec<f32> = dilim.par_iter().map(|&v| v as f32).collect();
            // SAFETY: f32 dizisi hizalı ve doldurma içermez.
            let bayt =
                unsafe { std::slice::from_raw_parts(veri.as_ptr().cast::<u8>(), veri.len() * 4) };
            bg.kuyruk.write_buffer(t.buf(), 0, bayt);
        }
        Ok(t)
    }

    /// Satır sayısı.
    pub fn satir(&self) -> usize {
        self.satir
    }

    /// Sütun sayısı.
    pub fn sutun(&self) -> usize {
        self.sutun
    }

    fn bayt(&self) -> u64 {
        (self.satir * self.sutun * 4) as u64
    }

    fn buf(&self) -> &wgpu::Buffer {
        self.tampon
            .tampon
            .as_ref()
            .expect("tampon yalnızca düşerken alınır")
    }

    fn bagla(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: self.buf(),
            offset: 0,
            size: std::num::NonZeroU64::new(self.bayt().max(4)),
        })
    }

    /// Tensörü (tek başına bir gönderimle) CPU'ya okur.
    pub fn oku(&self) -> Result<Array2<Float>> {
        GpuOturum::yeni()?.oku(self)
    }
}

// ---------------------------------------------------------------------------
// Çekirdekler
// ---------------------------------------------------------------------------

struct Hatlar {
    yogun: wgpu::ComputePipeline,
    yogun_duzen: wgpu::BindGroupLayout,
    softmax: wgpu::ComputePipeline,
    softmax_duzen: wgpu::BindGroupLayout,
}

static HATLAR: OnceLock<Hatlar> = OnceLock::new();

/// Bağlama türü. Tek tip (uniform) bağlamalar dinamik kaydırmalıdır: eğitim
/// bütün adımların ayarlarını tek tampona yazar ve kaydırmayla seçer.
#[derive(Clone, Copy)]
enum Bag {
    Oku,
    Yaz,
    Tek,
}

fn duzen(bg: &Baglam, ad: &str, girisler: &[(u32, Bag)]) -> wgpu::BindGroupLayout {
    let girisler: Vec<_> = girisler
        .iter()
        .map(|&(baglama, tur)| wgpu::BindGroupLayoutEntry {
            binding: baglama,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match tur {
                    Bag::Oku => wgpu::BufferBindingType::Storage { read_only: true },
                    Bag::Yaz => wgpu::BufferBindingType::Storage { read_only: false },
                    Bag::Tek => wgpu::BufferBindingType::Uniform,
                },
                has_dynamic_offset: matches!(tur, Bag::Tek),
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    bg.cihaz
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(ad),
            entries: &girisler,
        })
}

fn hat(
    bg: &Baglam,
    modul: &wgpu::ShaderModule,
    duzen: &wgpu::BindGroupLayout,
    giris: &str,
) -> wgpu::ComputePipeline {
    let hat_duzeni = bg
        .cihaz
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(giris),
            bind_group_layouts: &[Some(duzen)],
            immediate_size: 0,
        });
    bg.cihaz
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(giris),
            layout: Some(&hat_duzeni),
            module: modul,
            entry_point: Some(giris),
            compilation_options: Default::default(),
            cache: None,
        })
}

fn modul(bg: &Baglam, ad: &str, kaynak: &'static str) -> wgpu::ShaderModule {
    bg.cihaz.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(ad),
        source: wgpu::ShaderSource::Wgsl(kaynak.into()),
    })
}

/// Kullanılmayan bağlamalar için 4 baytlık yer tutucu tamponlar (okunan ve
/// yazılan bağlamalar ayrı tampon ister: aynı tampon bir geçişte hem salt
/// okunur hem yazılır bağlanamaz).
struct Bos {
    oku: wgpu::Buffer,
    yaz: [wgpu::Buffer; 3],
}

static BOS: OnceLock<Bos> = OnceLock::new();

fn bos(bg: &Baglam) -> &'static Bos {
    BOS.get_or_init(|| {
        let t = |ad| {
            bg.cihaz.create_buffer(&wgpu::BufferDescriptor {
                label: Some(ad),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        Bos {
            oku: t("turk_bos_oku"),
            yaz: [t("turk_bos_yaz0"), t("turk_bos_yaz1"), t("turk_bos_yaz2")],
        }
    })
}

/// Tek tip ayar bağlaması: tampondaki ilk `bayt` (dinamik kaydırma ayrıca
/// verilir).
fn ayar_baglamasi(t: &wgpu::Buffer, bayt: u64) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: t,
        offset: 0,
        size: std::num::NonZeroU64::new(bayt),
    })
}

fn hatlar(bg: &Baglam) -> &'static Hatlar {
    HATLAR.get_or_init(|| {
        let modul = modul(
            bg,
            "turk_katman",
            concat!(
                include_str!("hesap_aktivasyon.wgsl"),
                include_str!("hesap_katman.wgsl")
            ),
        );
        let yogun_duzen = duzen(
            bg,
            "turk_yogun",
            &[
                (0, Bag::Oku),
                (1, Bag::Oku),
                (2, Bag::Yaz),
                (3, Bag::Tek),
                (4, Bag::Oku),
                (5, Bag::Yaz),
            ],
        );
        let softmax_duzen = duzen(bg, "turk_softmax", &[(2, Bag::Yaz), (3, Bag::Tek)]);
        Hatlar {
            yogun: hat(bg, &modul, &yogun_duzen, "yogun"),
            softmax: hat(bg, &modul, &softmax_duzen, "softmax_satir"),
            yogun_duzen,
            softmax_duzen,
        }
    })
}

/// WGSL `Ayar` yapısı (32 bayt).
fn ayar_baytlari(m: u32, n: u32, k: u32, akt: u32, alfa: f32) -> [u8; 32] {
    let mut b = [0u8; 32];
    for (i, v) in [m, n, k, akt, alfa.to_bits()].into_iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    b
}

/// Aktivasyonun çekirdekteki kodu ve parametresi. Softmax satır boyunca
/// çalıştığı için ayrı bir geçiştir (çekirdekte doğrusal, `true`).
#[allow(clippy::unnecessary_cast)] // f32 derlemesinde dönüşüm etkisiz
fn aktivasyon_kodu(akt: Activation) -> (u32, f32, bool) {
    match akt {
        Activation::Linear => (0, 0.0, false),
        Activation::Relu => (1, 0.0, false),
        Activation::LeakyRelu(a) => (2, a as f32, false),
        Activation::Sigmoid => (3, 0.0, false),
        Activation::Tanh => (4, 0.0, false),
        Activation::Elu(a) => (5, a as f32, false),
        Activation::Selu => (6, 0.0, false),
        Activation::Swish => (7, 0.0, false),
        Activation::Gelu => (8, 0.0, false),
        Activation::Mish => (9, 0.0, false),
        Activation::Softmax => (0, 0.0, true),
    }
}

fn u32_boyut(x: usize) -> Result<u32> {
    u32::try_from(x).map_err(|_| hata("matris GPU için çok büyük"))
}

// ---------------------------------------------------------------------------
// GpuOturum
// ---------------------------------------------------------------------------

/// Bir dizi GPU işlemini tek komut kodlayıcısında toplar; [`GpuOturum::oku`]
/// hepsini tek gönderimle çalıştırıp sonucu döndürür.
///
/// Oturumda kullanılan her tensör gönderim bitene kadar oturumca tutulur:
/// böylece arada düşürülen bir tensörün tamponu havuzdan başka bir işleme
/// verilip komutlar çalışmadan üzerine yazılamaz.
pub struct GpuOturum {
    bg: &'static Baglam,
    kodlayici: wgpu::CommandEncoder,
    tutulan: Vec<GpuTensor>,
}

impl GpuOturum {
    /// Yeni oturum (GPU yoksa hata).
    pub fn yeni() -> Result<Self> {
        let bg = bg()?;
        let kodlayici = bg
            .cihaz
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("turk_oturum"),
            });
        Ok(Self {
            bg,
            kodlayici,
            tutulan: Vec::new(),
        })
    }

    fn tut(&mut self, t: &GpuTensor) {
        self.tutulan.push(t.clone());
    }

    /// `aktivasyon(x · w + b)`; `b` 1×n. Matris çarpımı, bias ve aktivasyon
    /// tek çekirdekte; Softmax için ardından satır başına bir geçiş daha.
    pub fn yogun(
        &mut self,
        x: &GpuTensor,
        w: &GpuTensor,
        b: &GpuTensor,
        akt: Activation,
    ) -> Result<GpuTensor> {
        let (m, k, n) = (x.satir, x.sutun, w.sutun);
        if w.satir != k || b.satir != 1 || b.sutun != n {
            return Err(TurkError::shape_mismatch(&format!(
                "GPU yoğun katman: x {}x{}, w {}x{}, b {}x{}",
                x.satir, x.sutun, w.satir, w.sutun, b.satir, b.sutun
            )));
        }
        let y = GpuTensor::ayir(self.bg, m.max(1), n.max(1))?;
        let y = GpuTensor {
            satir: m,
            sutun: n,
            ..y
        };
        if m == 0 || n == 0 {
            return Ok(y);
        }
        let (kod, alfa, softmax) = aktivasyon_kodu(akt);
        let (mu, nu, ku) = (u32_boyut(m)?, u32_boyut(n)?, u32_boyut(k)?);
        let hat = hatlar(self.bg);
        let ayar = self
            .bg
            .cihaz
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("turk_ayar"),
                contents: &ayar_baytlari(mu, nu, ku, kod, alfa),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        // k = 0 ise X ve W boştur; bağlama için 4 baytlık yer tutucu yeter
        // (çekirdek döngüsü hiç çalışmaz).
        let grup = self.bg.cihaz.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("turk_yogun"),
            layout: &hat.yogun_duzen,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x.bagla(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w.bagla(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y.bagla(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ayar.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b.bagla(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: bos(self.bg).yaz[0].as_entire_binding(),
                },
            ],
        });
        {
            let mut gecis = self
                .kodlayici
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("yogun"),
                    timestamp_writes: None,
                });
            gecis.set_pipeline(&hat.yogun);
            gecis.set_bind_group(0, &grup, &[0]);
            gecis.dispatch_workgroups(nu.div_ceil(64), mu.div_ceil(64), 1);
        }
        if softmax {
            let grup = self.bg.cihaz.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("turk_softmax"),
                layout: &hat.softmax_duzen,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: y.bagla(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: ayar.as_entire_binding(),
                    },
                ],
            });
            let mut gecis = self
                .kodlayici
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("softmax"),
                    timestamp_writes: None,
                });
            gecis.set_pipeline(&hat.softmax);
            gecis.set_bind_group(0, &grup, &[0]);
            // Satırlar (x, y) ızgarasına dağıtılır: tek boyut 65535 ile sınırlı.
            gecis.dispatch_workgroups(mu.min(65535), mu.div_ceil(65535), 1);
        }
        self.tut(x);
        self.tut(w);
        self.tut(b);
        self.tut(&y);
        Ok(y)
    }

    /// Kuyruktaki işlemleri tek gönderimle çalıştırır ve `t`'yi CPU'ya okur.
    // f32 derlemesinde Float::from(f32) etkisizdir
    #[allow(clippy::useless_conversion)]
    pub fn oku(mut self, t: &GpuTensor) -> Result<Array2<Float>> {
        let bayt = t.bayt();
        if bayt == 0 {
            self.bg.kuyruk.submit(Some(self.kodlayici.finish()));
            return Ok(Array2::zeros((t.satir, t.sutun)));
        }
        let okuma = self.bg.cihaz.create_buffer(&wgpu::BufferDescriptor {
            label: Some("turk_oturum_okuma"),
            size: bayt,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.kodlayici
            .copy_buffer_to_buffer(t.buf(), 0, &okuma, 0, bayt);
        self.tut(t);
        self.bg.kuyruk.submit(Some(self.kodlayici.finish()));
        let (gonder, al) = std::sync::mpsc::channel();
        okuma.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = gonder.send(r);
        });
        self.bg
            .cihaz
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(hata)?;
        al.recv().map_err(hata)?.map_err(hata)?;
        let veri: Vec<Float> = {
            let gorunum = okuma.get_mapped_range(..).map_err(hata)?;
            let (parcalar, _) = gorunum.as_chunks::<4>();
            parcalar
                .par_iter()
                .with_min_len(1 << 14)
                .map(|b| Float::from(f32::from_le_bytes(*b)))
                .collect()
        };
        okuma.unmap();
        // Gönderim tamamlandı: tutulan tensörler artık havuza dönebilir.
        drop(self.tutulan);
        Array2::from_shape_vec((t.satir, t.sutun), veri).map_err(hata)
    }
}

/// GPU'da eğitim motoru (iç kullanım; `Sequential::fit` kullanır).
#[doc(hidden)]
#[path = "hesap_gpu_egitim.rs"]
pub mod egitim;

/// Tek bir GPU tamponunun alabileceği en büyük bayt (GPU yoksa 0).
pub fn en_buyuk_tampon() -> u64 {
    bg().map_or(0, |b| b.en_buyuk_tampon)
}

static EGITIM_KAPALI: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// GPU'da eğitim yolunu açar/kapatır (varsayılan: açık). Kapalıyken `fit`
/// katman katman çalışır, yalnızca matris çarpımları GPU'da yapılır (0.6.2
/// davranışı). Ölçüm ve sorun ayıklama içindir.
pub fn gpu_egitim_ayarla(acik: bool) {
    EGITIM_KAPALI.store(!acik, std::sync::atomic::Ordering::Relaxed);
}

/// GPU'da eğitim yolu açık mı?
pub fn gpu_egitim_acik() -> bool {
    !EGITIM_KAPALI.load(std::sync::atomic::Ordering::Relaxed)
}

static KALICI_KAPALI: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Kalıcı GPU çıkarım yolunu açar/kapatır (varsayılan: açık). Kapalıyken
/// `predict` katman katman çalışır, yalnızca matris çarpımları GPU'da yapılır
/// (0.6.1 davranışı). Ölçüm ve sorun ayıklama içindir.
pub fn kalici_cikarim_ayarla(acik: bool) {
    KALICI_KAPALI.store(!acik, std::sync::atomic::Ordering::Relaxed);
}

/// Kalıcı GPU çıkarım yolu açık mı?
pub fn kalici_cikarim_acik() -> bool {
    !KALICI_KAPALI.load(std::sync::atomic::Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// Ağırlık önbelleği
// ---------------------------------------------------------------------------

/// Ağırlık ve bias değerlerinin içerik parmak izi. `weights` alanı herkese
/// açık olduğu ve yerinde değiştirilebildiği için (ör. gradyan denetimi)
/// sürüm sayacı yetmez; içerik paralel olarak özetlenir. Bayt sırası ve
/// konumu da özete girer.
pub(crate) fn parmak_izi(diziler: &[&ArrayView2<Float>]) -> u64 {
    const PARCA: usize = 1 << 14;
    fn karistir(mut h: u64) -> u64 {
        // splitmix64 sonlandırıcısı
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    }
    let mut toplam = 0u64;
    for (d, dizi) in diziler.iter().enumerate() {
        let (r, c) = dizi.dim();
        toplam = toplam.wrapping_add(karistir(((d as u64) << 48) ^ ((r as u64) << 24) ^ c as u64));
        let x = dizi.as_standard_layout();
        let Some(dilim) = x.as_slice() else { continue };
        toplam = toplam.wrapping_add(
            dilim
                .par_chunks(PARCA)
                .enumerate()
                .map(|(i, p)| {
                    let mut h = karistir(((d as u64) << 40) ^ (i as u64 + 1));
                    for v in p {
                        #[allow(clippy::unnecessary_cast)]
                        let bit = v.to_bits() as u64;
                        h = (h ^ bit)
                            .wrapping_mul(0x0000_0100_0000_01b3)
                            .rotate_left(23);
                    }
                    karistir(h)
                })
                .reduce(|| 0, u64::wrapping_add),
        );
    }
    toplam
}

/// Dense katmanının GPU'daki ağırlıkları ve yüklendikleri andaki parmak izi.
#[derive(Clone, Debug)]
pub(crate) struct GpuAgirliklari {
    pub iz: u64,
    pub w: GpuTensor,
    pub b: GpuTensor,
}

/// Parmak izi değişmediyse önbellektekini, değiştiyse yeni yüklenmiş
/// ağırlıkları döndürür (önbelleği de günceller).
pub(crate) fn agirliklari_hazirla(
    onbellek: &mut Option<GpuAgirliklari>,
    w: &ArrayView2<Float>,
    b: &ArrayView2<Float>,
) -> Result<GpuAgirliklari> {
    let iz = parmak_izi(&[&w.view(), &b.view()]);
    if let Some(o) = onbellek.as_ref().filter(|o| o.iz == iz) {
        return Ok(o.clone());
    }
    let yeni = GpuAgirliklari {
        iz,
        w: GpuTensor::yukle(w)?,
        b: GpuTensor::yukle(b)?,
    };
    *onbellek = Some(yeni.clone());
    YUKLEME_SAYACI.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(yeni)
}

static YUKLEME_SAYACI: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Süreç başından beri GPU'ya yüklenen katman ağırlığı sayısı (önbellek
/// isabetlerini test etmek için).
pub fn agirlik_yukleme_sayisi() -> usize {
    YUKLEME_SAYACI.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod testler {
    use super::*;
    use ndarray::array;

    #[test]
    fn parmak_izi_icerige_ve_konuma_duyarli() {
        let a = array![[1.0 as Float, 2.0], [3.0, 4.0]];
        let mut b = a.clone();
        assert_eq!(parmak_izi(&[&a.view()]), parmak_izi(&[&b.view()]));
        b[[1, 1]] += 1e-6;
        assert_ne!(parmak_izi(&[&a.view()]), parmak_izi(&[&b.view()]));
        // Aynı değerler, farklı şekil
        let c = a.clone().into_shape((1, 4)).unwrap();
        assert_ne!(parmak_izi(&[&a.view()]), parmak_izi(&[&c.view()]));
        // Yer değiştiren değerler
        let d = array![[2.0 as Float, 1.0], [3.0, 4.0]];
        assert_ne!(parmak_izi(&[&a.view()]), parmak_izi(&[&d.view()]));
        // Devrik görünüm standart düzene çevrilip özetlenir
        let t = a.t();
        assert_eq!(
            parmak_izi(&[&t]),
            parmak_izi(&[&a.t().as_standard_layout().view()])
        );
    }

    #[test]
    fn ayar_baytlari_wgsl_duzenine_uyar() {
        let b = ayar_baytlari(1, 2, 3, 4, 0.5);
        assert_eq!(&b[0..4], &1u32.to_le_bytes());
        assert_eq!(&b[12..16], &4u32.to_le_bytes());
        assert_eq!(&b[16..20], &0.5f32.to_le_bytes());
        assert_eq!(&b[20..32], &[0u8; 12]);
    }
}

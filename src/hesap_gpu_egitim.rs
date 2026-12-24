//! GPU'da eğitim (wgpu): bir epoch'un bütün batch'leri GPU'da çalışır.
//!
//! Epoch başında eğitim verisi, ağırlıklar ve optimizer durumu GPU'ya
//! yüklenir; batch'ler GPU'da karıştırılmış sırayla toplanır, ileri geçiş,
//! kayıp, geri yayılım, gradyan normu ve optimizer adımı tek komut
//! kodlayıcısında sıraya konur. CPU hiçbir batch'i beklemez: kayıp ve
//! gradyan normu GPU'daki bir ölçüm dizisine yazılır ve epoch sonunda bir
//! kez okunur. Epoch sonunda ağırlıklar ve optimizer durumu CPU'ya indirilir;
//! böylece checkpoint, erken durdurma, kayıt ve doğrulama değişmeden çalışır.
//!
//! Desteklenen: Dense, Conv1D, Conv2D (bütün aktivasyonlar), MaxPool2D,
//! Flatten ve Dropout katmanları; MSE, ikili
//! ve kategorik çapraz entropi; SGD (momentum, Nesterov, azalma), Adam,
//! AdamW; global norm gradyan kırpması. Dropout maskeleri CPU'nun rastgele
//! üretecinden aynı sırayla üretilip yüklenir: GPU ve CPU eğitimi aynı
//! maskeleri kullanır.

use ndarray::{Array2, ArrayView2};

use super::{bos, duzen, hat, hatlar, modul, Bag};
use crate::aktivasyon::Activation;
use crate::dtype::Float;
use crate::error::{Result, TurkError};
use crate::optimizer::{KatmanDurumu, OptimizerKaydi};

use super::super::wgpu_arka::Baglam;

fn hata(e: impl std::fmt::Display) -> TurkError {
    TurkError::RuntimeError(format!("GPU eğitim hatası: {e}"))
}

/// GPU eğitimine verilen katman tarifi ([`crate::layer::Layer::gpu_egitim_tarifi`]).
#[derive(Debug, Clone)]
pub enum KatmanTarifi {
    Yogun {
        w: Array2<Float>,
        b: Array2<Float>,
        akt: Activation,
        egitilebilir: bool,
    },
    Dropout {
        oran: Float,
    },
    /// im2col evrişimi (Conv1D / Conv2D): `kaynak[q·k + j]` çıkış konumu
    /// `q`'nun `j`. yama elemanının girdi satırındaki indeksi; `w` (k, oc).
    Evrisim {
        w: Array2<Float>,
        b: Array2<Float>,
        akt: Activation,
        egitilebilir: bool,
        kaynak: Vec<usize>,
        /// Girdi genişliği (örnek başına)
        girdi: usize,
        /// Çıkış konumu sayısı
        p: usize,
    },
    /// Örtüşmeyen 2B en büyük havuzlama (HWC düzeni).
    Havuz {
        in_h: usize,
        in_w: usize,
        kanal: usize,
        boy: usize,
        out_h: usize,
        out_w: usize,
    },
    /// Veriyi olduğu gibi geçirir (Flatten).
    Ozdes,
}

impl KatmanTarifi {
    /// Eğitilebilir ağırlıklı katmanın (W, b) ağırlıkları.
    fn agirlik(&self) -> Option<(&Array2<Float>, &Array2<Float>, Activation, bool)> {
        match self {
            Self::Yogun {
                w,
                b,
                akt,
                egitilebilir,
            }
            | Self::Evrisim {
                w,
                b,
                akt,
                egitilebilir,
                ..
            } => Some((w, b, *akt, *egitilebilir)),
            _ => None,
        }
    }
}

/// GPU'da desteklenen kayıplar ([`crate::loss::Loss::name`] ile seçilir).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KayipTuru {
    Mse,
    Ikili,
    Kategorik,
}

impl KayipTuru {
    pub(crate) fn addan(ad: &str) -> Option<Self> {
        match ad {
            "mse" => Some(Self::Mse),
            "binary_crossentropy" => Some(Self::Ikili),
            "categorical_crossentropy" => Some(Self::Kategorik),
            _ => None,
        }
    }

    fn kod(self) -> u32 {
        match self {
            Self::Mse => 0,
            Self::Ikili => 1,
            Self::Kategorik => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum OptTuru {
    Sgd {
        momentum: Option<f64>,
        nesterov: bool,
        decay: f64,
    },
    Adam {
        beta1: f64,
        beta2: f64,
        eps: f64,
        wd: f64,
    },
}

impl OptTuru {
    #[allow(clippy::unnecessary_cast)] // f64 derlemesinde dönüşüm etkisiz
    fn kayittan(k: &OptimizerKaydi) -> Option<Self> {
        let f = |v: Option<Float>, d: f64| v.map_or(d, |x| x as f64);
        match k.tur.to_lowercase().as_str() {
            "sgd" => Some(Self::Sgd {
                momentum: k.momentum.map(|m| m as f64),
                nesterov: k.nesterov,
                decay: f(k.decay, 0.0),
            }),
            "adam" => Some(Self::Adam {
                beta1: f(k.beta1, 0.9),
                beta2: f(k.beta2, 0.999),
                eps: f(k.epsilon, 1e-8),
                wd: 0.0,
            }),
            "adamw" => Some(Self::Adam {
                beta1: f(k.beta1, 0.9),
                beta2: f(k.beta2, 0.999),
                eps: f(k.epsilon, 1e-8),
                wd: f(k.weight_decay, 0.01),
            }),
            _ => None,
        }
    }

    /// Birinci / ikinci durum dizisi gerekli mi?
    fn durumlar(self) -> (bool, bool) {
        match self {
            Self::Sgd { momentum, .. } => (momentum.is_some(), false),
            Self::Adam { .. } => (true, true),
        }
    }
}

static EPOCH_SAYACI: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Süreç başından beri bütünüyle GPU'da eğitilen epoch sayısı (testler GPU
/// yolunun gerçekten kullanıldığını bununla doğrular).
pub fn gpu_epoch_sayisi() -> usize {
    EPOCH_SAYACI.load(std::sync::atomic::Ordering::Relaxed)
}

/// Bu optimizer GPU'da eğitilebilir mi?
pub(crate) fn optimizer_destekli(k: &OptimizerKaydi) -> bool {
    OptTuru::kayittan(k).is_some()
}

/// Bir epoch'un girdisi.
pub(crate) struct EpochGirdisi<'a> {
    pub x: ArrayView2<'a, Float>,
    pub y: ArrayView2<'a, Float>,
    /// Karıştırılmış örnek sırası (CPU yoluyla aynı üreteçten)
    pub sira: &'a [usize],
    pub batch: usize,
    pub katmanlar: &'a [KatmanTarifi],
    pub kayip: KayipTuru,
    pub opt: &'a OptimizerKaydi,
    pub kirpma: Option<Float>,
}

/// Epoch sonucu: eğitilebilir Dense katmanlarının yeni ağırlıkları (katman
/// sırasıyla; diğerleri `None`), güncellenmiş optimizer kaydı, batch başına
/// kayıp ve gradyan normu.
pub(crate) struct EpochSonucu {
    pub agirliklar: Vec<Option<(Array2<Float>, Array2<Float>)>>,
    pub opt: OptimizerKaydi,
    pub kayiplar: Vec<f64>,
    pub normlar: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Hatlar
// ---------------------------------------------------------------------------

struct EgitimHatlari {
    eleman_duzen: wgpu::BindGroupLayout,
    carp_duzen: wgpu::BindGroupLayout,
    topla_satir: wgpu::ComputePipeline,
    kayip: wgpu::ComputePipeline,
    aktivasyon_geri: wgpu::ComputePipeline,
    eleman_carp: wgpu::ComputePipeline,
    sutun_topla: wgpu::ComputePipeline,
    kismi_topla: wgpu::ComputePipeline,
    son_topla: wgpu::ComputePipeline,
    softmax_geri: wgpu::ComputePipeline,
    sigmoid_ikili_geri: wgpu::ComputePipeline,
    softmax_kategorik_geri: wgpu::ComputePipeline,
    optimizer: wgpu::ComputePipeline,
    im2col: wgpu::ComputePipeline,
    col2im: wgpu::ComputePipeline,
    havuz_ileri: wgpu::ComputePipeline,
    havuz_geri: wgpu::ComputePipeline,
    sutun_parca: wgpu::ComputePipeline,
    carp: wgpu::ComputePipeline,
}

static EGITIM_HATLARI: std::sync::OnceLock<EgitimHatlari> = std::sync::OnceLock::new();

fn egitim_hatlari(bg: &Baglam) -> &'static EgitimHatlari {
    EGITIM_HATLARI.get_or_init(|| {
        let em = modul(
            bg,
            "turk_egitim",
            concat!(
                include_str!("hesap_aktivasyon.wgsl"),
                include_str!("hesap_egitim.wgsl")
            ),
        );
        let cm = modul(
            bg,
            "turk_egitim_carp",
            include_str!("hesap_egitim_carp.wgsl"),
        );
        let eleman_duzen = duzen(
            bg,
            "turk_egitim",
            &[
                (0, Bag::Oku),
                (1, Bag::Oku),
                (2, Bag::Yaz),
                (3, Bag::Tek),
                (4, Bag::Yaz),
                (5, Bag::Oku),
                (6, Bag::Yaz),
            ],
        );
        let carp_duzen = duzen(
            bg,
            "turk_egitim_carp",
            &[(0, Bag::Oku), (1, Bag::Oku), (2, Bag::Yaz), (3, Bag::Tek)],
        );
        let h = |ad| hat(bg, &em, &eleman_duzen, ad);
        EgitimHatlari {
            topla_satir: h("topla_satir"),
            kayip: h("kayip"),
            aktivasyon_geri: h("aktivasyon_geri"),
            eleman_carp: h("eleman_carp"),
            sutun_topla: h("sutun_topla"),
            kismi_topla: h("kismi_topla"),
            son_topla: h("son_topla"),
            softmax_geri: h("softmax_geri"),
            sigmoid_ikili_geri: h("sigmoid_ikili_geri"),
            softmax_kategorik_geri: h("softmax_kategorik_geri"),
            optimizer: h("optimizer_adimi"),
            im2col: h("im2col"),
            col2im: h("col2im"),
            havuz_ileri: h("havuz_ileri"),
            havuz_geri: h("havuz_geri"),
            sutun_parca: h("sutun_parca"),
            carp: hat(bg, &cm, &carp_duzen, "carp"),
            eleman_duzen,
            carp_duzen,
        }
    })
}

// ---------------------------------------------------------------------------
// Ayar (uniform) yapıları
// ---------------------------------------------------------------------------

/// WGSL `P` (48 bayt).
#[derive(Clone, Copy, Default)]
struct P {
    n: u32,
    m: u32,
    kod: u32,
    ofs: u32,
    f: [f32; 8],
}

const AYAR_BAYT: usize = 64;

impl P {
    fn bayt(&self) -> [u8; AYAR_BAYT] {
        let mut b = [0u8; AYAR_BAYT];
        for (i, v) in [self.n, self.m, self.kod, self.ofs].into_iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.f.iter().enumerate() {
            b[16 + i * 4..20 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        b
    }
}

fn u32ler(d: &[u32]) -> [u8; AYAR_BAYT] {
    let mut b = [0u8; AYAR_BAYT];
    for (i, v) in d.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    b
}

/// Genel çarpım ayarı: C (m×n) = A'(m×k)·B'(k×n), adımlar satır/sütun.
fn carp_ayari(m: u32, n: u32, k: u32, a: (u32, u32), b: (u32, u32)) -> [u8; AYAR_BAYT] {
    carp_ayari_parcali(m, n, k, 0, a, b)
}

/// [`carp_ayari`], toplama ekseni `k_parca`'lık parçalara bölünmüş (split-K).
fn carp_ayari_parcali(
    m: u32,
    n: u32,
    k: u32,
    k_parca: u32,
    a: (u32, u32),
    b: (u32, u32),
) -> [u8; AYAR_BAYT] {
    u32ler(&[m, n, k, k_parca, a.0, a.1, b.0, b.1])
}

/// Split-K parça boyu: en az 1024, en çok 256 parça, 16'nın katı.
fn k_parca_boyu(k_en_cok: usize) -> usize {
    k_en_cok.div_ceil(256).max(1024).next_multiple_of(16)
}

/// Sütun toplamı ilk aşamasında parça başına satır.
const SUTUN_PARCA: u32 = 256;

/// `hesap_katman.wgsl` `Ayar` yapısı, z_yaz = 1.
fn yogun_ayari(m: u32, n: u32, k: u32, akt: u32, alfa: f32) -> [u8; AYAR_BAYT] {
    u32ler(&[m, n, k, akt, alfa.to_bits(), 1, 0, 0])
}

/// `n_grup` iş grubunu (x ≤ 65535, y) ızgarasına yayar.
fn izgara(n_grup: u32) -> [u32; 3] {
    if n_grup <= 65535 {
        [n_grup.max(1), 1, 1]
    } else {
        [65535, n_grup.div_ceil(65535), 1]
    }
}

fn grup256(n: u32) -> [u32; 3] {
    izgara(n.div_ceil(256))
}

// ---------------------------------------------------------------------------
// Adımlar
// ---------------------------------------------------------------------------

/// Bir batch'in bilgisi (adımların ayarları buna göre hesaplanır).
#[derive(Clone, Copy)]
struct Bilgi {
    /// Epoch içindeki batch sırası
    b: u32,
    /// Bu batch'teki örnek sayısı
    m: u32,
    /// Karıştırılmış sırada başlangıç
    bas: u32,
}

type AyarFn = Box<dyn Fn(Bilgi) -> ([u8; AYAR_BAYT], [u32; 3])>;

enum Adim {
    Gecis {
        hat: &'static wgpu::ComputePipeline,
        grup: wgpu::BindGroup,
        ayar: AyarFn,
    },
    Kopya {
        kaynak: usize,
        hedef: usize,
        /// Bayt sayısı batch boyutuna göre
        bayt: Box<dyn Fn(Bilgi) -> u64>,
    },
}

/// Tampon listesi: adımlar tamponlara sıra numarasıyla başvurur.
struct Tamponlar {
    liste: Vec<wgpu::Buffer>,
    /// Tampondaki anlamlı f32 sayısı (tampon en az 16 bayttır)
    adet: Vec<usize>,
}

impl Tamponlar {
    fn yeni(&mut self, bg: &Baglam, ad: &str, f32_sayisi: usize) -> Result<usize> {
        let bayt = (f32_sayisi.max(4) * 4) as u64;
        if bayt > bg.en_buyuk_tampon {
            return Err(hata(format!(
                "{ad}: {} MB GPU tampon sınırını ({} MB) aşıyor",
                bayt >> 20,
                bg.en_buyuk_tampon >> 20
            )));
        }
        self.liste
            .push(bg.cihaz.create_buffer(&wgpu::BufferDescriptor {
                label: Some(ad),
                size: bayt,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        self.adet.push(f32_sayisi);
        Ok(self.liste.len() - 1)
    }

    fn yukle(&self, bg: &Baglam, i: usize, veri: &[f32]) {
        if !veri.is_empty() {
            bg.kuyruk.write_buffer(&self.liste[i], 0, f32_bayt(veri));
        }
    }

    /// u32 dizisini yeni bir tampona yükler.
    fn u32_yeni(&mut self, bg: &Baglam, ad: &str, veri: &[u32]) -> Result<usize> {
        let i = self.yeni(bg, ad, veri.len())?;
        if !veri.is_empty() {
            // SAFETY: u32 dizisi hizalı ve doldurma içermez.
            let bayt = unsafe {
                std::slice::from_raw_parts(veri.as_ptr().cast::<u8>(), std::mem::size_of_val(veri))
            };
            bg.kuyruk.write_buffer(&self.liste[i], 0, bayt);
        }
        Ok(i)
    }
}

fn f32_bayt(v: &[f32]) -> &[u8] {
    // SAFETY: f32 dizisi hizalı ve doldurma içermez.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

#[allow(clippy::unnecessary_cast)] // f32 derlemesinde dönüşüm etkisiz
fn f32e(x: &ArrayView2<Float>) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

/// Eleman çekirdeği bağlamaları: (A, B, C, D, Sira, E); `None` boş tampon.
struct Baglamalar {
    a: Option<usize>,
    b: Option<usize>,
    c: Option<usize>,
    d: Option<usize>,
    sira: Option<usize>,
    e: Option<usize>,
}

impl Baglamalar {
    fn bos() -> Self {
        Self {
            a: None,
            b: None,
            c: None,
            d: None,
            sira: None,
            e: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Epoch
// ---------------------------------------------------------------------------

/// Durum dizileri (birinci / ikinci) ve adım sayısı, katman başına.
struct Durum {
    mw: Option<usize>,
    mb: Option<usize>,
    vw: Option<usize>,
    vb: Option<usize>,
    t: i32,
}

/// Bir epoch'u GPU'da eğitir. `maske(katman, satir, sutun)` Dropout için
/// 0/1 maskesini CPU'daki üreteçten üretir (CPU yoluyla aynı sırada çağrılır:
/// batch sırasıyla, her batch'te katman sırasıyla).
// Float f64 derlemesinde `as f64` dönüşümleri etkisizdir.
#[allow(clippy::unnecessary_cast, clippy::too_many_lines)]
pub(crate) fn epoch(
    g: &EpochGirdisi,
    maske: &mut dyn FnMut(usize, usize, usize) -> Array2<Float>,
) -> Result<EpochSonucu> {
    let bg = super::bg()?;
    if std::mem::size_of::<Float>() == 8 {
        static UYARI: std::sync::Once = std::sync::Once::new();
        UYARI.call_once(|| {
            log::warn!(
                "GPU eğitimi f32 hesaplar: f64 derlemede ağırlıklar epoch başında f32'ye \
                 çevrilir, sonunda geri alınır. Tam f32 için --features \"gpu f32\" ile derleyin."
            )
        });
    }
    let h = egitim_hatlari(bg);
    let kh = hatlar(bg);
    let bos = bos(bg);
    let opt = OptTuru::kayittan(g.opt)
        .ok_or_else(|| hata(format!("{} optimizer'ı GPU'da desteklenmiyor", g.opt.tur)))?;
    let n_ornek = g.sira.len();
    let bmax = g.batch.min(n_ornek).max(1);
    let n_batch = n_ornek.div_ceil(bmax);
    let katman_sayisi = g.katmanlar.len();
    let u = |x: usize| u32::try_from(x).map_err(|_| hata("boyut GPU için çok büyük"));

    // Katman sınırlarındaki genişlikler
    let mut gen = vec![g.x.ncols()];
    let uyusmaz = || TurkError::shape_mismatch("GPU eğitimi: katman boyutları uyuşmuyor");
    for k in g.katmanlar {
        let onceki = *gen.last().expect("boş değil");
        let sonraki = match k {
            KatmanTarifi::Yogun { w, .. } => {
                if w.nrows() != onceki {
                    return Err(uyusmaz());
                }
                w.ncols()
            }
            KatmanTarifi::Evrisim {
                w,
                kaynak,
                girdi,
                p,
                ..
            } => {
                if *girdi != onceki
                    || kaynak.len() != p * w.nrows()
                    || kaynak.iter().any(|&q| q >= onceki)
                {
                    return Err(uyusmaz());
                }
                p * w.ncols()
            }
            KatmanTarifi::Havuz {
                in_h,
                in_w,
                kanal,
                boy,
                out_h,
                out_w,
            } => {
                if in_h * in_w * kanal != onceki
                    || *boy == 0
                    || out_h * boy > *in_h
                    || out_w * boy > *in_w
                {
                    return Err(uyusmaz());
                }
                out_h * out_w * kanal
            }
            KatmanTarifi::Dropout { .. } | KatmanTarifi::Ozdes => onceki,
        };
        gen.push(sonraki);
    }
    if g.y.ncols() != gen[katman_sayisi] || g.y.nrows() != g.x.nrows() {
        return Err(TurkError::shape_mismatch(
            "GPU eğitimi: hedef boyutu uyuşmuyor",
        ));
    }

    // --- Tamponlar ---------------------------------------------------------
    let mut t = Tamponlar {
        liste: Vec::new(),
        adet: Vec::new(),
    };
    let x_t = t.yeni(bg, "X", g.x.len())?;
    let y_t = t.yeni(bg, "Y", g.y.len())?;
    let sira_t = t.yeni(bg, "sira", n_ornek)?;
    let a: Vec<usize> = gen
        .iter()
        .map(|&w| t.yeni(bg, "A", bmax * w))
        .collect::<Result<_>>()?;
    let gr: Vec<usize> = gen
        .iter()
        .map(|&w| t.yeni(bg, "G", bmax * w))
        .collect::<Result<_>>()?;
    let yb = t.yeni(bg, "Yb", bmax * gen[katman_sayisi])?;
    let kayip_t = t.yeni(bg, "kayip", bmax * gen[katman_sayisi])?;
    let kayip_kismi_sayi = (bmax * gen[katman_sayisi]).div_ceil(2048);
    let kayip_kismi = t.yeni(bg, "kayip_kismi", kayip_kismi_sayi)?;
    let olcum = t.yeni(bg, "olcum", 2 * n_batch)?;

    /// Evrişim katmanının ek tamponları. Evrişim, satırları örnek · konum
    /// olan bir yoğun katman gibi hesaplanır: yama matrisi (m·p, k) · W (k, oc).
    struct EvrT {
        /// Çıkış konumu sayısı
        p: u32,
        /// [kaynak (p·k) | ters başlangıçlar (gi+1) | ters liste (p·k)], u32
        tablo: usize,
        yama: usize,
        /// Yama gradyanı (ilk katmanda yok)
        dyama: Option<usize>,
        /// Split-K: parça boyu ve parça sonuçları (dW)
        k_parca: u32,
        dw_kismi: usize,
        /// Bias gradyanı parça toplamları
        db_kismi: usize,
    }
    struct YogunT {
        w: usize,
        b: usize,
        z: usize,
        dz: usize,
        dw: usize,
        db: usize,
        d: Durum,
        akt: Activation,
        egitilebilir: bool,
        evr: Option<EvrT>,
    }
    struct HavuzT {
        bitler: [f32; 4],
    }
    let mut yogun: Vec<Option<YogunT>> = Vec::with_capacity(katman_sayisi);
    let mut havuz: Vec<Option<HavuzT>> = Vec::with_capacity(katman_sayisi);
    let mut maske_t: Vec<Option<(usize, Float)>> = Vec::with_capacity(katman_sayisi);
    let (bir, iki) = opt.durumlar();
    for (i, k) in g.katmanlar.iter().enumerate() {
        if let KatmanTarifi::Havuz {
            in_w,
            kanal,
            boy,
            out_w,
            ..
        } = k
        {
            let b = |x: usize| u(x).map(f32::from_bits);
            havuz.push(Some(HavuzT {
                bitler: [b(*in_w)?, b(*kanal)?, b(*out_w)?, b(*boy)?],
            }));
        } else {
            havuz.push(None);
        }
        match k.agirlik() {
            Some((w, b, akt, egitilebilir)) => {
                let akt = &akt;
                let egitilebilir = &egitilebilir;
                let (wi, wo) = w.dim();
                // Evrişimde satır sayısı örnek · konum
                let p_k = match k {
                    KatmanTarifi::Evrisim { p, .. } => *p,
                    _ => 1,
                };
                let w_t = t.yeni(bg, "W", wi * wo)?;
                let b_t = t.yeni(bg, "b", wo)?;
                t.yukle(bg, w_t, &f32e(&w.view()));
                t.yukle(bg, b_t, &f32e(&b.view()));
                let z = t.yeni(bg, "Z", bmax * p_k * wo)?;
                let dz = t.yeni(bg, "dZ", bmax * p_k * wo)?;
                let (dw, db) = if *egitilebilir {
                    (t.yeni(bg, "dW", wi * wo)?, t.yeni(bg, "db", wo)?)
                } else {
                    (usize::MAX, usize::MAX)
                };
                let evr = match k {
                    KatmanTarifi::Evrisim {
                        kaynak, girdi, p, ..
                    } => {
                        // Ters tablo (col2im): her girdi elemanına düşen yama
                        // elemanları, artan sırada
                        let mut say = vec![0u32; girdi + 1];
                        for &q in kaynak {
                            say[q + 1] += 1;
                        }
                        for j in 0..*girdi {
                            say[j + 1] += say[j];
                        }
                        let mut dolu = say.clone();
                        let mut liste = vec![0u32; kaynak.len()];
                        for (qi, &q) in kaynak.iter().enumerate() {
                            liste[dolu[q] as usize] = u(qi)?;
                            dolu[q] += 1;
                        }
                        let mut tablo: Vec<u32> =
                            kaynak.iter().map(|&q| u(q)).collect::<Result<_>>()?;
                        tablo.extend(say);
                        tablo.extend(liste);
                        let satir_en_cok = bmax * p;
                        let k_parca = k_parca_boyu(satir_en_cok);
                        let parca = satir_en_cok.div_ceil(k_parca);
                        Some(EvrT {
                            p: u(*p)?,
                            tablo: t.u32_yeni(bg, "tablo", &tablo)?,
                            yama: t.yeni(bg, "yama", satir_en_cok * wi)?,
                            dyama: if i > 0 {
                                Some(t.yeni(bg, "dyama", satir_en_cok * wi)?)
                            } else {
                                None
                            },
                            k_parca: u(k_parca)?,
                            dw_kismi: if *egitilebilir {
                                t.yeni(bg, "dW_kismi", parca * wi * wo)?
                            } else {
                                usize::MAX
                            },
                            db_kismi: if *egitilebilir {
                                t.yeni(
                                    bg,
                                    "db_kismi",
                                    satir_en_cok.div_ceil(SUTUN_PARCA as usize) * wo,
                                )?
                            } else {
                                usize::MAX
                            },
                        })
                    }
                    _ => None,
                };
                let onceki = g.opt.katmanlar.iter().find(|d| d.katman == i);
                let mut d = Durum {
                    mw: None,
                    mb: None,
                    vw: None,
                    vb: None,
                    t: onceki.map_or(0, |d| d.t),
                };
                if *egitilebilir {
                    let yukle = |t: &mut Tamponlar, ad, dizi: Option<&Array2<Float>>, n| {
                        let i = t.yeni(bg, ad, n)?;
                        if let Some(v) = dizi.filter(|v| v.len() == n) {
                            t.yukle(bg, i, &f32e(&v.view()));
                        } else {
                            t.yukle(bg, i, &vec![0.0; n]);
                        }
                        Ok::<_, TurkError>(i)
                    };
                    if bir {
                        d.mw = Some(yukle(&mut t, "m_w", onceki.map(|d| &d.m_w), wi * wo)?);
                        d.mb = Some(yukle(&mut t, "m_b", onceki.map(|d| &d.m_b), wo)?);
                    }
                    if iki {
                        d.vw = Some(yukle(&mut t, "v_w", onceki.map(|d| &d.v_w), wi * wo)?);
                        d.vb = Some(yukle(&mut t, "v_b", onceki.map(|d| &d.v_b), wo)?);
                    }
                }
                yogun.push(Some(YogunT {
                    w: w_t,
                    b: b_t,
                    z,
                    dz,
                    dw,
                    db,
                    d,
                    akt: *akt,
                    egitilebilir: *egitilebilir,
                    evr,
                }));
                maske_t.push(None);
            }
            None => {
                yogun.push(None);
                maske_t.push(match k {
                    KatmanTarifi::Dropout { oran } if *oran > 0.0 => {
                        Some((t.yeni(bg, "maske", bmax * gen[i])?, *oran))
                    }
                    _ => None,
                });
            }
        }
    }
    // Gradyan normu için kısmi toplamlar
    let mut norm_parcalari: Vec<(usize, usize, usize)> = Vec::new(); // (tampon, n, ofs)
    let mut norm_sayi = 0usize;
    for y in yogun.iter().flatten().filter(|y| y.egitilebilir) {
        for (tampon, n) in [(y.dw, t_boyut(&t, y.dw)), (y.db, t_boyut(&t, y.db))] {
            norm_parcalari.push((tampon, n, norm_sayi));
            norm_sayi += n.div_ceil(2048);
        }
    }
    let norm_kismi = t.yeni(bg, "norm_kismi", norm_sayi)?;

    // Veri: bütün eğitim seti ve karıştırılmış sıra
    t.yukle(bg, x_t, &f32e(&g.x));
    t.yukle(bg, y_t, &f32e(&g.y));
    let sira: Vec<u32> = g.sira.iter().map(|&s| u(s)).collect::<Result<_>>()?;
    // SAFETY: u32 dizisi hizalı ve doldurma içermez.
    let sira_bayt =
        unsafe { std::slice::from_raw_parts(sira.as_ptr().cast::<u8>(), sira.len() * 4) };
    if !sira_bayt.is_empty() {
        bg.kuyruk.write_buffer(&t.liste[sira_t], 0, sira_bayt);
    }

    // --- Adımlar -----------------------------------------------------------
    let ayar_adimi =
        u64::from(bg.cihaz.limits().min_uniform_buffer_offset_alignment).max(AYAR_BAYT as u64);
    let tl = &t.liste;
    let tampon = |i: Option<usize>, yaz: usize| -> &wgpu::Buffer {
        match i {
            Some(i) => &tl[i],
            None if yaz == usize::MAX => &bos.oku,
            None => &bos.yaz[yaz],
        }
    };
    let mut adimlar: Vec<Adim> = Vec::new();
    // Ayar tamponu adım sayısı belli olunca ayrılır; bağlama grupları ona
    // başvurduğu için önce adımlar sayılır, sonra kurulur. Bunun yerine
    // yeterince büyük bir üst sınır ayrılır.
    let ust_adim = 8 + katman_sayisi * 14 + norm_parcalari.len() + 2;
    let ayar_t = bg.cihaz.create_buffer(&wgpu::BufferDescriptor {
        label: Some("turk_egitim_ayar"),
        size: ayar_adimi * ust_adim as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let ayar_bag = || {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &ayar_t,
            offset: 0,
            size: std::num::NonZeroU64::new(48),
        })
    };
    let eleman = |hat: &'static wgpu::ComputePipeline, bag: Baglamalar, ayar: AyarFn| {
        let grup = bg.cihaz.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("turk_egitim"),
            layout: &h.eleman_duzen,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tampon(bag.a, usize::MAX).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tampon(bag.b, usize::MAX).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tampon(bag.c, 0).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ayar_bag(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: tampon(bag.d, 1).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: tampon(bag.sira, usize::MAX).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: tampon(bag.e, 2).as_entire_binding(),
                },
            ],
        });
        Adim::Gecis { hat, grup, ayar }
    };
    let carp = |a_t: usize, b_t: usize, c_t: usize, ayar: AyarFn| {
        let grup = bg.cihaz.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("turk_egitim_carp"),
            layout: &h.carp_duzen,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tl[a_t].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tl[b_t].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tl[c_t].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &ayar_t,
                        offset: 0,
                        size: std::num::NonZeroU64::new(32),
                    }),
                },
            ],
        });
        Adim::Gecis {
            hat: &h.carp,
            grup,
            ayar,
        }
    };

    // 1) Batch'i topla
    for (kaynak, hedef, n) in [(x_t, a[0], gen[0]), (y_t, yb, gen[katman_sayisi])] {
        let n = u(n)?;
        adimlar.push(eleman(
            &h.topla_satir,
            Baglamalar {
                a: Some(kaynak),
                c: Some(hedef),
                sira: Some(sira_t),
                ..Baglamalar::bos()
            },
            Box::new(move |bi| {
                (
                    P {
                        n,
                        m: bi.m,
                        ofs: bi.bas,
                        ..P::default()
                    }
                    .bayt(),
                    grup256(bi.m * n),
                )
            }),
        ));
    }

    // Ağırlıklı katmanın çarpım boyutları: (girdi sütunu, çıkış sütunu,
    // örnek başına satır). Yoğunda (gi, go, 1), evrişimde (k, oc, p).
    let carpim = |i: usize| -> Result<(u32, u32, u32)> {
        let (w, ..) = g.katmanlar[i].agirlik().expect("ağırlıklı katman");
        let p = yogun[i]
            .as_ref()
            .and_then(|y| y.evr.as_ref())
            .map_or(1, |e| e.p);
        Ok((u(w.nrows())?, u(w.ncols())?, p))
    };

    // 2) İleri geçiş
    for i in 0..katman_sayisi {
        let (gi, go) = (u(gen[i])?, u(gen[i + 1])?);
        if let Some(y) = &yogun[i] {
            let (kod, alfa, softmax) = super::aktivasyon_kodu(y.akt);
            let (ki, ko, pk) = carpim(i)?;
            let girdi = match &y.evr {
                Some(e) => {
                    // Yamaları topla: (m·p, k)
                    let pk_k = pk * ki;
                    adimlar.push(eleman(
                        &h.im2col,
                        Baglamalar {
                            a: Some(a[i]),
                            c: Some(e.yama),
                            sira: Some(e.tablo),
                            ..Baglamalar::bos()
                        },
                        Box::new(move |bi| {
                            (
                                P {
                                    n: bi.m * pk_k,
                                    m: pk_k,
                                    ofs: gi,
                                    ..P::default()
                                }
                                .bayt(),
                                grup256(bi.m * pk_k),
                            )
                        }),
                    ));
                    e.yama
                }
                None => a[i],
            };
            let grup = bg.cihaz.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("turk_yogun_egitim"),
                layout: &kh.yogun_duzen,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tl[girdi].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tl[y.w].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: tl[a[i + 1]].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &ayar_t,
                            offset: 0,
                            size: std::num::NonZeroU64::new(32),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: tl[y.b].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: tl[y.z].as_entire_binding(),
                    },
                ],
            });
            adimlar.push(Adim::Gecis {
                hat: &kh.yogun,
                grup,
                ayar: Box::new(move |bi| {
                    let satir = bi.m * pk;
                    (
                        yogun_ayari(satir, ko, ki, kod, alfa),
                        [ko.div_ceil(64).max(1), satir.div_ceil(64).max(1), 1],
                    )
                }),
            });
            if softmax {
                let grup = bg.cihaz.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("turk_softmax_egitim"),
                    layout: &kh.softmax_duzen,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: tl[a[i + 1]].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &ayar_t,
                                offset: 0,
                                size: std::num::NonZeroU64::new(32),
                            }),
                        },
                    ],
                });
                adimlar.push(Adim::Gecis {
                    hat: &kh.softmax,
                    grup,
                    ayar: Box::new(move |bi| {
                        (
                            yogun_ayari(bi.m, go, gi, 0, 0.0),
                            [bi.m.clamp(1, 65535), bi.m.div_ceil(65535).max(1), 1],
                        )
                    }),
                });
            }
        } else if let Some(hv) = &havuz[i] {
            let bitler = hv.bitler;
            adimlar.push(eleman(
                &h.havuz_ileri,
                Baglamalar {
                    a: Some(a[i]),
                    c: Some(a[i + 1]),
                    ..Baglamalar::bos()
                },
                Box::new(move |bi| {
                    (
                        P {
                            n: bi.m * go,
                            m: go,
                            ofs: gi,
                            f: [
                                bitler[0], bitler[1], bitler[2], bitler[3], 0.0, 0.0, 0.0, 0.0,
                            ],
                            ..P::default()
                        }
                        .bayt(),
                        grup256(bi.m * go),
                    )
                }),
            ));
        } else if let Some((m_t, _)) = maske_t[i] {
            adimlar.push(eleman(
                &h.eleman_carp,
                Baglamalar {
                    a: Some(a[i]),
                    b: Some(m_t),
                    c: Some(a[i + 1]),
                    ..Baglamalar::bos()
                },
                Box::new(move |bi| {
                    (
                        P {
                            n: bi.m * go,
                            ..P::default()
                        }
                        .bayt(),
                        grup256(bi.m * go),
                    )
                }),
            ));
        } else {
            let (k, h2) = (a[i], a[i + 1]);
            adimlar.push(Adim::Kopya {
                kaynak: k,
                hedef: h2,
                bayt: Box::new(move |bi| u64::from(bi.m * go) * 4),
            });
        }
    }

    // 3) Kayıp ve gradyanı
    let son = u(gen[katman_sayisi])?;
    let kayip_kod = g.kayip.kod();
    adimlar.push(eleman(
        &h.kayip,
        Baglamalar {
            a: Some(a[katman_sayisi]),
            b: Some(yb),
            c: Some(gr[katman_sayisi]),
            d: Some(kayip_t),
            ..Baglamalar::bos()
        },
        Box::new(move |bi| {
            let n = bi.m * son;
            let mut p = P {
                n,
                kod: kayip_kod,
                ..P::default()
            };
            p.f[0] = 1.0 / n.max(1) as f32;
            (p.bayt(), grup256(n))
        }),
    ));
    adimlar.push(eleman(
        &h.kismi_topla,
        Baglamalar {
            a: Some(kayip_t),
            c: Some(kayip_kismi),
            ..Baglamalar::bos()
        },
        Box::new(move |bi| {
            let n = bi.m * son;
            (
                P {
                    n,
                    kod: 0,
                    ofs: 0,
                    ..P::default()
                }
                .bayt(),
                izgara(n.div_ceil(2048)),
            )
        }),
    ));
    adimlar.push(eleman(
        &h.son_topla,
        Baglamalar {
            a: Some(kayip_kismi),
            d: Some(olcum),
            ..Baglamalar::bos()
        },
        Box::new(move |bi| {
            let n = bi.m * son;
            let mut p = P {
                n: n.div_ceil(2048),
                ofs: 2 * bi.b,
                ..P::default()
            };
            p.f[0] = 1.0 / n.max(1) as f32;
            (p.bayt(), [1, 1, 1])
        }),
    ));

    // 4) Geri yayılım
    // Son katman Dense ise ve aktivasyonu kayıpla birleşiyorsa dZ doğrudan
    // p − y'den gelir; CPU yolu aynı durumda `Layer::backward_logit` kullanır.
    let birlesik = match (g.katmanlar.last(), g.kayip) {
        (Some(KatmanTarifi::Yogun { akt, .. }), KayipTuru::Kategorik) => {
            *akt == Activation::Softmax
        }
        (Some(KatmanTarifi::Yogun { akt, .. }), KayipTuru::Ikili) => *akt == Activation::Sigmoid,
        _ => false,
    };
    for i in (0..katman_sayisi).rev() {
        let (gi, go) = (u(gen[i])?, u(gen[i + 1])?);
        if let Some(y) = &yogun[i] {
            let (kod, alfa, softmax) = super::aktivasyon_kodu(y.akt);
            if birlesik && i + 1 == katman_sayisi {
                adimlar.push(eleman(
                    if softmax {
                        &h.softmax_kategorik_geri
                    } else {
                        &h.sigmoid_ikili_geri
                    },
                    Baglamalar {
                        a: Some(a[i + 1]),
                        b: Some(yb),
                        c: Some(y.dz),
                        ..Baglamalar::bos()
                    },
                    Box::new(move |bi| {
                        let n = bi.m * go;
                        let mut p = P {
                            n: if softmax { go } else { n },
                            m: bi.m,
                            ..P::default()
                        };
                        p.f[0] = 1.0 / n.max(1) as f32;
                        let boy = if softmax {
                            [bi.m.clamp(1, 65535), bi.m.div_ceil(65535).max(1), 1]
                        } else {
                            grup256(n)
                        };
                        (p.bayt(), boy)
                    }),
                ));
            } else if softmax {
                adimlar.push(eleman(
                    &h.softmax_geri,
                    Baglamalar {
                        a: Some(a[i + 1]),
                        b: Some(gr[i + 1]),
                        c: Some(y.dz),
                        ..Baglamalar::bos()
                    },
                    Box::new(move |bi| {
                        (
                            P {
                                n: go,
                                m: bi.m,
                                ..P::default()
                            }
                            .bayt(),
                            [bi.m.clamp(1, 65535), bi.m.div_ceil(65535).max(1), 1],
                        )
                    }),
                ));
            } else {
                adimlar.push(eleman(
                    &h.aktivasyon_geri,
                    Baglamalar {
                        a: Some(y.z),
                        b: Some(gr[i + 1]),
                        c: Some(y.dz),
                        ..Baglamalar::bos()
                    },
                    Box::new(move |bi| {
                        let mut p = P {
                            n: bi.m * go,
                            kod,
                            ..P::default()
                        };
                        p.f[0] = alfa;
                        (p.bayt(), grup256(bi.m * go))
                    }),
                ));
            }
            let (ki, ko, pk) = carpim(i)?;
            if let (Some(e), true) = (&y.evr, y.egitilebilir) {
                // dW = Yamaᵀ · dZ  (k × oc), toplama ekseni m·p: split-K
                let kp = e.k_parca;
                adimlar.push(carp(
                    e.yama,
                    y.dz,
                    e.dw_kismi,
                    Box::new(move |bi| {
                        let satir = bi.m * pk;
                        (
                            carp_ayari_parcali(ki, ko, satir, kp, (1, ki), (ko, 1)),
                            [
                                ko.div_ceil(64).max(1),
                                ki.div_ceil(64).max(1),
                                satir.div_ceil(kp).max(1),
                            ],
                        )
                    }),
                ));
                adimlar.push(eleman(
                    &h.sutun_topla,
                    Baglamalar {
                        a: Some(e.dw_kismi),
                        c: Some(y.dw),
                        ..Baglamalar::bos()
                    },
                    Box::new(move |bi| {
                        (
                            P {
                                n: ki * ko,
                                m: (bi.m * pk).div_ceil(kp),
                                ..P::default()
                            }
                            .bayt(),
                            grup256(ki * ko),
                        )
                    }),
                ));
                // db: satır parçalarının sütun toplamları, sonra parçaların toplamı
                adimlar.push(eleman(
                    &h.sutun_parca,
                    Baglamalar {
                        a: Some(y.dz),
                        c: Some(e.db_kismi),
                        ..Baglamalar::bos()
                    },
                    Box::new(move |bi| {
                        let satir = bi.m * pk;
                        (
                            P {
                                n: ko,
                                m: satir,
                                ofs: SUTUN_PARCA,
                                ..P::default()
                            }
                            .bayt(),
                            grup256(satir.div_ceil(SUTUN_PARCA) * ko),
                        )
                    }),
                ));
                adimlar.push(eleman(
                    &h.sutun_topla,
                    Baglamalar {
                        a: Some(e.db_kismi),
                        c: Some(y.db),
                        ..Baglamalar::bos()
                    },
                    Box::new(move |bi| {
                        (
                            P {
                                n: ko,
                                m: (bi.m * pk).div_ceil(SUTUN_PARCA),
                                ..P::default()
                            }
                            .bayt(),
                            grup256(ko),
                        )
                    }),
                ));
            } else if y.egitilebilir {
                // dW = Aᵀ · dZ  (gi × go), k = m
                adimlar.push(carp(
                    a[i],
                    y.dz,
                    y.dw,
                    Box::new(move |bi| {
                        (
                            carp_ayari(gi, go, bi.m, (1, gi), (go, 1)),
                            [go.div_ceil(64).max(1), gi.div_ceil(64).max(1), 1],
                        )
                    }),
                ));
                adimlar.push(eleman(
                    &h.sutun_topla,
                    Baglamalar {
                        a: Some(y.dz),
                        c: Some(y.db),
                        ..Baglamalar::bos()
                    },
                    Box::new(move |bi| {
                        (
                            P {
                                n: go,
                                m: bi.m,
                                ..P::default()
                            }
                            .bayt(),
                            grup256(go),
                        )
                    }),
                ));
            }
            if let (Some(e), Some(dyama)) = (&y.evr, y.evr.as_ref().and_then(|e| e.dyama)) {
                // dYama = dZ · Wᵀ  (m·p × k), sonra col2im
                adimlar.push(carp(
                    y.dz,
                    y.w,
                    dyama,
                    Box::new(move |bi| {
                        let satir = bi.m * pk;
                        (
                            carp_ayari(satir, ki, ko, (ko, 1), (1, ko)),
                            [ki.div_ceil(64).max(1), satir.div_ceil(64).max(1), 1],
                        )
                    }),
                ));
                let pk_k = pk * ki;
                adimlar.push(eleman(
                    &h.col2im,
                    Baglamalar {
                        a: Some(dyama),
                        c: Some(gr[i]),
                        sira: Some(e.tablo),
                        ..Baglamalar::bos()
                    },
                    Box::new(move |bi| {
                        (
                            P {
                                n: bi.m * gi,
                                m: gi,
                                kod: pk_k,
                                ofs: pk_k,
                                ..P::default()
                            }
                            .bayt(),
                            grup256(bi.m * gi),
                        )
                    }),
                ));
            } else if i > 0 {
                // dX = dZ · Wᵀ  (m × gi), k = go
                adimlar.push(carp(
                    y.dz,
                    y.w,
                    gr[i],
                    Box::new(move |bi| {
                        (
                            carp_ayari(bi.m, gi, go, (go, 1), (1, go)),
                            [gi.div_ceil(64).max(1), bi.m.div_ceil(64).max(1), 1],
                        )
                    }),
                ));
            }
        } else if i > 0 {
            if let Some(hv) = &havuz[i] {
                let bitler = hv.bitler;
                adimlar.push(eleman(
                    &h.havuz_geri,
                    Baglamalar {
                        a: Some(a[i]),
                        b: Some(gr[i + 1]),
                        c: Some(gr[i]),
                        ..Baglamalar::bos()
                    },
                    Box::new(move |bi| {
                        (
                            P {
                                n: bi.m * gi,
                                m: gi,
                                ofs: go,
                                f: [
                                    bitler[0], bitler[1], bitler[2], bitler[3], 0.0, 0.0, 0.0, 0.0,
                                ],
                                ..P::default()
                            }
                            .bayt(),
                            grup256(bi.m * gi),
                        )
                    }),
                ));
            } else if let Some((m_t, _)) = maske_t[i] {
                adimlar.push(eleman(
                    &h.eleman_carp,
                    Baglamalar {
                        a: Some(gr[i + 1]),
                        b: Some(m_t),
                        c: Some(gr[i]),
                        ..Baglamalar::bos()
                    },
                    Box::new(move |bi| {
                        (
                            P {
                                n: bi.m * go,
                                ..P::default()
                            }
                            .bayt(),
                            grup256(bi.m * go),
                        )
                    }),
                ));
            } else {
                let (k, h2) = (gr[i + 1], gr[i]);
                adimlar.push(Adim::Kopya {
                    kaynak: k,
                    hedef: h2,
                    bayt: Box::new(move |bi| u64::from(bi.m * go) * 4),
                });
            }
        }
    }

    // 5) Gradyan normu (karesi) → ölçüm[2b + 1]
    for &(tampon_i, n, ofs) in &norm_parcalari {
        let (n, ofs) = (u(n)?, u(ofs)?);
        adimlar.push(eleman(
            &h.kismi_topla,
            Baglamalar {
                a: Some(tampon_i),
                c: Some(norm_kismi),
                ..Baglamalar::bos()
            },
            Box::new(move |_| {
                (
                    P {
                        n,
                        kod: 1,
                        ofs,
                        ..P::default()
                    }
                    .bayt(),
                    izgara(n.div_ceil(2048)),
                )
            }),
        ));
    }
    let norm_sayi_u = u(norm_sayi)?;
    adimlar.push(eleman(
        &h.son_topla,
        Baglamalar {
            a: Some(norm_kismi),
            d: Some(olcum),
            ..Baglamalar::bos()
        },
        Box::new(move |bi| {
            let mut p = P {
                n: norm_sayi_u,
                ofs: 2 * bi.b + 1,
                ..P::default()
            };
            p.f[0] = 1.0;
            (p.bayt(), [1, 1, 1])
        }),
    ));

    // 6) Optimizer
    let kirpma = g.kirpma.map_or(0.0, |k| k as f32);
    let lr = g.opt.learning_rate as f64;
    let iter0 = g.opt.iterations;
    for y in yogun.iter().flatten().filter(|y| y.egitilebilir) {
        let t0 = y.d.t;
        for (param, grad, d1, d2, n, agirlik) in [
            (y.w, y.dw, y.d.mw, y.d.vw, t_boyut(&t, y.w), true),
            (y.b, y.db, y.d.mb, y.d.vb, t_boyut(&t, y.b), false),
        ] {
            let n = u(n)?;
            adimlar.push(eleman(
                &h.optimizer,
                Baglamalar {
                    a: Some(grad),
                    b: Some(olcum),
                    c: Some(param),
                    d: d1,
                    e: d2,
                    ..Baglamalar::bos()
                },
                Box::new(move |bi| {
                    let mut p = P {
                        n,
                        ofs: 2 * bi.b + 1,
                        ..P::default()
                    };
                    p.f[7] = kirpma;
                    match opt {
                        OptTuru::Sgd {
                            momentum,
                            nesterov,
                            decay,
                        } => {
                            // Adım sayacı batch başına bir artar
                            let adim = iter0 + u64::from(bi.b) + 1;
                            p.f[0] = (lr / (1.0 + decay * (adim - 1) as f64)) as f32;
                            p.kod = match (momentum, nesterov) {
                                (None, _) => 0,
                                (Some(_), false) => 1,
                                (Some(_), true) => 2,
                            };
                            p.f[1] = momentum.unwrap_or(0.0) as f32;
                        }
                        OptTuru::Adam {
                            beta1,
                            beta2,
                            eps,
                            wd,
                        } => {
                            let tt = t0 + bi.b as i32 + 1;
                            p.kod = 3;
                            p.f[0] = lr as f32;
                            p.f[1] = beta1 as f32;
                            p.f[2] = beta2 as f32;
                            p.f[3] = eps as f32;
                            p.f[4] = if agirlik { wd as f32 } else { 0.0 };
                            p.f[5] = (1.0 - beta1.powi(tt)) as f32;
                            p.f[6] = (1.0 - beta2.powi(tt)) as f32;
                        }
                    }
                    (p.bayt(), grup256(n))
                }),
            ));
        }
    }
    debug_assert!(adimlar.len() <= ust_adim, "ayar tamponu yetersiz");
    if adimlar.len() > ust_adim {
        return Err(hata("adım sayısı ayar tamponunu aşıyor"));
    }

    // --- Batch'ler ---------------------------------------------------------
    let mut ayar_veri = vec![0u8; (ayar_adimi as usize) * adimlar.len()];
    for b in 0..n_batch {
        let bas = b * bmax;
        let m = (n_ornek - bas).min(bmax);
        let bi = Bilgi {
            b: u(b)?,
            m: u(m)?,
            bas: u(bas)?,
        };
        // Dropout maskeleri, CPU yoluyla aynı sırada
        for (i, mt) in maske_t.iter().enumerate() {
            if let Some((m_t, oran)) = *mt {
                let mk = maske(i, m, gen[i + 1]);
                let olcek = 1.0 / (1.0 - oran as f64);
                let v: Vec<f32> = mk.iter().map(|&x| (x as f64 * olcek) as f32).collect();
                t.yukle(bg, m_t, &v);
            }
        }
        let mut boyutlar = Vec::with_capacity(adimlar.len());
        for (j, adim) in adimlar.iter().enumerate() {
            if let Adim::Gecis { ayar, .. } = adim {
                let (bayt, boy) = ayar(bi);
                let o = j * ayar_adimi as usize;
                ayar_veri[o..o + AYAR_BAYT].copy_from_slice(&bayt);
                boyutlar.push(boy);
            } else {
                boyutlar.push([0, 0, 0]);
            }
        }
        bg.kuyruk.write_buffer(&ayar_t, 0, &ayar_veri);
        let mut kod = bg
            .cihaz
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("turk_egitim_batch"),
            });
        for (j, adim) in adimlar.iter().enumerate() {
            match adim {
                Adim::Gecis { hat, grup, .. } => {
                    let mut gecis = kod.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: None,
                        timestamp_writes: None,
                    });
                    gecis.set_pipeline(hat);
                    gecis.set_bind_group(0, grup, &[(j as u64 * ayar_adimi) as u32]);
                    let [x, y, z] = boyutlar[j];
                    gecis.dispatch_workgroups(x, y, z);
                }
                Adim::Kopya {
                    kaynak,
                    hedef,
                    bayt,
                } => {
                    let n = bayt(bi);
                    if n > 0 {
                        kod.copy_buffer_to_buffer(&t.liste[*kaynak], 0, &t.liste[*hedef], 0, n);
                    }
                }
            }
        }
        bg.kuyruk.submit(Some(kod.finish()));
    }

    // --- Sonuçları indir ---------------------------------------------------
    let mut parcalar: Vec<usize> = vec![olcum];
    for y in yogun.iter().flatten().filter(|y| y.egitilebilir) {
        parcalar.extend([y.w, y.b]);
        parcalar.extend([y.d.mw, y.d.mb, y.d.vw, y.d.vb].into_iter().flatten());
    }
    let veri = indir(bg, &t, &parcalar)?;
    let mut parca = veri.into_iter();
    let olcumler = parca.next().expect("ölçüm var");
    let kayiplar: Vec<f64> = (0..n_batch).map(|b| f64::from(olcumler[2 * b])).collect();
    let normlar: Vec<f64> = (0..n_batch)
        .map(|b| f64::from(olcumler[2 * b + 1]).sqrt())
        .collect();

    let dizi = |v: Vec<f32>, r: usize, c: usize| -> Result<Array2<Float>> {
        Array2::from_shape_vec((r, c), v.into_iter().map(|x| x as Float).collect()).map_err(hata)
    };
    let mut agirliklar = Vec::with_capacity(katman_sayisi);
    let mut yeni_opt = g.opt.clone();
    yeni_opt.iterations = g.opt.iterations + n_batch as u64;
    let mut durumlar: Vec<KatmanDurumu> = g
        .opt
        .katmanlar
        .iter()
        .filter(|d| !matches!(yogun.get(d.katman), Some(Some(y)) if y.egitilebilir))
        .cloned()
        .collect();
    for (i, k) in g.katmanlar.iter().enumerate() {
        match (k.agirlik(), &yogun[i]) {
            (Some((w, ..)), Some(y)) if y.egitilebilir => {
                let (wi, wo) = w.dim();
                let w_y = dizi(parca.next().expect("W"), wi, wo)?;
                let b_y = dizi(parca.next().expect("b"), 1, wo)?;
                let mut al = |var: bool, r, c| -> Result<Array2<Float>> {
                    if var {
                        dizi(parca.next().expect("durum"), r, c)
                    } else {
                        Ok(Array2::zeros((r, c)))
                    }
                };
                let m_w = al(y.d.mw.is_some(), wi, wo)?;
                let m_b = al(y.d.mb.is_some(), 1, wo)?;
                let v_w = al(y.d.vw.is_some(), wi, wo)?;
                let v_b = al(y.d.vb.is_some(), 1, wo)?;
                if bir || iki {
                    durumlar.push(KatmanDurumu {
                        katman: i,
                        m_w,
                        m_b,
                        v_w,
                        v_b,
                        t: match opt {
                            OptTuru::Adam { .. } => y.d.t + n_batch as i32,
                            OptTuru::Sgd { .. } => y.d.t,
                        },
                    });
                }
                agirliklar.push(Some((w_y, b_y)));
            }
            _ => agirliklar.push(None),
        }
    }
    durumlar.sort_by_key(|d| d.katman);
    yeni_opt.katmanlar = durumlar;
    EPOCH_SAYACI.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(EpochSonucu {
        agirliklar,
        opt: yeni_opt,
        kayiplar,
        normlar,
    })
}

fn t_boyut(t: &Tamponlar, i: usize) -> usize {
    t.adet[i]
}

/// Tamponları tek okuma tamponuna kopyalar ve f32 olarak döndürür.
fn indir(bg: &Baglam, t: &Tamponlar, parcalar: &[usize]) -> Result<Vec<Vec<f32>>> {
    let boyutlar: Vec<u64> = parcalar.iter().map(|&i| t.adet[i] as u64 * 4).collect();
    let toplam: u64 = boyutlar.iter().sum();
    let okuma = bg.cihaz.create_buffer(&wgpu::BufferDescriptor {
        label: Some("turk_egitim_okuma"),
        size: toplam.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut kod = bg
        .cihaz
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("turk_egitim_indir"),
        });
    let mut ofs = 0;
    for (&i, &b) in parcalar.iter().zip(&boyutlar) {
        if b > 0 {
            kod.copy_buffer_to_buffer(&t.liste[i], 0, &okuma, ofs, b);
        }
        ofs += b;
    }
    bg.kuyruk.submit(Some(kod.finish()));
    let (gonder, al) = std::sync::mpsc::channel();
    okuma.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = gonder.send(r);
    });
    bg.cihaz
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(hata)?;
    al.recv().map_err(hata)?.map_err(hata)?;
    let sonuc = {
        let gorunum = okuma.get_mapped_range(..).map_err(hata)?;
        let (d, _) = gorunum.as_chunks::<4>();
        let mut ofs = 0usize;
        boyutlar
            .iter()
            .map(|&b| {
                let n = (b / 4) as usize;
                let v = d[ofs..ofs + n]
                    .iter()
                    .map(|x| f32::from_le_bytes(*x))
                    .collect();
                ofs += n;
                v
            })
            .collect()
    };
    okuma.unmap();
    Ok(sonuc)
}

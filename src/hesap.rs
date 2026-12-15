//! Hesaplama arka ucu: matris çarpımını seçili cihazda yapar.
//!
//! Katmanlar matris çarpımı için `ndarray`'in `dot` yöntemi yerine
//! [`carp`] kullanır. Hangi cihazın kullanılacağı iş parçacığına bağlı
//! "etkin cihaz"dan okunur; `Sequential` bunu ileri ve geri yayılım boyunca
//! modelin cihazına ayarlar ([`kapsam`]). Katman tek başına kullanıldığında
//! etkin cihaz `cpu`'dur.
//!
//! - **cpu**: `matrixmultiply` (çalışma anında AVX/FMA seçen SIMD çekirdekleri),
//!   tek iş parçacığı.
//! - **paralel**: aynı çekirdek, satır blokları Rayon ile çekirdeklere dağıtılır.
//!   Her çıktı elemanı aynı sırayla toplandığı için sonuç `cpu` ile **bit bit
//!   aynıdır**. Küçük çarpımlar (bkz. [`PARALEL_ESIGI`]) tek iş parçacığında kalır.
//! - **gpu**: yalnızca GPU'lu derlemede ve gerçek bir GPU bulunduğunda.
//!   `--features gpu`: wgpu (Vulkan / DX12 / Metal; AMD, NVIDIA, Intel, Apple),
//!   GPU'da f32 hesaplanır. `--features cuda`: NVIDIA cuBLAS. İkisi birden
//!   derlenmişse önce CUDA denenir. Veri her çağrıda GPU'ya
//!   kopyalanıp geri alınır; bu yüzden [`GPU_ESIGI`] altındaki küçük çarpımlar
//!   CPU'da (paralel) kalır. GPU sonucu CPU ile kayan nokta yuvarlaması
//!   kadar farklı olabilir (toplama sırası farklıdır).

use std::cell::Cell;

use ndarray::{Array2, ArrayView2};

use crate::cihaz::Cihaz;
use crate::dtype::Float;
use crate::error::Result;

/// `m·k·n` bu değerin altındaysa `paralel` cihaz da tek iş parçacığı kullanır
/// (iş parçacığı başlatma maliyeti kazancı aşar).
pub const PARALEL_ESIGI: usize = 1 << 15;

/// Varsayılan GPU eşiği: `m·k·n` bu değerin altındaysa `gpu` cihazı çarpımı
/// CPU'da (paralel) yapar, çünkü GPU'ya kopyalama maliyeti küçük çarpımlarda
/// hesaptan uzun sürer. [`gpu_esigini_ayarla`] ile değiştirilebilir.
pub const GPU_ESIGI: usize = 1 << 21;

static GPU_ESIK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(GPU_ESIGI);

/// GPU eşiğini değiştirir (bütün süreç için). `0`: GPU varken her çarpım
/// GPU'da yapılır (eşdeğerlik testleri bunu kullanır).
pub fn gpu_esigini_ayarla(esik: usize) {
    GPU_ESIK.store(esik, std::sync::atomic::Ordering::Relaxed);
}

/// Geçerli GPU eşiği.
pub fn gpu_esigi() -> usize {
    GPU_ESIK.load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    static ETKIN: Cell<Cihaz> = const { Cell::new(Cihaz::Cpu) };
}

/// Bu iş parçacığındaki etkin hesaplama cihazı.
pub fn etkin_cihaz() -> Cihaz {
    ETKIN.with(|e| e.get())
}

/// Etkin cihazı geçici olarak değiştirir; döndürülen değer düşürülünce
/// önceki cihaz geri yüklenir.
#[must_use = "kapsam düşürülünce önceki cihaz geri gelir"]
pub fn kapsam(cihaz: Cihaz) -> CihazKapsami {
    let onceki = ETKIN.with(|e| e.replace(cihaz));
    CihazKapsami { onceki }
}

/// [`kapsam`] tarafından döndürülür.
pub struct CihazKapsami {
    onceki: Cihaz,
}

impl Drop for CihazKapsami {
    fn drop(&mut self) {
        ETKIN.with(|e| e.set(self.onceki));
    }
}

/// `a · b` matris çarpımı, etkin cihazda.
pub fn carp(a: &ArrayView2<Float>, b: &ArrayView2<Float>) -> Result<Array2<Float>> {
    carp_cihazda(etkin_cihaz(), a, b)
}

/// `a · b` matris çarpımı, verilen cihazda.
pub fn carp_cihazda(
    cihaz: Cihaz,
    a: &ArrayView2<Float>,
    b: &ArrayView2<Float>,
) -> Result<Array2<Float>> {
    boyut_denetle(a, b)?;
    match cihaz {
        Cihaz::Cpu => Ok(a.dot(b)),
        Cihaz::Paralel => Ok(paralel_carp(a, b)),
        Cihaz::Gpu => {
            if is_hacmi(a, b) < gpu_esigi() || !gpu_sigar(a, b) {
                Ok(paralel_carp(a, b))
            } else {
                gpu_carp(a, b)
            }
        }
    }
}

fn boyut_denetle(a: &ArrayView2<Float>, b: &ArrayView2<Float>) -> Result<()> {
    if a.ncols() != b.nrows() {
        return Err(crate::error::TurkError::ShapeMismatch(format!(
            "Matris çarpımı: {}x{} · {}x{} — iç boyutlar eşit olmalı",
            a.nrows(),
            a.ncols(),
            b.nrows(),
            b.ncols()
        )));
    }
    Ok(())
}

fn is_hacmi(a: &ArrayView2<Float>, b: &ArrayView2<Float>) -> usize {
    a.nrows()
        .saturating_mul(a.ncols())
        .saturating_mul(b.ncols())
}

/// Çok çekirdekli CPU çarpımı. Sonuç `a.dot(b)` ile bit bit aynıdır.
pub fn paralel_carp(a: &ArrayView2<Float>, b: &ArrayView2<Float>) -> Array2<Float> {
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        use ndarray::{linalg::general_mat_mul, Axis};
        use rayon::prelude::*;

        let m = a.nrows();
        let is_parcacigi = rayon::current_num_threads();
        if is_parcacigi < 2 || m < 16 || is_hacmi(a, b) < PARALEL_ESIGI {
            return a.dot(b);
        }
        // Satır blokları 8'in katı: matrixmultiply'ın mikro çekirdek döşemesi
        // bloklar arasında aynı kalır.
        let blok = m.div_ceil(is_parcacigi).div_ceil(8) * 8;
        let mut c = Array2::<Float>::zeros((m, b.ncols()));
        c.axis_chunks_iter_mut(Axis(0), blok)
            .into_par_iter()
            .zip(a.axis_chunks_iter(Axis(0), blok).into_par_iter())
            .for_each(|(mut c_blok, a_blok)| {
                general_mat_mul(1.0, &a_blok, b, 0.0, &mut c_blok);
            });
        c
    }
    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    {
        a.dot(b)
    }
}

/// GPU'nun bu derlemede ve bu makinede kullanılabilirlik durumu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuDurumu {
    /// Kütüphane `--features cuda` olmadan derlendi.
    Derlenmedi,
    /// CUDA derlendi ama GPU kullanılamıyor (sebep).
    Yok(String),
    /// Kullanılabilir GPU (aygıt adı).
    Var(String),
}

/// GPU durumunu döndürür. İlk çağrıda NVIDIA sürücüsü ve cuBLAS yüklenmeye
/// çalışılır; sonuç önbelleğe alınır.
pub fn gpu_durumu() -> GpuDurumu {
    #[allow(unused_mut)]
    let mut sebepler: Vec<String> = Vec::new();
    #[cfg(feature = "cuda")]
    match cuda::baglam() {
        Ok(b) => return GpuDurumu::Var(b.ad.clone()),
        Err(e) => sebepler.push(format!("CUDA: {e}")),
    }
    #[cfg(feature = "gpu")]
    match wgpu_arka::baglam() {
        Ok(b) => return GpuDurumu::Var(b.ad.clone()),
        Err(e) => sebepler.push(e.clone()),
    }
    if sebepler.is_empty() {
        GpuDurumu::Derlenmedi
    } else {
        GpuDurumu::Yok(sebepler.join("; "))
    }
}

/// GPU, bu boyuttaki çarpımı tek seferde alabilir mi? (wgpu tampon sınırı)
fn gpu_sigar(a: &ArrayView2<Float>, b: &ArrayView2<Float>) -> bool {
    #[cfg(feature = "cuda")]
    if cuda::baglam().is_ok() {
        return true;
    }
    #[cfg(feature = "gpu")]
    if wgpu_arka::baglam().is_ok() {
        return wgpu_arka::sigar(a, b);
    }
    let _ = (a, b);
    true
}

/// Son wgpu çarpımının süre dökümü (saniye): `[eşleme (yükleme tamponunu
/// CPU'ya açma beklemesi), yazma (geri kalan CPU hazırlığı: düzen kopyası,
/// tampon kurulumu, f32 çevirme ve yükleme tamponuna kopya), hesap
/// (GPU'ya kopya + çekirdek), geri okuma]`. Hazırlık = eşleme + yazma.
/// CUDA ya da wgpu'suz derlemede `None`.
pub fn son_gpu_dokumu() -> Option<[f64; 4]> {
    #[cfg(feature = "gpu")]
    {
        wgpu_arka::son_dokum()
    }
    #[cfg(not(feature = "gpu"))]
    {
        None
    }
}

/// Son wgpu çarpımının GPU saatiyle ölçülen süreleri (saniye): `[yükleme
/// kopyası (RAM/yükleme tamponu → GPU tamponları), çekirdek, sonuç kopyası]`.
/// Kart zaman damgası desteklemiyorsa ya da wgpu'suz derlemede `None`.
pub fn son_gpu_zamani() -> Option<[f64; 3]> {
    #[cfg(feature = "gpu")]
    {
        wgpu_arka::son_gpu_zamani()
    }
    #[cfg(not(feature = "gpu"))]
    {
        None
    }
}

/// GPU (wgpu) zaman damgası destekliyor mu?
pub fn gpu_zaman_damgasi_var() -> bool {
    #[cfg(feature = "gpu")]
    {
        wgpu_arka::zaman_damgasi_var()
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// `a · b` çarpımını eşik gözetmeden GPU'da yapar. GPU yoksa hata döner.
pub fn gpu_carp(a: &ArrayView2<Float>, b: &ArrayView2<Float>) -> Result<Array2<Float>> {
    boyut_denetle(a, b)?;
    #[cfg(feature = "cuda")]
    if cuda::baglam().is_ok() {
        return cuda::carp(a, b);
    }
    #[cfg(feature = "gpu")]
    if wgpu_arka::baglam().is_ok() {
        return wgpu_arka::carp(a, b);
    }
    match gpu_durumu() {
        GpuDurumu::Derlenmedi => Err(crate::error::TurkError::RuntimeError(
            crate::cihaz::GPU_DERLENMEDI.into(),
        )),
        GpuDurumu::Yok(sebep) | GpuDurumu::Var(sebep) => Err(
            crate::error::TurkError::RuntimeError(format!("GPU kullanılamıyor: {sebep}")),
        ),
    }
}

#[cfg(feature = "gpu")]
#[path = "hesap_wgpu.rs"]
mod wgpu_arka;

/// Kalıcı GPU tensörleri ve tek gönderimde çıkarım (wgpu).
#[cfg(feature = "gpu")]
#[path = "hesap_gpu.rs"]
pub mod gpu;

/// GPU işi wgpu ile mi yapılıyor? (CUDA derlenmiş ve çalışıyorsa önce o
/// kullanılır; o zaman wgpu'ya özgü kalıcı tensör yolu devre dışıdır.)
#[cfg(feature = "gpu")]
pub fn wgpu_etkin() -> bool {
    #[cfg(feature = "cuda")]
    if cuda::baglam().is_ok() {
        return false;
    }
    wgpu_arka::baglam().is_ok()
}

/// `turk cihaz olc` satırı: bir cihazda matris çarpımı ölçümü ve doğruluğu.
#[derive(Debug, Clone)]
pub struct OlcumSatiri {
    pub cihaz: Cihaz,
    /// Tek çarpımın ortanca süresi (saniye).
    pub sure: f64,
    /// Saniyedeki kayan nokta işlemi (milyar).
    pub gflops: f64,
    /// CPU sonucuna göre en büyük göreli fark.
    pub fark: f64,
}

/// `boyut×boyut` matris çarpımını kullanılabilir her cihazda `tekrar` kez
/// ölçer ve sonucu CPU ile karşılaştırır. GPU ölçümü eşik gözetmeden
/// doğrudan GPU'da yapılır (veri kopyalama dahil).
// Float f64 derlemesinde `as f64` dönüşümü etkisizdir, f32'de gereklidir.
#[allow(clippy::unnecessary_cast)]
pub fn cihaz_olcumu(boyut: usize, tekrar: usize) -> Result<Vec<OlcumSatiri>> {
    use rand::{Rng, SeedableRng};
    let mut g = rand::rngs::StdRng::seed_from_u64(42);
    let a = Array2::<Float>::from_shape_fn((boyut, boyut), |_| g.gen_range(-1.0..1.0));
    let b = Array2::<Float>::from_shape_fn((boyut, boyut), |_| g.gen_range(-1.0..1.0));
    let referans = a.dot(&b);
    let olcek = referans
        .iter()
        .fold(0.0 as Float, |m, v| m.max(v.abs()))
        .max(1e-30);

    let mut cihazlar = vec![Cihaz::Cpu];
    if Cihaz::paralel_secilebilir() {
        cihazlar.push(Cihaz::Paralel);
    }
    if Cihaz::gpu_secilebilir() {
        cihazlar.push(Cihaz::Gpu);
    }
    let mut satirlar = Vec::new();
    for cihaz in cihazlar {
        let calistir = || match cihaz {
            Cihaz::Gpu => gpu_carp(&a.view(), &b.view()),
            c => carp_cihazda(c, &a.view(), &b.view()),
        };
        let sonuc = calistir()?; // ısınma (GPU'da bağlam ve cuBLAS kurulumu)
        let mut sureler = Vec::with_capacity(tekrar.max(1));
        for _ in 0..tekrar.max(1) {
            let t = std::time::Instant::now();
            std::hint::black_box(calistir()?);
            sureler.push(t.elapsed().as_secs_f64());
        }
        sureler.sort_by(|x, y| x.total_cmp(y));
        let sure = sureler[sureler.len() / 2];
        let fark = sonuc
            .iter()
            .zip(referans.iter())
            .fold(0.0 as Float, |m, (x, y)| m.max((x - y).abs()))
            / olcek;
        satirlar.push(OlcumSatiri {
            cihaz,
            sure,
            gflops: gflops(boyut, sure),
            fark: fark as f64,
        });
    }
    Ok(satirlar)
}

/// [`cihaz_olcumu`] sonucunu tablo olarak biçimlendirir.
/// RAM ↔ GPU kopya hızı çok düşükse uyarı metni. Masaüstü kartlarda PCIe 3.0
/// x8 bile ~7 GB/s taşır; 2 GB/s altı genellikle kartın yanlış yuvada (az hat
/// ya da eski PCIe sürümü) çalıştığını gösterir. RX 6600 chipset yuvasında
/// "x2 2.0" ile 0.8 GB/s ölçüldü. Küçük çarpımlarda sabit maliyet baskın
/// olduğundan uyarı yalnızca ≥ 1024 boyutta verilir.
fn pcie_uyarisi(boyut: usize, gb_s: f64) -> String {
    if boyut >= 1024 && gb_s < 2.0 {
        format!(
            "  UYARI: RAM ↔ GPU kopyası {gb_s:.1} GB/s; PCIe bağlantısı yavaş görünüyor. \
             Kartın işlemciye bağlı x16 yuvada olduğunu kontrol edin (GPU-Z: Bus Interface).\n"
        )
    } else {
        String::new()
    }
}

/// `boyut`³ çarpımın `sure` saniyedeki hızı (GFLOPS).
/// Hiçbir PCIe bağlantısının (5.0 x16 ≈ 63 GB/s) ulaşamayacağı kopya hızı.
/// Yükleme kopyası bundan hızlıysa yükleme tamponu ekran kartı belleğindedir
/// (Vulkan'da sık): GPU saati yalnızca GPU içi kopyayı ölçer, PCIe aktarımı
/// CPU'nun "yazma" süresine düşer.
const PCIE_UST_SINIRI_GB_S: f64 = 64.0;

/// Yükleme kopyasının açıklaması ve PCIe uyarısı için kullanılacak hız.
fn yukleme_aciklamasi(yukleme_hizi: f64, okuma_hizi: f64) -> (String, f64) {
    if yukleme_hizi > PCIE_UST_SINIRI_GB_S {
        (
            "GPU içi; PCIe aktarımı \"yazma\" süresinde".into(),
            okuma_hizi,
        )
    } else {
        (
            format!("{yukleme_hizi:.1} GB/s"),
            yukleme_hizi.min(okuma_hizi),
        )
    }
}

fn gflops(boyut: usize, sure: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let islem = 2.0 * (boyut as f64).powi(3);
    islem / sure.max(1e-12) / 1e9
}

pub fn olcum_metni(boyut: usize, satirlar: &[OlcumSatiri]) -> String {
    let hassasiyet = if std::mem::size_of::<Float>() == 4 {
        "f32"
    } else {
        "f64"
    };
    let cpu = satirlar.first().map(|s| s.sure).unwrap_or(0.0);
    let mut out = format!("Matris çarpımı {boyut}x{boyut} ({hassasiyet}), ortanca süre:\n");
    for s in satirlar {
        out.push_str(&format!(
            "  {:<12} {:>9.2} ms  {:>8.1} GFLOPS  {:>5.2}x  CPU'dan fark {:.1e}\n",
            s.cihaz.ad(),
            s.sure * 1e3,
            s.gflops,
            cpu / s.sure.max(1e-12),
            s.fark
        ));
    }
    match gpu_durumu() {
        GpuDurumu::Var(ad) => {
            out.push_str(&format!("  GPU: {ad}\n"));
            if let Some([esleme, yazma, hesap, okuma]) = son_gpu_dokumu() {
                out.push_str(&format!(
                    "  Son GPU çarpımı: hazırlık {:.2} ms (eşleme {:.2}, yazma {:.2}), \
                     hesap {:.2} ms, geri okuma {:.2} ms\n",
                    (esleme + yazma) * 1e3,
                    esleme * 1e3,
                    yazma * 1e3,
                    hesap * 1e3,
                    okuma * 1e3
                ));
                match son_gpu_zamani() {
                    Some([kopya, cekirdek, sonuc]) => {
                        // f32: A ve B yüklenir (2·n²), C okunur (n²).
                        #[allow(clippy::cast_precision_loss)]
                        let matris_bayt = (boyut * boyut * 4) as f64;
                        let yukleme_hizi = 2.0 * matris_bayt / kopya.max(1e-12) / 1e9;
                        let okuma_hizi = matris_bayt / sonuc.max(1e-12) / 1e9;
                        let (yukleme, pcie_hizi) = yukleme_aciklamasi(yukleme_hizi, okuma_hizi);
                        out.push_str(&format!(
                            "  GPU saati: yükleme kopyası {:.2} ms ({yukleme}), çekirdek {:.2} ms \
                             ({:.0} GFLOPS), sonuç kopyası {:.2} ms ({:.1} GB/s)\n",
                            kopya * 1e3,
                            cekirdek * 1e3,
                            gflops(boyut, cekirdek),
                            sonuc * 1e3,
                            okuma_hizi
                        ));
                        out.push_str(&pcie_uyarisi(boyut, pcie_hizi));
                    }
                    None if !gpu_zaman_damgasi_var() => {
                        out.push_str("  GPU saati: bu kart / sürücü zaman damgası desteklemiyor\n")
                    }
                    None => {}
                }
            }
        }
        GpuDurumu::Yok(sebep) => out.push_str(&format!("  GPU ölçülmedi: {sebep}\n")),
        GpuDurumu::Derlenmedi => {
            out.push_str("  GPU ölçülmedi: bu derleme GPU'suz (--features gpu ya da cuda)\n")
        }
    }
    out
}

#[cfg(feature = "cuda")]
mod cuda {
    //! cuBLAS ile GPU matris çarpımı. Kütüphaneler çalışma anında yüklenir.

    use std::sync::{Arc, Mutex, OnceLock};

    use cudarc::cublas::{sys::cublasOperation_t, CudaBlas, Gemm, GemmConfig};
    use cudarc::driver::{CudaContext, CudaStream};
    use ndarray::{Array2, ArrayView2};

    use crate::dtype::Float;
    use crate::error::{Result, TurkError};

    pub(super) struct Baglam {
        pub ad: String,
        akis: Arc<CudaStream>,
        blas: Mutex<CudaBlas>,
    }

    static BAGLAM: OnceLock<std::result::Result<Baglam, String>> = OnceLock::new();

    pub(super) fn baglam() -> std::result::Result<&'static Baglam, &'static String> {
        BAGLAM
            .get_or_init(|| {
                // cudarc kütüphane bulunamazsa panik verir; önce varlığını
                // denetle, yine de beklenmedik bir panik olursa hataya çevir.
                std::panic::catch_unwind(kur).unwrap_or_else(|_| {
                    Err("CUDA kütüphaneleri yüklenirken beklenmedik hata".into())
                })
            })
            .as_ref()
    }

    fn kur() -> std::result::Result<Baglam, String> {
        // SAFETY: yalnızca paylaşımlı kütüphanenin açılıp açılamadığını dener.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err("NVIDIA sürücüsü bulunamadı".into());
        }
        if !unsafe { cudarc::cublas::sys::is_culib_present() } {
            return Err("CUDA 12 cuBLAS bulunamadı".into());
        }
        let sayi = CudaContext::device_count().map_err(|e| format!("CUDA başlatılamadı: {e}"))?;
        if sayi < 1 {
            return Err("NVIDIA GPU bulunamadı".into());
        }
        let ctx = CudaContext::new(0).map_err(|e| format!("GPU 0 açılamadı: {e}"))?;
        let ad = format!(
            "{} (CUDA, cuBLAS)",
            ctx.name().unwrap_or_else(|_| "NVIDIA GPU".into())
        );
        let akis = ctx.default_stream();
        let blas = CudaBlas::new(akis.clone()).map_err(|e| format!("cuBLAS başlatılamadı: {e}"))?;
        Ok(Baglam {
            ad,
            akis,
            blas: Mutex::new(blas),
        })
    }

    fn hata(e: impl std::fmt::Display) -> TurkError {
        TurkError::RuntimeError(format!("GPU hatası: {e}"))
    }

    pub(super) fn carp(a: &ArrayView2<Float>, b: &ArrayView2<Float>) -> Result<Array2<Float>> {
        let bg =
            baglam().map_err(|e| TurkError::RuntimeError(format!("GPU kullanılamıyor: {e}")))?;
        let (m, k) = a.dim();
        let n = b.ncols();
        if m == 0 || n == 0 || k == 0 {
            return Ok(Array2::zeros((m, n)));
        }
        let boyut = |x: usize| i32::try_from(x).map_err(|_| hata("matris cuBLAS için çok büyük"));
        let (mi, ni, ki) = (boyut(m)?, boyut(n)?, boyut(k)?);

        let a_s = a.as_standard_layout();
        let b_s = b.as_standard_layout();
        let a_d = bg
            .akis
            .clone_htod(a_s.as_slice().expect("standart düzen"))
            .map_err(hata)?;
        let b_d = bg
            .akis
            .clone_htod(b_s.as_slice().expect("standart düzen"))
            .map_err(hata)?;
        let mut c_d = bg.akis.alloc_zeros::<Float>(m * n).map_err(hata)?;

        // Satır öncelikli C = A·B, sütun öncelikli Cᵀ = Bᵀ·Aᵀ demektir:
        // satır öncelikli B tamponu sütun öncelikli Bᵀ'dir (ld = n).
        let cfg = GemmConfig::<Float> {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: ni,
            n: mi,
            k: ki,
            alpha: 1.0,
            lda: ni,
            ldb: ki,
            beta: 0.0,
            ldc: ni,
        };
        {
            let blas = bg
                .blas
                .lock()
                .map_err(|_| hata("cuBLAS kilidi zehirlendi"))?;
            // SAFETY: tampon boyutları m·k, k·n ve m·n; lda/ldb/ldc yukarıdaki
            // satır öncelikli düzenle tutarlı.
            unsafe { blas.gemm(cfg, &b_d, &a_d, &mut c_d) }.map_err(hata)?;
        }
        let c = bg.akis.clone_dtoh(&c_d).map_err(hata)?;
        Array2::from_shape_vec((m, n), c).map_err(hata)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use rand::{Rng, SeedableRng};

    fn rastgele(r: usize, c: usize, tohum: u64) -> Array2<Float> {
        let mut g = rand::rngs::StdRng::seed_from_u64(tohum);
        Array2::from_shape_fn((r, c), |_| g.gen_range(-1.0..1.0))
    }

    #[test]
    fn paralel_carpim_cpu_ile_bit_bit_ayni() {
        // Blok sınırına denk gelmeyen satır sayıları ve devrik görünümler dahil
        for &(m, k, n) in &[
            (128, 784, 256),
            (257, 63, 129),
            (37, 300, 17),
            (1000, 10, 64),
        ] {
            let a = rastgele(m, k, 1);
            let b = rastgele(k, n, 2);
            assert_eq!(paralel_carp(&a.view(), &b.view()), a.dot(&b), "{m}x{k}x{n}");
            let at = rastgele(k, m, 3);
            assert_eq!(
                paralel_carp(&at.t(), &b.view()),
                at.t().dot(&b),
                "devrik {m}x{k}x{n}"
            );
        }
    }

    #[test]
    fn kapsam_onceki_cihazi_geri_yukler() {
        assert_eq!(etkin_cihaz(), Cihaz::Cpu);
        {
            let _k = kapsam(Cihaz::Paralel);
            assert_eq!(etkin_cihaz(), Cihaz::Paralel);
            {
                let _i = kapsam(Cihaz::Cpu);
                assert_eq!(etkin_cihaz(), Cihaz::Cpu);
            }
            assert_eq!(etkin_cihaz(), Cihaz::Paralel);
        }
        assert_eq!(etkin_cihaz(), Cihaz::Cpu);
    }

    #[test]
    fn boyut_uyusmazligi_hata() {
        let a = rastgele(3, 4, 1);
        let b = rastgele(5, 2, 2);
        assert!(carp(&a.view(), &b.view()).is_err());
        assert!(carp_cihazda(Cihaz::Paralel, &a.view(), &b.view()).is_err());
    }

    #[test]
    fn olcum_her_cihazda_dogru_sonuc_verir() {
        let satirlar = cihaz_olcumu(64, 2).unwrap();
        assert_eq!(satirlar[0].cihaz, Cihaz::Cpu);
        for s in &satirlar {
            assert!(s.sure > 0.0 && s.gflops > 0.0);
            match s.cihaz {
                Cihaz::Gpu => assert!(s.fark < 1e-4, "{s:?}"),
                _ => assert_eq!(s.fark, 0.0, "{s:?}"),
            }
        }
        let metin = olcum_metni(64, &satirlar);
        assert!(metin.contains("CPU"), "{metin}");
    }

    #[test]
    fn gpu_ici_yukleme_kopyasi_pcie_hizi_sayilmaz() {
        // RX 6600, Vulkan: 2048² f32 iki matris 0.4 ms'de (≈84 GB/s) GPU içinde
        let (metin, hiz) = yukleme_aciklamasi(84.0, 6.0);
        assert!(metin.contains("GPU içi"), "{metin}");
        assert_eq!(hiz, 6.0);
        // DX12: yükleme gerçekten PCIe'den
        let (metin, hiz) = yukleme_aciklamasi(6.5, 6.7);
        assert_eq!(metin, "6.5 GB/s");
        assert_eq!(hiz, 6.5);
        let (_, hiz) = yukleme_aciklamasi(120.0, 0.8);
        assert!(!pcie_uyarisi(2048, hiz).is_empty());
    }

    #[test]
    fn pcie_uyarisi_yalnizca_yavas_buyuk_kopyada() {
        assert!(pcie_uyarisi(2048, 0.8).contains("PCIe"));
        assert!(pcie_uyarisi(2048, 6.5).is_empty());
        assert!(pcie_uyarisi(256, 0.1).is_empty());
    }

    #[test]
    fn gpu_yoksa_durust_hata() {
        if let GpuDurumu::Var(ad) = gpu_durumu() {
            eprintln!("GPU var ({ad}); bu test yalnızca GPU'suz makinede anlamlı");
            return;
        }
        let a = rastgele(4, 4, 1);
        let e = gpu_carp(&a.view(), &a.view()).unwrap_err().to_string();
        assert!(e.contains("GPU"), "{e}");
    }
}

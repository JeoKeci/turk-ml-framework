//! wgpu ile taşınabilir GPU matris çarpımı (Vulkan / DX12 / Metal).
//!
//! AMD, NVIDIA, Intel ve Apple GPU'larında çalışır. WGSL'de f64 olmadığı için
//! GPU'da f32 hesaplanır; `Float = f64` derlemesinde veri f32'ye çevrilir ve
//! sonuç geri f64'e alınır (bir kez uyarı verilir).
//!
//! Yazılımsal sürücüler (ör. Mesa llvmpipe/lavapipe) gerçek GPU değildir ve
//! varsayılan olarak reddedilir. Yalnızca test için
//! `TURK_YAZILIM_GPU=1` ile kabul edilir; o zaman cihaz adı bunu açıkça yazar.

use std::sync::{Once, OnceLock};

use ndarray::{Array2, ArrayView2};

use crate::dtype::Float;
use crate::error::{Result, TurkError};

/// Yazılımsal (CPU üzerinde çalışan) sürücüyü test için kabul ettiren değişken.
pub const YAZILIM_GPU_DEGISKENI: &str = "TURK_YAZILIM_GPU";

pub(super) struct Baglam {
    pub ad: String,
    pub(super) cihaz: wgpu::Device,
    pub(super) kuyruk: wgpu::Queue,
    hat: wgpu::ComputePipeline,
    duzen: wgpu::BindGroupLayout,
    pub(super) en_buyuk_tampon: u64,
    /// Çağrılar arasında yeniden kullanılan tamponlar. Her çağrıda GPU belleği
    /// ayırmak (ve wgpu'nun sıfırlaması) RX 6600'de 2048³ çarpımda hazırlığı
    /// 110 ms'ye çıkarıyordu.
    tamponlar: std::sync::Mutex<Tamponlar>,
    /// GPU zaman damgaları (kart `TIMESTAMP_QUERY` destekliyorsa).
    zaman: Option<Zaman>,
}

/// GPU saatinden ölçüm: 4 zaman damgası (yükleme kopyası öncesi, çekirdek
/// başı, çekirdek sonu, sonuç kopyası sonrası).
struct Zaman {
    kume: wgpu::QuerySet,
    cozum: wgpu::Buffer,
    okuma: wgpu::Buffer,
    /// Bir zaman damgası adımının nanosaniye karşılığı.
    periyot: f64,
}

const ZAMAN_SAYISI: u32 = 4;

#[derive(Default)]
struct Tamponlar {
    a: Option<wgpu::Buffer>,
    b: Option<wgpu::Buffer>,
    c: Option<wgpu::Buffer>,
    okuma: Option<wgpu::Buffer>,
    boyut: Option<wgpu::Buffer>,
    /// Kalıcı yükleme tamponu (MAP_WRITE). `queue.write_buffer` her çağrıda
    /// yeni bir ara tampon ayırıyordu: RX 6600'de 2048³ için 63 ms.
    yukleme: Option<wgpu::Buffer>,
}

/// `yer` en az `bayt` büyüklüğünde değilse yenisini (2'nin kuvveti) ayırır.
fn tampon_al<'a>(
    cihaz: &wgpu::Device,
    yer: &'a mut Option<wgpu::Buffer>,
    bayt: u64,
    kullanim: wgpu::BufferUsages,
    ad: &str,
    sinir: u64,
) -> &'a wgpu::Buffer {
    let yetersiz = yer.as_ref().is_none_or(|t| t.size() < bayt);
    if yetersiz {
        *yer = Some(cihaz.create_buffer(&wgpu::BufferDescriptor {
            label: Some(ad),
            // Büyümeye yer bırak, ama cihaz sınırını aşma
            size: bayt.max(16).next_power_of_two().min(sinir).max(bayt),
            usage: kullanim,
            mapped_at_creation: false,
        }));
    }
    yer.as_ref().expect("az önce ayrıldı")
}

static BAGLAM: OnceLock<std::result::Result<Baglam, String>> = OnceLock::new();

/// Son GPU çarpımının süre dökümü (saniye): eşleme (yükleme tamponunu
/// CPU'ya açma beklemesi), yazma (geri kalan CPU hazırlığı: düzen kopyası,
/// tampon kurulumu, f32 çevirme ve yükleme tamponuna kopya), hesap
/// (GPU'ya kopya + çekirdek + sonuç kopyası), geri okuma.
static SON_DOKUM: std::sync::Mutex<Option<[f64; 4]>> = std::sync::Mutex::new(None);

pub(super) fn son_dokum() -> Option<[f64; 4]> {
    *SON_DOKUM.lock().unwrap_or_else(|e| e.into_inner())
}

/// Son çarpımın GPU saatiyle ölçülen süreleri (saniye): yükleme kopyası,
/// çekirdek, sonuç kopyası. Kart zaman damgası desteklemiyorsa `None`.
static SON_GPU_ZAMANI: std::sync::Mutex<Option<[f64; 3]>> = std::sync::Mutex::new(None);

pub(super) fn son_gpu_zamani() -> Option<[f64; 3]> {
    *SON_GPU_ZAMANI.lock().unwrap_or_else(|e| e.into_inner())
}

/// Kart zaman damgası destekliyor mu? (GPU yoksa `false`.)
pub(super) fn zaman_damgasi_var() -> bool {
    baglam().is_ok_and(|bg| bg.zaman.is_some())
}

pub(super) fn baglam() -> std::result::Result<&'static Baglam, &'static String> {
    BAGLAM
        .get_or_init(|| {
            std::panic::catch_unwind(|| pollster::block_on(kur()))
                .unwrap_or_else(|_| Err("GPU sürücüsü yüklenirken beklenmedik hata".into()))
        })
        .as_ref()
}

fn yazilim_kabul() -> bool {
    std::env::var(YAZILIM_GPU_DEGISKENI).is_ok_and(|v| v == "1")
}

async fn kur() -> std::result::Result<Baglam, String> {
    // WGPU_BACKEND (ör. "dx12", "vulkan") arka ucu seçmeye izin verir.
    let ornek =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle().with_env());
    let adaptor = ornek
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })
        .await
        .map_err(|_| "Vulkan / DX12 / Metal destekli GPU bulunamadı".to_string())?;
    let bilgi = adaptor.get_info();
    let yazilim = bilgi.device_type == wgpu::DeviceType::Cpu;
    if yazilim && !yazilim_kabul() {
        return Err(format!(
            "yalnızca yazılımsal sürücü bulundu ({}), gerçek GPU değil",
            bilgi.name
        ));
    }
    let ad = if yazilim {
        format!(
            "Yazılımsal GPU (test): {} ({:?})",
            bilgi.name, bilgi.backend
        )
    } else {
        format!("{} ({:?})", bilgi.name, bilgi.backend)
    };

    let sinirlar = adaptor.limits();
    // Zaman damgası isteğe bağlı: destekleyen kartta kopya ve çekirdek süresi
    // GPU saatinden ayrı ayrı ölçülür.
    let zaman_var = adaptor.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let (cihaz, kuyruk) = adaptor
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("turk"),
            required_limits: sinirlar.clone(),
            required_features: if zaman_var {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            },
            ..Default::default()
        })
        .await
        .map_err(|e| format!("GPU açılamadı: {e}"))?;

    let modul = cihaz.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("turk_matmul"),
        source: wgpu::ShaderSource::Wgsl(include_str!("hesap_matmul.wgsl").into()),
    });
    let depolama = |baglama: u32, salt_okunur: bool| wgpu::BindGroupLayoutEntry {
        binding: baglama,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage {
                read_only: salt_okunur,
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let duzen = cihaz.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("turk_matmul"),
        entries: &[
            depolama(0, true),
            depolama(1, true),
            depolama(2, false),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let hat_duzeni = cihaz.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("turk_matmul"),
        bind_group_layouts: &[Some(&duzen)],
        immediate_size: 0,
    });
    let hat = cihaz.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("turk_matmul"),
        layout: Some(&hat_duzeni),
        module: &modul,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let en_buyuk_tampon = sinirlar
        .max_storage_buffer_binding_size
        .min(sinirlar.max_buffer_size);
    let zaman = zaman_var.then(|| {
        let bayt = u64::from(ZAMAN_SAYISI) * 8;
        Zaman {
            kume: cihaz.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("turk_zaman"),
                ty: wgpu::QueryType::Timestamp,
                count: ZAMAN_SAYISI,
            }),
            cozum: cihaz.create_buffer(&wgpu::BufferDescriptor {
                label: Some("turk_zaman_cozum"),
                size: bayt,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            okuma: cihaz.create_buffer(&wgpu::BufferDescriptor {
                label: Some("turk_zaman_okuma"),
                size: bayt,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            periyot: f64::from(kuyruk.get_timestamp_period()),
        }
    });
    Ok(Baglam {
        ad,
        cihaz,
        kuyruk,
        hat,
        duzen,
        en_buyuk_tampon,
        tamponlar: std::sync::Mutex::new(Tamponlar::default()),
        zaman,
    })
}

fn hata(e: impl std::fmt::Display) -> TurkError {
    TurkError::RuntimeError(format!("GPU hatası: {e}"))
}

/// Bu matrisler GPU tampon sınırına sığıyor mu?
pub(super) fn sigar(a: &ArrayView2<Float>, b: &ArrayView2<Float>) -> bool {
    let Ok(bg) = baglam() else { return false };
    let en_buyuk = [a.len(), b.len(), a.nrows() * b.ncols()]
        .into_iter()
        .max()
        .unwrap_or(0) as u64
        * 4;
    en_buyuk <= bg.en_buyuk_tampon
}

/// Dört zaman damgasından üç aralığı (saniye) çıkarır. Damgalar sıralı
/// değilse (bazı sürücüler geçersiz değer yazabilir) `None`.
fn zaman_farklari(d: &[u64], periyot: f64) -> Option<[f64; 3]> {
    let [t0, t1, t2, t3] = *d else { return None };
    if !(t0 <= t1 && t1 <= t2 && t2 <= t3) || t3 == 0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let sn = |a: u64, b: u64| (b - a) as f64 * periyot * 1e-9;
    Some([sn(t0, t1), sn(t1, t2), sn(t2, t3)])
}

/// Paralel yazmada bir iş parçacığına düşen en az eleman sayısı.
const PARCA: usize = 1 << 16;

/// `kaynak`ı f32'ye çevirip eşlenmiş GPU belleğine yazar. Parçalar iş
/// parçacıklarına dağıtılır: hem f64→f32 çevirme hem de (çoğu zaman yazma
/// birleştirmeli) GPU belleğine kopya paralel yapılır.
fn f32_yaz(kaynak: &[Float], mut hedef: wgpu::WriteOnly<'_, [[u8; 4]]>) {
    use rayon::prelude::*;
    let mut parcalar = Vec::with_capacity(kaynak.len().div_ceil(PARCA));
    for k in kaynak.chunks(PARCA) {
        let (bu, kalan) = std::mem::take(&mut hedef).split_at(k.len());
        parcalar.push((k, bu));
        hedef = kalan;
    }
    // Her parça önce önbellekteki geçici diziye çevrilir, sonra tek bir
    // memcpy ile GPU belleğine yazılır: yazma birleştirmeli bellekte geniş,
    // sıralı yazmalar en hızlısıdır.
    parcalar
        .into_par_iter()
        .for_each_init(Vec::new, |gecici: &mut Vec<[u8; 4]>, (k, mut h)| {
            gecici.clear();
            #[allow(clippy::unnecessary_cast)] // f32 derlemesinde dönüşüm etkisiz
            gecici.extend(k.iter().map(|&x| (x as f32).to_le_bytes()));
            h.copy_from_slice(gecici);
        });
}

// f32 derlemesinde Float::from(f32) etkisizdir
#[allow(clippy::useless_conversion)]
pub(super) fn carp(a: &ArrayView2<Float>, b: &ArrayView2<Float>) -> Result<Array2<Float>> {
    let bg = baglam().map_err(|e| TurkError::RuntimeError(format!("GPU kullanılamıyor: {e}")))?;
    let (m, k) = a.dim();
    let n = b.ncols();
    if m == 0 || n == 0 || k == 0 {
        return Ok(Array2::zeros((m, n)));
    }
    if !sigar(a, b) {
        return Err(hata(format!(
            "{m}x{k}·{k}x{n} çarpımı GPU tampon sınırını ({} MB) aşıyor",
            bg.en_buyuk_tampon >> 20
        )));
    }
    if std::mem::size_of::<Float>() == 8 {
        static UYARI: Once = Once::new();
        UYARI.call_once(|| {
            log::warn!(
                "GPU (wgpu) f32 hesaplar: f64 derlemede matris çarpımları f32'ye çevrilir \
                 (göreli fark ~1e-6). Tam f32 için --features \"gpu f32\" ile derleyin."
            )
        });
    }
    let boyut = |x: usize| u32::try_from(x).map_err(|_| hata("matris GPU için çok büyük"));
    let (mu, nu, ku) = (boyut(m)?, boyut(n)?, boyut(k)?);

    let t0 = std::time::Instant::now();
    // Bitişik olmayan (ör. devrik) görünümler önce bitişik hale getirilir;
    // bitişik matrisler kopyalanmaz.
    let a_s = a.as_standard_layout();
    let b_s = b.as_standard_layout();
    let a_dilim = a_s.as_slice().ok_or_else(|| hata("A bitişik değil"))?;
    let b_dilim = b_s.as_slice().ok_or_else(|| hata("B bitişik değil"))?;
    let c_bayt = (m * n * 4) as u64;
    let boyutlar = [mu, nu, ku, 0u32];
    // SAFETY: u32 dizisi hizalı ve doldurma içermez.
    let boyut_bayt = unsafe { std::slice::from_raw_parts(boyutlar.as_ptr().cast::<u8>(), 16) };

    let mut tm = bg
        .tamponlar
        .lock()
        .map_err(|_| hata("tampon kilidi zehirlendi"))?;
    let Tamponlar {
        a: ta,
        b: tb,
        c: tc,
        okuma: tok,
        boyut: tu,
        yukleme: tyuk,
    } = &mut *tm;
    let depo = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let a_t = tampon_al(
        &bg.cihaz,
        ta,
        (a_dilim.len() * 4) as u64,
        depo,
        "A",
        bg.en_buyuk_tampon,
    );
    let b_t = tampon_al(
        &bg.cihaz,
        tb,
        (b_dilim.len() * 4) as u64,
        depo,
        "B",
        bg.en_buyuk_tampon,
    );
    let c_t = tampon_al(
        &bg.cihaz,
        tc,
        c_bayt,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        "C",
        bg.en_buyuk_tampon,
    );
    let okuma = tampon_al(
        &bg.cihaz,
        tok,
        c_bayt,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        "okuma",
        bg.en_buyuk_tampon,
    );
    let u_t = tampon_al(
        &bg.cihaz,
        tu,
        16,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        "boyut",
        bg.en_buyuk_tampon,
    );
    let a_bayt = (a_dilim.len() * 4) as u64;
    let b_bayt = (b_dilim.len() * 4) as u64;
    let yukleme = tampon_al(
        &bg.cihaz,
        tyuk,
        a_bayt + b_bayt,
        wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
        "yukleme",
        bg.en_buyuk_tampon,
    );
    let (t_esleme, t_yazma) = {
        // Boştaki tampon hemen eşlenir; bellek kalıcı olduğu için her çağrıda
        // yeni sayfa ayrılmaz.
        let t_esleme_basi = std::time::Instant::now();
        let (gonder, al) = std::sync::mpsc::channel();
        yukleme.map_async(wgpu::MapMode::Write, ..a_bayt + b_bayt, move |r| {
            let _ = gonder.send(r);
        });
        bg.cihaz
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(hata)?;
        al.recv().map_err(hata)?.map_err(hata)?;
        let mut gorunum = yukleme
            .get_mapped_range_mut(..a_bayt + b_bayt)
            .map_err(hata)?;
        // Eşleme yalnızca map_async beklemesidir; düzen kopyası ve tampon
        // kurulumu yazma (CPU hazırlığı) tarafına sayılır.
        let t_esleme = std::time::Instant::now() - t_esleme_basi;
        let (hedef, _) = gorunum.slice(..).into_chunks::<4>();
        let (a_hedef, b_hedef) = hedef.split_at(a_dilim.len());
        f32_yaz(a_dilim, a_hedef);
        f32_yaz(b_dilim, b_hedef);
        (t_esleme, std::time::Instant::now())
    };
    yukleme.unmap();
    bg.kuyruk.write_buffer(u_t, 0, boyut_bayt);
    // Tamponlar gerekenden büyük olabilir: bağlamalar tam boyutla sınırlanır.
    fn bagla(t: &wgpu::Buffer, bayt: u64) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: t,
            offset: 0,
            size: std::num::NonZeroU64::new(bayt),
        })
    }
    let grup = bg.cihaz.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("turk_matmul"),
        layout: &bg.duzen,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: bagla(a_t, (a_dilim.len() * 4) as u64),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: bagla(b_t, (b_dilim.len() * 4) as u64),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bagla(c_t, c_bayt),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: bagla(u_t, 16),
            },
        ],
    });

    let mut kodlayici = bg
        .cihaz
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    // Zaman damgaları yalnızca geçişlerin başına / sonuna yazılabilir
    // (TIMESTAMP_QUERY_INSIDE_ENCODERS gerekmesin diye): kopyaların önüne ve
    // arkasına boş birer geçiş konur.
    let damga = |bas: Option<u32>, son: Option<u32>| {
        bg.zaman.as_ref().map(|z| wgpu::ComputePassTimestampWrites {
            query_set: &z.kume,
            beginning_of_pass_write_index: bas,
            end_of_pass_write_index: son,
        })
    };
    if bg.zaman.is_some() {
        kodlayici.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("zaman_0"),
            timestamp_writes: damga(None, Some(0)),
        });
    }
    kodlayici.copy_buffer_to_buffer(yukleme, 0, a_t, 0, a_bayt);
    kodlayici.copy_buffer_to_buffer(yukleme, a_bayt, b_t, 0, b_bayt);
    {
        let mut gecis = kodlayici.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: damga(Some(1), Some(2)),
        });
        gecis.set_pipeline(&bg.hat);
        gecis.set_bind_group(0, &grup, &[]);
        gecis.dispatch_workgroups(nu.div_ceil(64), mu.div_ceil(64), 1);
    }
    kodlayici.copy_buffer_to_buffer(c_t, 0, okuma, 0, c_bayt);
    if let Some(z) = &bg.zaman {
        kodlayici.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("zaman_3"),
            timestamp_writes: damga(Some(3), None),
        });
        kodlayici.resolve_query_set(&z.kume, 0..ZAMAN_SAYISI, &z.cozum, 0);
        kodlayici.copy_buffer_to_buffer(&z.cozum, 0, &z.okuma, 0, z.okuma.size());
    }
    bg.kuyruk.submit(Some(kodlayici.finish()));

    bg.cihaz
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(hata)?;
    let t2 = std::time::Instant::now();
    let (gonder, al) = std::sync::mpsc::channel();
    okuma.map_async(wgpu::MapMode::Read, ..c_bayt, move |r| {
        let _ = gonder.send(r);
    });
    let zaman_al = bg.zaman.as_ref().map(|z| {
        let (gonder, al) = std::sync::mpsc::channel();
        z.okuma.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = gonder.send(r);
        });
        al
    });
    bg.cihaz
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(hata)?;
    al.recv().map_err(hata)?.map_err(hata)?;
    let gpu_zamani = match (&bg.zaman, zaman_al) {
        (Some(z), Some(al)) => {
            al.recv().map_err(hata)?.map_err(hata)?;
            let sure = {
                let gorunum = z.okuma.get_mapped_range(..).map_err(hata)?;
                let (d, _) = gorunum.as_chunks::<8>();
                let d: Vec<u64> = d.iter().map(|b| u64::from_le_bytes(*b)).collect();
                zaman_farklari(&d, z.periyot)
            };
            z.okuma.unmap();
            sure
        }
        _ => None,
    };
    *SON_GPU_ZAMANI.lock().unwrap_or_else(|e| e.into_inner()) = gpu_zamani;
    let c: Vec<Float> = {
        use rayon::prelude::*;
        let gorunum = okuma.get_mapped_range(..c_bayt).map_err(hata)?;
        let (parcalar, _) = gorunum.as_chunks::<4>();
        parcalar
            .par_iter()
            .with_min_len(PARCA)
            .map(|b| Float::from(f32::from_le_bytes(*b)))
            .collect()
    };
    okuma.unmap();
    let t3 = std::time::Instant::now();
    *SON_DOKUM.lock().unwrap_or_else(|e| e.into_inner()) = Some([
        t_esleme.as_secs_f64(),
        ((t_yazma - t0) - t_esleme).as_secs_f64(),
        (t2 - t_yazma).as_secs_f64(),
        (t3 - t2).as_secs_f64(),
    ]);
    Array2::from_shape_vec((m, n), c).map_err(hata)
}

#[cfg(test)]
mod testler {
    use super::zaman_farklari;

    #[test]
    fn zaman_farklari_nanosaniyeyi_saniyeye_cevirir() {
        let s = zaman_farklari(&[100, 1_100, 3_100, 3_600], 2.0).unwrap();
        assert!((s[0] - 2e-6).abs() < 1e-15);
        assert!((s[1] - 4e-6).abs() < 1e-15);
        assert!((s[2] - 1e-6).abs() < 1e-15);
    }

    #[test]
    fn sirasiz_zaman_damgalari_reddedilir() {
        assert!(zaman_farklari(&[5, 3, 6, 7], 1.0).is_none());
        assert!(zaman_farklari(&[0, 0, 0, 0], 1.0).is_none());
        assert!(zaman_farklari(&[1, 2, 3], 1.0).is_none());
    }
}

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
use wgpu::util::DeviceExt;

use crate::dtype::Float;
use crate::error::{Result, TurkError};

/// Yazılımsal (CPU üzerinde çalışan) sürücüyü test için kabul ettiren değişken.
pub const YAZILIM_GPU_DEGISKENI: &str = "TURK_YAZILIM_GPU";

pub(super) struct Baglam {
    pub ad: String,
    cihaz: wgpu::Device,
    kuyruk: wgpu::Queue,
    hat: wgpu::ComputePipeline,
    duzen: wgpu::BindGroupLayout,
    en_buyuk_tampon: u64,
}

static BAGLAM: OnceLock<std::result::Result<Baglam, String>> = OnceLock::new();

/// Son GPU çarpımının süre dökümü (saniye): hazırlık (f32 çevirme + GPU'ya
/// yükleme), hesap (çekirdek + sonuç kopyası), geri okuma.
static SON_DOKUM: std::sync::Mutex<Option<[f64; 3]>> = std::sync::Mutex::new(None);

pub(super) fn son_dokum() -> Option<[f64; 3]> {
    *SON_DOKUM.lock().unwrap_or_else(|e| e.into_inner())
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
    let ornek = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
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
    let (cihaz, kuyruk) = adaptor
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("turk"),
            required_limits: sinirlar.clone(),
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
    Ok(Baglam {
        ad,
        cihaz,
        kuyruk,
        hat,
        duzen,
        en_buyuk_tampon,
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

fn f32e(v: &ArrayView2<Float>) -> Vec<f32> {
    #[allow(clippy::unnecessary_cast)] // f32 derlemesinde dönüşüm etkisiz
    v.iter().map(|&x| x as f32).collect()
}

fn baytlar(v: &[f32]) -> &[u8] {
    // SAFETY: f32 dizisi hizalı ve doldurma içermez; bayt görünümü aynı belleği okur.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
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
    let a32 = f32e(a);
    let b32 = f32e(b);
    let c_bayt = (m * n * 4) as u64;
    let tampon = |ad: &str, veri: &[f32]| {
        bg.cihaz
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(ad),
                contents: baytlar(veri),
                usage: wgpu::BufferUsages::STORAGE,
            })
    };
    let a_t = tampon("A", &a32);
    let b_t = tampon("B", &b32);
    let c_t = bg.cihaz.create_buffer(&wgpu::BufferDescriptor {
        label: Some("C"),
        size: c_bayt,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let okuma = bg.cihaz.create_buffer(&wgpu::BufferDescriptor {
        label: Some("okuma"),
        size: c_bayt,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let boyutlar = [mu, nu, ku, 0u32];
    // SAFETY: u32 dizisi hizalı ve doldurma içermez.
    let boyut_bayt = unsafe { std::slice::from_raw_parts(boyutlar.as_ptr().cast::<u8>(), 16) };
    let u_t = bg
        .cihaz
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("boyut"),
            contents: boyut_bayt,
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let grup = bg.cihaz.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("turk_matmul"),
        layout: &bg.duzen,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: a_t.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b_t.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: c_t.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: u_t.as_entire_binding(),
            },
        ],
    });

    let t1 = std::time::Instant::now();
    let mut kodlayici = bg
        .cihaz
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut gecis = kodlayici.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        gecis.set_pipeline(&bg.hat);
        gecis.set_bind_group(0, &grup, &[]);
        gecis.dispatch_workgroups(nu.div_ceil(64), mu.div_ceil(64), 1);
    }
    kodlayici.copy_buffer_to_buffer(&c_t, 0, &okuma, 0, c_bayt);
    bg.kuyruk.submit(Some(kodlayici.finish()));

    bg.cihaz
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(hata)?;
    let t2 = std::time::Instant::now();
    let (gonder, al) = std::sync::mpsc::channel();
    okuma.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = gonder.send(r);
    });
    bg.cihaz
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(hata)?;
    al.recv().map_err(hata)?.map_err(hata)?;
    let c: Vec<Float> = {
        let gorunum = okuma.get_mapped_range(..).map_err(hata)?;
        let (parcalar, _) = gorunum.as_chunks::<4>();
        parcalar
            .iter()
            .map(|b| Float::from(f32::from_le_bytes(*b)))
            .collect()
    };
    okuma.unmap();
    let t3 = std::time::Instant::now();
    *SON_DOKUM.lock().unwrap_or_else(|e| e.into_inner()) = Some([
        (t1 - t0).as_secs_f64(),
        (t2 - t1).as_secs_f64(),
        (t3 - t2).as_secs_f64(),
    ]);
    Array2::from_shape_vec((m, n), c).map_err(hata)
}

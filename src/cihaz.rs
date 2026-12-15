//! Hesaplama cihazı seçimi: `cpu`, `paralel` ve `gpu`.
//!
//! - `cpu`: tek iş parçacığı, SIMD (AVX/FMA) matris çekirdekleri.
//! - `paralel`: matris çarpımları Rayon ile bütün çekirdeklere dağıtılır;
//!   sonuç `cpu` ile bit bit aynıdır (`--features parallel`, varsayılan).
//! - `gpu`: **yalnızca gerçek bir GPU**. TÜRK `--features gpu` (wgpu: AMD,
//!   NVIDIA, Intel, Apple) ya da `--features cuda` (NVIDIA cuBLAS) ile
//!   derlenmiş ve makinede uygun sürücü bulunuyor olmalı.
//!   Aksi halde `cihaz=gpu` sessizce CPU'ya düşmez, sebebini söyleyen bir hata
//!   verir. Hesabın nasıl dağıtıldığı için bkz. [`crate::hesap`].

use crate::error::{Result, TurkError};
use crate::hesap::{gpu_durumu, GpuDurumu};
use serde::{Deserialize, Serialize};
use std::fmt;

/// TÜRK `cuda` özelliği olmadan derlendiğinde `cihaz=gpu` hatası.
pub const GPU_DERLENMEDI: &str = "Bu TÜRK derlemesinde GPU desteği yok. `--features gpu` \
     (AMD / NVIDIA / Intel, Vulkan-DX12-Metal) ya da `--features cuda` (NVIDIA) ile derleyin; \
     çok çekirdekli CPU için cihaz=paralel kullanın.";

/// Hesaplama cihazı
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Cihaz {
    #[default]
    Cpu,
    /// Rayon ile çok çekirdekli CPU.
    Paralel,
    /// Gerçek GPU (wgpu ya da CUDA). Yalnızca GPU'lu derlemede seçilebilir.
    Gpu,
}

impl Cihaz {
    pub fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_lowercase().as_str() {
            "cpu" | "islemci" | "işlemci" => Ok(Cihaz::Cpu),
            "paralel" | "parallel" | "multi-thread" => {
                if !paralel_secilebilir() {
                    return Err(TurkError::RuntimeError(
                        "Paralel mod bu derlemede yok. Derleyin: cargo build \
                         (tek çekirdek için: --no-default-features --features csv)"
                            .into(),
                    ));
                }
                Ok(Cihaz::Paralel)
            }
            "gpu" | "cuda" | "ekran_karti" | "ekran_kartı" => {
                gpu_hazir()?;
                Ok(Cihaz::Gpu)
            }
            other => Err(TurkError::SyntaxError(format!(
                "Bilinmeyen cihaz: '{other}'. Geçerli: cpu, paralel, gpu"
            ))),
        }
    }

    pub fn ad(self) -> &'static str {
        match self {
            Cihaz::Cpu => "CPU",
            Cihaz::Paralel => "Paralel CPU",
            Cihaz::Gpu => "GPU",
        }
    }

    pub fn kisa(self) -> &'static str {
        match self {
            Cihaz::Cpu => "cpu",
            Cihaz::Paralel => "paralel",
            Cihaz::Gpu => "gpu",
        }
    }

    /// Paralel cihazın seçilebilir olup olmadığı
    pub fn paralel_secilebilir() -> bool {
        paralel_secilebilir()
    }

    /// Gerçek bir GPU'nun kullanılabilir olup olmadığı (`cuda` derlemesi ve
    /// NVIDIA GPU + sürücü gerekir).
    pub fn gpu_secilebilir() -> bool {
        matches!(gpu_durumu(), GpuDurumu::Var(_))
    }

    /// Cihazı eğitim öncesi hazırlar; GPU kullanılamıyorsa hata döner.
    pub fn hazirla(self) -> Result<()> {
        match self {
            Cihaz::Cpu => Ok(()),
            Cihaz::Paralel => {
                if paralel_secilebilir() {
                    log::info!(
                        "Paralel CPU modu: matris çarpımları {} iş parçacığına dağıtılır",
                        paralel_is_parcacigi()
                    );
                    Ok(())
                } else {
                    Err(TurkError::RuntimeError(
                        "Paralel mod derlenmemiş (--features parallel)".into(),
                    ))
                }
            }
            Cihaz::Gpu => gpu_hazir(),
        }
    }
}

fn gpu_hazir() -> Result<()> {
    match gpu_durumu() {
        GpuDurumu::Var(ad) => {
            // Her ileri geçişte çağrılır: bir kez yazılır. Ad arka ucu içerir
            // (wgpu: "(Vulkan)" / "(Dx12)"; CUDA: aygıt adı).
            static BILGI: std::sync::Once = std::sync::Once::new();
            BILGI.call_once(|| log::info!("GPU modu: {ad}"));
            Ok(())
        }
        GpuDurumu::Yok(sebep) => Err(TurkError::RuntimeError(format!(
            "GPU kullanılamıyor (cihaz=gpu): {sebep}. Çok çekirdekli CPU için cihaz=paralel kullanın."
        ))),
        GpuDurumu::Derlenmedi => Err(TurkError::RuntimeError(GPU_DERLENMEDI.into())),
    }
}

fn paralel_is_parcacigi() -> usize {
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    {
        1
    }
}

fn paralel_secilebilir() -> bool {
    cfg!(feature = "parallel")
}

/// Kullanılabilir cihazların listesini döndürür
pub fn mevcut_cihazlar() -> Vec<CihazDurumu> {
    vec![
        CihazDurumu {
            ad: "cpu",
            mevcut: true,
            aciklama: "Tek iş parçacıklı CPU".into(),
        },
        CihazDurumu {
            ad: "paralel",
            mevcut: paralel_secilebilir(),
            aciklama: if paralel_secilebilir() {
                format!(
                    "Çok çekirdekli CPU, {} iş parçacığı",
                    paralel_is_parcacigi()
                )
            } else {
                "Bu derlemede yok (--no-default-features)".into()
            },
        },
        match gpu_durumu() {
            GpuDurumu::Var(ad) => CihazDurumu {
                ad: "gpu",
                mevcut: true,
                aciklama: ad,
            },
            GpuDurumu::Yok(sebep) => CihazDurumu {
                ad: "gpu",
                mevcut: false,
                aciklama: format!("Yok: {sebep}"),
            },
            GpuDurumu::Derlenmedi => CihazDurumu {
                ad: "gpu",
                mevcut: false,
                aciklama: "Yok: GPU'suz derleme (--features gpu)".into(),
            },
        },
    ]
}

/// Cihaz durumu özeti
#[derive(Debug, Clone)]
pub struct CihazDurumu {
    /// `cihaz=` değeri
    pub ad: &'static str,
    pub mevcut: bool,
    pub aciklama: String,
}

/// Cihaz listesini metin tablosu olarak biçimlendirir
pub fn cihaz_listesi_metin() -> String {
    const GENISLIK: usize = 39;
    let mut out = String::from("╔══════════════════════════════════════════════════════╗\n");
    out.push_str("║  TÜRK hesaplama cihazları                            ║\n");
    out.push_str("╠══════════════════════════════════════════════════════╣\n");
    for d in mevcut_cihazlar() {
        let durum = if d.mevcut { "✓" } else { "—" };
        // Karakter (bayt değil) sayısıyla kesilir: Türkçe harfler UTF-8'de
        // iki bayttır, bayt dilimi panik verirdi.
        let aciklama: String = d.aciklama.chars().take(GENISLIK).collect();
        let bosluk = GENISLIK - aciklama.chars().count();
        out.push_str(&format!(
            "║  [{durum}] {:<7} {aciklama}{} ║\n",
            d.ad,
            " ".repeat(bosluk)
        ));
    }
    out.push_str("╚══════════════════════════════════════════════════════╝\n");
    out
}

impl fmt::Display for Cihaz {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.ad())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_parse() {
        assert_eq!(Cihaz::from_str("cpu").unwrap(), Cihaz::Cpu);
    }

    #[test]
    fn test_paralel_parse_feature() {
        let r = Cihaz::from_str("paralel");
        #[cfg(feature = "parallel")]
        assert!(r.is_ok());
        #[cfg(not(feature = "parallel"))]
        assert!(r.is_err());
    }

    #[test]
    fn gpu_yalnizca_gercek_gpu_demek() {
        for ad in ["gpu", "cuda", "ekran_karti"] {
            match Cihaz::from_str(ad) {
                Ok(c) => {
                    assert_eq!(c, Cihaz::Gpu);
                    assert!(Cihaz::gpu_secilebilir());
                }
                Err(e) => {
                    // GPU yoksa paralel CPU'ya sessizce düşülmez
                    assert!(!Cihaz::gpu_secilebilir());
                    assert!(e.to_string().contains("GPU"), "{e}");
                    assert!(Cihaz::Gpu.hazirla().is_err());
                }
            }
        }
    }

    #[test]
    fn test_cihaz_listesi() {
        let t = cihaz_listesi_metin();
        assert!(t.contains("CPU"));
        // GPU yalnızca gerçekten varsa ✓ ile listelenir; satırlar aynı genişlikte
        if Cihaz::gpu_secilebilir() {
            assert!(t.contains("[✓] gpu"));
        } else {
            assert!(t.contains("[—] gpu"));
        }
        let genislikler: Vec<usize> = t.lines().map(|s| s.chars().count()).collect();
        assert!(genislikler.windows(2).all(|w| w[0] == w[1]), "{t}");
    }
}

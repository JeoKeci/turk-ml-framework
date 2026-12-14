//! Hesaplama cihazı soyutlaması (CPU / Paralel CPU).
//!
//! `--features parallel` (varsayılan) ile `cihaz=paralel` seçilebilir; bu mod
//! Rayon ile çok çekirdekli CPU matris işlemlerini etkinleştirir.
//!
//! **TÜRK bugün GPU kullanmaz.** `cihaz=gpu` yalnızca eski betikler kırılmasın
//! diye paralel CPU'ya yönlendirilir ve her seferinde uyarı verir; cihaz
//! adı her yerde "Paralel CPU" olarak görünür. Gerçek GPU (CUDA) Aşama 2
//! (0.6.x) hedefidir.

use crate::error::{Result, TurkError};
use serde::{Deserialize, Serialize};
use std::fmt;

/// `cihaz=gpu` seçildiğinde gösterilen uyarı.
pub const GPU_UYARISI: &str = "cihaz=gpu GPU kullanmaz: TÜRK'te henüz gerçek GPU desteği yok. \
     Çok çekirdekli CPU (Rayon) seçildi; açıkça yazmak için cihaz=paralel kullanın.";

/// Hesaplama cihazı
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Cihaz {
    #[default]
    Cpu,
    /// Rayon ile çok çekirdekli CPU (varsayılan derlemede etkin). Eski
    /// dosyalardaki "gpu" değeri de buna okunur; GPU değildir.
    #[serde(alias = "gpu")]
    Paralel,
}

impl Cihaz {
    pub fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_lowercase().as_str() {
            "cpu" | "islemci" | "işlemci" => Ok(Cihaz::Cpu),
            ad @ ("paralel" | "parallel" | "multi-thread" | "gpu") => {
                if !paralel_secilebilir() {
                    return Err(TurkError::RuntimeError(
                        "Paralel mod bu derlemede yok. Derleyin: cargo build \
                         (tek çekirdek için: --no-default-features --features csv)"
                            .into(),
                    ));
                }
                if ad == "gpu" {
                    log::warn!("{GPU_UYARISI}");
                }
                Ok(Cihaz::Paralel)
            }
            "cuda" | "ekran_karti" | "ekran_kartı" => Err(TurkError::RuntimeError(
                "Gerçek GPU (CUDA) henüz desteklenmiyor. Çok çekirdekli CPU için: cihaz=paralel"
                    .into(),
            )),
            other => Err(TurkError::SyntaxError(format!(
                "Bilinmeyen cihaz: '{other}'. Geçerli: cpu, paralel"
            ))),
        }
    }

    pub fn ad(self) -> &'static str {
        match self {
            Cihaz::Cpu => "CPU",
            Cihaz::Paralel => "Paralel CPU",
        }
    }

    pub fn kisa(self) -> &'static str {
        match self {
            Cihaz::Cpu => "cpu",
            Cihaz::Paralel => "paralel",
        }
    }

    /// Paralel cihazın seçilebilir olup olmadığı
    pub fn paralel_secilebilir() -> bool {
        paralel_secilebilir()
    }

    /// Eski ad; GPU değil, paralel CPU'nun seçilebilirliğini döndürür.
    #[deprecated(note = "GPU desteği yok; Cihaz::paralel_secilebilir kullanın")]
    pub fn gpu_secilebilir() -> bool {
        paralel_secilebilir()
    }

    /// Cihazı eğitim öncesi hazırlar
    pub fn hazirla(self) -> Result<()> {
        match self {
            Cihaz::Cpu => Ok(()),
            Cihaz::Paralel => {
                #[cfg(feature = "parallel")]
                {
                    let threads = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4);
                    let _ = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build_global();
                    log::info!("Paralel CPU modu etkin — {threads} iş parçacığı (GPU değil)");
                    Ok(())
                }
                #[cfg(not(feature = "parallel"))]
                {
                    Err(TurkError::RuntimeError(
                        "Paralel mod derlenmemiş (--features parallel)".into(),
                    ))
                }
            }
        }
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
                "Çok çekirdekli CPU (Rayon)".into()
            } else {
                "Bu derlemede yok (--no-default-features)".into()
            },
        },
        CihazDurumu {
            ad: "gpu",
            mevcut: false,
            aciklama: "Yok: gerçek GPU desteği henüz yok".into(),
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
    fn test_gpu_alias_parse() {
        let r = Cihaz::from_str("gpu");
        #[cfg(feature = "parallel")]
        assert_eq!(r.unwrap(), Cihaz::Paralel);
        #[cfg(not(feature = "parallel"))]
        assert!(r.is_err());
    }

    #[test]
    fn test_cihaz_listesi() {
        let t = cihaz_listesi_metin();
        assert!(t.contains("CPU"));
        // GPU açıkça "yok" olarak listelenir; satırlar aynı genişlikte
        assert!(t.contains("[—] gpu"));
        let genislikler: Vec<usize> = t.lines().map(|s| s.chars().count()).collect();
        assert!(genislikler.windows(2).all(|w| w[0] == w[1]), "{t}");
    }

    #[test]
    fn gpu_hicbir_yerde_gpu_olarak_gorunmez() {
        if let Ok(c) = Cihaz::from_str("gpu") {
            assert!(!c.ad().to_lowercase().contains("gpu"));
            assert_eq!(c.kisa(), "paralel");
        }
        assert!(Cihaz::from_str("cuda").is_err());
    }
}

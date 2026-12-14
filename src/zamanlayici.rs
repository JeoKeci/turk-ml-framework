//! Öğrenme oranı planı (learning rate scheduler): ısınma (warmup), adım
//! azalması (step decay) ve kosinüs azalması (cosine decay).
//!
//! Plan epoch başına uygulanır: her epoch başında optimizer'ın öğrenme oranı
//! `temel_oo × çarpan(epoch)` yapılır. Planın durumu (temel oran, tamamlanan
//! epoch) model dosyasına yazılır; eğitime devam edildiğinde plan kaldığı
//! epoch'tan sürer.

use crate::dtype::Float;
use crate::error::{Result, TurkError};
use serde::{Deserialize, Serialize};

/// Isınmadan sonra uygulanan azalma biçimi.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Azalma {
    /// Öğrenme oranı sabit kalır.
    Sabit,
    /// Her `her` epoch'ta oran `carpan` ile çarpılır.
    Adim { her: usize, carpan: Float },
    /// Kosinüs eğrisiyle `min_carpan × temel` değerine iner
    /// (Loshchilov & Hutter 2017, yeniden başlatmasız).
    Kosinus { min_carpan: Float },
}

/// Öğrenme oranı planı.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OgrenmePlani {
    /// Doğrusal ısınma süresi (epoch). 0: ısınma yok.
    pub isinma: usize,
    pub azalma: Azalma,
    /// Planın süresi (epoch; kosinüs için). `None` ise plan ilk
    /// uygulandığı eğitim çağrısının epoch sayısıyla sabitlenir.
    pub toplam: Option<usize>,
    /// Planın başladığı epoch (modelin o ana kadar tamamladığı epoch sayısı).
    #[serde(default)]
    pub baslangic: usize,
}

impl OgrenmePlani {
    pub fn yeni(isinma: usize, azalma: Azalma) -> Result<Self> {
        match azalma {
            Azalma::Adim { her, carpan } => {
                if her == 0 || !(carpan > 0.0 && carpan.is_finite()) {
                    return Err(TurkError::ValueError(format!(
                        "Adım azalması: 'her' en az 1, çarpan pozitif olmalı (her={her}, çarpan={carpan})"
                    )));
                }
            }
            Azalma::Kosinus { min_carpan } => {
                if !(0.0..=1.0).contains(&min_carpan) {
                    return Err(TurkError::ValueError(format!(
                        "Kosinüs azalması: en düşük çarpan 0 ile 1 arasında olmalı ({min_carpan})"
                    )));
                }
            }
            Azalma::Sabit => {}
        }
        Ok(Self {
            isinma,
            azalma,
            toplam: None,
            baslangic: 0,
        })
    }

    /// Modelin `epoch` numaralı epoch'u (0'dan, eğitimin başından beri) için çarpan.
    pub fn carpan(&self, epoch: usize) -> Float {
        let epoch = epoch.saturating_sub(self.baslangic);
        if epoch < self.isinma {
            return (epoch + 1) as Float / self.isinma as Float;
        }
        let e = epoch - self.isinma;
        match self.azalma {
            Azalma::Sabit => 1.0,
            Azalma::Adim { her, carpan } => carpan.powi((e / her) as i32),
            Azalma::Kosinus { min_carpan } => {
                let toplam = self.toplam.unwrap_or(epoch + 1);
                let sure = toplam.saturating_sub(self.isinma).max(1);
                let t = (e as Float / sure as Float).min(1.0);
                let pi = std::f64::consts::PI as Float;
                min_carpan + (1.0 - min_carpan) * 0.5 * (1.0 + (pi * t).cos())
            }
        }
    }
}

/// Eğitimin kaydedilen ilerleme durumu.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct EgitimDurumu {
    /// Bu modelle şimdiye kadar tamamlanan epoch sayısı.
    pub tamamlanan_epoch: usize,
    /// Planın ölçeklediği temel öğrenme oranı (plan ilk uygulandığında alınır).
    pub temel_oo: Option<Float>,
    pub plan: Option<OgrenmePlani>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn yakin(a: Float, b: Float) {
        assert!((a - b).abs() < 1e-6, "{a} ≠ {b}");
    }

    #[test]
    fn isinma_dogrusal_artar() {
        let p = OgrenmePlani::yeni(4, Azalma::Sabit).unwrap();
        let c: Vec<Float> = (0..6).map(|e| p.carpan(e)).collect();
        for (a, b) in c.iter().zip([0.25, 0.5, 0.75, 1.0, 1.0, 1.0]) {
            yakin(*a, b);
        }
    }

    #[test]
    fn adim_azalmasi() {
        let p = OgrenmePlani::yeni(
            0,
            Azalma::Adim {
                her: 3,
                carpan: 0.1,
            },
        )
        .unwrap();
        for (e, b) in [(0, 1.0), (2, 1.0), (3, 0.1), (5, 0.1), (6, 0.01)] {
            yakin(p.carpan(e), b);
        }
    }

    #[test]
    fn kosinus_referans() {
        // PyTorch CosineAnnealingLR(T_max=10, eta_min=0.1·lr) ile aynı eğri
        let mut p = OgrenmePlani::yeni(0, Azalma::Kosinus { min_carpan: 0.1 }).unwrap();
        p.toplam = Some(10);
        yakin(p.carpan(0), 1.0);
        yakin(p.carpan(5), 0.55);
        yakin(p.carpan(10), 0.1);
        yakin(p.carpan(20), 0.1);
        // ısınma + kosinüs: ısınmadan sonra 1'den başlar
        let mut q = OgrenmePlani::yeni(2, Azalma::Kosinus { min_carpan: 0.0 }).unwrap();
        q.toplam = Some(6);
        yakin(q.carpan(1), 1.0);
        yakin(q.carpan(2), 1.0);
        yakin(q.carpan(4), 0.5);
    }

    #[test]
    fn plan_baslangictan_sayar() {
        let mut p = OgrenmePlani::yeni(2, Azalma::Sabit).unwrap();
        p.baslangic = 50;
        yakin(p.carpan(50), 0.5);
        yakin(p.carpan(51), 1.0);
    }

    #[test]
    fn gecersiz_plan_reddedilir() {
        assert!(OgrenmePlani::yeni(
            0,
            Azalma::Adim {
                her: 0,
                carpan: 0.5
            }
        )
        .is_err());
        assert!(OgrenmePlani::yeni(
            0,
            Azalma::Adim {
                her: 2,
                carpan: 0.0
            }
        )
        .is_err());
        assert!(OgrenmePlani::yeni(0, Azalma::Kosinus { min_carpan: 1.5 }).is_err());
    }
}

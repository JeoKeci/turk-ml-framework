//! Kalıcı arayüz ayarları: `~/.turk/sistem/ayarlar.json`.
//!
//! Dosya yoksa ya da bozuksa varsayılanlar kullanılır; uygulama hiçbir zaman
//! ayar dosyası yüzünden açılmamazlık etmez. Bilinmeyen alanlar yok sayılır,
//! eksik alanlar varsayılanı alır (eski sürümün dosyası yenisinde de okunur).

use super::alan::Alan;
use super::tasarim::{TemaTuru, OLCEK_ARALIK};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Ayarlar {
    pub tema: TemaTuru,
    /// Arayüz ölçeği (egui yakınlaştırma çarpanı), `OLCEK_ARALIK` içinde.
    pub olcek: f32,
    /// Sağdaki asistan paneli açık mı (Asistan alanı dışındaki ekranlarda).
    pub asistan_paneli: bool,
    /// Uygulama kapanırken açık olan alan; açılışta oradan devam edilir.
    pub son_alan: Alan,
    /// Eğitim Stüdyosu'nda en son açık olan betik; açılışta yeniden açılır.
    pub son_betik: Option<PathBuf>,
}

impl Default for Ayarlar {
    fn default() -> Self {
        Self {
            tema: TemaTuru::Koyu,
            olcek: 1.0,
            asistan_paneli: true,
            son_alan: Alan::AnaSayfa,
            son_betik: None,
        }
    }
}

impl Ayarlar {
    pub fn dosya_yolu() -> PathBuf {
        crate::otomasyon::turk_sistem_veri_dizini().join("ayarlar.json")
    }

    /// Varsayılan dosyadan okur.
    pub fn yukle() -> Self {
        Self::yoldan_yukle(&Self::dosya_yolu())
    }

    /// Varsayılan dosyaya yazar. Hata olursa açıklamasını döndürür.
    pub fn kaydet(&self) -> Result<(), String> {
        self.yola_kaydet(&Self::dosya_yolu())
    }

    pub fn yoldan_yukle(yol: &Path) -> Self {
        std::fs::read_to_string(yol)
            .ok()
            .and_then(|m| serde_json::from_str::<Ayarlar>(&m).ok())
            .map(Ayarlar::duzelt)
            .unwrap_or_default()
    }

    pub fn yola_kaydet(&self, yol: &Path) -> Result<(), String> {
        if let Some(ust) = yol.parent() {
            std::fs::create_dir_all(ust).map_err(|e| e.to_string())?;
        }
        let metin = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        crate::otomasyon::guvenlik::atomik_yaz(yol, metin.as_bytes()).map_err(|e| e.to_string())
    }

    /// Elle düzenlenmiş dosyadaki geçersiz değerleri sınırlar içine çeker.
    pub fn duzelt(mut self) -> Self {
        if !self.olcek.is_finite() {
            self.olcek = 1.0;
        }
        self.olcek = self.olcek.clamp(*OLCEK_ARALIK.start(), *OLCEK_ARALIK.end());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gecici_yol(ad: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("turk_ayar_test_{}_{}", std::process::id(), ad));
        let _ = std::fs::remove_dir_all(&d);
        d.join("ayarlar.json")
    }

    #[test]
    fn yaz_oku_ayni() {
        let yol = gecici_yol("gidis_donus");
        let a = Ayarlar {
            tema: TemaTuru::Acik,
            olcek: 1.25,
            asistan_paneli: false,
            son_alan: Alan::Egitim,
            son_betik: Some(PathBuf::from("betikler/deneme.turk")),
        };
        a.yola_kaydet(&yol).unwrap();
        assert_eq!(Ayarlar::yoldan_yukle(&yol), a);
        let _ = std::fs::remove_dir_all(yol.parent().unwrap());
    }

    #[test]
    fn dosya_yoksa_ya_da_bozuksa_varsayilan() {
        let yol = gecici_yol("bozuk");
        assert_eq!(Ayarlar::yoldan_yukle(&yol), Ayarlar::default());
        std::fs::create_dir_all(yol.parent().unwrap()).unwrap();
        std::fs::write(&yol, "{ bu json değil").unwrap();
        assert_eq!(Ayarlar::yoldan_yukle(&yol), Ayarlar::default());
        let _ = std::fs::remove_dir_all(yol.parent().unwrap());
    }

    #[test]
    fn eksik_ve_bilinmeyen_alanlar() {
        let yol = gecici_yol("eksik");
        std::fs::create_dir_all(yol.parent().unwrap()).unwrap();
        std::fs::write(&yol, r#"{"tema":"Acik","gelecek_alan":42}"#).unwrap();
        let a = Ayarlar::yoldan_yukle(&yol);
        assert_eq!(a.tema, TemaTuru::Acik);
        assert_eq!(a.olcek, 1.0);
        assert!(a.asistan_paneli);
        let _ = std::fs::remove_dir_all(yol.parent().unwrap());
    }

    #[test]
    fn olcek_sinirlanir() {
        let a = Ayarlar {
            olcek: 9.0,
            ..Ayarlar::default()
        };
        assert_eq!(a.duzelt().olcek, *OLCEK_ARALIK.end());
        let a = Ayarlar {
            olcek: f32::NAN,
            ..Ayarlar::default()
        };
        assert_eq!(a.duzelt().olcek, 1.0);
    }
}

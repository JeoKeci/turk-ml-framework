//! TÜRK Çekirdeği — yerel kişisel yapay zeka motoru.

mod beyin;
mod hafiza;
pub mod onay_penceresi;
mod otonom_zincir_planlayici;

pub use beyin::{
    AsistanBeyni, AsistanYanit, BekleyenIslem, Beyin, BeyinTuru, KuralTabanliBeyin, TurkBeyin,
    YerelGgufBeyin, SISTEM_PROMPT,
};
pub use hafiza::{
    hafiza_tara, hafiza_tara_ozet, Hafiza, HafizaEslesme, HafizaHavuzu, HafizaKaydi, HafizaMerkezi,
    SemantikKayit,
};
pub use otonom_zincir_planlayici::{
    cok_adimli_mi, otonom_zincir_planla_ve_yurut, plan_olustur, zincir_yurut, ZincirAdimi,
    ZincirSonuc,
};

use crate::otomasyon::onay::{OnayKaynagi, OnayKimligi};
use std::path::PathBuf;
use turk::error::{Result, TurkError};

/// TÜRK sistemi motoru: AsistanBeyni + hafıza
pub struct TurkSistem {
    asistan: AsistanBeyni,
    hafiza: Hafiza,
}

impl TurkSistem {
    pub fn yeni() -> Self {
        Self {
            asistan: AsistanBeyni::yeni(),
            hafiza: Hafiza::yeni(),
        }
    }

    pub fn asistan(&self) -> &AsistanBeyni {
        &self.asistan
    }

    pub fn asistan_mut(&mut self) -> &mut AsistanBeyni {
        &mut self.asistan
    }

    pub fn hafiza(&self) -> &Hafiza {
        &self.hafiza
    }

    pub fn hafiza_mut(&mut self) -> &mut Hafiza {
        &mut self.hafiza
    }

    /// Kullanıcı mesajını işler (GUI / CLI giriş noktası)
    pub fn mesaj_isle(&mut self, kullanici: &str) -> Result<String> {
        let kullanici = kullanici.trim();
        if kullanici.is_empty() {
            return Err(TurkError::ValueError("Boş mesaj gönderilemez.".into()));
        }

        self.hafiza.ekle("kullanici", kullanici);
        let baglam = self.hafiza.ilgili_baglam(kullanici, 4);
        let yanit = self.asistan.dusunce_dongusu(kullanici, &baglam)?;
        self.hafiza.ekle("turk", &yanit);
        Ok(yanit)
    }

    /// Onay bekleyen isteğin kimliği ve onay penceresi içeriği; yoksa `None`. İstemci bu
    /// kimliği tutar ve kullanıcının kararını onunla bildirir.
    pub fn bekleyen_onay(&self) -> Option<(OnayKimligi, onay_penceresi::OnayPenceresi)> {
        self.asistan
            .bekleyen_istek()
            .map(|istek| (istek.kimlik(), istek.pencere()))
    }

    /// Kimliği verilen bekleyen isteği çalıştırır. Yalnız kullanıcının açık onayını işleyen
    /// kodda (düğme, sohbet onayı) çağrılır; `kaynak` onayın kanalı, `istemci` çağıranın
    /// sabit adıdır (ör. `"kokpit"`). Kimlik eskiyse hiçbir şey çalışmaz ve hata döner.
    pub fn onayla(
        &mut self,
        kimlik: OnayKimligi,
        kaynak: OnayKaynagi,
        istemci: &'static str,
    ) -> Result<String> {
        let yanit = self.asistan.bekleyeni_onayla(kimlik, kaynak, istemci)?;
        self.hafiza.ekle("turk", &yanit);
        Ok(yanit)
    }

    /// Kimliği verilen bekleyen isteği çalıştırmadan iptal eder; `kaynak` reddin kanalıdır.
    /// Kimlik eskiyse `None`.
    pub fn reddet(
        &mut self,
        kimlik: OnayKimligi,
        kaynak: OnayKaynagi,
        istemci: &'static str,
    ) -> Option<String> {
        let yanit = self.asistan.bekleyeni_reddet(kimlik, kaynak, istemci)?;
        self.hafiza.ekle("turk", &yanit);
        Some(yanit)
    }

    /// Semantik havuz son hatırlanan bağlamlar (HUD)
    pub fn semantik_son_hatirlanan(&self) -> Vec<String> {
        self.hafiza.havuz().son_hatirlananlar().to_vec()
    }

    pub fn gguf_model_ayarla(&mut self, yol: impl Into<PathBuf>) {
        self.asistan.gguf_model_ayarla(yol.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// U-11 (ADR-0012, S-01 kanıt C'nin tersi): `mesaj_isle` + onay yalnız kütüphanenin
    /// verdiği kimlikle mümkün (kimliksiz `onayla()` derlenmez, `otomasyon::onay` CF-11);
    /// onay kaydında istemcinin beyan ettiği kaynak ve adı görünür.
    #[test]
    fn istemci_onayi_kimlik_kaynak_ve_istemci_tasir() {
        crate::otomasyon::guvenlik::test_ortami();
        let mut motor = TurkSistem::yeni();
        let y = motor.mesaj_isle("çalıştır: echo u11_kanit").unwrap();
        assert!(y.contains("Onay gerekiyor"), "{y}");
        let (kimlik, pencere) = motor.bekleyen_onay().expect("onay bekler");
        assert!(pencere.adimlar[0].ozet.contains("u11_kanit"));
        let y = motor
            .onayla(kimlik, OnayKaynagi::Pencere, "deneme-istemci")
            .unwrap();
        assert!(y.contains("u11_kanit"), "{y}");
        assert!(motor.bekleyen_onay().is_none());

        let kayit =
            std::fs::read_to_string(crate::otomasyon::guvenlik::ayar().denetim_dosyasi).unwrap();
        let onaylandi: serde_json::Value = kayit
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .find(|v| v["olay"] == "onaylandi" && v["onay_id"] == kimlik.deger())
            .expect("onaylandi kaydı");
        assert_eq!(onaylandi["kaynak"], "pencere");
        assert_eq!(onaylandi["istemci"], "deneme-istemci");
        assert!(motor
            .onayla(kimlik, OnayKaynagi::Pencere, "deneme-istemci")
            .is_err());
    }

    #[test]
    fn test_turk_selamlama() {
        let mut motor = TurkSistem::yeni();
        let yanit = motor.mesaj_isle("Merhaba TÜRK").unwrap();
        assert!(yanit.to_lowercase().contains("türk") || yanit.to_lowercase().contains("turk"));
    }

    #[test]
    fn test_turk_sistem_araci() {
        let mut motor = TurkSistem::yeni();
        let yanit = motor.mesaj_isle("sistem durumu").unwrap();
        assert!(yanit.contains("CPU") || yanit.contains("RAM"));
    }

    #[test]
    fn test_turk_dosya_listele() {
        let mut motor = TurkSistem::yeni();
        let yanit = motor.mesaj_isle("dosya listele .").unwrap();
        assert!(yanit.contains("öğe") || yanit.contains("dosya") || yanit.contains("[klasör]"));
    }
}

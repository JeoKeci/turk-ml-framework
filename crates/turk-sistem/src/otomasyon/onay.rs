//! İşleme bağlı onay (ADR-0012).
//!
//! Onay gerektiren her iş için kütüphane bir [`OnayIstegi`] kurar: değişmez plan ve süreç
//! içinde tekil bir [`OnayKimligi`]. İstemci (bugün Kokpit) isteği somut içeriğiyle
//! gösterir; insan onaylarsa isteğin kimliğini, onay kanalını ([`OnayKaynagi`]) ve kendi
//! adını verir. [`OnayIstegi::onayla`] isteği tüketir ve [`OnaylanmisIstek`] döndürür;
//! yürütücü yalnız bunu kabul eder ve yalnız içindeki planı çalıştırır. Onaylanan ile
//! yürütülen aynı değerdir (Rust sahipliği); özet ya da imza gerekmez.
//!
//! Modülün arayüz (egui) ya da tokio bağımlılığı yoktur; her istemci aynı modeli kullanır.
//!
//! ## Kalan risk
//! Kütüphane, `onayla` çağrısının gerçekten bir insan eyleminden geldiğini doğrulayamaz.
//! Bu çağrıyı yapan istemci güvenilen istemcidir; çağrı yalnız kullanıcı eyleminin
//! (düğme, sohbet onayı) işleyicisinde yer alır (ADR-0012 §1, §4).
//!
//! ## Derleyici kanıtı
//!
//! CF-10: istek ve onaylanmış istek crate dışında kurulamaz.
//!
//! ```compile_fail
//! let _ = turk_sistem::otomasyon::onay::OnaylanmisIstek { kimlik: todo!(), kaynak: todo!(),
//!     istemci: "x", icerik: todo!() };
//! ```
//!
//! ```compile_fail
//! let _ = turk_sistem::otomasyon::onay::OnayIstegi { kimlik: todo!(), icerik: todo!() };
//! ```
//!
//! CF-11: kimliksiz onay yoktur; `TurkSistem::onayla` hangi isteğin onaylandığını ister.
//!
//! ```compile_fail
//! let mut sistem = turk_sistem::TurkSistem::yeni();
//! let _ = sistem.onayla();
//! ```
//!
//! Kimlik de crate dışında uydurulamaz:
//!
//! ```compile_fail
//! let _ = turk_sistem::otomasyon::onay::OnayKimligi(7);
//! ```

use super::guvenlik::{self, KayitKaynagi, Onay};
use crate::asistan::onay_penceresi::OnayPenceresi;
use crate::asistan::BekleyenIslem;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

/// Süreç içinde tekil, artan, asla yeniden kullanılmayan onay isteği numarası.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OnayKimligi(u64);

impl OnayKimligi {
    fn yeni() -> Self {
        static SAYAC: AtomicU64 = AtomicU64::new(1);
        Self(SAYAC.fetch_add(1, Ordering::Relaxed))
    }

    /// Denetim kaydındaki `onay_id` değeri.
    pub fn deger(self) -> u64 {
        self.0
    }
}

impl fmt::Display for OnayKimligi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}

/// İstemcinin beyan ettiği insan onayı kanalı.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnayKaynagi {
    /// Onay penceresindeki «Onayla» düğmesi.
    Pencere,
    /// Sohbette, kütüphanenin metniyle gösterilmiş isteğe verilen «evet».
    Sohbet,
}

impl OnayKaynagi {
    pub(crate) fn kayit(self) -> KayitKaynagi {
        match self {
            Self::Pencere => KayitKaynagi::Pencere,
            Self::Sohbet => KayitKaynagi::Sohbet,
        }
    }
}

/// İsteğin gizli içeriği: onaylanırsa çalışacak plan.
#[derive(Debug)]
pub(crate) enum IstekIcerigi {
    /// Asistanın bekleyen aracı ya da zinciri.
    Asistan(BekleyenIslem),
}

impl IstekIcerigi {
    fn etiket(&self) -> String {
        match self {
            Self::Asistan(islem) => islem.etiket(),
        }
    }

    fn ozet(&self) -> String {
        match self {
            Self::Asistan(islem) => islem.ozet_satirlari().join(" | "),
        }
    }
}

/// Onay bekleyen değişmez işlem planı ve kimliği.
///
/// Yalnız bu crate kurar; `Clone` ve içeriğe `&mut` erişimi yoktur. Kurulurken
/// `onay_istendi` kaydı `onay_id` ile yazılır.
#[derive(Debug)]
pub struct OnayIstegi {
    kimlik: OnayKimligi,
    icerik: IstekIcerigi,
}

impl OnayIstegi {
    /// Asistanın bekleyen işlemi için istek kurar ve `onay_istendi` kaydını yazar.
    pub(crate) fn asistan(islem: BekleyenIslem) -> Self {
        let istek = Self {
            kimlik: OnayKimligi::yeni(),
            icerik: IstekIcerigi::Asistan(islem),
        };
        istek.kaydet("onay_istendi", KayitKaynagi::Sistem, None);
        istek
    }

    pub fn kimlik(&self) -> OnayKimligi {
        self.kimlik
    }

    /// Onay penceresinde gösterilecek içerik (her adımın özeti ve tam metni).
    pub fn pencere(&self) -> OnayPenceresi {
        match &self.icerik {
            IstekIcerigi::Asistan(islem) => islem.onay_penceresi(),
        }
    }

    /// İçerikteki asistan işlemi (salt okunur).
    pub fn islem(&self) -> &BekleyenIslem {
        match &self.icerik {
            IstekIcerigi::Asistan(islem) => islem,
        }
    }

    pub(crate) fn etiket(&self) -> String {
        self.icerik.etiket()
    }

    pub(crate) fn ozet(&self) -> String {
        self.icerik.ozet()
    }

    /// İsteği yürütmeden düşürür (ret ya da yerine yeni istek) ve olayı kaydeder.
    pub(crate) fn birak(self, olay: &str, kaynak: KayitKaynagi, istemci: Option<&'static str>) {
        self.kaydet(olay, kaynak, istemci);
    }

    /// İnsan onayıyla isteği tüketir.
    ///
    /// `onaylandi` kaydı (`onay_id`, `kaynak`, `istemci`) yazılamazsa onay oluşmaz ve
    /// istek düşer: denetim kaydı olmadan hiçbir şey yürütülmez.
    pub fn onayla(
        self,
        kaynak: OnayKaynagi,
        istemci: &'static str,
    ) -> Result<OnaylanmisIstek, String> {
        guvenlik::denetim_kaydet_baglamli_zorunlu(
            "onaylandi",
            &self.etiket(),
            &self.ozet(),
            kaynak.kayit(),
            Some(self.kimlik),
            Some(istemci),
        )
        .map_err(|e| format!("Güvenlik: {e}. Onay oluşmadı, hiçbir şey çalıştırılmadı."))?;
        Ok(OnaylanmisIstek {
            kimlik: self.kimlik,
            kaynak,
            istemci,
            icerik: self.icerik,
        })
    }

    fn kaydet(&self, olay: &str, kaynak: KayitKaynagi, istemci: Option<&'static str>) {
        guvenlik::denetim_kaydet_baglamli(
            olay,
            &self.etiket(),
            &self.ozet(),
            kaynak,
            Some(self.kimlik),
            istemci,
        );
    }
}

/// İnsanca onaylanmış, tek kullanımlık istek. Yalnız [`OnayIstegi::onayla`] üretir;
/// `Clone` yoktur ve yürütücü onu tüketir.
#[derive(Debug)]
pub struct OnaylanmisIstek {
    kimlik: OnayKimligi,
    kaynak: OnayKaynagi,
    istemci: &'static str,
    icerik: IstekIcerigi,
}

impl OnaylanmisIstek {
    pub fn kimlik(&self) -> OnayKimligi {
        self.kimlik
    }

    pub fn kaynak(&self) -> OnayKaynagi {
        self.kaynak
    }

    pub fn istemci(&self) -> &'static str {
        self.istemci
    }

    /// Yürütme için planı ve ona bağlı `Onay` belirtecini verir. `Onay` her adım kaydına
    /// bu isteğin `onay_id`, `kaynak` ve `istemci` alanlarını taşır.
    pub(crate) fn yurutmeye_al(self) -> (IstekIcerigi, Onay) {
        let onay = Onay::istekten(self.kimlik, self.kaynak.kayit(), self.istemci);
        (self.icerik, onay)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::otomasyon::araclar::AracKomut;

    fn ornek(yol: &str) -> BekleyenIslem {
        BekleyenIslem::Arac {
            girdi: String::new(),
            arac: AracKomut::DosyaYaz {
                yol: yol.into(),
                icerik: "x".into(),
            },
        }
    }

    fn satirlar() -> Vec<serde_json::Value> {
        std::fs::read_to_string(guvenlik::ayar().denetim_dosyasi)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect()
    }

    fn kayit(olay: &str, kimlik: OnayKimligi) -> serde_json::Value {
        satirlar()
            .into_iter()
            .find(|v| v["olay"] == olay && v["onay_id"] == kimlik.deger())
            .unwrap_or_else(|| panic!("kayıt yok: {olay} {kimlik}"))
    }

    #[test]
    fn kimlikler_tekil_ve_artan() {
        let a = OnayKimligi::yeni();
        let b = OnayKimligi::yeni();
        assert!(b > a);
        assert_ne!(a, b);
    }

    /// U-4 (sözleşme): istek, onay ve yürütme belirteci aynı `onay_id`'yi taşır; kaynak ve
    /// istemci kayda doğru yazılır.
    #[test]
    fn onay_kaydi_kaynak_ve_istemci_icerir() {
        guvenlik::test_ortami();
        let istek = OnayIstegi::asistan(ornek("sozlesme_u4.txt"));
        let kimlik = istek.kimlik();
        let istendi = kayit("onay_istendi", kimlik);
        assert_eq!(istendi["kaynak"], "sistem");
        assert!(istendi["istemci"].is_null());

        let onaylanmis = istek.onayla(OnayKaynagi::Sohbet, "deneme").unwrap();
        assert_eq!(onaylanmis.kimlik(), kimlik);
        let onaylandi = kayit("onaylandi", kimlik);
        assert_eq!(onaylandi["kaynak"], "sohbet");
        assert_eq!(onaylandi["istemci"], "deneme");
        assert_eq!(onaylandi["ayrinti"], istendi["ayrinti"]);

        let (_, onay) = onaylanmis.yurutmeye_al();
        guvenlik::denetim_kaydet_onayli("birim_adim", "birim", "u4", &onay);
        let adim = kayit("birim_adim", kimlik);
        assert_eq!(adim["kaynak"], "sohbet");
        assert_eq!(adim["istemci"], "deneme");
    }

    /// U-6 (sözleşme): `onaylandi` kaydı yazılamazsa onay oluşmaz.
    #[test]
    fn kayit_yazilamazsa_onay_olusmaz() {
        guvenlik::test_ortami();
        let istek = OnayIstegi::asistan(ornek("sozlesme_u6.txt"));
        let sonuc =
            guvenlik::denetim_dosyasi_yazilamazken(|| istek.onayla(OnayKaynagi::Pencere, "deneme"));
        let hata = sonuc.expect_err("kayıt yazılamazken onay oluşmamalı");
        assert!(hata.contains("Onay oluşmadı"), "{hata}");
    }
}

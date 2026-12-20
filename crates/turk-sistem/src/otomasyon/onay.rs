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
//! CF-9: Vekil'e yetki mesajla taşınamaz; eski mesajlar yok, `Yurut` yalnız onaylanmış
//! istek alır ve o da crate dışında kurulamaz.
//!
//! ```compile_fail
//! let _ = turk_sistem::VekilKomut::OptimizasyonOnayla(vec![]);
//! ```
//!
//! ```compile_fail
//! let _ = turk_sistem::VekilKomut::OtonomMod(true);
//! ```
//!
//! Kimlik de crate dışında uydurulamaz:
//!
//! ```compile_fail
//! let _ = turk_sistem::otomasyon::onay::OnayKimligi(7);
//! ```

use super::guvenlik::{self, KayitKaynagi, Onay};
use super::vekil::{self, SurecKimligi};
use crate::asistan::onay_penceresi::{OnayAdimi, OnayPenceresi, TamMetin};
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
enum IstekIcerigi {
    /// Asistanın bekleyen aracı ya da zinciri.
    Asistan(BekleyenIslem),
    /// Vekil'in kritik yükte önerdiği süreç listesi.
    SurecListesi(Vec<SurecKimligi>),
    /// Vekil otonom yetkisi: bu oturumda, yüksek yükte, onay sormadan süreç sonlandırma.
    OtonomYetki,
}

/// Otonom yetkinin pencere ve sohbet metni.
const OTONOM_YETKI_METNI: &str = "Vekil otonom mod: sistem yükü eşiği aştığında yükü en \
     yüksek en fazla 3 süreci onay sormadan sonlandırır. Korumalı sistem süreçlerine dokunmaz. \
     Yetki yalnız bu oturum içindir ve her an kapatılabilir; her sonlandırma bu onayın \
     kimliğiyle denetim kaydına yazılır.";

impl IstekIcerigi {
    fn etiket(&self) -> String {
        match self {
            Self::Asistan(islem) => islem.etiket(),
            Self::SurecListesi(_) => "vekil".into(),
            Self::OtonomYetki => "vekil_otonom".into(),
        }
    }

    fn ozet(&self) -> String {
        match self {
            Self::Asistan(islem) => islem.ozet_satirlari().join(" | "),
            Self::SurecListesi(liste) => vekil::sonlandirma_ozeti(liste),
            Self::OtonomYetki => "Vekil otonom modu aç (yalnız bu oturum)".into(),
        }
    }
}

/// Onaylanmış isteğin yürütmesi: plan ve ona bağlı yetki.
#[derive(Debug)]
pub(crate) enum Yurutme {
    Asistan(BekleyenIslem, Onay),
    SurecListesi(Vec<SurecKimligi>, Onay),
    OtonomYetki(OtonomYetki),
}

/// İnsanca onaylanmış otonom yetki. Süreç ömrüyle sınırlıdır (diske yazılmaz), tek yetki
/// sınıfı vardır (süreç sonlandırma) ve her otonom eylemin `Onay`'ı bu yetkinin kimliğini
/// `kaynak: "otonom"` ile taşır. `Clone` yoktur; kapatmak için düşürülür.
#[derive(Debug)]
pub(crate) struct OtonomYetki {
    kimlik: OnayKimligi,
    istemci: &'static str,
}

impl OtonomYetki {
    pub(crate) fn kimlik(&self) -> OnayKimligi {
        self.kimlik
    }

    /// Tek bir otonom eylem için yürütme belirteci.
    pub(crate) fn eylem_onayi(&self) -> Onay {
        Onay::istekten(self.kimlik, KayitKaynagi::Otonom, self.istemci)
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
        Self::kur(IstekIcerigi::Asistan(islem))
    }

    /// Vekil'in sonlandırmayı önerdiği süreçler için istek.
    pub(crate) fn surec_listesi(liste: Vec<SurecKimligi>) -> Self {
        Self::kur(IstekIcerigi::SurecListesi(liste))
    }

    /// Vekil otonom yetkisi isteği.
    pub(crate) fn otonom_yetki() -> Self {
        Self::kur(IstekIcerigi::OtonomYetki)
    }

    fn kur(icerik: IstekIcerigi) -> Self {
        let istek = Self {
            kimlik: OnayKimligi::yeni(),
            icerik,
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
            IstekIcerigi::SurecListesi(liste) => OnayPenceresi {
                adimlar: vec![OnayAdimi {
                    ozet: vekil::sonlandirma_ozeti(liste),
                    tam_metin: (!liste.is_empty()).then(|| {
                        TamMetin::yeni(
                            &liste
                                .iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join("\n"),
                        )
                    }),
                }],
                zincir: false,
                kok_notu: None,
            },
            IstekIcerigi::OtonomYetki => OnayPenceresi {
                adimlar: vec![OnayAdimi {
                    ozet: OTONOM_YETKI_METNI.into(),
                    tam_metin: None,
                }],
                zincir: false,
                kok_notu: None,
            },
        }
    }

    /// İçerikteki asistan işlemi (salt okunur); istek asistanın değilse `None`.
    pub fn islem(&self) -> Option<&BekleyenIslem> {
        match &self.icerik {
            IstekIcerigi::Asistan(islem) => Some(islem),
            _ => None,
        }
    }

    /// Sonlandırılacak süreçler (salt okunur); istek bir süreç listesi değilse boş.
    pub fn surecler(&self) -> &[SurecKimligi] {
        match &self.icerik {
            IstekIcerigi::SurecListesi(liste) => liste,
            _ => &[],
        }
    }

    /// Kullanıcı isteği reddetti: hiçbir şey yürütülmez, `reddedildi` kaydı isteğin
    /// kimliği, ret kanalı ve istemciyle yazılır.
    pub fn reddet(self, kaynak: OnayKaynagi, istemci: &'static str) {
        self.kaydet("reddedildi", kaynak.kayit(), Some(istemci));
    }

    pub(crate) fn etiket(&self) -> String {
        self.icerik.etiket()
    }

    pub(crate) fn ozet(&self) -> String {
        self.icerik.ozet()
    }

    /// İsteği yürütmeden düşürür (ör. yerine yeni istek geldi) ve olayı kaydeder.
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

    /// Yürütme için planı ve ona bağlı yetkiyi verir. `Onay` her adım kaydına bu isteğin
    /// `onay_id`, `kaynak` ve `istemci` alanlarını taşır. `Onay` belirteci üretimde yalnız
    /// buradan ve otonom yetkiden (`OtonomYetki::eylem_onayi`) doğar.
    pub(crate) fn yurutmeye_al(self) -> Yurutme {
        let onay = Onay::istekten(self.kimlik, self.kaynak.kayit(), self.istemci);
        match self.icerik {
            IstekIcerigi::Asistan(islem) => Yurutme::Asistan(islem, onay),
            IstekIcerigi::SurecListesi(liste) => Yurutme::SurecListesi(liste, onay),
            IstekIcerigi::OtonomYetki => Yurutme::OtonomYetki(OtonomYetki {
                kimlik: self.kimlik,
                istemci: self.istemci,
            }),
        }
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

        let Yurutme::Asistan(_, onay) = onaylanmis.yurutmeye_al() else {
            panic!("asistan yürütmesi bekleniyordu");
        };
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

//! TÜRK beyin katmanı — 3 aşamalı düşünce döngüsü (reasoning loop).

use super::onay_penceresi::{gorunur_metin, OnayAdimi, OnayPenceresi, TamMetin};
use super::otonom_zincir_planlayici::{self, ZincirAdimi, ZincirSonuc};
use crate::otomasyon::araclar::{self, AracCagrisiJson, AracKomut};
use crate::otomasyon::guvenlik::{self, KayitKaynagi};
use crate::otomasyon::onay::{OnayIstegi, OnayKaynagi, OnayKimligi, Yurutme};
use crate::otomasyon::vekil;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use turk::error::{Result, TurkError};

pub const SISTEM_PROMPT: &str = "\
Sen kullanıcının yerel yapay zeka asistanı TÜRK'sün (v3). \
Tamamen Türkçe, zeki ve sistem komutlarını tetikleyebilen bir asistansın. \
Araçlar: dosya_listele, terminal_komutu_calistir, sistem_durumu, proje_derle, proje_kontrol, \
dosya_yaz, dosya_olustur, hafiza_tara, web_arama, kod_yaz, otonom_derle, proje_refaktor. \
Çok adımlı komutlarda otonom_zincir devreye girer. \
JSON örnek: {\"arac\":\"proje_refaktor\",\"parametre\":\"src/lib.rs\",\"parametre2\":\"optimize et\"}";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "tur", rename_all = "snake_case")]
pub enum AsistanYanit {
    AracCagrisi {
        arac: String,
        parametre: Option<String>,
        parametre2: Option<String>,
    },
    DogalDil {
        metin: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BeyinTuru {
    KuralTabanli,
    YerelGguf,
}

pub trait Beyin: Send {
    fn tur(&self) -> BeyinTuru;
    fn yanit_uret(&mut self, kullanici: &str, hafiza_baglam: &str) -> Result<String>;
}

/// Kullanıcı onayı bekleyen işlem: tek araç ya da çok adımlı zincir.
#[derive(Debug, Clone)]
pub enum BekleyenIslem {
    Arac {
        girdi: String,
        arac: AracKomut,
    },
    Zincir {
        girdi: String,
        plan: Vec<ZincirAdimi>,
    },
}

impl BekleyenIslem {
    /// Onay penceresinde gösterilecek satırlar.
    pub fn ozet_satirlari(&self) -> Vec<String> {
        match self {
            Self::Arac { arac, .. } => vec![arac.ozet()],
            Self::Zincir { plan, .. } => plan
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let ayrinti = if a.vekil_temizlik {
                        vekil::sonlandirma_ozeti(&a.adaylar)
                    } else if let Some(arac) = &a.arac {
                        arac.ozet()
                    } else {
                        a.aciklama.clone()
                    };
                    format!("{}. {ayrinti}", i + 1)
                })
                .collect(),
        }
    }

    /// Onay penceresi: her adımın özeti, altında kısaltılmamış tam metni (tam kabuk komutu,
    /// yazılacak içerik); dosya yazan adım varsa yazmaya izin verilen klasörler.
    pub fn onay_penceresi(&self) -> OnayPenceresi {
        let vekil_listeleri: Vec<Option<String>> = match self {
            Self::Arac { .. } => vec![None],
            Self::Zincir { plan, .. } => plan
                .iter()
                .map(|a| {
                    (a.vekil_temizlik && !a.adaylar.is_empty()).then(|| {
                        a.adaylar
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                })
                .collect(),
        };
        let araclar: Vec<Option<&AracKomut>> = match self {
            Self::Arac { arac, .. } => vec![Some(arac)],
            Self::Zincir { plan, .. } => plan
                .iter()
                .map(|a| a.arac.as_ref().filter(|_| !a.vekil_temizlik))
                .collect(),
        };
        let adimlar = self
            .ozet_satirlari()
            .into_iter()
            .zip(araclar.iter().zip(&vekil_listeleri))
            .map(|(ozet, (arac, vekil_listesi))| OnayAdimi {
                ozet: gorunur_metin(&ozet).0,
                tam_metin: vekil_listesi
                    .clone()
                    .or_else(|| arac.and_then(AracKomut::onay_ayrintisi).map(str::to_string))
                    .filter(|m| !m.is_empty())
                    .map(|m| TamMetin::yeni(&m)),
            })
            .collect();
        let kok_notu = araclar
            .iter()
            .flatten()
            .any(|a| a.kok_sinirina_bagli())
            .then(|| {
                let kokler: Vec<String> = guvenlik::ayar()
                    .izinli_kokler
                    .iter()
                    .map(|k| k.display().to_string())
                    .collect();
                format!(
                    "Dosya araçları yalnız şu klasörlere yazar: {}",
                    kokler.join(" · ")
                )
            });
        OnayPenceresi {
            adimlar,
            zincir: matches!(self, Self::Zincir { .. }),
            kok_notu,
        }
    }

    pub(crate) fn etiket(&self) -> String {
        match self {
            Self::Arac { arac, .. } => arac.etiket().to_string(),
            Self::Zincir { .. } => "otonom_zincir".into(),
        }
    }
}

/// Zincirin bir adımı dosya yazıyor, süreç başlatıyor ya da süreç sonlandırıyorsa `true`.
fn zincir_onay_gerekir(plan: &[ZincirAdimi]) -> bool {
    plan.iter()
        .any(|a| a.vekil_temizlik || a.arac.as_ref().is_some_and(AracKomut::onay_gerekir))
}

/// Merkezi akıl — prompt → karar → araç → son cevap döngüsü
pub struct AsistanBeyni {
    ic_beyin: KuralTabanliBeyin,
    gguf_yolu: Option<PathBuf>,
    bekleyen: Option<OnayIstegi>,
}

impl AsistanBeyni {
    pub fn yeni() -> Self {
        Self {
            ic_beyin: KuralTabanliBeyin::yeni(),
            gguf_yolu: None,
            bekleyen: None,
        }
    }

    /// Onay bekleyen işlem (varsa).
    pub fn bekleyen_islem(&self) -> Option<&BekleyenIslem> {
        self.bekleyen.as_ref().and_then(OnayIstegi::islem)
    }

    /// Onay bekleyen istek (varsa): kimliği ve gösterilecek içeriği.
    pub fn bekleyen_istek(&self) -> Option<&OnayIstegi> {
        self.bekleyen.as_ref()
    }

    /// Kimliği verilen bekleyen isteği insan onayıyla çalıştırır.
    ///
    /// Kimlik şu an bekleyen isteğinki değilse (pencere eski, istek değişti ya da zaten
    /// onaylandı/reddedildi) hiçbir şey çalışmaz, `onay_eskidi` yazılır ve bekleyen istek
    /// olduğu gibi kalır.
    pub fn bekleyeni_onayla(
        &mut self,
        kimlik: OnayKimligi,
        kaynak: OnayKaynagi,
        istemci: &'static str,
    ) -> Result<String> {
        let istek = self.bekleyen_al(kimlik, kaynak.kayit(), istemci, "onay")?;
        let onaylanmis = istek
            .onayla(kaynak, istemci)
            .map_err(TurkError::RuntimeError)?;
        match onaylanmis.yurutmeye_al() {
            Yurutme::Asistan(BekleyenIslem::Arac { girdi, arac }, onay) => {
                let ham = araclar::arac_calistir(&arac, Some(&onay))?;
                Ok(self.arac_sonucunu_yorumla(&girdi, &arac, &ham))
            }
            Yurutme::Asistan(BekleyenIslem::Zincir { girdi, plan }, onay) => {
                let sonuc = otonom_zincir_planlayici::zincir_yurut(&plan, Some(&onay))?;
                Ok(zincir_yanit_bicimlendir(&girdi, sonuc))
            }
            // Asistan yalnız kendi isteklerini bekletir (`onaya_birak`).
            Yurutme::SurecListesi(..) | Yurutme::OtonomYetki(_) => Err(TurkError::RuntimeError(
                "Güvenlik: bu istek asistanda yürütülmez.".into(),
            )),
        }
    }

    /// Kimliği verilen bekleyen isteği çalıştırmadan iptal eder; `kaynak` reddin kanalıdır.
    /// Kimlik eskiyse hiçbir şey iptal edilmez (`onay_eskidi` yazılır) ve `None` döner.
    pub fn bekleyeni_reddet(
        &mut self,
        kimlik: OnayKimligi,
        kaynak: OnayKaynagi,
        istemci: &'static str,
    ) -> Option<String> {
        let istek = self
            .bekleyen_al(kimlik, kaynak.kayit(), istemci, "ret")
            .ok()?;
        let ozet = istek
            .islem()
            .map(|i| i.ozet_satirlari().join("; "))
            .unwrap_or_default();
        istek.reddet(kaynak, istemci);
        Some(format!(
            "İşlem iptal edildi, hiçbir şey çalıştırılmadı: {ozet}"
        ))
    }

    /// Bekleyen isteği yalnız kimliği eşleşirse çıkarır; eşleşmezse `onay_eskidi` yazar.
    fn bekleyen_al(
        &mut self,
        kimlik: OnayKimligi,
        kaynak: KayitKaynagi,
        istemci: &'static str,
        karar: &str,
    ) -> Result<OnayIstegi> {
        if self.bekleyen.as_ref().map(OnayIstegi::kimlik) == Some(kimlik) {
            return Ok(self.bekleyen.take().expect("bekleyen istek"));
        }
        let simdiki = self
            .bekleyen
            .as_ref()
            .map_or_else(|| "yok".to_string(), |i| i.kimlik().to_string());
        guvenlik::denetim_kaydet_baglamli(
            "onay_eskidi",
            "onay",
            &format!("{karar}: {kimlik} artık bekleyen istek değil (bekleyen: {simdiki})"),
            kaynak,
            Some(kimlik),
            Some(istemci),
        );
        Err(TurkError::ValueError(format!(
            "Bu onay artık geçerli değil ({kimlik}); hiçbir şey çalıştırılmadı."
        )))
    }

    /// Yeni isteği onaya bırakır. Aynı anda yalnız bir istek bekler: önceki istek varsa iptal
    /// edilir ve bu, yanıtın başında söylenir (yoksa önceki istek sohbette sessizce düşerdi).
    fn onaya_birak(&mut self, islem: BekleyenIslem) -> String {
        let mut iptal_notu = String::new();
        if let Some(eski) = self.bekleyen.take() {
            let ozet = eski
                .islem()
                .map(|i| i.ozet_satirlari().join("; "))
                .unwrap_or_default();
            iptal_notu =
                format!("ℹ Önceki onay isteği iptal edildi, hiçbir şey çalıştırılmadı: {ozet}\n");
            eski.birak("iptal_yeni_istek", KayitKaynagi::Sistem, None);
        }
        let satirlar = islem.ozet_satirlari();
        self.bekleyen = Some(OnayIstegi::asistan(islem));
        format!(
            "{iptal_notu}⚠ Onay gerekiyor — bu işlem dosya yazar, süreç başlatır ya da sonlandırır:\n{}\n\
             Onay penceresinden «Onayla» ya da «Reddet» seç.",
            satirlar
                .iter()
                .map(|s| format!("• {s}"))
                .collect::<Vec<_>>()
                .join("\n")
        )
    }

    pub fn gguf_model_ayarla(&mut self, yol: PathBuf) {
        self.gguf_yolu = Some(yol);
    }

    /// Aşama 1: Karar — doğal cevap mı, araç mı?
    pub fn analiz_et(&mut self, girdi: &str, hafiza_baglam: &str) -> Result<AsistanYanit> {
        let girdi = girdi.trim();
        if girdi.is_empty() {
            return Err(TurkError::ValueError("Boş girdi.".into()));
        }

        // Yalnızca belirgin araç niyeti varsa otomasyon tetiklenir
        if araclar::metin_arac_niyeti(girdi) {
            if let Some(arac) = araclar::json_veya_metin_arac(girdi) {
                return Ok(arac_to_yanit(&arac));
            }
        }

        let gguf_aktif = self.gguf_yolu.as_ref().is_some_and(|p| p.is_file());

        if !gguf_aktif {
            return Ok(AsistanYanit::DogalDil {
                metin: sohbet_fallback(girdi, hafiza_baglam),
            });
        }

        let llm_girdi = if hafiza_baglam.is_empty() {
            girdi.to_string()
        } else {
            format!("Bağlam:\n{hafiza_baglam}\n\nKullanıcı: {girdi}")
        };
        let metin = self.llm_metin_uret(&llm_girdi, hafiza_baglam)?;

        if araclar::metin_arac_niyeti(girdi) {
            if let Some(arac) = araclar::json_icerik_ayikla(&metin) {
                return Ok(arac_to_yanit(&arac));
            }
        }

        Ok(AsistanYanit::DogalDil { metin })
    }

    /// Tam düşünce döngüsü: Prompt → [Zincir | Karar] → [Araç + Otomasyon] → Son cevap
    pub fn dusunce_dongusu(&mut self, girdi: &str, hafiza_baglam: &str) -> Result<String> {
        // ALPER v0.3: çok adımlı zincir önceliği
        if otonom_zincir_planlayici::cok_adimli_mi(girdi) {
            if let Some(mut plan) = otonom_zincir_planlayici::plan_olustur(girdi) {
                // Süreç listesi onay isteğinden önce bir kez alınır; pencerede gösterilen ve
                // yürütülen liste aynıdır (S-02, L1).
                otonom_zincir_planlayici::vekil_adaylarini_al(&mut plan, vekil::surec_adaylari);
                if zincir_onay_gerekir(&plan) {
                    return Ok(self.onaya_birak(BekleyenIslem::Zincir {
                        girdi: girdi.to_string(),
                        plan,
                    }));
                }
                let sonuc = otonom_zincir_planlayici::zincir_yurut(&plan, None)?;
                return Ok(zincir_yanit_bicimlendir(girdi, sonuc));
            }
        }

        let birlesik_baglam = if hafiza_baglam.is_empty() {
            String::new()
        } else {
            format!("{hafiza_baglam}\n---")
        };

        let karar = self.analiz_et(girdi, &birlesik_baglam)?;

        match karar {
            AsistanYanit::DogalDil { metin } => Ok(metin),
            AsistanYanit::AracCagrisi {
                arac,
                parametre,
                parametre2,
            } => {
                let json = AracCagrisiJson {
                    arac,
                    parametre,
                    parametre2,
                    enjekte_hedef: None,
                };
                let arac_komut = araclar::AracKomut::json_den(&json)
                    .ok_or_else(|| TurkError::RuntimeError("Geçersiz araç çağrısı.".into()))?;

                if arac_komut.onay_gerekir() {
                    return Ok(self.onaya_birak(BekleyenIslem::Arac {
                        girdi: girdi.to_string(),
                        arac: arac_komut,
                    }));
                }

                // Aşama 2: Rust otomasyonu
                let ham_sonuc = araclar::arac_calistir(&arac_komut, None)?;

                // Aşama 3: Sonucu beyne geri besle → kullanıcıya özet cevap
                Ok(self.arac_sonucunu_yorumla(girdi, &arac_komut, &ham_sonuc))
            }
        }
    }

    /// Geriye uyumluluk
    pub fn islem(&mut self, girdi: &str, hafiza_baglam: &str) -> Result<String> {
        self.dusunce_dongusu(girdi, hafiza_baglam)
    }

    fn llm_metin_uret(&mut self, girdi: &str, hafiza_baglam: &str) -> Result<String> {
        if let Some(ref yol) = self.gguf_yolu {
            if !yol.is_file() {
                return Err(TurkError::RuntimeError(format!(
                    "GGUF model bulunamadı: {}",
                    yol.display()
                )));
            }
        }
        self.ic_beyin.yanit_uret(girdi, hafiza_baglam)
    }

    fn arac_sonucunu_yorumla(&self, kullanici: &str, arac: &AracKomut, ham: &str) -> String {
        if matches!(arac, AracKomut::WebArama { .. }) && ham.starts_with("[TÜRK]:") {
            return format!("[Araç: {}]\n{ham}", arac.etiket());
        }

        let ozet = match arac {
            AracKomut::SistemDurumu => {
                "İşte güncel sistem özeti. Görev Yöneticisi ile karşılaştırabilirsin."
            }
            AracKomut::DosyaListele { .. } if ham.starts_with("Hata:") => {
                "Dizini listeleyemedim; yolu kontrol et."
            }
            AracKomut::DosyaListele { .. } => "Dizin listesi hazır.",
            AracKomut::ProjeDerle { .. } => {
                if ham.contains('✗') || ham.to_lowercase().contains("error") {
                    "Derlemede sorun var — logu incele, birlikte düzeltiriz."
                } else {
                    "Proje derlemesi temiz görünüyor."
                }
            }
            AracKomut::ProjeKontrol { .. } => {
                // Başarı mesajı da "Rust hatası" içerir ("… bulunamadı"), bu yüzden
                // önekle ayırt edilir: ✓ temiz, ✗ hata; ikisi de yoksa araç hiç
                // çalışamamıştır (dizin/Cargo.toml yok, cargo başlatılamadı).
                let ham = ham.trim_start();
                if ham.starts_with('✓') {
                    "Kod temiz, derleme hatası yok."
                } else if ham.starts_with('✗') {
                    "Kodda hata yakaladım — dosya, satır ve açıklamalar aşağıda."
                } else {
                    "Kontrol tamamlanamadı — yukarıdaki nedene bak."
                }
            }
            AracKomut::DosyaYaz { .. } => "Dosya diske yazıldı.",
            AracKomut::DosyaOlustur { .. } => "Dosya oluşturuldu ve kaydedildi.",
            AracKomut::TerminalKomut { .. } => "Terminal komutu tamamlandı.",
            AracKomut::HafizaTara { .. }
                if ham.contains("için not bulunamadı") || ham.starts_with("Henüz not yok") =>
            {
                "Gösterecek not yok."
            }
            AracKomut::HafizaTara { anahtar_kelime } if anahtar_kelime.trim().is_empty() => {
                "Notların yukarıda; tamamı Notlar ekranında."
            }
            AracKomut::HafizaTara { .. } => "Not arşivinde eşleşen kayıtlar yukarıda.",
            AracKomut::WebArama { .. } => "Canlı web verisi alındı.",
            AracKomut::KodYaz { .. } => {
                "Kod dosyasını oluşturdum/güncelledim — kod_ustasi devrede."
            }
            AracKomut::OtonomDerle { .. } => {
                if ham.contains("✓ [DERLE]") {
                    "Otonom derleme döngüsü temiz tamamlandı, kanka! 🏎️"
                } else {
                    "Derleme döngüsü çalıştı — kalan hatalar için loga bak."
                }
            }
            AracKomut::ProjeRefaktor { .. } => {
                if ham.contains("✓ [REFAKTÖR]") {
                    "Geliştirme tamamlandı ve kararlı şekilde derlendi, hazır!"
                } else {
                    "Refaktör hattı çalıştı — enjeksiyon yapıldı, derleme raporuna bak."
                }
            }
        };

        format!(
            "[Araç: {}]\n{ham}\n\n— TÜRK: {ozet} (İstek: \"{kullanici}\")",
            arac.etiket()
        )
    }
}

fn zincir_yanit_bicimlendir(kullanici: &str, sonuc: ZincirSonuc) -> String {
    let mut cikti = sonuc.adim_loglari.join("\n");
    cikti.push_str("\n\n");
    for ham in &sonuc.ham_ciktilar {
        cikti.push_str("---\n");
        cikti.push_str(ham);
        cikti.push('\n');
    }
    cikti.push_str("\n— TÜRK: ");
    cikti.push_str(&sonuc.ozet);
    cikti.push_str(&format!(" (İstek: \"{kullanici}\")"));
    cikti
}

fn arac_to_yanit(arac: &AracKomut) -> AsistanYanit {
    match arac {
        AracKomut::DosyaListele { yol } => AsistanYanit::AracCagrisi {
            arac: "dosya_listele".into(),
            parametre: Some(yol.clone()),
            parametre2: None,
        },
        AracKomut::TerminalKomut { komut } => AsistanYanit::AracCagrisi {
            arac: "terminal_komutu_calistir".into(),
            parametre: Some(komut.clone()),
            parametre2: None,
        },
        AracKomut::SistemDurumu => AsistanYanit::AracCagrisi {
            arac: "sistem_durumu".into(),
            parametre: None,
            parametre2: None,
        },
        AracKomut::ProjeDerle { yol } => AsistanYanit::AracCagrisi {
            arac: "proje_derle".into(),
            parametre: Some(yol.clone()),
            parametre2: None,
        },
        AracKomut::ProjeKontrol { yol } => AsistanYanit::AracCagrisi {
            arac: "proje_kontrol".into(),
            parametre: Some(yol.clone()),
            parametre2: None,
        },
        AracKomut::DosyaYaz { yol, icerik } => AsistanYanit::AracCagrisi {
            arac: "dosya_yaz".into(),
            parametre: Some(yol.clone()),
            parametre2: Some(icerik.clone()),
        },
        AracKomut::DosyaOlustur { yol, icerik } => AsistanYanit::AracCagrisi {
            arac: "dosya_olustur".into(),
            parametre: Some(yol.clone()),
            parametre2: Some(icerik.clone()),
        },
        AracKomut::HafizaTara { anahtar_kelime } => AsistanYanit::AracCagrisi {
            arac: "hafiza_tara".into(),
            parametre: Some(anahtar_kelime.clone()),
            parametre2: None,
        },
        AracKomut::WebArama { sorgu } => AsistanYanit::AracCagrisi {
            arac: "web_arama".into(),
            parametre: Some(sorgu.clone()),
            parametre2: None,
        },
        AracKomut::KodYaz {
            yol,
            icerik,
            enjekte_hedef: _,
        } => AsistanYanit::AracCagrisi {
            arac: "kod_yaz".into(),
            parametre: Some(yol.clone()),
            parametre2: Some(icerik.clone()),
        },
        AracKomut::OtonomDerle {
            yol,
            uyarilari_temizle,
        } => AsistanYanit::AracCagrisi {
            arac: "otonom_derle".into(),
            parametre: Some(yol.clone()),
            parametre2: if *uyarilari_temizle {
                Some("uyarilar".into())
            } else {
                None
            },
        },
        AracKomut::ProjeRefaktor { yol, istek } => AsistanYanit::AracCagrisi {
            arac: "proje_refaktor".into(),
            parametre: Some(yol.clone()),
            parametre2: Some(istek.clone()),
        },
    }
}

pub struct KuralTabanliBeyin;

impl KuralTabanliBeyin {
    pub fn yeni() -> Self {
        Self
    }
}

impl Beyin for KuralTabanliBeyin {
    fn tur(&self) -> BeyinTuru {
        BeyinTuru::KuralTabanli
    }

    fn yanit_uret(&mut self, kullanici: &str, _hafiza_baglam: &str) -> Result<String> {
        let k = crate::otomasyon::guvenlik::kucuk_harf(kullanici);

        if k.contains("merhaba") || k.contains("selam") || k == "hey" {
            return Ok("Merhaba! Ben TÜRK — yerel kişisel yapay zeka sistemin. \
                 Sistem durumu, dosya listeleme, not alma, proje kontrol veya terminal için yaz."
                .into());
        }

        if k.contains("kim") && (k.contains("sen") || k.contains("türk") || k.contains("turk")) {
            return Ok(SISTEM_PROMPT.into());
        }

        if k.contains("yardım") || k.contains("yardim") || k.contains("komut") {
            return Ok(araclar::yardim_metni());
        }

        Ok(format!(
            "Anladım: \"{kullanici}\". 'yardım' yazarak komut listesine bakabilirsin."
        ))
    }
}

/// Yerel LLM bağlanana kadar samimi sohbet yanıtları (araç tetiklemez).
fn sohbet_fallback(kullanici: &str, _hafiza_baglam: &str) -> String {
    let k = crate::otomasyon::guvenlik::kucuk_harf(kullanici);

    // Yaş / doğum / yapım tarihi
    if k.contains("kaç yaş")
        || k.contains("kac yas")
        || k.contains("yaşındasın")
        || k.contains("yasindasin")
        || k.contains("ne zaman yazıl")
        || k.contains("ne zaman yazil")
        || k.contains("ne zaman yapıl")
        || k.contains("ne zaman yapil")
        || k.contains("doğum")
        || k.contains("dogum")
        || k.contains("yapım tarihi")
        || k.contains("yapim tarihi")
    {
        return "Ben TÜRK projesinin Rust ile yazılmış yerel asistanıyım; 2026'da geliştirildim. \
                Sohbeti ve notlarını bu bilgisayarda tutarım."
            .into();
    }

    // Kimlik / geliştirici
    if k.contains("seni kim eğitti")
        || k.contains("seni kim egiti")
        || k.contains("sen kimsin")
        || k.contains("kimsin")
        || k.contains("kim eğitti")
        || k.contains("kim egiti")
        || k.contains("sen nesin")
        || (k.contains("kim") && k.contains("sen"))
    {
        return "Ben TÜRK'üm: bilgisayarında çalışan, kural tabanlı bir komut asistanıyım. \
                Büyük dil modeli değilim; tanıdığım komutları yürütür, dosya yazan ya da süreç \
                başlatan her işte önce onayını alırım. Yalnız hava durumu internete çıkar. \
                Neler yapabildiğimi görmek için «yardım» yaz."
            .into();
    }

    if k.contains("interstellar")
        || k.contains("gönderme")
        || k.contains("gonderme")
        || k.contains("tars")
        || k.contains("cooper")
    {
        return "Interstellar göndermesini aldım, harika bir detay! 🌌 \
                TARS modunda değilim ama yerel çekirdekte seninle konuşmak güzel."
            .into();
    }

    if k.contains("merhaba") || k.contains("selam") || k == "hey" || k.contains("naber") {
        return "Selam! Ben TÜRK, yerel komut asistanın. Şunları deneyebilirsin: «sistem durumu», \
                «not al …», «dosya listele .», «projeyi kontrol et»."
            .into();
    }

    if k.contains("yardım") || k.contains("yardim") {
        return araclar::yardim_metni();
    }

    // Model eğitimi sohbetten değil, Eğitim Stüdyosu'ndan yapılır
    if ["eğit", "egit", "model kur", "xor"]
        .iter()
        .any(|t| k.contains(t))
    {
        return "Model eğitimi Eğitim Stüdyosu'nda yapılıyor (Ctrl+2): «Örnekler»den bir betik \
                aç, ▶ Çalıştır'a bas. XOR örneği veri istemez ve saniyeler içinde biter."
            .into();
    }

    // Tanınmayan istek: ne yapabildiğini açıkça söyle
    "Bu isteği tanımadım. Ben komut asistanıyım, serbest sohbet eden bir dil modeli değilim. \
     Deneyebileceklerin: «sistem durumu», «not al …», «notlarımı göster», «dosya listele .», \
     «projeyi kontrol et». Tam liste için «yardım» yaz."
        .into()
}

pub struct YerelGgufBeyin {
    model_yolu: PathBuf,
    yedek: KuralTabanliBeyin,
}

impl YerelGgufBeyin {
    pub fn yeni(model_yolu: PathBuf) -> Self {
        Self {
            model_yolu,
            yedek: KuralTabanliBeyin::yeni(),
        }
    }
}

impl Beyin for YerelGgufBeyin {
    fn tur(&self) -> BeyinTuru {
        BeyinTuru::YerelGguf
    }

    fn yanit_uret(&mut self, kullanici: &str, hafiza_baglam: &str) -> Result<String> {
        if !self.model_yolu.is_file() {
            return Err(TurkError::RuntimeError(format!(
                "GGUF model bulunamadı: {}",
                self.model_yolu.display()
            )));
        }
        self.yedek.yanit_uret(kullanici, hafiza_baglam)
    }
}

pub struct TurkBeyin;

impl TurkBeyin {
    pub fn varsayilan() -> Box<dyn Beyin + Send> {
        Box::new(KuralTabanliBeyin::yeni())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bekleyen isteğin kimliği (pencerenin tuttuğu değer).
    fn kimlik(beyin: &AsistanBeyni) -> OnayKimligi {
        beyin.bekleyen_istek().expect("bekleyen istek").kimlik()
    }

    /// Pencerenin yaptığı gibi: gösterilen isteğin kimliğiyle onaylar.
    fn onayla(beyin: &mut AsistanBeyni) -> Result<String> {
        let k = kimlik(beyin);
        beyin.bekleyeni_onayla(k, OnayKaynagi::Pencere, "test")
    }

    fn reddet(beyin: &mut AsistanBeyni) -> Option<String> {
        let k = kimlik(beyin);
        beyin.bekleyeni_reddet(k, OnayKaynagi::Pencere, "test")
    }

    #[test]
    fn test_dusunce_dongusu_proje_kontrol() {
        guvenlik::test_ortami();
        let mut beyin = AsistanBeyni::yeni();
        let y = beyin.dusunce_dongusu("hata var mı", "").unwrap();
        assert!(y.contains("Onay gerekiyor"), "{y}");
        assert!(beyin.bekleyen_islem().is_some());
        let y = onayla(&mut beyin).unwrap();
        assert!(y.contains("Araç: proje_kontrol"));
        assert!(beyin.bekleyen_islem().is_none());
    }

    /// Listeleme başarısızsa yanıt «Dizin listesi hazır» demez.
    #[test]
    fn dosya_listele_hatasi_hazir_diye_yorumlanmaz() {
        let beyin = AsistanBeyni::yeni();
        let arac = AracKomut::DosyaListele { yol: "yok".into() };
        let y =
            beyin.arac_sonucunu_yorumla("dosya listele yok", &arac, "Hata: Yol bulunamadı: yok");
        assert!(!y.contains("hazır"), "{y}");
        assert!(y.contains("listeleyemedim"), "{y}");
        let y = beyin.arac_sonucunu_yorumla("dosya listele .", &arac, ". — 2 öğe:\na\nb");
        assert!(y.contains("Dizin listesi hazır"), "{y}");
    }

    #[test]
    fn proje_kontrol_basarisi_hata_diye_yorumlanmaz() {
        let beyin = AsistanBeyni::yeni();
        let arac = AracKomut::ProjeKontrol { yol: ".".into() };
        let temiz = beyin.arac_sonucunu_yorumla(
            "cargo check",
            &arac,
            "✓ Projede herhangi bir Rust hatası bulunamadı, kanka! 🏎️\n(Dizin: .)",
        );
        assert!(temiz.contains("Kod temiz"), "{temiz}");
        assert!(!temiz.contains("hata yakaladım"), "{temiz}");
        let hatali =
            beyin.arac_sonucunu_yorumla("cargo check", &arac, "✗ 2 Rust hatası bulundu (.):");
        assert!(hatali.contains("hata yakaladım"), "{hatali}");
        let calismadi =
            beyin.arac_sonucunu_yorumla("cargo check", &arac, "Proje dizini bulunamadı: yok");
        assert!(calismadi.contains("tamamlanamadı"), "{calismadi}");
        assert!(!calismadi.contains("Kod temiz"), "{calismadi}");
    }

    #[test]
    fn yazan_arac_onaysiz_calismaz() {
        let kok = guvenlik::test_ortami();
        let yol = kok.join("onaysiz.txt");
        let _ = std::fs::remove_file(&yol);
        let mut beyin = AsistanBeyni::yeni();
        let komut = format!(
            "{{\"arac\":\"dosya_yaz\",\"parametre\":\"{}\",\"parametre2\":\"x\"}}",
            yol.display().to_string().replace('\\', "/")
        );
        let y = beyin.dusunce_dongusu(&komut, "").unwrap();
        assert!(y.contains("Onay gerekiyor"), "{y}");
        assert!(!yol.exists());
        let reddedilen = kimlik(&beyin);
        let iptal = reddet(&mut beyin).unwrap();
        assert!(iptal.contains("iptal"));
        assert!(!yol.exists());
        assert!(beyin
            .bekleyeni_onayla(reddedilen, OnayKaynagi::Pencere, "test")
            .is_err());
        assert!(!yol.exists());
    }

    #[test]
    fn kabuk_komutu_onaysiz_calismaz() {
        guvenlik::test_ortami();
        let mut beyin = AsistanBeyni::yeni();
        let y = beyin.dusunce_dongusu("çalıştır: echo selam", "").unwrap();
        assert!(
            y.contains("Onay gerekiyor") && y.contains("echo selam"),
            "{y}"
        );
        let y = onayla(&mut beyin).unwrap();
        assert!(y.contains("selam"), "{y}");
    }

    #[test]
    fn onay_penceresi_komutu_ve_icerigi_kisaltmaz() {
        let kok = guvenlik::test_ortami();
        let komut = format!("echo {}; echo son", "a".repeat(250));
        let islem = BekleyenIslem::Arac {
            girdi: String::new(),
            arac: AracKomut::TerminalKomut {
                komut: komut.clone(),
            },
        };
        assert!(!islem.ozet_satirlari()[0].contains("echo son"));
        let tam = islem.onay_penceresi().satirlar().join("\n");
        assert!(tam.contains(&komut), "{tam}");
        assert!(!tam.contains("klasörlere yazar"), "{tam}");

        let kisa = BekleyenIslem::Arac {
            girdi: String::new(),
            arac: AracKomut::TerminalKomut { komut: "ls".into() },
        };
        assert_eq!(kisa.onay_penceresi().satirlar(), kisa.ozet_satirlari());

        let yaz = BekleyenIslem::Arac {
            girdi: String::new(),
            arac: AracKomut::DosyaYaz {
                yol: kok.join("a.txt").display().to_string(),
                icerik: "gizli satır".into(),
            },
        };
        let tam = yaz.onay_penceresi().satirlar().join("\n");
        assert!(tam.contains("gizli satır"), "{tam}");
        assert!(tam.contains("klasörlere yazar"), "{tam}");
        assert!(tam.contains(&kok.display().to_string()), "{tam}");
    }

    fn dosya_yazma(yol: &std::path::Path) -> BekleyenIslem {
        BekleyenIslem::Arac {
            girdi: String::new(),
            arac: AracKomut::DosyaYaz {
                yol: yol.display().to_string(),
                icerik: "yazildi".into(),
            },
        }
    }

    fn denetim_satirlari() -> Vec<serde_json::Value> {
        std::fs::read_to_string(guvenlik::ayar().denetim_dosyasi)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect()
    }

    /// U-1 (ADR-0012): pencere A'yı gösterirken yeni mesaj B isteğini oluşturdu. A'nın
    /// kimliğiyle gelen onay B'yi çalıştırmaz, A'yı da çalıştırmaz; `onay_eskidi` yazılır ve
    /// B bekler. Eski API'de (`onayla()`) bu onay B'yi çalıştırıyordu.
    #[test]
    fn eski_kimlikle_onay_reddedilir() {
        let kok = guvenlik::test_ortami().join("u1_eski_kimlik");
        std::fs::create_dir_all(&kok).unwrap();
        let (a, b) = (kok.join("a.txt"), kok.join("b.txt"));
        let mut beyin = AsistanBeyni::yeni();
        let ilk = beyin.onaya_birak(dosya_yazma(&a));
        assert!(!ilk.contains("iptal edildi"), "{ilk}");
        let eski = kimlik(&beyin);
        // Windows denemesi: önceki istek sohbette hiçbir not olmadan düşüyordu.
        let ikinci = beyin.onaya_birak(dosya_yazma(&b));
        assert!(
            ikinci.starts_with("ℹ Önceki onay isteği iptal edildi") && ikinci.contains("a.txt"),
            "{ikinci}"
        );
        let yeni = kimlik(&beyin);
        assert_ne!(eski, yeni);

        let hata = beyin
            .bekleyeni_onayla(eski, OnayKaynagi::Pencere, "test")
            .expect_err("eski kimlik reddedilmeli");
        assert!(hata.to_string().contains("artık geçerli değil"), "{hata}");
        assert!(!a.exists() && !b.exists(), "hiçbir dosya yazılmamalı");
        assert_eq!(kimlik(&beyin), yeni, "yeni istek beklemeye devam eder");
        assert!(
            beyin
                .bekleyeni_reddet(eski, OnayKaynagi::Pencere, "test")
                .is_none(),
            "eski kimlikle ret de yeni isteği iptal etmez"
        );
        assert_eq!(kimlik(&beyin), yeni);

        let eskidi: Vec<_> = denetim_satirlari()
            .into_iter()
            .filter(|v| v["olay"] == "onay_eskidi" && v["onay_id"] == eski.deger())
            .collect();
        assert_eq!(eskidi.len(), 2, "{eskidi:?}");
        assert_eq!(eskidi[0]["kaynak"], "pencere");
        assert_eq!(eskidi[0]["istemci"], "test");
        assert!(reddet(&mut beyin).is_some());
        assert!(!b.exists());
    }

    /// U-2 (ADR-0012): bir onay tek kullanımlıktır; aynı kimlikle ikinci onay hiçbir şey
    /// çalıştırmaz.
    #[test]
    fn onay_tek_kullanimlik() {
        let kok = guvenlik::test_ortami().join("u2_tek_kullanim");
        std::fs::create_dir_all(&kok).unwrap();
        let yol = kok.join("bir_kez.txt");
        let _ = std::fs::remove_file(&yol);
        let mut beyin = AsistanBeyni::yeni();
        beyin.onaya_birak(dosya_yazma(&yol));
        let k = kimlik(&beyin);
        beyin
            .bekleyeni_onayla(k, OnayKaynagi::Pencere, "test")
            .unwrap();
        assert!(yol.exists());
        std::fs::remove_file(&yol).unwrap();
        assert!(beyin
            .bekleyeni_onayla(k, OnayKaynagi::Pencere, "test")
            .is_err());
        assert!(!yol.exists(), "ikinci onay yeniden yazmamalı");
    }

    /// U-4 (ADR-0012): onay isteği, onay ve yürütme adımı kayıtları aynı `onay_id`'yi taşır.
    #[test]
    fn adim_kayitlari_onay_kimligini_tasir() {
        let kok = guvenlik::test_ortami().join("u4_adim_kaydi");
        std::fs::create_dir_all(&kok).unwrap();
        let yol = kok.join("adim.txt");
        let mut beyin = AsistanBeyni::yeni();
        beyin.onaya_birak(dosya_yazma(&yol));
        let k = kimlik(&beyin);
        beyin
            .bekleyeni_onayla(k, OnayKaynagi::Sohbet, "test")
            .unwrap();
        let satirlar: Vec<_> = denetim_satirlari()
            .into_iter()
            .filter(|v| v["onay_id"] == k.deger())
            .collect();
        let olaylar: Vec<&str> = satirlar.iter().filter_map(|v| v["olay"].as_str()).collect();
        assert_eq!(
            olaylar,
            ["onay_istendi", "onaylandi", "calistiriliyor", "tamamlandi"],
            "{satirlar:?}"
        );
        for v in &satirlar[1..] {
            assert_eq!(v["kaynak"], "sohbet", "{v}");
            assert_eq!(v["istemci"], "test", "{v}");
        }
    }

    fn zincir_adimi(etiket: &str, arac: Option<AracKomut>, vekil: bool) -> ZincirAdimi {
        ZincirAdimi {
            etiket: etiket.into(),
            aciklama: format!("{etiket} açıklaması"),
            yol: None,
            arac,
            vekil_temizlik: vekil,
            adaylar: Vec::new(),
        }
    }

    /// Birden fazla dosya yazan, kabuk komutu, Vekil ve araçsız adım içeren zincirde her adım
    /// kendi özetiyle, kendi tam metniyle ve doğru sırada gösterilir; içerikler karışmaz.
    #[test]
    fn zincir_onay_penceresi_her_adimi_kendi_ayrintisiyla_gosterir() {
        let kok = guvenlik::test_ortami();
        let a_icerik = "# A dosyası\nalfa satırı";
        let b_icerik = "# B dosyası\nbeta satırı";
        let kod = "fn topla(a: i32, b: i32) -> i32 {\n    a + b\n}\n";
        let komut = format!("echo {}; echo zincir-sonu", "z".repeat(250));
        let plan = vec![
            zincir_adimi(
                "a_yaz",
                Some(AracKomut::DosyaYaz {
                    yol: kok.join("a.md").display().to_string(),
                    icerik: a_icerik.into(),
                }),
                false,
            ),
            zincir_adimi("vekil", None, true),
            zincir_adimi(
                "b_olustur",
                Some(AracKomut::DosyaOlustur {
                    yol: kok.join("b.md").display().to_string(),
                    icerik: b_icerik.into(),
                }),
                false,
            ),
            zincir_adimi(
                "kod",
                Some(AracKomut::KodYaz {
                    yol: kok.join("c.rs").display().to_string(),
                    icerik: kod.into(),
                    enjekte_hedef: None,
                }),
                false,
            ),
            zincir_adimi("sistem", Some(AracKomut::SistemDurumu), false),
            zincir_adimi(
                "komut",
                Some(AracKomut::TerminalKomut {
                    komut: komut.clone(),
                }),
                false,
            ),
            zincir_adimi("atla", None, false),
        ];
        let islem = BekleyenIslem::Zincir {
            girdi: String::new(),
            plan,
        };
        let p = islem.onay_penceresi();
        assert!(p.zincir);
        assert_eq!(p.adimlar.len(), 7);

        // Özetler numaralı, sırası plandaki gibi.
        let beklenen_ozet = [
            "1. Dosyaya yaz: ",
            "2. Vekil: ",
            "3. Dosya oluştur: ",
            "4. Kod dosyası yaz: ",
            "5. Sistem durumunu oku",
            "6. Kabuk komutu çalıştır: ",
            "7. atla açıklaması",
        ];
        for (a, b) in p.adimlar.iter().zip(beklenen_ozet) {
            assert!(a.ozet.starts_with(b), "{} ≠ {b}", a.ozet);
        }
        assert!(p.adimlar[0].ozet.contains("a.md") && p.adimlar[2].ozet.contains("b.md"));
        assert!(p.adimlar[3].ozet.contains("c.rs (3 satır"));

        // Tam metin her adımın kendi içeriği; Vekil, okuma ve araçsız adımda yok.
        let tam: Vec<Option<&str>> = p
            .adimlar
            .iter()
            .map(|a| a.tam_metin.as_ref().map(|t| t.metin.as_str()))
            .collect();
        assert_eq!(
            tam,
            vec![
                Some(a_icerik),
                None,
                Some(b_icerik),
                Some(kod),
                None,
                Some(komut.as_str()),
                None
            ]
        );
        assert_eq!(p.tam_metinli_adim(), 4);
        let t = p.adimlar[3].tam_metin.as_ref().unwrap();
        assert_eq!((t.satir, t.karakter), (3, kod.chars().count()));
        assert!(!t.gizli_karakter);

        // Düz metinde her tam metin kendi özetinin hemen altında, sonraki özetten önce;
        // başlık adım numarasını taşır. İzinli klasör notu bir kez, en sonda.
        let satirlar = p.satirlar();
        let konum = |aranan: &str| {
            satirlar
                .iter()
                .position(|s| s.contains(aranan))
                .unwrap_or_else(|| panic!("«{aranan}» yok: {satirlar:#?}"))
        };
        assert!(konum("1. Dosyaya yaz") < konum("alfa satırı"));
        assert!(konum("alfa satırı") < konum("2. Vekil"));
        assert!(konum("3. Dosya oluştur") < konum("beta satırı"));
        assert!(konum("beta satırı") < konum("4. Kod dosyası"));
        assert!(konum("4. Kod dosyası") < konum("a + b"));
        assert!(konum("a + b") < konum("5. Sistem"));
        assert!(konum("6. Kabuk") < konum("zincir-sonu"));
        assert!(satirlar[konum("alfa satırı")].starts_with("── 1. adımın tam metni"));
        assert!(satirlar[konum("beta satırı")].starts_with("── 3. adımın tam metni"));
        assert!(satirlar[konum("zincir-sonu")].starts_with("── 6. adımın tam metni"));
        assert_eq!(
            satirlar
                .iter()
                .filter(|s| s.contains("klasörlere yazar"))
                .count(),
            1
        );
        assert!(satirlar
            .last()
            .unwrap()
            .contains(&kok.display().to_string()));
    }

    /// Planlayıcının ürettiği zincir (sistem kontrolü → kod yazma → derleme): onay penceresi
    /// her adımı gösterir, yazılacak kod tam görünür; sohbet özeti de tüm adımları listeler.
    #[test]
    fn planlanan_zincir_onay_penceresinde_tam_gorunur() {
        guvenlik::test_ortami();
        let mut beyin = AsistanBeyni::yeni();
        let y = beyin
            .dusunce_dongusu(
                "Sistemi kontrol et ve ardından src/ornek.rs dosyasına kod yaz, sonra derle",
                "",
            )
            .unwrap();
        let islem = beyin.bekleyen_islem().expect("zincir onay bekler").clone();
        let BekleyenIslem::Zincir { plan, .. } = &islem else {
            panic!("zincir bekleniyordu: {islem:?}");
        };
        let etiketler: Vec<&str> = plan.iter().map(|a| a.etiket.as_str()).collect();
        assert_eq!(etiketler, ["sistem_kontrol", "kod_enjekte", "otonom_derle"]);

        let p = islem.onay_penceresi();
        assert_eq!(p.adimlar.len(), 3);
        assert!(p.adimlar[0].ozet.starts_with("1. Sistem durumunu oku"));
        assert!(p.adimlar[1]
            .ozet
            .starts_with("2. Kod dosyası yaz: src/ornek.rs"));
        assert!(p.adimlar[2].ozet.starts_with("3. Otonom derleme döngüsü"));
        assert_eq!(
            p.adimlar[1].tam_metin.as_ref().map(|t| t.metin.as_str()),
            Some(crate::otomasyon::kod_ustasi::MERHABA_DUNYA_RS)
        );
        assert!(p.adimlar[0].tam_metin.is_none() && p.adimlar[2].tam_metin.is_none());
        assert!(p.kok_notu.is_some());

        for ozet in islem.ozet_satirlari() {
            assert!(y.contains(&format!("• {ozet}")), "{ozet} sohbette yok: {y}");
        }
        assert!(reddet(&mut beyin).is_some());
    }

    /// Onaylanan çok dosyalı zincir, pencerede gösterilen içeriği aynen yazar; denetim kaydında
    /// onay istenen ve onaylanan adımlar aynıdır.
    #[test]
    fn onaylanan_zincir_gosterilen_icerigi_yazar() {
        let kok = guvenlik::test_ortami().join("zincir_yaz");
        std::fs::create_dir_all(&kok).unwrap();
        let icerikler = [
            ("bir.txt", "birinci dosya\nikinci satır"),
            ("iki.txt", "ikinci dosya — çğışöü"),
            ("uc.txt", "üçüncü dosya"),
        ];
        let plan: Vec<ZincirAdimi> = icerikler
            .iter()
            .map(|(ad, icerik)| {
                zincir_adimi(
                    ad,
                    Some(AracKomut::DosyaYaz {
                        yol: kok.join(ad).display().to_string(),
                        icerik: (*icerik).into(),
                    }),
                    false,
                )
            })
            .collect();
        let mut beyin = AsistanBeyni::yeni();
        beyin.onaya_birak(BekleyenIslem::Zincir {
            girdi: "üç dosya yaz".into(),
            plan,
        });
        let p = beyin.bekleyen_islem().unwrap().onay_penceresi();
        let gosterilen: Vec<String> = p
            .adimlar
            .iter()
            .map(|a| a.tam_metin.as_ref().unwrap().metin.clone())
            .collect();
        for (ad, _) in &icerikler {
            assert!(!kok.join(ad).exists(), "onaydan önce yazılmamalı: {ad}");
        }

        onayla(&mut beyin).unwrap();
        for ((ad, icerik), goster) in icerikler.iter().zip(&gosterilen) {
            let yazilan = std::fs::read_to_string(kok.join(ad)).unwrap();
            assert_eq!(&yazilan, icerik);
            assert_eq!(&yazilan, goster);
        }

        let denetim = std::fs::read_to_string(guvenlik::ayar().denetim_dosyasi).unwrap();
        let bul = |olay: &str| {
            denetim
                .lines()
                .rev()
                .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
                .find(|v| {
                    v["olay"] == olay
                        && v["ayrinti"].as_str().is_some_and(|a| a.contains("bir.txt"))
                })
                .unwrap_or_else(|| panic!("{olay} kaydı yok"))
        };
        let istendi = bul("onay_istendi");
        let onaylandi = bul("onaylandi");
        assert_eq!(istendi["ayrinti"], onaylandi["ayrinti"]);
        assert_eq!(istendi["kaynak"], "sistem");
        assert_eq!(onaylandi["kaynak"], "pencere");
        assert_eq!(onaylandi["istemci"], "test");
        assert!(onaylandi["onay_id"].is_u64(), "{onaylandi}");
        assert_eq!(istendi["onay_id"], onaylandi["onay_id"]);
        let ayrinti = onaylandi["ayrinti"].as_str().unwrap();
        for (i, (ad, _)) in icerikler.iter().enumerate() {
            assert!(
                ayrinti.contains(&format!("{}. Dosyaya yaz: ", i + 1)),
                "{ayrinti}"
            );
            assert!(ayrinti.contains(ad), "{ayrinti}");
        }
    }

    /// Gizli karakterli kısa komut: özet de tam metin de karakteri görünür gösterir, uyarı açılır.
    #[test]
    fn gizli_karakterli_komut_isaretlenir() {
        guvenlik::test_ortami();
        let islem = BekleyenIslem::Arac {
            girdi: String::new(),
            arac: AracKomut::TerminalKomut {
                komut: "echo zararsız\u{202E}fr- mr\u{202C}".into(),
            },
        };
        let p = islem.onay_penceresi();
        assert!(
            !p.adimlar[0].ozet.contains('\u{202E}'),
            "{}",
            p.adimlar[0].ozet
        );
        assert!(p.adimlar[0].ozet.contains("‹U+202E›"));
        let t = p.adimlar[0]
            .tam_metin
            .as_ref()
            .expect("gizli karakterde tam metin");
        assert!(t.gizli_karakter);
        assert_eq!(t.metin, "echo zararsız‹U+202E›fr- mr‹U+202C›");
    }

    /// Zincir onay penceresi sonlandırılacak her süreci adı ve PID'iyle gösterir (S-02, L1).
    #[test]
    fn zincir_onayinda_surec_listesi_gorunur() {
        let mut vekil = zincir_adimi("vekil_temizle", None, true);
        vekil.adaylar = vec![
            vekil::SurecKimligi::test_icin(4120, "chrome.exe", 1_700_000_000),
            vekil::SurecKimligi::test_icin(5300, "Code.exe", 1_700_000_100),
        ];
        let islem = BekleyenIslem::Zincir {
            girdi: "sistemi kontrol et ve temizle".into(),
            plan: vec![
                zincir_adimi("sistem_kontrol", Some(AracKomut::SistemDurumu), false),
                vekil,
            ],
        };
        let pencere = islem.onay_penceresi();
        let adim = &pencere.adimlar[1];
        assert!(adim.ozet.contains("chrome.exe (PID 4120)"), "{}", adim.ozet);
        assert!(adim.ozet.contains("Code.exe (PID 5300)"), "{}", adim.ozet);
        let tam = &adim
            .tam_metin
            .as_ref()
            .expect("süreç listesi tam metinde")
            .metin;
        assert_eq!(tam, "chrome.exe (PID 4120)\nCode.exe (PID 5300)");
        assert!(pencere.adimlar[0].tam_metin.is_none());
    }

    #[test]
    fn bos_aday_listesi_pencerede_belirtilir() {
        let islem = BekleyenIslem::Zincir {
            girdi: "sistemi kontrol et ve temizle".into(),
            plan: vec![zincir_adimi("vekil_temizle", None, true)],
        };
        let pencere = islem.onay_penceresi();
        assert!(
            pencere.adimlar[0].ozet.contains("bulunamadı"),
            "{}",
            pencere.adimlar[0].ozet
        );
        assert!(pencere.adimlar[0].tam_metin.is_none());
    }

    #[test]
    fn vekil_temizligi_iceren_zincir_onay_bekler() {
        guvenlik::test_ortami();
        let mut beyin = AsistanBeyni::yeni();
        let y = beyin
            .dusunce_dongusu("Sistemi kontrol et ve vekil ile temizle", "")
            .unwrap();
        assert!(y.contains("Onay gerekiyor") && y.contains("Vekil"), "{y}");
        assert!(matches!(
            beyin.bekleyen_islem(),
            Some(BekleyenIslem::Zincir { .. })
        ));
        assert!(reddet(&mut beyin).is_some());
    }

    #[test]
    fn test_dusunce_dongusu_arac() {
        let mut beyin = AsistanBeyni::yeni();
        let y = beyin.dusunce_dongusu("sistem durumu", "").unwrap();
        assert!(y.contains("Araç:") && (y.contains("CPU") || y.contains("RAM")));
    }

    #[test]
    fn test_dusunce_dongusu_dogal() {
        let mut beyin = AsistanBeyni::yeni();
        let y = beyin.dusunce_dongusu("merhaba", "").unwrap();
        assert!(y.contains("TÜRK") || y.to_lowercase().contains("merhaba"));
    }

    #[test]
    fn test_sohbet_sistem_durumu_tetiklemez() {
        let mut beyin = AsistanBeyni::yeni();
        let uzun = "Ne arıyorsunuz? Tutun elinden götürün";
        let y = beyin
            .dusunce_dongusu(uzun, "önceki mesaj: merhaba")
            .unwrap();
        assert!(!y.contains("Araç: sistem_durumu"));
        assert!(!y.contains("CPU:"));
        assert!(y.contains("Bu isteği tanımadım"));
    }

    #[test]
    fn test_sohbet_yas_sorgusu() {
        let mut beyin = AsistanBeyni::yeni();
        let y = beyin.dusunce_dongusu("kaç yaşındasın", "").unwrap();
        assert!(y.contains("2026"));
        assert!(y.contains("Rust"));
        assert!(!y.contains("Araç:"));
    }

    #[test]
    fn test_sohbet_kimlik_sorgusu() {
        let mut beyin = AsistanBeyni::yeni();
        let y = beyin.dusunce_dongusu("sen kimsin", "").unwrap();
        assert!(y.contains("TÜRK"));
        assert!(y.contains("kural tabanlı"), "{y}");
        assert!(y.contains("Büyük dil modeli değilim"), "{y}");
        assert!(!y.contains("SISTEM_PROMPT"));
        assert!(!y.contains("Araç:"));
    }

    #[test]
    fn test_interstellar_sohbet() {
        let mut beyin = AsistanBeyni::yeni();
        let y = beyin
            .dusunce_dongusu("Interstellar göndermesini aldım", "")
            .unwrap();
        assert!(y.contains("Interstellar") || y.contains("🌌"));
        assert!(!y.contains("Araç:"));
    }
}

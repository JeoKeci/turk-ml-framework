//! TÜRK araç (tool calling) kaydı — JSON ve doğal dil → sistem eylemleri.

use super::derleyici::otonom_derle_rapor;
use super::guvenlik::{self, harf_duyarsiz_bul, kucuk_harf, Onay};
use super::kod_ustasi::{self, kod_yaz_uygula};
use super::notlar::hafiza_tara_ozet;
use super::refaktor::proje_refaktor_yurut;
use super::sistem::{
    dosya_olustur, dosya_yaz, dosyalari_listele, proje_derle, proje_kontrol, sistem_durumu,
    terminal_komutu_calistir,
};
use super::web::{canli_hava_durumu_cek, hava_sorgusu_mu, sehir_ayikla};
use serde::Deserialize;
use turk::error::Result;

/// Onay özetinde kabuk komutu ve isteklerin gösterilen en fazla karakter sayısı.
const OZET_SINIRI: usize = 200;

/// Metin onay özetine sığmıyor ve kısaltılıyorsa `true`.
fn ozette_kisalir(m: &str) -> bool {
    m.chars().count() > OZET_SINIRI
}

/// Kısa komut da görünmez ya da yön değiştiren karakter içeriyorsa onay penceresinde tam
/// metin kutusunda, uyarıyla gösterilir.
fn tam_metin_gerekir(m: &str) -> bool {
    ozette_kisalir(m) || crate::asistan::onay_penceresi::gizli_karakter_var(m)
}

/// LLM'den beklenen JSON araç çağrısı
#[derive(Debug, Clone, Deserialize)]
pub struct AracCagrisiJson {
    pub arac: String,
    #[serde(default)]
    pub parametre: Option<String>,
    /// `dosya_yaz` / `dosya_olustur` / `kod_yaz` için içerik
    #[serde(default)]
    pub parametre2: Option<String>,
    /// `kod_yaz` enjeksiyon hedefi (fonksiyon/satır)
    #[serde(default)]
    pub enjekte_hedef: Option<String>,
}

/// LLM veya kural motorunun çağırabileceği araçlar
#[derive(Debug, Clone)]
pub enum AracKomut {
    DosyaListele {
        yol: String,
    },
    TerminalKomut {
        komut: String,
    },
    SistemDurumu,
    ProjeDerle {
        yol: String,
    },
    ProjeKontrol {
        yol: String,
    },
    DosyaYaz {
        yol: String,
        icerik: String,
    },
    DosyaOlustur {
        yol: String,
        icerik: String,
    },
    HafizaTara {
        anahtar_kelime: String,
    },
    WebArama {
        sorgu: String,
    },
    KodYaz {
        yol: String,
        icerik: String,
        enjekte_hedef: Option<String>,
    },
    OtonomDerle {
        yol: String,
        uyarilari_temizle: bool,
    },
    ProjeRefaktor {
        yol: String,
        istek: String,
    },
}

impl AracKomut {
    pub fn etiket(&self) -> &'static str {
        match self {
            Self::DosyaListele { .. } => "dosya_listele",
            Self::TerminalKomut { .. } => "terminal_komutu_calistir",
            Self::SistemDurumu => "sistem_durumu",
            Self::ProjeDerle { .. } => "proje_derle",
            Self::ProjeKontrol { .. } => "proje_kontrol",
            Self::DosyaYaz { .. } => "dosya_yaz",
            Self::DosyaOlustur { .. } => "dosya_olustur",
            Self::HafizaTara { .. } => "hafiza_tara",
            Self::WebArama { .. } => "web_arama",
            Self::KodYaz { .. } => "kod_yaz",
            Self::OtonomDerle { .. } => "otonom_derle",
            Self::ProjeRefaktor { .. } => "proje_refaktor",
        }
    }

    /// Araç dosya yazıyor, süreç başlatıyor ya da kod değiştiriyorsa `true`:
    /// bu araçlar kullanıcı onayı olmadan çalıştırılmaz.
    pub fn onay_gerekir(&self) -> bool {
        match self {
            Self::DosyaListele { .. }
            | Self::SistemDurumu
            | Self::HafizaTara { .. }
            | Self::WebArama { .. } => false,
            Self::TerminalKomut { .. }
            | Self::ProjeDerle { .. }
            | Self::ProjeKontrol { .. }
            | Self::DosyaYaz { .. }
            | Self::DosyaOlustur { .. }
            | Self::KodYaz { .. }
            | Self::OtonomDerle { .. }
            | Self::ProjeRefaktor { .. } => true,
        }
    }

    /// Onay penceresinde ve denetim kaydında gösterilen tek satırlık açıklama.
    pub fn ozet(&self) -> String {
        fn kisalt(m: &str) -> String {
            if ozette_kisalir(m) {
                format!("{}…", m.chars().take(OZET_SINIRI).collect::<String>())
            } else {
                m.to_string()
            }
        }
        match self {
            Self::DosyaListele { yol } => format!("Dizini listele: {yol}"),
            Self::TerminalKomut { komut } => format!("Kabuk komutu çalıştır: {}", kisalt(komut)),
            Self::SistemDurumu => "Sistem durumunu oku".into(),
            Self::ProjeDerle { yol } => {
                format!("cargo check çalıştır (derleme betikleri dahil): {yol}")
            }
            Self::ProjeKontrol { yol } => {
                format!("cargo check çalıştır (derleme betikleri dahil): {yol}")
            }
            Self::DosyaYaz { yol, icerik } => format!(
                "Dosyaya yaz: {yol} ({} karakter, varsa eskisi yedeklenir)",
                icerik.chars().count()
            ),
            Self::DosyaOlustur { yol, icerik } => format!(
                "Dosya oluştur: {} ({} karakter)",
                if yol.is_empty() { "not klasörü" } else { yol },
                icerik.chars().count()
            ),
            Self::HafizaTara { anahtar_kelime } => format!("Notlarda ara: {anahtar_kelime}"),
            Self::WebArama { sorgu } => format!("Web sorgusu: {sorgu}"),
            Self::KodYaz {
                yol,
                icerik,
                enjekte_hedef,
            } => match enjekte_hedef {
                Some(h) => format!(
                    "Koda ekle: {yol}, «{}» satırının altına {} satır (dosya yedeklenir)",
                    kisalt(h),
                    icerik.lines().count()
                ),
                None => format!(
                    "Kod dosyası yaz: {yol} ({} satır, varsa eskisi yedeklenir)",
                    icerik.lines().count()
                ),
            },
            Self::OtonomDerle {
                yol,
                uyarilari_temizle,
            } => format!(
                "Otonom derleme döngüsü: {yol} (cargo check + otomatik onarım{})",
                if *uyarilari_temizle {
                    ", uyarı temizliği"
                } else {
                    ""
                }
            ),
            Self::ProjeRefaktor { yol, istek } => format!(
                "Refaktör: {yol} — {} (dosya düzenlenir, yedeklenir, sonra derlenir)",
                kisalt(istek)
            ),
        }
    }

    /// Özette görünmeyen tam metin: kısaltılmış kabuk komutu ya da refaktör isteği, yazılacak
    /// içerik. Onay penceresinde özetin altında kısaltılmadan gösterilir.
    pub fn onay_ayrintisi(&self) -> Option<&str> {
        match self {
            Self::TerminalKomut { komut } if tam_metin_gerekir(komut) => Some(komut.as_str()),
            Self::ProjeRefaktor { istek, .. } if tam_metin_gerekir(istek) => Some(istek.as_str()),
            Self::DosyaYaz { icerik, .. }
            | Self::DosyaOlustur { icerik, .. }
            | Self::KodYaz { icerik, .. } => Some(icerik.as_str()),
            _ => None,
        }
    }

    /// Araç dosya yazıyorsa ve yazma yolu güvenlik katmanının izinli köklerine bağlıysa `true`.
    pub fn kok_sinirina_bagli(&self) -> bool {
        matches!(
            self,
            Self::DosyaYaz { .. }
                | Self::DosyaOlustur { .. }
                | Self::KodYaz { .. }
                | Self::OtonomDerle { .. }
                | Self::ProjeRefaktor { .. }
        )
    }

    pub fn json_den(cagri: &AracCagrisiJson) -> Option<Self> {
        let ad = cagri.arac.to_lowercase().replace('-', "_");
        match ad.as_str() {
            "dosya_listele" | "dosyalari_listele" | "dosya_list" => Some(Self::DosyaListele {
                yol: cagri.parametre.clone().unwrap_or_else(|| ".".into()),
            }),
            "terminal_komutu_calistir" | "terminal_komut" | "surec_baslat" | "komut_calistir" => {
                cagri
                    .parametre
                    .as_ref()
                    .map(|k| Self::TerminalKomut { komut: k.clone() })
            }
            "sistem_durumu" | "sistem" => Some(Self::SistemDurumu),
            "proje_derle" | "cargo_derle" | "derle" => Some(Self::ProjeDerle {
                yol: cagri.parametre.clone().unwrap_or_else(|| ".".into()),
            }),
            "proje_kontrol" | "cargo_check" | "kontrol" => Some(Self::ProjeKontrol {
                yol: cagri.parametre.clone().unwrap_or_else(|| ".".into()),
            }),
            "dosya_yaz" | "dosya_kaydet" => {
                let yol = cagri.parametre.clone()?;
                let icerik = cagri.parametre2.clone().unwrap_or_default();
                Some(Self::DosyaYaz { yol, icerik })
            }
            "dosya_olustur" | "not_al" => {
                let yol = cagri.parametre.clone().unwrap_or_default();
                let icerik = cagri.parametre2.clone().unwrap_or_default();
                Some(Self::DosyaOlustur { yol, icerik })
            }
            "hafiza_tara" | "hafiza_ara" | "not_ara" => {
                let anahtar = cagri.parametre.clone().unwrap_or_default();
                Some(Self::HafizaTara {
                    anahtar_kelime: anahtar,
                })
            }
            "web_arama" | "web_sorgu" | "hava_durumu" => {
                let sorgu = cagri.parametre.clone().unwrap_or_default();
                Some(Self::WebArama { sorgu })
            }
            "kod_yaz" | "kod_yazma" | "kod_ustasi" => {
                let yol = cagri.parametre.clone().unwrap_or_default();
                let icerik = cagri
                    .parametre2
                    .clone()
                    .unwrap_or_else(|| kod_ustasi::MERHABA_DUNYA_RS.to_string());
                Some(Self::KodYaz {
                    yol,
                    icerik,
                    enjekte_hedef: cagri.enjekte_hedef.clone(),
                })
            }
            "otonom_derle" | "otonom_derleme" | "self_healing" => Some(Self::OtonomDerle {
                yol: cagri.parametre.clone().unwrap_or_else(|| ".".into()),
                uyarilari_temizle: cagri
                    .parametre2
                    .as_deref()
                    .is_some_and(|p| p == "uyarilar" || p.contains("uyari")),
            }),
            "proje_refaktor" | "proje_refaktör" | "refaktor" | "refaktör" => {
                let yol = cagri.parametre.clone().unwrap_or_default();
                let istek = cagri
                    .parametre2
                    .clone()
                    .unwrap_or_else(|| "dosyayı optimize et".into());
                Some(Self::ProjeRefaktor { yol, istek })
            }
            _ => None,
        }
    }
}

/// Aracı çalıştır ve ham sonuç döndür.
///
/// Onay gerektiren araçlar (`AracKomut::onay_gerekir`) yalnızca bir `Onay` ile çalışır;
/// onu kullanıcı onayından sonra `AsistanBeyni` üretir. `None` ile yalnızca salt okunur
/// araçlar çalışır, ötekiler engellenir. Her çağrı denetim kaydına yazılır; onay gerektiren
/// bir araç için başlangıç kaydı yazılamazsa araç çalıştırılmaz.
pub fn arac_calistir(arac: &AracKomut, onay: Option<&Onay>) -> Result<String> {
    let onay = if arac.onay_gerekir() {
        let Some(onay) = onay else {
            guvenlik::denetim_kaydet("engellendi", arac.etiket(), "kullanıcı onayı yok");
            return Err(turk::error::TurkError::RuntimeError(format!(
                "Güvenlik: «{}» kullanıcı onayı olmadan çalıştırılamaz.",
                arac.etiket()
            )));
        };
        guvenlik::denetim_kaydet_onayli_zorunlu(
            "calistiriliyor",
            arac.etiket(),
            &arac.ozet(),
            onay,
        )
        .map_err(|e| {
            turk::error::TurkError::RuntimeError(format!(
                "Güvenlik: {e}. Denetim kaydı olmadan «{}» çalıştırılmadı.",
                arac.etiket()
            ))
        })?;
        Some(onay)
    } else {
        None
    };
    let sonuc = arac_calistir_ic(arac);
    if let Some(onay) = onay {
        let durum = match &sonuc {
            Ok(m) if m.starts_with("Hata:") || m.contains('✗') => "basarisiz",
            Ok(_) => "tamamlandi",
            Err(_) => "hata",
        };
        guvenlik::denetim_kaydet_onayli(durum, arac.etiket(), &arac.ozet(), onay);
    }
    sonuc
}

fn arac_calistir_ic(arac: &AracKomut) -> Result<String> {
    Ok(match arac {
        AracKomut::DosyaListele { yol } => {
            let liste = dosyalari_listele(yol);
            if liste.is_empty() {
                format!("{yol} — boş dizin.")
            } else if liste.len() == 1 && liste[0].starts_with("Hata:") {
                liste[0].clone()
            } else {
                format!("{yol} — {} öğe:\n{}", liste.len(), liste.join("\n"))
            }
        }
        AracKomut::TerminalKomut { komut } => terminal_komutu_calistir(komut),
        AracKomut::SistemDurumu => {
            let d = sistem_durumu();
            let cpu = d.cpu_yuzde.round();
            format!(
                "Sistem: {} | CPU: {:.0}% | RAM: {:.1}/{:.1} GB ({:.0}%){}",
                d.os_ad,
                cpu,
                d.ram_kullanilan_gb,
                d.ram_toplam_gb,
                d.ram_yuzde,
                d.disk_yuzde
                    .map(|p| format!(" | Disk (dolu): {p:.0}%"))
                    .unwrap_or_default()
            )
        }
        AracKomut::ProjeDerle { yol } => proje_derle(yol),
        AracKomut::ProjeKontrol { yol } => proje_kontrol(yol),
        AracKomut::DosyaYaz { yol, icerik } => dosya_yaz(yol, icerik),
        AracKomut::DosyaOlustur { yol, icerik } => dosya_olustur(yol, icerik),
        AracKomut::HafizaTara { anahtar_kelime } => hafiza_tara_ozet(anahtar_kelime),
        AracKomut::WebArama { sorgu } => {
            if hava_sorgusu_mu(sorgu) {
                return canli_hava_durumu_cek(&sehir_ayikla(sorgu))
                    .map_err(turk::error::TurkError::RuntimeError);
            }
            "Web araması henüz yalnızca hava durumu için aktif. \
             Örnek: «istanbulda hava durumu kaç»"
                .into()
        }
        AracKomut::KodYaz {
            yol,
            icerik,
            enjekte_hedef,
        } => kod_yaz_uygula(yol, icerik, enjekte_hedef.as_deref())
            .map_err(turk::error::TurkError::RuntimeError)?,
        AracKomut::OtonomDerle {
            yol,
            uyarilari_temizle,
        } => otonom_derle_rapor(yol, *uyarilari_temizle),
        AracKomut::ProjeRefaktor { yol, istek } => {
            proje_refaktor_yurut(yol, istek).map_err(turk::error::TurkError::RuntimeError)?
        }
    })
}

pub fn json_icerik_ayikla(metin: &str) -> Option<AracKomut> {
    let trimmed = metin.trim();
    if let Ok(cagri) = serde_json::from_str::<AracCagrisiJson>(trimmed) {
        return AracKomut::json_den(&cagri);
    }
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if start < end {
            let blok = &trimmed[start..=end];
            if let Ok(cagri) = serde_json::from_str::<AracCagrisiJson>(blok) {
                return AracKomut::json_den(&cagri);
            }
        }
    }
    None
}

pub fn json_veya_metin_arac(metin: &str) -> Option<AracKomut> {
    json_icerik_ayikla(metin).or_else(|| metinden_arac_ayikla(metin))
}

/// Girdide belirgin bir araç komutu niyeti var mı? (gevşek alt-dize eşleşmesi yok)
pub fn metin_arac_niyeti(metin: &str) -> bool {
    if json_icerik_ayikla(metin).is_some() {
        return true;
    }
    let k = kucuk_harf(metin);
    if kod_yaz_niyeti_mi(&k)
        || otonom_derle_niyeti_mi(&k)
        || refaktor_niyeti_mi(&k)
        || notlari_listele_niyeti_mi(&k)
    {
        return true;
    }
    const TETIKLER: &[&str] = &[
        "sistem durumu",
        "sistem durum",
        "sistem bilgi",
        "cpu kullan",
        "ram kullan",
        "ram durum",
        "not al",
        "şunu kaydet",
        "sunu kaydet",
        "bunu kaydet",
        "dosya listele",
        "dosyalari listele",
        "dosya yaz",
        "dosya kaydet",
        "dosya oluştur",
        "dosya olustur",
        "cargo check",
        "cargo build",
        "cargo derle",
        "proje kontrol",
        "projeyi kontrol",
        "proje derle",
        "projeyi derle",
        "hata var mı",
        "hata var mi",
        "hata varmi",
        "çalıştır:",
        "calistir:",
        "başlat:",
        "baslat:",
        "komut:",
        "notumu bul",
        "notu bul",
        "notumu getir",
        "geçen haftaki not",
        "gecen haftaki not",
        "hafıza",
        "hafiza",
        "hafiza_tara",
        "hava durumu",
        "hava nasıl",
        "hava nasil",
        "kaç derece",
        "kac derece",
        "kod_yaz",
        "kod yaz",
        "kod_ustasi",
        "otonom derle",
        "otonom_derle",
        "kendi kendini onar",
        "uyarıları temizle",
        "uyarilari temizle",
        "proje_refaktor",
        "proje refaktor",
        "refaktör",
        "refaktor",
        "optimize et",
        "siber özellik",
        "siber ozellik",
    ];
    TETIKLER.iter().any(|t| k.contains(t))
}

pub fn metinden_arac_ayikla(metin: &str) -> Option<AracKomut> {
    if !metin_arac_niyeti(metin) {
        return None;
    }
    let k = kucuk_harf(metin);

    if refaktor_niyeti_mi(&k) {
        if let Some(arac) = refaktor_ayikla(metin) {
            return Some(arac);
        }
    }

    if kod_yaz_niyeti_mi(&k) {
        if let Some(arac) = kod_yaz_ayikla(metin) {
            return Some(arac);
        }
    }

    if otonom_derle_niyeti_mi(&k) {
        let yol = yol_ayikla(metin).unwrap_or_else(|| ".".into());
        let uyarilari_temizle = k.contains("uyar") && k.contains("temizle");
        return Some(AracKomut::OtonomDerle {
            yol,
            uyarilari_temizle,
        });
    }

    if k.contains("sistem durum")
        || k.contains("sistem bilgi")
        || k.contains("cpu kullan")
        || k.contains("ram kullan")
        || k.contains("ram durum")
    {
        return Some(AracKomut::SistemDurumu);
    }

    if k.contains("not al")
        || k.contains("şunu kaydet")
        || k.contains("sunu kaydet")
        || k.contains("bunu kaydet")
        || ((k.contains("dosya") || k.contains("not"))
            && (k.contains("yaz")
                || k.contains("kaydet")
                || k.contains("olustur")
                || k.contains("oluştur")))
    {
        if let Some((yol, icerik)) = dosya_olustur_ayikla(metin) {
            return Some(AracKomut::DosyaOlustur { yol, icerik });
        }
    }

    if k.contains("dosya")
        && (k.contains("listele") || k.contains("göster") || k.contains("goster"))
    {
        let yol = yol_ayikla(metin).unwrap_or_else(|| ".".into());
        return Some(AracKomut::DosyaListele { yol });
    }

    if k.contains("cargo check")
        || (k.contains("projeyi") && k.contains("kontrol"))
        || (k.contains("proje") && k.contains("kontrol"))
        || (k.contains("hata")
            && (k.contains("var mı") || k.contains("varmi") || k.contains("var mi")))
    {
        let yol = yol_ayikla(metin).unwrap_or_else(|| ".".into());
        return Some(AracKomut::ProjeKontrol { yol });
    }

    if (k.contains("proje") || k.contains("cargo"))
        && (k.contains("derle") || k.contains("build"))
        && !k.contains("kontrol")
    {
        let yol = yol_ayikla(metin).unwrap_or_else(|| ".".into());
        return Some(AracKomut::ProjeDerle { yol });
    }

    if k.contains("cargo") && (k.contains("build") || k.contains("derle")) {
        return Some(AracKomut::TerminalKomut {
            komut: "cargo build".into(),
        });
    }

    if k.contains("çalıştır")
        || k.contains("calistir")
        || k.contains("başlat")
        || k.contains("baslat")
    {
        if let Some(komut) = komut_ayikla(metin) {
            return Some(AracKomut::TerminalKomut { komut });
        }
    }

    if notlari_listele_niyeti_mi(&k) {
        return Some(AracKomut::HafizaTara {
            anahtar_kelime: String::new(),
        });
    }

    if hafiza_niyeti_mi(&k) {
        let anahtar = hafiza_anahtar_ayikla(metin);
        if !anahtar.is_empty() {
            return Some(AracKomut::HafizaTara {
                anahtar_kelime: anahtar,
            });
        }
    }

    if hava_sorgusu_mu(metin) {
        return Some(AracKomut::WebArama {
            sorgu: metin.to_string(),
        });
    }

    None
}

fn refaktor_niyeti_mi(k: &str) -> bool {
    k.contains("proje_refaktor")
        || k.contains("proje refaktor")
        || k.contains("refaktör")
        || k.contains("refaktor")
        || (k.contains("incele")
            && (k.contains("optimize")
                || k.contains("optimiz")
                || k.contains("siber")
                || k.contains("geliştir")
                || k.contains("gelistir")
                || k.contains("iyileştir")
                || k.contains("iyilestir")))
        || (k.contains("dosya") && k.contains("optimize"))
        || (k.contains("dosyasını") && k.contains("optimize"))
        || (k.contains("dosyasini") && k.contains("optimize"))
        || (k.contains("siber")
            && (k.contains("ekle") || k.contains("özellik") || k.contains("ozellik")))
        || (k.contains("dosya") && k.contains("siber"))
}

fn refaktor_ayikla(metin: &str) -> Option<AracKomut> {
    let yol = kod_ustasi::rs_yol_ayikla(metin).or_else(|| {
        yol_ayikla(metin).filter(|y| y.contains('.') || y.contains('/') || y.contains('\\'))
    })?;

    Some(AracKomut::ProjeRefaktor {
        yol,
        istek: metin.to_string(),
    })
}

fn kod_yaz_niyeti_mi(k: &str) -> bool {
    k.contains("kod_yaz")
        || k.contains("kod yaz")
        || (k.contains("kod_ustasi") && (k.contains("yaz") || k.contains("aç") || k.contains("ac")))
        || (k.contains(".rs")
            && (k.contains("aç")
                || k.contains("ac")
                || k.contains("oluştur")
                || k.contains("olustur")
                || k.contains("yaz")))
        || (k.contains("rust") && k.contains("dosya"))
        || (k.contains("merhaba")
            && (k.contains("dünya") || k.contains("dunya"))
            && (k.contains(".rs") || k.contains("rust")))
}

fn otonom_derle_niyeti_mi(k: &str) -> bool {
    k.contains("otonom derle")
        || k.contains("otonom_derle")
        || k.contains("kendi kendini onar")
        || k.contains("kendi kendine onar")
        || (k.contains("uyar") && k.contains("temizle") && k.contains("kod"))
        || (k.contains("kod_ustasi") && k.contains("temizle"))
}

fn kod_yaz_ayikla(metin: &str) -> Option<AracKomut> {
    let k = kucuk_harf(metin);
    let mut yol = kod_ustasi::rs_yol_ayikla(metin)
        .or_else(|| yol_ayikla(metin).filter(|y| y.ends_with(".rs") || y.contains('/')))?;

    if !yol.contains('/') && (k.contains("src/bin") || k.contains("bin/") || k.contains("bin ")) {
        yol = format!("src/bin/{yol}");
    }
    if !yol.ends_with(".rs") {
        yol.push_str(".rs");
    }

    let icerik = tirnak_icerik(metin)
        .or_else(|| kod_ustasi::varsayilan_rust_icerik(metin))
        .unwrap_or_else(|| kod_ustasi::MERHABA_DUNYA_RS.to_string());

    Some(AracKomut::KodYaz {
        yol,
        icerik,
        enjekte_hedef: None,
    })
}

/// «notlarımı göster», «notlari listele», «notlarım»: bütün notların listesi.
fn notlari_listele_niyeti_mi(k: &str) -> bool {
    let kelimeler: Vec<&str> = k
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let not = kelimeler.iter().any(|w| {
        matches!(
            *w,
            "notlar" | "notları" | "notlari" | "notlarım" | "notlarim" | "notlarımı" | "notlarimi"
        )
    });
    let fiil = kelimeler.iter().any(|w| {
        ["göster", "goster", "listele", "getir"]
            .iter()
            .any(|f| w.starts_with(f))
    });
    not && (fiil || kelimeler.len() == 1)
}

fn hafiza_niyeti_mi(k: &str) -> bool {
    k.contains("notumu bul")
        || k.contains("notu bul")
        || k.contains("notumu getir")
        || k.contains("notu getir")
        || k.contains("geçen haftaki not")
        || k.contains("gecen haftaki not")
        || k.contains("hafıza")
        || k.contains("hafiza")
        || k.contains("hafiza_tara")
        || (k.contains("dosya") && k.contains("getir") && k.contains("not"))
        || k.contains("selam verdiğim")
        || k.contains("selam verdigi")
}

fn hafiza_anahtar_ayikla(metin: &str) -> String {
    if let Some(icerik) = tirnak_icerik(metin) {
        return icerik;
    }

    let k = kucuk_harf(metin);

    if k.contains("selam verdiğim") || k.contains("selam verdigi") {
        return "selam".into();
    }

    for tetik in [
        "notumu bul",
        "notu bul",
        "notumu getir",
        "notu getir",
        "geçen haftaki not",
        "gecen haftaki not",
        "dosyayı getir",
        "dosyayi getir",
        "hafızada ara",
        "hafizada ara",
        "hafızada",
        "hafizada",
    ] {
        if let Some((_, son)) = harf_duyarsiz_bul(metin, tetik) {
            let kalan = metin[son..].trim();
            let temiz = kalan
                .trim_matches(|c: char| c == '?' || c == '.' || c == '!' || c == ',')
                .trim();
            if !temiz.is_empty() {
                return temiz.into();
            }
        }
    }

    // Son anlamlı kelime grubu
    let kelimeler: Vec<&str> = metin.split_whitespace().collect();
    if kelimeler.len() >= 2 {
        return kelimeler[kelimeler.len() - 2..].join(" ");
    }

    metin.trim().into()
}

fn tirnak_icerik(metin: &str) -> Option<String> {
    if let Some(start) = metin.find('"') {
        if let Some(end) = metin[start + 1..].find('"') {
            return Some(metin[start + 1..start + 1 + end].to_string());
        }
    }
    if let Some(start) = metin.find('\'') {
        if let Some(end) = metin[start + 1..].find('\'') {
            return Some(metin[start + 1..start + 1 + end].to_string());
        }
    }
    None
}

fn dosya_olustur_ayikla(metin: &str) -> Option<(String, String)> {
    if let Some(icerik) = tirnak_icerik(metin) {
        let temiz = metin
            .replace(&format!("\"{icerik}\""), " ")
            .replace(&format!("'{icerik}'"), " ");
        if let Some(yol) = yol_ayikla(&temiz) {
            return Some((yol, icerik));
        }
        return Some((String::new(), icerik));
    }

    for ayirici in [": ", " -> ", " => ", " | "] {
        if let Some(pos) = metin.find(ayirici) {
            let (sol, sag) = metin.split_at(pos);
            let kelimeler: Vec<&str> = sol.split_whitespace().collect();
            if let Some(aday) = kelimeler.last() {
                if aday.contains('.') || aday.contains('/') || aday.contains('\\') {
                    let icerik = sag[ayirici.len()..].trim();
                    if !icerik.is_empty() {
                        return Some((aday.to_string(), icerik.to_string()));
                    }
                }
            }
        }
    }

    for tetik in [
        "not al",
        "şunu kaydet",
        "sunu kaydet",
        "bunu kaydet",
        "dosya yaz",
        "dosya kaydet",
        "dosya oluştur",
        "dosya olustur",
    ] {
        if let Some((_, son)) = harf_duyarsiz_bul(metin, tetik) {
            // «not al: rapor yaz»: tetikten sonraki noktalama notun parçası değildir
            let icerik = metin[son..]
                .trim_start_matches(|c: char| c.is_whitespace() || matches!(c, ':' | ',' | '-'))
                .trim_end();
            if !icerik.is_empty() {
                // Yol yalnız ilk kelimedeyse yoldur; notun ortasında geçen yol metindir
                let ilk = icerik.split_whitespace().next().unwrap_or("");
                if let Some(yol) = yol_ayikla(ilk) {
                    return Some((yol, icerik[ilk.len()..].trim().to_string()));
                }
                return Some((String::new(), icerik.to_string()));
            }
        }
    }

    None
}

fn yol_ayikla(metin: &str) -> Option<String> {
    if let Some(start) = metin.find('"') {
        if let Some(end) = metin[start + 1..].find('"') {
            return Some(metin[start + 1..start + 1 + end].to_string());
        }
    }
    for parca in metin.split_whitespace() {
        if surucu_yolu_mu(parca) || parca.starts_with('/') || parca.starts_with('.') {
            return Some(yol_noktalamasini_at(parca).to_string()).filter(|y| !y.is_empty());
        }
        if parca.ends_with(".txt") || parca.ends_with(".rs") {
            return Some(parca.to_string());
        }
    }
    None
}

/// `C:\...` ya da `C:/...` mi? («15:30» ve «al:» yol değildir.)
fn surucu_yolu_mu(parca: &str) -> bool {
    let b = parca.trim_start_matches(',').as_bytes();
    b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && matches!(b[2], b'\\' | b'/')
}

/// Yolun etrafındaki cümle noktalamasını atar: virgüller ve sondaki tek nokta («src/lib.rs.»
/// → «src/lib.rs»). Yolun kendisi olan noktalara dokunmaz: «.», «..», «./src» ve «../x»
/// olduğu gibi kalır (eskiden «.» boş yola, «./src» de kök dizindeki «/src»'ye dönüyordu).
fn yol_noktalamasini_at(parca: &str) -> &str {
    let yol = parca.trim_matches(',');
    if yol.chars().all(|c| c == '.') {
        return yol;
    }
    yol.strip_suffix('.').unwrap_or(yol)
}

fn komut_ayikla(metin: &str) -> Option<String> {
    let tetikleyiciler = [
        "çalıştır:",
        "calistir:",
        "başlat:",
        "baslat:",
        "komut:",
        "run:",
    ];
    for t in tetikleyiciler {
        if let Some((_, son)) = harf_duyarsiz_bul(metin, t) {
            let geri_kalan = metin[son..].trim();
            if !geri_kalan.is_empty() {
                return Some(geri_kalan.to_string());
            }
        }
    }
    None
}

pub fn yardim_metni() -> String {
    "\
TÜRK Komutları (bilgisayarında çalışır; yalnız hava durumu internete çıkar):
• sistem durumu — CPU, RAM, disk
• dosya listele . — dizin içeriği
• not al <metin> — ~/.turk/sistem/notlar/ altına .txt kaydeder
• dosya yaz not.rs: fn main() {} — .txt/.rs dosya oluşturur
• proje kontrol / cargo check / hata var mı — JSON ile hata satırlarını raporlar
• proje derle — cargo check (özet)
• JSON: {\"arac\":\"dosya_olustur\",\"parametre\":\"not.txt\",\"parametre2\":\"merhaba\"}
• JSON: {\"arac\":\"proje_kontrol\",\"parametre\":\".\"}
• notlarımı göster — son notların listesi
• notumu bul selam — notlarda arama
• izmirde hava durumu kaç — canlı hava (web_arama)
• kod_yaz / src/bin/deneme.rs merhaba dünya — Rust dosyası oluştur
• otonom derle / uyarıları kod_ustasi ile temizle — self-healing cargo check
• TÜRK, src/foo.rs incele ve optimize et — proje_refaktor (analiz + enjekte + derle)
• Merhaba / yardım — sohbet"
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onay_gerektiren_arac_onaysiz_calismaz() {
        let hedef = guvenlik::test_ortami().join("arac_onaysiz.txt");
        let _ = std::fs::remove_file(&hedef);
        let arac = AracKomut::DosyaYaz {
            yol: hedef.to_string_lossy().into_owned(),
            icerik: "x".into(),
        };
        let hata = arac_calistir(&arac, None).unwrap_err();
        assert!(hata.to_string().contains("onayı olmadan"), "{hata}");
        assert!(!hedef.exists());
        let kayit = std::fs::read_to_string(guvenlik::ayar().denetim_dosyasi).unwrap();
        assert!(kayit
            .lines()
            .any(|l| l.contains("\"olay\":\"engellendi\"") && l.contains("dosya_yaz")));

        let onay = Onay::kullanici_onayladi();
        arac_calistir(&arac, Some(&onay)).unwrap();
        assert_eq!(std::fs::read_to_string(&hedef).unwrap(), "x");
    }

    #[test]
    fn salt_okunur_arac_onaysiz_calisir() {
        guvenlik::test_ortami();
        assert!(arac_calistir(&AracKomut::SistemDurumu, None).is_ok());
    }

    /// Windows el denemesi: sohbetteki «dosya listele .» düğmesi yolu boş bırakıyor, yanıtta
    /// hem «Yol bulunamadı» hem «Dizin listesi hazır» çıkıyordu.
    #[test]
    fn dosya_listele_nokta_yolunu_korur() {
        let yol = |metin: &str| match metinden_arac_ayikla(metin) {
            Some(AracKomut::DosyaListele { yol }) => yol,
            diger => panic!("{metin}: DosyaListele bekleniyordu, {diger:?}"),
        };
        assert_eq!(yol("dosya listele ."), ".");
        assert_eq!(yol("dosya listele .."), "..");
        assert_eq!(yol("dosya listele ./src"), "./src");
        assert_eq!(yol("dosya listele ../belgeler,"), "../belgeler");
        assert_eq!(yol("dosya listele /tmp."), "/tmp");
        assert_eq!(yol("dosya listele"), ".");
        let cikti = arac_calistir(&AracKomut::DosyaListele { yol: ".".into() }, None).unwrap();
        assert!(!cikti.starts_with("Hata:"), "{cikti}");
    }

    #[test]
    fn test_json_arac() {
        let json = r#"{"arac":"dosya_listele","parametre":"."}"#;
        let arac = json_icerik_ayikla(json).unwrap();
        assert!(matches!(arac, AracKomut::DosyaListele { .. }));
    }

    #[test]
    fn test_proje_derle_arac() {
        assert!(matches!(
            metinden_arac_ayikla("projeyi derle"),
            Some(AracKomut::ProjeDerle { .. })
        ));
    }

    #[test]
    fn test_hata_var_mi_arac() {
        assert!(matches!(
            metinden_arac_ayikla("hata var mı"),
            Some(AracKomut::ProjeKontrol { .. })
        ));
    }

    #[test]
    fn test_proje_kontrol_arac() {
        assert!(matches!(
            metinden_arac_ayikla("projeyi kontrol et"),
            Some(AracKomut::ProjeKontrol { .. })
        ));
        assert!(matches!(
            metinden_arac_ayikla("cargo check"),
            Some(AracKomut::ProjeKontrol { .. })
        ));
    }

    #[test]
    fn test_dosya_olustur_arac() {
        let arac = metinden_arac_ayikla("not al TÜRK test notu").unwrap();
        assert!(matches!(arac, AracKomut::DosyaOlustur { .. }));
        if let AracKomut::DosyaOlustur { yol, icerik } = arac {
            assert!(yol.is_empty());
            assert!(icerik.contains("TÜRK"));
        }
    }

    #[test]
    fn not_al_iki_nokta_ve_saat_dosya_adi_sayilmaz() {
        let not = |metin: &str| match metinden_arac_ayikla(metin) {
            Some(AracKomut::DosyaOlustur { yol, icerik }) => (yol, icerik),
            diger => panic!("{metin}: DosyaOlustur bekleniyordu, {diger:?}"),
        };
        let bos = |i: &str| (String::new(), i.to_string());
        assert_eq!(not("not al: rapor yaz"), bos("rapor yaz"));
        assert_eq!(not("Not al : süt al"), bos("süt al"));
        assert_eq!(not("not al toplantı 15:30"), bos("toplantı 15:30"));
        assert_eq!(not("not al: \"süt al\""), bos("süt al"));
        assert_eq!(not("not al yedek /tmp içinde"), bos("yedek /tmp içinde"));
        assert_eq!(
            not("not al liste.txt süt, ekmek"),
            ("liste.txt".to_string(), "süt, ekmek".to_string())
        );
        assert_eq!(
            not(r"dosya yaz C:\not.txt merhaba"),
            (r"C:\not.txt".to_string(), "merhaba".to_string())
        );
    }

    #[test]
    fn notlarimi_goster_not_listesini_acar() {
        for m in [
            "notlarimi goster",
            "Notlarımı göster",
            "notları listele",
            "notlarım",
        ] {
            assert!(
                matches!(metinden_arac_ayikla(m),
                    Some(AracKomut::HafizaTara { ref anahtar_kelime }) if anahtar_kelime.is_empty()),
                "{m}"
            );
        }
        assert!(metinden_arac_ayikla("notlar çok düşük geldi").is_none());
    }

    #[test]
    fn test_arac_sistem() {
        assert!(matches!(
            metinden_arac_ayikla("sistem durumunu göster"),
            Some(AracKomut::SistemDurumu)
        ));
    }

    #[test]
    fn test_proje_refaktor_arac() {
        let metin = "TÜRK, src/bin/turk_sistem.rs dosyasını incele ve optimize et";
        let arac = metinden_arac_ayikla(metin).unwrap();
        assert!(matches!(arac, AracKomut::ProjeRefaktor { .. }));
        if let AracKomut::ProjeRefaktor { yol, .. } = arac {
            assert!(yol.contains("turk_sistem.rs"));
        }
    }

    #[test]
    fn test_siber_refaktor_arac() {
        assert!(refaktor_niyeti_mi(
            "src/lib.rs dosyasına yeni siber özellik ekle"
        ));
    }

    #[test]
    fn test_kod_yaz_arac() {
        let metin = "TÜRK, src/bin/deneme.rs adında yeni bir Rust dosyası aç ve içine merhaba dünya kodu yaz";
        let arac = metinden_arac_ayikla(metin).unwrap();
        assert!(matches!(arac, AracKomut::KodYaz { .. }));
        if let AracKomut::KodYaz { yol, icerik, .. } = arac {
            assert!(yol.contains("deneme.rs"));
            assert!(icerik.contains("Merhaba dünya") || icerik.contains("println"));
        }
    }

    #[test]
    fn test_otonom_derle_arac() {
        assert!(matches!(
            metinden_arac_ayikla("Projedeki uyarıları kontrol et ve kod_ustasi ile temizle"),
            Some(AracKomut::OtonomDerle { .. })
        ));
    }

    #[test]
    fn buyuk_i_iceren_komut_dogru_ayiklanir() {
        let arac = metinden_arac_ayikla("İSTANBUL İÇİN çalıştır: echo selam").unwrap();
        match arac {
            AracKomut::TerminalKomut { komut } => assert_eq!(komut, "echo selam"),
            diger => panic!("beklenmeyen araç: {diger:?}"),
        }
        // Eskiden küçük harfli kopyadaki dizin özgün metinde kullanılıyordu: panik ya da kayma
        let arac = metinden_arac_ayikla("İİİİ başlat: ls").unwrap();
        assert!(matches!(arac, AracKomut::TerminalKomut { komut } if komut == "ls"));
        assert_eq!(
            hafiza_anahtar_ayikla("İİ notumu bul İzmir planı"),
            "İzmir planı"
        );
    }

    #[test]
    fn onay_siniflandirmasi() {
        assert!(!AracKomut::SistemDurumu.onay_gerekir());
        assert!(!AracKomut::DosyaListele { yol: ".".into() }.onay_gerekir());
        assert!(AracKomut::TerminalKomut { komut: "ls".into() }.onay_gerekir());
        assert!(AracKomut::KodYaz {
            yol: "a.rs".into(),
            icerik: String::new(),
            enjekte_hedef: None
        }
        .onay_gerekir());
    }

    #[test]
    fn onay_ayrintisi_uzun_komutu_kisaltmaz() {
        let komut = format!("echo {}; rm -rf gizli", "a".repeat(250));
        let arac = AracKomut::TerminalKomut {
            komut: komut.clone(),
        };
        assert!(!arac.ozet().contains("rm -rf gizli"));
        assert_eq!(arac.onay_ayrintisi(), Some(komut.as_str()));
        let yaz = AracKomut::DosyaYaz {
            yol: "a.txt".into(),
            icerik: "satır 1\nsatır 2".into(),
        };
        assert_eq!(yaz.onay_ayrintisi(), Some("satır 1\nsatır 2"));
        assert!(yaz.kok_sinirina_bagli());
        assert!(!arac.kok_sinirina_bagli());
        let kisa = AracKomut::TerminalKomut { komut: "ls".into() };
        assert_eq!(kisa.onay_ayrintisi(), None);
        let gizli = AracKomut::TerminalKomut {
            komut: "ls\u{202E}fr- mr".into(),
        };
        assert_eq!(gizli.onay_ayrintisi(), Some("ls\u{202E}fr- mr"));
        assert_eq!(AracKomut::SistemDurumu.onay_ayrintisi(), None);
    }

    #[test]
    fn test_sohbet_sistem_niyeti_yok() {
        assert!(!metin_arac_niyeti("Ne arıyorsunuz? Tutun elinden götürün"));
        assert!(metinden_arac_ayikla("Ne arıyorsunuz? Tutun elinden götürün").is_none());
    }
}

//! ALPER v0.3 — çok adımlı otonom araç zincirleme (Chain of Thought).

use crate::otomasyon::araclar::{self, AracKomut};
use crate::otomasyon::guvenlik::{self, Onay};
use crate::otomasyon::kod_ustasi;
use crate::otomasyon::vekil::os_seviyesi_kontrol;
use turk::error::{Result, TurkError};

/// Tek zincir adımı
#[derive(Debug, Clone)]
pub struct ZincirAdimi {
    pub etiket: String,
    pub aciklama: String,
    pub yol: Option<String>,
    pub arac: Option<AracKomut>,
    pub vekil_temizlik: bool,
}

/// Zincir yürütme sonucu
#[derive(Debug, Clone)]
pub struct ZincirSonuc {
    pub basarili: bool,
    pub adim_loglari: Vec<String>,
    pub ham_ciktilar: Vec<String>,
    pub ozet: String,
}

/// Çok adımlı komut mu?
pub fn cok_adimli_mi(metin: &str) -> bool {
    let k = crate::otomasyon::guvenlik::kucuk_harf(metin);
    const BAGLACLAR: &[&str] = &[
        "ve ardından",
        "ve ardindan",
        " ardından ",
        " ardindan ",
        "ve sonra",
        " sonrasında",
        " sonrasinda ",
        " ardından,",
        " ardindan,",
    ];
    if BAGLACLAR.iter().any(|b| k.contains(b)) {
        return true;
    }
    let mut n = 0_u8;
    if vekil_niyeti(metin) {
        n += 1;
    }
    if k.contains("refaktör") || k.contains("refaktor") || k.contains("siber") {
        n += 1;
    }
    if k.contains("derle") || k.contains("cargo") || k.contains("kararlı") || k.contains("kararli")
    {
        n += 1;
    }
    if k.contains("kontrol") || k.contains("sistem durumu") || k.contains("sistem kontrol") {
        n += 1;
    }
    if k.contains("dosya")
        && (k.contains("oku") || k.contains("refaktör") || k.contains("refaktor"))
    {
        n += 1;
    }
    n >= 2 && (k.contains(" ve ") || k.contains("sonra") || k.contains("ardın"))
}

/// Metin süreç sonlandırma (Vekil temizliği) istiyor mu?
///
/// Kelime düzeyinde karar verir; alt dize eşleşmesi kullanılmaz. Vekil adımı yalnız iki
/// durumda eklenir: metinde açık «vekil» kelimesi var; ya da bir temizlik fiili
/// («temizle», «optimize», «boşalt») ile bir sistem nesnesi («sistem», «bellek», «RAM»,
/// «süreç»…) birlikte geçiyor ve hiçbir kod bağlamı («kod», «proje», «derle», «uyarı»,
/// dosya yolu…) yok. Belirsizlikte süreç sonlandırılmaz: «sistemi temizle ve projeyi derle»
/// vekil adımı üretmez; kullanıcı «vekil» diyerek açıkça isteyebilir.
fn vekil_niyeti(metin: &str) -> bool {
    let k = guvenlik::kucuk_harf(metin);
    let kelimeler: Vec<&str> = k
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let onekle = |onekler: &[&str]| {
        kelimeler
            .iter()
            .any(|w| onekler.iter().any(|o| w.starts_with(o)))
    };
    let tam = |liste: &[&str]| kelimeler.iter().any(|w| liste.contains(w));

    if tam(&["vekil", "vekili", "vekile"]) {
        return true;
    }
    // Fiil biçimleri: «temizle», «temizleyip», «optimize», «boşalt»… «temizlik»,
    // «optimizasyon», «temizleme seçenekleri» gibi adlar eylem değildir.
    let temizlik_fiili = kelimeler.iter().any(|w| {
        ["temizle", "optimize", "boşalt", "bosalt"]
            .iter()
            .any(|o| w.starts_with(o))
            && !w.ends_with("ma")
            && !w.ends_with("me")
            && !w.contains("leme")
            && !w.contains("tma")
    });
    let sistem_nesnesi = onekle(&[
        "sistem", "bellek", "belleğ", "belleg", "işlemci", "islemci", "süreç", "surec",
    ]) || tam(&["ram", "cpu", "yük", "yükü", "yükünü", "yuk", "yuku"]);
    let kod_baglami = onekle(&[
        "kod",
        "proje",
        "derle",
        "cargo",
        "uyarı",
        "uyari",
        "hata",
        "dosya",
        "refakt",
        "test",
        "fonksiyon",
        "import",
        "modül",
        "modul",
        "clippy",
        "lint",
        "crate",
        "siber",
    ]) || metin
        .split_whitespace()
        .any(|t| t.contains('/') || t.contains('\\') || t.ends_with(".rs") || t.ends_with(".toml"));
    temizlik_fiili && sistem_nesnesi && !kod_baglami
}

fn dosya_yolu_cikar(metin: &str) -> Option<String> {
    for token in metin.split_whitespace() {
        let t = token.trim_matches(|c: char| ",.;:\"'()[]".contains(c));
        if t.contains('/') || t.contains('\\') || t.ends_with(".rs") || t.ends_with(".toml") {
            return Some(t.to_string());
        }
    }
    None
}

fn refaktor_istegi(metin: &str) -> String {
    let k = crate::otomasyon::guvenlik::kucuk_harf(metin);
    if k.contains("siber") {
        "siber temaya göre refaktör et".into()
    } else if k.contains("optimize") {
        "optimize et".into()
    } else {
        "refaktör uygula".into()
    }
}

/// Kullanıcı girdisinden otonom plan üret.
pub fn plan_olustur(metin: &str) -> Option<Vec<ZincirAdimi>> {
    if !cok_adimli_mi(metin) {
        return None;
    }
    let k = crate::otomasyon::guvenlik::kucuk_harf(metin);
    let yol = dosya_yolu_cikar(metin).unwrap_or_else(|| "src/bin/turk_sistem.rs".into());
    let proje_yolu = ".".to_string();

    let mut plan = Vec::new();

    if k.contains("kontrol") || k.contains("sistem") || k.contains("durum") {
        plan.push(ZincirAdimi {
            etiket: "sistem_kontrol".into(),
            aciklama: "Sistem durumu kontrol ediliyor".into(),
            yol: None,
            arac: Some(AracKomut::SistemDurumu),
            vekil_temizlik: false,
        });
    }

    if vekil_niyeti(metin) {
        plan.push(ZincirAdimi {
            etiket: "vekil_temizle".into(),
            aciklama: "Sistem temizliği (vekil) tetikleniyor".into(),
            yol: None,
            arac: None,
            vekil_temizlik: true,
        });
    }

    if k.contains("refaktör") || k.contains("refaktor") || k.contains("siber") {
        plan.push(ZincirAdimi {
            etiket: "proje_refaktor".into(),
            aciklama: format!("Refaktör: {yol}"),
            yol: Some(yol.clone()),
            arac: Some(AracKomut::ProjeRefaktor {
                yol: yol.clone(),
                istek: refaktor_istegi(metin),
            }),
            vekil_temizlik: false,
        });
    } else if k.contains("dosya") && k.contains("oku") {
        plan.push(ZincirAdimi {
            etiket: "dosya_oku".into(),
            aciklama: format!("Dosya okunuyor: {yol}"),
            yol: Some(yol.clone()),
            arac: None,
            vekil_temizlik: false,
        });
    }

    if k.contains("kod") && (k.contains("enjekte") || k.contains("yaz")) {
        plan.push(ZincirAdimi {
            etiket: "kod_enjekte".into(),
            aciklama: format!("Kod enjeksiyonu: {yol}"),
            yol: Some(yol.clone()),
            arac: Some(AracKomut::KodYaz {
                yol: yol.clone(),
                icerik: kod_ustasi::MERHABA_DUNYA_RS.to_string(),
                enjekte_hedef: None,
            }),
            vekil_temizlik: false,
        });
    }

    if k.contains("derle")
        || k.contains("cargo")
        || k.contains("kararlı")
        || k.contains("kararli")
        || k.contains("kararlı derle")
    {
        plan.push(ZincirAdimi {
            etiket: "otonom_derle".into(),
            aciklama: "Kararlı otonom derleme döngüsü".into(),
            yol: Some(proje_yolu.clone()),
            arac: Some(AracKomut::OtonomDerle {
                yol: proje_yolu,
                uyarilari_temizle: k.contains("uyarı")
                    || k.contains("uyari")
                    || k.contains("temizle"),
            }),
            vekil_temizlik: false,
        });
    }

    if plan.len() >= 2 {
        Some(plan)
    } else {
        None
    }
}

fn adim_log(adim_no: usize, toplam: usize, aciklama: &str) -> String {
    format!("▸ [ZİNCİR] Adım {adim_no}/{toplam}: {aciklama}...")
}

fn adim_basarili_log(adim_no: usize, toplam: usize, aciklama: &str) -> String {
    format!("✓ [ZİNCİR] Adım {adim_no}/{toplam}: {aciklama} tamamlandı")
}

/// Planı sırayla yürüt — her adım başarılı olunca sonrakine geç.
///
/// Dosya yazan, komut çalıştıran ya da süreç sonlandıran adımlar yalnızca `onay` ile
/// çalışır; `None` ile böyle bir adıma gelinirse zincir hata verir.
pub fn zincir_yurut(plan: &[ZincirAdimi], onay: Option<&Onay>) -> Result<ZincirSonuc> {
    let toplam = plan.len();
    let mut adim_loglari = Vec::new();
    let mut ham_ciktilar = Vec::new();

    adim_loglari.push(format!(
        "[Plan: {}]",
        plan.iter()
            .map(|a| a.etiket.as_str())
            .collect::<Vec<_>>()
            .join(" -> ")
    ));

    for (i, adim) in plan.iter().enumerate() {
        let no = i + 1;
        adim_loglari.push(adim_log(no, toplam, &adim.aciklama));

        let sonuc = if adim.vekil_temizlik {
            let onay = onay.ok_or_else(|| {
                guvenlik::denetim_kaydet("engellendi", "vekil", "zincir: kullanıcı onayı yok");
                TurkError::RuntimeError(
                    "Güvenlik: süreç sonlandırma kullanıcı onayı olmadan çalıştırılamaz.".into(),
                )
            })?;
            match os_seviyesi_kontrol(onay) {
                Ok(liste) => {
                    if liste.is_empty() {
                        "Vekil: temizlenecek ağır süreç bulunamadı.".into()
                    } else {
                        format!("Vekil temizlik: sonlandırılan — {}", liste.join(", "))
                    }
                }
                Err(e) => format!("Vekil temizlik hatası: {e}"),
            }
        } else if adim.etiket == "dosya_oku" {
            let yol = adim.yol.as_deref().unwrap_or(".");
            kod_ustasi::dosya_oku(yol).unwrap_or_else(|e| format!("Okuma hatası: {e}"))
        } else if let Some(ref arac) = adim.arac {
            araclar::arac_calistir(arac, onay)?
        } else {
            "Atlandı.".into()
        };

        let basarisiz = sonuc.contains('✗')
            || sonuc.to_lowercase().contains("hata:")
            || sonuc.to_lowercase().contains("error") && !sonuc.contains("✓");

        ham_ciktilar.push(sonuc.clone());

        if basarisiz {
            adim_loglari.push(format!(
                "✗ [ZİNCİR] Adım {no}/{toplam} başarısız — zincir durduruldu."
            ));
            return Ok(ZincirSonuc {
                basarili: false,
                adim_loglari,
                ham_ciktilar,
                ozet: format!("Zincir adım {no}/{toplam} başarısız oldu. Logları incele."),
            });
        }

        adim_loglari.push(adim_basarili_log(no, toplam, &adim.aciklama));
    }

    Ok(ZincirSonuc {
        basarili: true,
        adim_loglari,
        ham_ciktilar,
        ozet: "✓ Çoklu operasyon zinciri başarıyla kararlı sonuca ulaştırıldı, hazır!".into(),
    })
}

/// Plan + yürütme, onaysız: yalnızca salt okunur adımlar çalışır; onay gerektiren bir
/// adıma gelinirse zincir hata verir. Onaylı yürütme `AsistanBeyni` üzerinden yapılır.
pub fn otonom_zincir_planla_ve_yurut(metin: &str) -> Option<Result<ZincirSonuc>> {
    plan_olustur(metin).map(|p| zincir_yurut(&p, None))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cok_adimli_algila() {
        let m = "Sistemi kontrol et, temizle ve ardından src/lib.rs dosyasını refaktör edip kararlı derle";
        assert!(cok_adimli_mi(m));
        let plan = plan_olustur(m).unwrap();
        assert!(plan.len() >= 3);
    }

    fn adim(arac: Option<AracKomut>, vekil_temizlik: bool) -> ZincirAdimi {
        ZincirAdimi {
            etiket: "test".into(),
            aciklama: "test adımı".into(),
            yol: None,
            arac,
            vekil_temizlik,
        }
    }

    #[test]
    fn onaysiz_zincir_yazan_adimi_calistirmaz() {
        let hedef = guvenlik::test_ortami().join("zincir_onaysiz.rs");
        let _ = std::fs::remove_file(&hedef);
        let plan = vec![
            adim(Some(AracKomut::SistemDurumu), false),
            adim(
                Some(AracKomut::KodYaz {
                    yol: hedef.to_string_lossy().into_owned(),
                    icerik: "fn x() {}\n".into(),
                    enjekte_hedef: None,
                }),
                false,
            ),
        ];
        assert!(zincir_yurut(&plan, None).is_err());
        assert!(!hedef.exists());
    }

    #[test]
    fn onaysiz_zincir_surec_sonlandirmaz() {
        guvenlik::test_ortami();
        let hata = zincir_yurut(&[adim(None, true)], None).unwrap_err();
        assert!(hata.to_string().contains("onayı olmadan"), "{hata}");
    }

    fn vekil_adimi_var(metin: &str) -> bool {
        plan_olustur(metin).is_some_and(|p| p.iter().any(|a| a.vekil_temizlik))
    }

    /// Kod üzerinde çalışma niyeti taşıyan cümleler süreç sonlandırma adımı üretmez (S-02, T2).
    #[test]
    fn kod_cumleleri_surec_sonlandirma_uretmez() {
        // Son dört satır: temizlik/optimizasyon *adı* geçen, eylem istemeyen cümleler.
        const KOD_CUMLELERI: &[&str] = &[
            "projeyi derle ve optimize et",
            "projeyi derle ve uyarıları temizle",
            "kodu optimize et ve sonra cargo check yap",
            "src/lib.rs dosyasını refaktör et ve optimize et",
            "Projedeki uyarıları kontrol et ve kod_ustasi ile temizle",
            "Sistemi kontrol et, temizle ve ardından src/lib.rs dosyasını refaktör edip kararlı derle",
            "gereksiz importları temizle ve projeyi derle",
            "kodun bellek kullanımını optimize et ve derle",
            "testleri temizle ve ardından cargo test çalıştır",
            "hataları kontrol et ve kodu temizle",
            "src/main.rs dosyasını temizle ve sonra derle",
            "uyarıları temizle ve ardından kararlı derle",
            "fonksiyonları optimize et ve projeyi kontrol et",
            "sistemi temizle ve projeyi derle",
            "Cargo.toml dosyasını kontrol et ve temizle",
            "kodu siber temaya göre refaktör et ve optimize et",
            "sistemi kontrol et ve temizlik seçeneklerini göster",
            "sistemi kontrol et ve temizleme seçeneklerini listele",
            "sistem durumunu kontrol et ve optimizasyon önerilerini göster",
            "sistemi kontrol et ve bellek boşaltma ayarlarını göster",
        ];
        for m in KOD_CUMLELERI {
            assert!(
                !vekil_adimi_var(m),
                "süreç sonlandırma adımı üretmemeli: «{m}»"
            );
        }
    }

    /// Açık sistem temizliği istekleri süreç sonlandırma adımı üretmeye devam eder.
    #[test]
    fn acik_sistem_istekleri_vekil_uretir() {
        for m in [
            "sistemi kontrol et ve temizle",
            "vekil ile sistemi temizle ve durumu kontrol et",
            "belleği boşalt ve sistem durumunu kontrol et",
            "sistem durumunu kontrol et ve ardından RAM'i temizle",
        ] {
            assert!(
                vekil_adimi_var(m),
                "süreç sonlandırma adımı üretmeli: «{m}»"
            );
        }
    }

    /// `cok_adimli_mi` de aynı kararı kullanır: kod cümlesindeki «optimize» tek başına
    /// ikinci bir iş sınıfı saymaz.
    #[test]
    fn cok_adimli_mi_kod_optimizasyonunu_vekil_saymaz() {
        assert!(!cok_adimli_mi("projeyi derle ve optimize et"));
        assert!(!cok_adimli_mi("projeyi derle ve uyarıları temizle"));
        assert!(cok_adimli_mi("sistemi kontrol et ve temizle"));
    }

    #[test]
    fn test_tek_adim_zincir_degil() {
        assert!(!cok_adimli_mi("sistem durumu"));
    }
}

//! Komut paleti (Ctrl+K): her ekrandan alanlara gitmek, örnek komutları
//! hazırlamak ve sık eylemleri çalıştırmak için tek arama kutusu.
//!
//! Arama Türkçe harflere duyarsızdır: «egitim» «Eğitim»i, «sistem» «SİSTEM»i bulur.

use super::alan::Alan;
use crate::otomasyon::guvenlik::kucuk_harf;
use crate::rehber;

/// Paletten seçilen bir öğenin yaptığı iş. Çizim kodu bunu uygular.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PaletEylemi {
    AlanaGit(Alan),
    /// Örnek komutu asistanın komut kutusuna koyar (Enter'la çalışır).
    KomutDoldur(&'static str),
    /// Modeli seçer ve Eğitim Stüdyosu'nu açar.
    ModelSec(&'static str),
    EgitimBaslat,
    TemaDegistir,
    AsistanPaneli,
    TuruBaslat,
    /// Vekil otonom modunu açar (onay penceresiyle) ya da kapatır.
    VekilOtonom,
    /// Eşleşme olmadığında yazılanı asistana gönderir.
    AsistanaSor(String),
}

#[derive(Debug, Clone)]
pub struct PaletOgesi {
    pub baslik: String,
    pub aciklama: String,
    /// Sağda gösterilen kısa ipucu: kısayol ya da tür.
    pub ipucu: String,
    /// Başlıkta geçmeyen ama aranınca bulunması gereken kelimeler.
    pub anahtar: &'static str,
    pub eylem: PaletEylemi,
}

impl PaletOgesi {
    fn yeni(
        baslik: impl Into<String>,
        aciklama: impl Into<String>,
        ipucu: impl Into<String>,
        anahtar: &'static str,
        eylem: PaletEylemi,
    ) -> Self {
        Self {
            baslik: baslik.into(),
            aciklama: aciklama.into(),
            ipucu: ipucu.into(),
            anahtar,
            eylem,
        }
    }
}

/// Paletin tüm öğeleri: alanlar, eylemler, hazır modeller ve araç örnekleri.
pub fn tum_ogeler() -> Vec<PaletOgesi> {
    let mut v = Vec::new();
    for a in Alan::TUMU {
        v.push(PaletOgesi::yeni(
            format!("Git: {}", a.baslik()),
            a.aciklama(),
            format!("Ctrl+{}", a.sira()),
            match a {
                Alan::AnaSayfa => "ozet baslangic home",
                Alan::Egitim => "model egit studyo loss",
                Alan::Asistan => "sohbet terminal konus",
                Alan::Sistem => "telemetri cpu ram disk vekil gunluk log",
                Alan::Notlar => "hafiza semantik not",
                Alan::Rehber => "yardim yetenek tur",
                Alan::Ayarlar => "tema olcek klasor whisper",
            },
            PaletEylemi::AlanaGit(a),
        ));
    }
    v.push(PaletOgesi::yeni(
        "Eğitimi başlat",
        "Seçili hazır modeli eğitir.",
        "eylem",
        "egit calistir train",
        PaletEylemi::EgitimBaslat,
    ));
    v.push(PaletOgesi::yeni(
        "Temayı değiştir",
        "Açık ve koyu tema arasında geçer.",
        "eylem",
        "acik koyu karanlik gorunum",
        PaletEylemi::TemaDegistir,
    ));
    v.push(PaletOgesi::yeni(
        "Asistan panelini aç / kapat",
        "Sağdaki asistan panelini gösterir ya da gizler.",
        "Ctrl+J",
        "sohbet yan panel",
        PaletEylemi::AsistanPaneli,
    ));
    v.push(PaletOgesi::yeni(
        "Tanıtım turunu başlat",
        "Ekranın bölümlerini adım adım tanıtır.",
        "eylem",
        "rehber yardim tur",
        PaletEylemi::TuruBaslat,
    ));
    v.push(PaletOgesi::yeni(
        "Vekil otonom modu aç / kapat",
        "Açmak onay ister; kapatmak hemen olur.",
        "eylem",
        "vekil otonom surec",
        PaletEylemi::VekilOtonom,
    ));
    for m in rehber::ZOO_MODELLERI {
        v.push(PaletOgesi::yeni(
            format!("Model: {}", m.baslik),
            m.aciklama,
            "model",
            "egitim zoo",
            PaletEylemi::ModelSec(m.id),
        ));
    }
    for y in rehber::ARAC_YETENEKLERI {
        v.push(PaletOgesi::yeni(
            format!("Komut: {}", y.baslik),
            y.ornek,
            y.kategori,
            "",
            PaletEylemi::KomutDoldur(y.ornek),
        ));
    }
    v
}

/// Aramada kullanılan biçim: küçük harf, Türkçe harfler ASCII karşılığına indirgenmiş.
pub fn arama_bicimi(metin: &str) -> String {
    kucuk_harf(metin)
        .chars()
        .map(|c| match c {
            'ç' => 'c',
            'ğ' => 'g',
            'ı' => 'i',
            'ö' => 'o',
            'ş' => 's',
            'ü' => 'u',
            'â' => 'a',
            'î' => 'i',
            'û' => 'u',
            _ => c,
        })
        .collect()
}

/// `kelime` başlıktaki bir kelimenin başında mı?
fn kelime_basi(baslik: &str, kelime: &str) -> bool {
    baslik
        .split(|c: char| !c.is_alphanumeric())
        .any(|p| p.starts_with(kelime))
}

/// `sorgu`nun harfleri `metin`de bu sırayla geçiyor mu (aralarında başka harf olabilir)?
fn sirali_icerir(metin: &str, sorgu: &str) -> bool {
    let mut it = metin.chars();
    sorgu.chars().all(|c| it.any(|m| m == c))
}

/// Bir öğenin sorguya uyum puanı; uymuyorsa `None`.
fn puan(oge: &PaletOgesi, sorgu: &str) -> Option<u32> {
    let baslik = arama_bicimi(&oge.baslik);
    // «Git: », «Komut: » gibi önekler aramada sayılmaz.
    let ad = baslik.split_once(": ").map_or(baslik.as_str(), |(_, a)| a);
    let anahtar = arama_bicimi(oge.anahtar);
    let aciklama = arama_bicimi(&oge.aciklama);
    let mut toplam = 0;
    for kelime in sorgu.split_whitespace() {
        let p = if ad.starts_with(kelime) {
            100
        } else if kelime_basi(ad, kelime) {
            70
        } else if baslik.contains(kelime) {
            45
        } else if anahtar.contains(kelime) {
            30
        } else if aciklama.contains(kelime) {
            10
        } else if kelime.chars().count() >= 3 && sirali_icerir(ad, kelime) {
            5
        } else {
            return None;
        };
        toplam += p;
    }
    Some(toplam)
}

/// Sorguya uyan öğelerin dizinleri, en iyi eşleşme başta. Boş sorgu hepsini verir.
pub fn filtrele(ogeler: &[PaletOgesi], sorgu: &str) -> Vec<usize> {
    let sorgu = arama_bicimi(sorgu.trim());
    if sorgu.is_empty() {
        return (0..ogeler.len()).collect();
    }
    let mut eslesen: Vec<(usize, u32)> = ogeler
        .iter()
        .enumerate()
        .filter_map(|(i, o)| puan(o, &sorgu).map(|p| (i, p)))
        .collect();
    // Eşit puanda özgün sıra korunur (sıralama kararlıdır).
    eslesen.sort_by_key(|e| std::cmp::Reverse(e.1));
    eslesen.into_iter().map(|(i, _)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ilk(sorgu: &str) -> PaletEylemi {
        let o = tum_ogeler();
        let s = filtrele(&o, sorgu);
        assert!(!s.is_empty(), "«{sorgu}» hiçbir şey bulmadı");
        o[s[0]].eylem.clone()
    }

    #[test]
    fn bos_sorgu_hepsini_verir() {
        let o = tum_ogeler();
        assert_eq!(filtrele(&o, "  ").len(), o.len());
    }

    #[test]
    fn her_alan_palette() {
        let o = tum_ogeler();
        for a in Alan::TUMU {
            assert!(
                o.iter().any(|x| x.eylem == PaletEylemi::AlanaGit(a)),
                "{a:?}"
            );
        }
    }

    #[test]
    fn her_arac_ornegi_palette() {
        let o = tum_ogeler();
        for y in rehber::ARAC_YETENEKLERI {
            assert!(o
                .iter()
                .any(|x| x.eylem == PaletEylemi::KomutDoldur(y.ornek)));
        }
    }

    #[test]
    fn turkce_harflere_duyarsiz() {
        assert_eq!(ilk("egitim"), PaletEylemi::AlanaGit(Alan::Egitim));
        assert_eq!(ilk("EĞİTİM"), PaletEylemi::AlanaGit(Alan::Egitim));
        assert_eq!(ilk("ayar"), PaletEylemi::AlanaGit(Alan::Ayarlar));
        assert_eq!(ilk("notlar"), PaletEylemi::AlanaGit(Alan::Notlar));
    }

    #[test]
    fn anahtar_kelime_ile_bulur() {
        // «cpu» başlıkta geçmez, Sistem alanının anahtar kelimesidir.
        assert_eq!(ilk("cpu"), PaletEylemi::AlanaGit(Alan::Sistem));
        assert_eq!(ilk("koyu"), PaletEylemi::TemaDegistir);
    }

    #[test]
    fn cok_kelimeli_sorgu() {
        assert_eq!(ilk("model xor"), PaletEylemi::ModelSec("xor"));
        assert_eq!(ilk("cargo check"), PaletEylemi::KomutDoldur("cargo check"));
    }

    #[test]
    fn eslesmeyen_sorgu_bos() {
        assert!(filtrele(&tum_ogeler(), "qqqzzz").is_empty());
    }

    #[test]
    fn arama_bicimi_turkce() {
        assert_eq!(
            arama_bicimi("İzmir'de Ağır Şiş Çöp Üzüm ı"),
            "izmir'de agir sis cop uzum i"
        );
    }
}

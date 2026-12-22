//! Uzun vadeli not arşivi taraması — ~/.turk/sistem/notlar/

use super::guvenlik::arama_katla;
use super::turk_sistem_veri_dizini;
use chrono::{Datelike, Local, TimeZone};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Not dizinindeki eşleşen kayıt
#[derive(Debug, Clone)]
pub struct HafizaEslesme {
    pub dosya_adi: String,
    pub yol: PathBuf,
    /// İnsan odaklı tarih: "24 Haziran 2026 tarihli notunuz"
    pub olusturulma: String,
    pub onizleme: String,
    pub zaman_unix: u64,
}

/// Uzun vadeli not arşivi
pub struct HafizaMerkezi;

impl HafizaMerkezi {
    pub fn notlar_dizini() -> PathBuf {
        turk_sistem_veri_dizini().join("notlar")
    }
}

/// Belirtilen anahtar kelimeyi not .txt dosyalarında arar (büyük/küçük harf duyarsız).
pub fn hafiza_tara(anahtar_kelime: &str) -> Vec<HafizaEslesme> {
    let anahtar = anahtar_kelime.trim();
    if anahtar.is_empty() {
        return Vec::new();
    }

    let dizin = HafizaMerkezi::notlar_dizini();
    if !dizin.is_dir() {
        return Vec::new();
    }

    let anahtar_kucuk = arama_katla(anahtar);
    let kelimeler: Vec<String> = anahtar_kucuk
        .split_whitespace()
        .filter(|k| k.len() >= 2)
        .map(str::to_string)
        .collect();

    let mut sonuclar = Vec::new();

    let Ok(girdiler) = fs::read_dir(&dizin) else {
        return sonuclar;
    };

    for girdi in girdiler.flatten() {
        let yol = girdi.path();
        if !yol.is_file() {
            continue;
        }
        if yol.extension().and_then(|e| e.to_str()) != Some("txt") {
            continue;
        }

        let dosya_adi = yol
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("not.txt")
            .to_string();

        let Ok(icerik) = fs::read_to_string(&yol) else {
            continue;
        };

        if !metin_eslesir(&dosya_adi, &icerik, &anahtar_kucuk, &kelimeler) {
            continue;
        }

        let zaman_unix = dosya_zaman_damgasi(&yol);
        let onizleme = icerik
            .lines()
            .find(|l| satir_eslesir(l, &anahtar_kucuk, &kelimeler))
            .or_else(|| icerik.lines().next())
            .unwrap_or("")
            .chars()
            .take(160)
            .collect::<String>();

        sonuclar.push(HafizaEslesme {
            dosya_adi: dosya_adi.clone(),
            olusturulma: insan_okunur_tarih(zaman_unix),
            onizleme,
            zaman_unix,
            yol,
        });
    }

    sonuclar.sort_by_key(|a| std::cmp::Reverse(a.zaman_unix));
    sonuclar
}

/// Not dizinindeki tüm notlar, en yenisi başta (en çok `limit` tane).
/// Önizleme notun ilk dolu satırıdır.
pub fn notlari_listele(limit: usize) -> Vec<HafizaEslesme> {
    notlari_listele_dizinden(&HafizaMerkezi::notlar_dizini(), limit)
}

fn notlari_listele_dizinden(dizin: &Path, limit: usize) -> Vec<HafizaEslesme> {
    let Ok(girdiler) = fs::read_dir(dizin) else {
        return Vec::new();
    };
    let mut notlar: Vec<HafizaEslesme> = girdiler
        .flatten()
        .map(|g| g.path())
        .filter(|y| y.is_file() && y.extension().and_then(|e| e.to_str()) == Some("txt"))
        .map(|yol| {
            let zaman_unix = dosya_zaman_damgasi(&yol);
            let onizleme = fs::read_to_string(&yol)
                .unwrap_or_default()
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("")
                .chars()
                .take(160)
                .collect();
            HafizaEslesme {
                dosya_adi: yol
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("not.txt")
                    .to_string(),
                olusturulma: insan_okunur_tarih(zaman_unix),
                onizleme,
                zaman_unix,
                yol,
            }
        })
        .collect();
    notlar.sort_by_key(|a| std::cmp::Reverse(a.zaman_unix));
    notlar.truncate(limit);
    notlar
}

/// Araç çıktısı için biçimlendirilmiş özet metin.
pub fn hafiza_tara_ozet(anahtar_kelime: &str) -> String {
    if anahtar_kelime.trim().is_empty() {
        return notlar_ozeti(&notlari_listele(8), &HafizaMerkezi::notlar_dizini());
    }
    let eslesmeler = hafiza_tara(anahtar_kelime);
    if eslesmeler.is_empty() {
        return format!(
            "«{anahtar_kelime}» için not bulunamadı.\n\
             Dizin: {}",
            HafizaMerkezi::notlar_dizini().display()
        );
    }

    let mut satirlar = vec![format!(
        "«{anahtar_kelime}» — {} eşleşme bulundu:",
        eslesmeler.len()
    )];

    for (i, e) in eslesmeler.iter().take(8).enumerate() {
        satirlar.push(format!(
            "\n{}. 📄 {}\n   Dosya: {}\n   Özet: {}\n   Yol: {}",
            i + 1,
            e.olusturulma,
            e.dosya_adi,
            e.onizleme,
            e.yol.display()
        ));
    }

    satirlar.join("")
}

/// Anahtar kelime verilmeden istenen not listesi («notlarımı göster»).
fn notlar_ozeti(notlar: &[HafizaEslesme], dizin: &Path) -> String {
    if notlar.is_empty() {
        return format!(
            "Henüz not yok. «not al <metin>» ile ilk notunu kaydedebilirsin.\nDizin: {}",
            dizin.display()
        );
    }
    let mut cikti = format!("Son {} not:", notlar.len());
    for (i, n) in notlar.iter().enumerate() {
        cikti.push_str(&format!(
            "\n{}. {} — {}\n   Dosya: {}",
            i + 1,
            n.onizleme,
            n.olusturulma,
            n.dosya_adi
        ));
    }
    cikti
}

fn metin_eslesir(dosya_adi: &str, icerik: &str, anahtar_kucuk: &str, kelimeler: &[String]) -> bool {
    let dosya_kucuk = arama_katla(dosya_adi);
    let icerik_kucuk = arama_katla(icerik);

    if dosya_kucuk.contains(anahtar_kucuk) || icerik_kucuk.contains(anahtar_kucuk) {
        return true;
    }

    if kelimeler.is_empty() {
        return false;
    }

    kelimeler
        .iter()
        .any(|k| dosya_kucuk.contains(k.as_str()) || icerik_kucuk.contains(k.as_str()))
}

fn satir_eslesir(satir: &str, anahtar_kucuk: &str, kelimeler: &[String]) -> bool {
    let k = arama_katla(satir);
    k.contains(anahtar_kucuk) || kelimeler.iter().any(|w| k.contains(w.as_str()))
}

fn dosya_zaman_damgasi(path: &Path) -> u64 {
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        if let Some(ts) = stem.strip_prefix("not_") {
            if let Ok(secs) = ts.parse::<u64>() {
                return secs;
            }
        }
    }

    fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn insan_okunur_tarih(zaman_unix: u64) -> String {
    if zaman_unix == 0 {
        return "tarihi bilinmeyen notunuz".into();
    }

    Local
        .timestamp_opt(zaman_unix as i64, 0)
        .single()
        .map(|dt| {
            format!(
                "{} {} {} tarihli notunuz",
                dt.day(),
                turkce_ay_adi(dt.month()),
                dt.year()
            )
        })
        .unwrap_or_else(|| "tarihi bilinmeyen notunuz".into())
}

fn turkce_ay_adi(ay: u32) -> &'static str {
    match ay {
        1 => "Ocak",
        2 => "Şubat",
        3 => "Mart",
        4 => "Nisan",
        5 => "Mayıs",
        6 => "Haziran",
        7 => "Temmuz",
        8 => "Ağustos",
        9 => "Eylül",
        10 => "Ekim",
        11 => "Kasım",
        12 => "Aralık",
        _ => "Ay",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insan_okunur_tarih() {
        // 21 Haziran 2026 UTC civarı
        let metin = insan_okunur_tarih(1_750_502_400);
        assert!(metin.contains("tarihli notunuz"));
    }

    #[test]
    fn notlar_yeniden_eskiye_listelenir() {
        let d = std::env::temp_dir().join(format!("turk_not_liste_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("not_100.txt"), "\n  eski not\nikinci").unwrap();
        fs::write(d.join("not_300.txt"), "en yeni").unwrap();
        fs::write(d.join("not_200.txt"), "orta").unwrap();
        fs::write(d.join("resim.png"), "x").unwrap();
        let n = notlari_listele_dizinden(&d, 10);
        let adlar: Vec<&str> = n.iter().map(|e| e.dosya_adi.as_str()).collect();
        assert_eq!(adlar, ["not_300.txt", "not_200.txt", "not_100.txt"]);
        assert_eq!(n[2].onizleme, "eski not");
        assert_eq!(notlari_listele_dizinden(&d, 2).len(), 2);
        assert!(notlari_listele_dizinden(&d.join("yok"), 5).is_empty());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn turkce_buyuk_kucuk_harf_duyarsiz() {
        let k = |m: &str| arama_katla(m);
        assert!(metin_eslesir(
            "a.txt",
            "IŞIK hazır",
            &k("ışık"),
            &[k("ışık")]
        ));
        assert!(metin_eslesir(
            "a.txt",
            "İzmir notu",
            &k("izmir"),
            &[k("izmir")]
        ));
        assert!(satir_eslesir("Eğitim planı", &k("EGITIM"), &[]));
    }

    #[test]
    fn test_metin_eslesir_dosya_adi() {
        assert!(metin_eslesir(
            "notlar_ozet.txt",
            "içerik",
            "notlar",
            &["notlar".into()]
        ));
        assert!(metin_eslesir(
            "a.txt",
            "selam dünya",
            "selam",
            &["selam".into()]
        ));
        assert!(!metin_eslesir("a.txt", "merhaba", "xyz", &["xyz".into()]));
    }
}

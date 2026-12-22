//! TÜRK terminal derleyici otomasyonu — cargo check ve kendi kendini onarma döngüsü.

use super::kod_ustasi::{cozumle_yol, dosya_oku, dosya_yaz, DegisiklikKaydi, SatirliMetin};
use super::sistem::proje_kok_dizini;
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

const MAX_ONARIM_DENEMESI: usize = 4;

/// Derleyici mesajı
#[derive(Debug, Clone)]
pub struct DerlemeHatasi {
    pub dosya: String,
    pub satir: u32,
    pub mesaj: String,
    pub seviye: String,
}

/// `cargo check --message-format=json` çıktısı
#[derive(Debug)]
pub struct CargoCheckSonuc {
    pub basarili: bool,
    pub ham_cikti: String,
    pub hatalar: Vec<DerlemeHatasi>,
    pub uyarilar: Vec<DerlemeHatasi>,
}

fn cargo_komutu() -> Command {
    #[cfg(windows)]
    if let Ok(home) = std::env::var("USERPROFILE") {
        let cargo = PathBuf::from(home)
            .join(".cargo")
            .join("bin")
            .join("cargo.exe");
        if cargo.is_file() {
            return Command::new(cargo);
        }
    }
    Command::new("cargo")
}

fn proje_dizini(yol: &str) -> PathBuf {
    if yol.trim().is_empty() || yol == "." {
        proje_kok_dizini()
    } else {
        PathBuf::from(yol)
    }
}

/// Proje kökünde cargo check çalıştırır (senkron — arka plan thread'inde çağrılır).
pub(crate) fn cargo_check_json(proje_yolu: &str) -> Result<CargoCheckSonuc, String> {
    let dir = proje_dizini(proje_yolu);
    if !dir.join("Cargo.toml").is_file() {
        return Err(format!("Cargo.toml bulunamadı: {}", dir.display()));
    }
    super::guvenlik::yazma_yolu_dogrula(&dir)?;

    let out = super::guvenlik::zaman_asimli_calistir(
        cargo_komutu()
            .args(["check", "--message-format=json"])
            .current_dir(&dir),
        super::guvenlik::CARGO_ZAMAN_ASIMI,
    )
    .map_err(|e| format!("cargo çalıştırılamadı: {e}"))?;

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let birlesik = format!("{stdout}{stderr}");
    let (hatalar, uyarilar) = json_mesajlari_ayikla(&birlesik);

    Ok(CargoCheckSonuc {
        basarili: out.status.success() && hatalar.is_empty(),
        ham_cikti: birlesik,
        hatalar,
        uyarilar,
    })
}

fn json_mesajlari_ayikla(cikti: &str) -> (Vec<DerlemeHatasi>, Vec<DerlemeHatasi>) {
    let mut hatalar = Vec::new();
    let mut uyarilar = Vec::new();
    let mut gorulen = HashSet::new();

    for satir in cikti.lines() {
        let satir = satir.trim();
        if satir.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(satir) else {
            continue;
        };
        if v.get("reason").and_then(|r| r.as_str()) != Some("compiler-message") {
            continue;
        }
        let Some(msg) = v.get("message") else {
            continue;
        };
        let seviye = msg
            .get("level")
            .and_then(|l| l.as_str())
            .unwrap_or("unknown")
            .to_string();

        if seviye != "error" && seviye != "warning" {
            continue;
        }

        let aciklama = msg
            .get("message")
            .and_then(|m| m.as_str())
            .or_else(|| msg.get("rendered").and_then(|m| m.as_str()))
            .unwrap_or("bilinmeyen mesaj")
            .lines()
            .next()
            .unwrap_or("bilinmeyen mesaj")
            .to_string();

        let (dosya, satir_no) = msg
            .get("spans")
            .and_then(|s| s.as_array())
            .and_then(|arr| arr.first())
            .map(|span| {
                (
                    span.get("file_name")
                        .and_then(|f| f.as_str())
                        .unwrap_or("?")
                        .to_string(),
                    span.get("line_start").and_then(|l| l.as_u64()).unwrap_or(0) as u32,
                )
            })
            .unwrap_or_else(|| ("?".into(), 0));

        let kayit = DerlemeHatasi {
            dosya,
            satir: satir_no,
            mesaj: aciklama,
            seviye: seviye.clone(),
        };

        let anahtar = (
            kayit.dosya.clone(),
            kayit.satir,
            kayit.mesaj.clone(),
            seviye.clone(),
        );
        if !gorulen.insert(anahtar) {
            continue;
        }

        if seviye == "error" {
            hatalar.push(kayit);
        } else {
            uyarilar.push(kayit);
        }
    }

    (hatalar, uyarilar)
}

/// Derleyici mesajındaki dosya adının diskteki yolu (`hata_onar`ın yazdığı dosya).
fn hata_dosya_yolu(hata: &DerlemeHatasi) -> PathBuf {
    cozumle_yol(&hata.dosya).unwrap_or_else(|_| proje_kok_dizini().join(&hata.dosya))
}

/// Tek bir hatayı sezgisel olarak onarmaya çalışır.
pub(crate) fn hata_onar(hata: &DerlemeHatasi) -> Result<String, String> {
    if hata.dosya == "?" || hata.satir == 0 {
        return Err("Geçersiz hata konumu.".into());
    }

    let yol = hata_dosya_yolu(hata);
    if !yol.is_file() {
        return Err(format!("Dosya bulunamadı: {}", yol.display()));
    }

    let icerik = dosya_oku(&yol.to_string_lossy())?;
    let mut metin = SatirliMetin::yeni(&icerik);
    let idx = hata.satir.saturating_sub(1) as usize;
    let satir_sayisi = metin.sayi();

    let mesaj_k = hata.mesaj.to_lowercase();
    let Some(satir) = metin.satir_mut(idx) else {
        return Err("Satır aralık dışı.".into());
    };

    if (mesaj_k.contains("expected `;`") || mesaj_k.contains("expected semicolon"))
        && !satir.trim_end().ends_with(';')
        && !satir.trim().is_empty()
    {
        satir.push(';');
        return kaydet_ve_bildir(&yol, &metin, "noktalı virgül eklendi");
    }

    if mesaj_k.contains("expected `}`") || mesaj_k.contains("unclosed delimiter") {
        metin.ekle(satir_sayisi, "}");
        return kaydet_ve_bildir(&yol, &metin, "kapanış süslü parantez eklendi");
    }

    if (mesaj_k.contains("unused import") || mesaj_k.contains("is never used"))
        && satir.trim_start().starts_with("use ")
    {
        let yorum = format!("// TÜRK otomatik: {satir}");
        *satir = yorum;
        return kaydet_ve_bildir(&yol, &metin, "kullanılmayan import yorumlandı");
    }

    if mesaj_k.contains("cannot find") && mesaj_k.contains("main") {
        metin.ekle(satir_sayisi, "fn main() {}");
        return kaydet_ve_bildir(&yol, &metin, "fn main iskeleti eklendi");
    }

    Err(format!("Otomatik onarım uygulanamadı: {}", hata.mesaj))
}

fn kaydet_ve_bildir(yol: &Path, metin: &SatirliMetin, islem: &str) -> Result<String, String> {
    dosya_yaz(&yol.to_string_lossy(), &metin.metin())?;
    Ok(format!("▸ [KOD] {islem}: {}", yol.display()))
}

/// Otonom derleme + self-healing döngüsü. Onarımlar projeyi derlenir hâle getirmezse
/// değiştirilen dosyalar özgün hâline döner.
pub(crate) fn otonom_derle_dongusu(
    proje_yolu: &str,
    uyarilari_temizle: bool,
) -> Result<String, String> {
    onar_ya_da_geri_al(
        |kayit| otonom_derle_dongusu_ic(proje_yolu, uyarilari_temizle, None, Some(kayit)),
        || cargo_check_json(proje_yolu).is_ok_and(|s| s.basarili),
    )
}

/// `onar` temiz bitmezse ve `derleniyor` hayır derse kayıtlı dosyaları geri alır.
/// (Yalnız uyarı kalmışsa proje derlenir; onarımlar korunur.)
fn onar_ya_da_geri_al(
    onar: impl FnOnce(&mut DegisiklikKaydi) -> Result<(String, bool), String>,
    derleniyor: impl FnOnce() -> bool,
) -> Result<String, String> {
    let mut kayit = DegisiklikKaydi::default();
    let sonuc = onar(&mut kayit);
    let geri_al = !matches!(sonuc, Ok((_, true))) && kayit.degisti_mi() && !derleniyor();
    let ek = if !geri_al {
        String::new()
    } else {
        match kayit.geri_al() {
            Ok(dosyalar) => format!(
                "\n✗ [DERLE] onarımlar projeyi derlenir hâle getirmedi; geri alındı: {}",
                dosyalar.join(", ")
            ),
            Err(e) => format!("\n✗ [DERLE] GERİ ALMA TAMAMLANAMADI: {e}"),
        }
    };
    match sonuc {
        Ok((log, _)) => Ok(log + &ek),
        Err(e) => Err(e + &ek),
    }
}

/// Döngünün kendisi: (log, proje temiz derlendi mi). `kayit` verilirse otomatik onarımın
/// yazacağı her dosya yazılmadan önce kayda geçer; çağıran başarısızlıkta geri alabilir.
pub(crate) fn otonom_derle_dongusu_ic(
    proje_yolu: &str,
    uyarilari_temizle: bool,
    oncelikli_dosyalar: Option<&[String]>,
    mut kayit: Option<&mut DegisiklikKaydi>,
) -> Result<(String, bool), String> {
    let mut log = vec![format!(
        "▸ [DERLE] otonom cargo check başlatıldı ({})",
        proje_dizini(proje_yolu).display()
    )];

    if let Some(dosyalar) = oncelikli_dosyalar {
        if !dosyalar.is_empty() {
            log.push(format!(
                "▸ [DERLE] öncelikli bağımlı dosyalar: {}",
                dosyalar.join(", ")
            ));
        }
    }

    for deneme in 1..=MAX_ONARIM_DENEMESI {
        let sonuc = cargo_check_json(proje_yolu)?;

        if sonuc.basarili && (!uyarilari_temizle || sonuc.uyarilar.is_empty()) {
            log.push(format!(
                "✓ [DERLE] proje temiz — deneme {deneme}/{MAX_ONARIM_DENEMESI}"
            ));
            return Ok((log.join("\n"), true));
        }

        let hedefler: Vec<DerlemeHatasi> = if !sonuc.hatalar.is_empty() {
            hatalari_onceliklendir(sonuc.hatalar, oncelikli_dosyalar)
        } else if uyarilari_temizle {
            hatalari_onceliklendir(sonuc.uyarilar, oncelikli_dosyalar)
        } else if sonuc.basarili {
            log.push(format!(
                "✓ [DERLE] hata yok ({} uyarı atlandı)",
                sonuc.uyarilar.len()
            ));
            return Ok((log.join("\n"), true));
        } else {
            // cargo başarısız bitti ama ayrıştırılabilir derleyici hatası yok (ör. derleme
            // betiği ya da bağımlılık çözümü hatası): bunu temiz diye raporlama.
            log.push(
                "✗ [DERLE] cargo check başarısız bitti; derleyici hatası ayrıştırılamadı — \
                 çıktıyı elle incele."
                    .into(),
            );
            return Ok((log.join("\n"), false));
        };

        log.push(format!(
            "▸ [DERLE] {} mesaj bulundu — deneme {deneme}/{MAX_ONARIM_DENEMESI}",
            hedefler.len()
        ));

        let mut onarildi = false;
        for hata in &hedefler {
            log.push(format!(
                "▸ [DERLE] {}:{} → {}",
                hata.dosya, hata.satir, hata.mesaj
            ));
            if let Some(k) = kayit.as_deref_mut() {
                if let Err(e) = k.kaydet(&hata_dosya_yolu(hata).to_string_lossy()) {
                    log.push(format!(
                        "▸ [DERLE] onarım atlandı (geri alma kaydı yok): {e}"
                    ));
                    continue;
                }
            }
            match hata_onar(hata) {
                Ok(bildirim) => {
                    log.push(bildirim);
                    onarildi = true;
                }
                Err(e) => log.push(format!("▸ [DERLE] onarım atlandı: {e}")),
            }
        }

        if !onarildi {
            log.push("✗ [DERLE] otomatik onarım mümkün değil — manuel müdahale gerekli.".into());
            break;
        }

        log.push("▸ [DERLE] onarım uygulandı, yeniden kontrol ediliyor...".into());
    }

    Ok((log.join("\n"), false))
}

fn hatalari_onceliklendir(
    hatalar: Vec<DerlemeHatasi>,
    oncelikli: Option<&[String]>,
) -> Vec<DerlemeHatasi> {
    let Some(oncelikli) = oncelikli else {
        return hatalar;
    };
    if oncelikli.is_empty() {
        return hatalar;
    }

    let mut once = Vec::new();
    let mut sonra = Vec::new();
    for hata in hatalar {
        let oncelikli_mi = oncelikli.iter().any(|p| dosya_eslesir(&hata.dosya, p));
        if oncelikli_mi {
            once.push(hata);
        } else {
            sonra.push(hata);
        }
    }
    once.extend(sonra);
    once
}

fn dosya_eslesir(hata_dosya: &str, oncelik: &str) -> bool {
    let h = hata_dosya.replace('\\', "/");
    let p = oncelik.replace('\\', "/");
    h.ends_with(&p) || p.ends_with(&h) || h.contains(&p) || p.contains(&h)
}

/// Araç çıktısı için özet rapor.
pub(crate) fn otonom_derle_rapor(proje_yolu: &str, uyarilari_temizle: bool) -> String {
    match otonom_derle_dongusu(proje_yolu, uyarilari_temizle) {
        Ok(rapor) => rapor,
        Err(e) => format!("✗ [DERLE] otonom derleme başarısız: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_ayikla_bos() {
        let (h, u) = json_mesajlari_ayikla("");
        assert!(h.is_empty());
        assert!(u.is_empty());
    }

    use crate::otomasyon::guvenlik;
    use std::fs;

    fn hata(dosya: &Path, satir: u32, mesaj: &str) -> DerlemeHatasi {
        DerlemeHatasi {
            dosya: dosya.to_string_lossy().into_owned(),
            satir,
            mesaj: mesaj.into(),
            seviye: "error".into(),
        }
    }

    #[test]
    fn onarim_satir_sonlarini_korur() {
        let yol = guvenlik::test_ortami().join("onarim_crlf.rs");
        fs::write(&yol, "fn a() {\r\n    let x = 1\r\n}\r\n").unwrap();
        hata_onar(&hata(&yol, 2, "expected `;`, found `}`")).unwrap();
        assert_eq!(
            fs::read_to_string(&yol).unwrap(),
            "fn a() {\r\n    let x = 1;\r\n}\r\n"
        );
        fs::write(&yol, "fn a() {\r\n").unwrap();
        hata_onar(&hata(&yol, 1, "this file contains an unclosed delimiter")).unwrap();
        assert_eq!(fs::read_to_string(&yol).unwrap(), "fn a() {\r\n}\r\n");
        assert!(hata_onar(&hata(&yol, 9, "expected `;`")).is_err());
    }

    #[test]
    fn basarisiz_onarim_geri_alinir_derlenen_kalir() {
        let yol = guvenlik::test_ortami().join("onarim_geri_al.rs");
        let onar = |sonuc: Result<(String, bool), String>| {
            let yol = yol.clone();
            move |k: &mut DegisiklikKaydi| {
                k.kaydet(&yol.to_string_lossy())?;
                hata_onar(&hata(&yol, 1, "expected `;`"))?;
                sonuc
            }
        };
        let ozgun = "let x = 1\n";
        let icerik = || fs::read_to_string(&yol).unwrap();

        fs::write(&yol, ozgun).unwrap();
        let log = onar_ya_da_geri_al(onar(Ok(("kaldı".into(), false))), || false).unwrap();
        assert!(log.contains("geri alındı"), "{log}");
        assert_eq!(icerik(), ozgun);

        let e = onar_ya_da_geri_al(onar(Err("cargo yok".into())), || false).unwrap_err();
        assert!(e.contains("cargo yok") && e.contains("geri alındı"), "{e}");
        assert_eq!(icerik(), ozgun);

        // Yalnız uyarı kaldı: proje derleniyor, onarım korunur
        let log = onar_ya_da_geri_al(onar(Ok(("uyarı".into(), false))), || true).unwrap();
        assert!(!log.contains("geri alındı"), "{log}");
        assert_eq!(icerik(), "let x = 1;\n");
    }
}

//! Standart kütüphane modülleri: `kullan matematik`, `kullan metin`,
//! `kullan dosya`, `kullan zaman`.
//!
//! `kullan matematik` betikte `matematik` adlı bir modül değeri tanımlar;
//! işlevleri `matematik.sin(x)`, sabitleri `matematik.pi` ile kullanılır.
//! Modül işlevleri yerleşik işlevlerle çakışmaz: `metin(5)` yerleşik işlev
//! olarak kalır, `metin.bicimle(...)` modülden gelir.

use super::{deger_hatasi, oneri, tip_hatasi, Deger};
use crate::error::{Result, TurkError};

/// Bir modül işlevinin adı ve kabul ettiği argüman sayısı.
pub(super) struct ModulIslevi {
    pub ad: &'static str,
    pub en_az: usize,
    /// `None`: üst sınır yok
    pub en_cok: Option<usize>,
}

const fn islev(ad: &'static str, en_az: usize, en_cok: usize) -> ModulIslevi {
    ModulIslevi {
        ad,
        en_az,
        en_cok: Some(en_cok),
    }
}

/// Standart kütüphane modülleri.
pub(super) const MODULLER: &[&str] = &["matematik", "metin", "dosya", "zaman"];

const MATEMATIK: &[ModulIslevi] = &[
    islev("sin", 1, 1),
    islev("cos", 1, 1),
    islev("tan", 1, 1),
    islev("atan", 1, 1),
    islev("ln", 1, 1),
    islev("log10", 1, 1),
    islev("log", 2, 2),
    islev("ustel", 1, 1),
    islev("taban", 1, 1),
    islev("tavan", 1, 1),
    islev("karekok", 1, 1),
    islev("mutlak", 1, 1),
    islev("us", 2, 2),
    islev("isaret", 1, 1),
];

const METIN: &[ModulIslevi] = &[
    islev("birlestir", 1, 2),
    islev("tekrarla", 2, 2),
    ModulIslevi {
        ad: "bicimle",
        en_az: 1,
        en_cok: None,
    },
    islev("sayi_mi", 1, 1),
    islev("ters", 1, 1),
];

const DOSYA: &[ModulIslevi] = &[
    islev("oku", 1, 1),
    islev("satirlar", 1, 1),
    islev("yaz", 2, 2),
    islev("ekle", 2, 2),
    islev("var_mi", 1, 1),
];

const ZAMAN: &[ModulIslevi] = &[
    islev("simdi", 0, 0),
    islev("sayac", 0, 0),
    islev("tarih", 0, 0),
    islev("bekle", 1, 1),
];

/// Modülün işlevleri (bilinmeyen modülde boş).
pub(super) fn islevler(modul: &str) -> &'static [ModulIslevi] {
    match modul {
        "matematik" => MATEMATIK,
        "metin" => METIN,
        "dosya" => DOSYA,
        "zaman" => ZAMAN,
        _ => &[],
    }
}

/// Modülün sabitleri.
pub(super) fn sabitler(modul: &str) -> &'static [&'static str] {
    match modul {
        "matematik" => &["pi", "e"],
        _ => &[],
    }
}

/// `kullan ad`: modülün kalıcı adı.
pub(super) fn bul(ad: &str) -> Option<&'static str> {
    MODULLER.iter().copied().find(|m| *m == ad)
}

/// `modul.ad`: sabit.
pub(super) fn sabit(modul: &'static str, ad: &str, satir: usize) -> Result<Deger> {
    let katli = super::katla(ad);
    match (modul, katli.as_str()) {
        ("matematik", "pi") => Ok(Deger::Sayi(std::f64::consts::PI)),
        ("matematik", "e") => Ok(Deger::Sayi(std::f64::consts::E)),
        _ if islevler(modul).iter().any(|i| i.ad == katli) => Err(tip_hatasi(
            satir,
            format!("'{modul}.{ad}' bir işlev; {modul}.{ad}(...) yazın"),
        )),
        _ => Err(bulunamadi(modul, ad, satir)),
    }
}

fn bulunamadi(modul: &str, ad: &str, satir: usize) -> TurkError {
    let adaylar = islevler(modul)
        .iter()
        .map(|i| i.ad)
        .chain(sabitler(modul).iter().copied());
    let mut mesaj = format!("'{modul}' modülünde '{ad}' yok");
    if let Some(o) = oneri(ad, adaylar) {
        mesaj.push_str(&format!(" — '{o}' mi demek istediniz?"));
    }
    tip_hatasi(satir, mesaj)
}

/// Argüman sayısı uygun değilse hata metni.
pub(super) fn arguman_sayisi_hatasi(
    modul: &str,
    i: &ModulIslevi,
    verilen: usize,
) -> Option<String> {
    let uygun = verilen >= i.en_az && i.en_cok.is_none_or(|e| verilen <= e);
    if uygun {
        return None;
    }
    let beklenen = match i.en_cok {
        Some(e) if e == i.en_az => format!("{e}"),
        Some(e) => format!("{}-{e}", i.en_az),
        None => format!("en az {}", i.en_az),
    };
    Some(format!(
        "'{modul}.{}' {beklenen} argüman bekliyor, {verilen} verildi",
        i.ad
    ))
}

/// `modul.ad(argümanlar)`. `kontrol` doğruysa (`turk denetle`) dosyaya
/// yazılmaz ve beklenmez.
pub(super) fn cagir(
    modul: &'static str,
    ad: &str,
    a: Vec<Deger>,
    satir: usize,
    kontrol: bool,
) -> Result<Deger> {
    let katli = super::katla(ad);
    let Some(tanim) = islevler(modul).iter().find(|i| i.ad == katli) else {
        if sabitler(modul).contains(&katli.as_str()) {
            return Err(tip_hatasi(
                satir,
                format!("'{modul}.{ad}' bir sabit; parantezsiz yazın"),
            ));
        }
        return Err(bulunamadi(modul, ad, satir));
    };
    if let Some(m) = arguman_sayisi_hatasi(modul, tanim, a.len()) {
        return Err(tip_hatasi(satir, m));
    }
    let tam_ad = format!("{modul}.{katli}");
    let sayi = |i: usize| a[i].sayi(&tam_ad).map_err(|e| super::satirla(satir, e));
    let metin = |i: usize| -> Result<&str> {
        match &a[i] {
            Deger::Metin(m) => Ok(m),
            d => Err(tip_hatasi(
                satir,
                format!("'{tam_ad}': metin bekleniyordu, {} geldi", d.tur_adi()),
            )),
        }
    };
    let sonlu = |y: f64| -> Result<Deger> {
        if y.is_finite() {
            Ok(Deger::Sayi(y))
        } else {
            Err(deger_hatasi(
                satir,
                format!("{tam_ad}: sonuç tanımsız ya da sonsuz"),
            ))
        }
    };
    let pozitif = |x: f64| -> Result<f64> {
        if x > 0.0 {
            Ok(x)
        } else {
            Err(deger_hatasi(
                satir,
                format!(
                    "{tam_ad}: pozitif sayı bekleniyordu, {} geldi",
                    super::sayi_yaz(x)
                ),
            ))
        }
    };
    match (modul, katli.as_str()) {
        ("matematik", "sin") => sonlu(sayi(0)?.sin()),
        ("matematik", "cos") => sonlu(sayi(0)?.cos()),
        ("matematik", "tan") => sonlu(sayi(0)?.tan()),
        ("matematik", "atan") => sonlu(sayi(0)?.atan()),
        ("matematik", "ln") => sonlu(pozitif(sayi(0)?)?.ln()),
        ("matematik", "log10") => sonlu(pozitif(sayi(0)?)?.log10()),
        ("matematik", "log") => {
            let x = pozitif(sayi(0)?)?;
            let taban = pozitif(sayi(1)?)?;
            if taban == 1.0 {
                return Err(deger_hatasi(satir, "matematik.log: taban 1 olamaz"));
            }
            sonlu(x.ln() / taban.ln())
        }
        ("matematik", "ustel") => sonlu(sayi(0)?.exp()),
        ("matematik", "taban") => Ok(Deger::Sayi(sayi(0)?.floor())),
        ("matematik", "tavan") => Ok(Deger::Sayi(sayi(0)?.ceil())),
        ("matematik", "karekok") => {
            let x = sayi(0)?;
            if x < 0.0 {
                return Err(deger_hatasi(satir, "matematik.karekok: negatif sayı"));
            }
            Ok(Deger::Sayi(x.sqrt()))
        }
        ("matematik", "mutlak") => Ok(Deger::Sayi(sayi(0)?.abs())),
        ("matematik", "us") => sonlu(sayi(0)?.powf(sayi(1)?)),
        ("matematik", "isaret") => {
            let x = sayi(0)?;
            Ok(Deger::Sayi(if x == 0.0 { 0.0 } else { x.signum() }))
        }

        ("metin", "birlestir") => {
            let ogeler = match &a[0] {
                Deger::Liste(l) | Deger::Demet(l) => l,
                d => {
                    return Err(tip_hatasi(
                        satir,
                        format!("'{tam_ad}': liste bekleniyordu, {} geldi", d.tur_adi()),
                    ))
                }
            };
            let ayirici = if a.len() > 1 { metin(1)? } else { "" };
            Ok(Deger::Metin(
                ogeler
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(ayirici),
            ))
        }
        ("metin", "tekrarla") => {
            let n = sayi(1)?;
            if n < 0.0 || n.fract() != 0.0 {
                return Err(deger_hatasi(
                    satir,
                    "metin.tekrarla: negatif olmayan tam sayı bekleniyordu",
                ));
            }
            let m = metin(0)?;
            if m.len() as f64 * n > 10_000_000.0 {
                return Err(deger_hatasi(
                    satir,
                    "metin.tekrarla: sonuç en fazla 10.000.000 bayt olabilir",
                ));
            }
            Ok(Deger::Metin(m.repeat(n as usize)))
        }
        ("metin", "bicimle") => {
            let sablon = metin(0)?;
            let parcalar: Vec<&str> = sablon.split("{}").collect();
            let yer = parcalar.len() - 1;
            if yer != a.len() - 1 {
                return Err(tip_hatasi(
                    satir,
                    format!(
                        "metin.bicimle: şablonda {yer} '{{}}' var, {} değer verildi",
                        a.len() - 1
                    ),
                ));
            }
            let mut sonuc = String::from(parcalar[0]);
            for (parca, deger) in parcalar[1..].iter().zip(&a[1..]) {
                sonuc.push_str(&deger.to_string());
                sonuc.push_str(parca);
            }
            Ok(Deger::Metin(sonuc))
        }
        ("metin", "sayi_mi") => {
            let m = metin(0)?.trim().replace(',', ".");
            Ok(Deger::Mantiksal(m.parse::<f64>().is_ok_and(f64::is_finite)))
        }
        ("metin", "ters") => Ok(Deger::Metin(metin(0)?.chars().rev().collect())),

        ("dosya", komut) => dosya(komut, &a, metin(0)?, satir, kontrol),
        ("zaman", komut) => zaman(komut, &a, satir, kontrol),
        _ => unreachable!("tabloda olup uygulanmamış işlev: {tam_ad}"),
    }
}

fn dosya(komut: &str, a: &[Deger], yol: &str, satir: usize, kontrol: bool) -> Result<Deger> {
    let gc = |e: std::io::Error| {
        TurkError::IOError(format!("Satır {satir}: dosya.{komut}('{yol}'): {e}"))
    };
    match komut {
        "var_mi" => Ok(Deger::Mantiksal(std::path::Path::new(yol).exists())),
        "oku" | "satirlar" => {
            let icerik = match std::fs::read_to_string(yol) {
                Ok(i) => i,
                // `turk denetle` yazma işlemlerini atladığı için dosya henüz olmayabilir
                Err(e) if kontrol && e.kind() == std::io::ErrorKind::NotFound => String::new(),
                Err(e) => return Err(gc(e)),
            };
            Ok(if komut == "oku" {
                Deger::Metin(icerik)
            } else {
                Deger::Liste(
                    icerik
                        .lines()
                        .map(|s| Deger::Metin(s.to_string()))
                        .collect(),
                )
            })
        }
        "yaz" | "ekle" => {
            if kontrol {
                return Ok(Deger::Yok);
            }
            let metin = a[1].to_string();
            if komut == "yaz" {
                std::fs::write(yol, metin).map_err(gc)?;
            } else {
                use std::io::Write;
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(yol)
                    .and_then(|mut f| f.write_all(metin.as_bytes()))
                    .map_err(gc)?;
            }
            Ok(Deger::Yok)
        }
        _ => unreachable!("dosya.{komut}"),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn zaman(komut: &str, a: &[Deger], satir: usize, kontrol: bool) -> Result<Deger> {
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
    static BASLANGIC: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let unix = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    };
    match komut {
        "simdi" => Ok(Deger::Sayi(unix())),
        "sayac" => Ok(Deger::Sayi(
            BASLANGIC.get_or_init(Instant::now).elapsed().as_secs_f64(),
        )),
        "tarih" => Ok(Deger::Metin(utc_tarih(unix() as i64))),
        "bekle" => {
            let s = a[0]
                .sayi("zaman.bekle")
                .map_err(|e| super::satirla(satir, e))?;
            if !(0.0..=86_400.0).contains(&s) {
                return Err(deger_hatasi(
                    satir,
                    "zaman.bekle: 0 ile 86400 saniye arasında olmalı",
                ));
            }
            if !kontrol {
                std::thread::sleep(Duration::from_secs_f64(s));
            }
            Ok(Deger::Yok)
        }
        _ => unreachable!("zaman.{komut}"),
    }
}

#[cfg(target_arch = "wasm32")]
fn zaman(komut: &str, _a: &[Deger], satir: usize, _kontrol: bool) -> Result<Deger> {
    Err(TurkError::RuntimeError(format!(
        "Satır {satir}: zaman.{komut} tarayıcıda (WASM) kullanılamaz"
    )))
}

/// Unix saniyesinden `YYYY-AA-GG SS:DD:SS` (UTC).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn utc_tarih(saniye: i64) -> String {
    let gun = saniye.div_euclid(86_400);
    let gun_ici = saniye.rem_euclid(86_400);
    // Howard Hinnant'ın civil_from_days algoritması
    let z = gun + 719_468;
    let cag = z.div_euclid(146_097);
    let doe = z - cag * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let g = doy - (153 * mp + 2) / 5 + 1;
    let ay = if mp < 10 { mp + 3 } else { mp - 9 };
    let yil = yoe + cag * 400 + i64::from(ay <= 2);
    format!(
        "{yil:04}-{ay:02}-{g:02} {:02}:{:02}:{:02}",
        gun_ici / 3600,
        gun_ici % 3600 / 60,
        gun_ici % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_tarih_bilinen_anlar() {
        assert_eq!(utc_tarih(0), "1970-01-01 00:00:00");
        assert_eq!(utc_tarih(951_782_400), "2000-02-29 00:00:00");
        assert_eq!(utc_tarih(1_798_761_599), "2026-12-31 23:59:59");
        assert_eq!(utc_tarih(-1), "1969-12-31 23:59:59");
    }

    #[test]
    fn her_tablo_islevi_uygulanmis() {
        // Tablodaki her işlev `cagir`da karşılanmalı (yoksa `unreachable!` panikler).
        // Yanlış türde argüman hatası beklenir; panik beklenmez.
        for modul in MODULLER {
            for i in islevler(modul) {
                let _ = cagir(modul, i.ad, vec![Deger::Sayi(1.0); i.en_az], 1, true);
                let _ = cagir(
                    modul,
                    i.ad,
                    vec![Deger::Metin("x".into()); i.en_az],
                    1,
                    true,
                );
            }
        }
    }
}

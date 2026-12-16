//! Kokpit güvenlik katmanı: yol sınırı, zaman aşımı, yedek ve denetim kaydı.
//!
//! Dosya yazan, süreç başlatan ya da süreç sonlandıran her araç bu modülden geçer:
//! - yazma yolları çalışma kökü (ya da TÜRK veri dizini) altında olmalıdır;
//! - üzerine yazılan kaynak dosyanın önce yedeği alınır;
//! - kabuk ve cargo komutları zaman aşımıyla çalışır;
//! - her onay, ret, çalıştırma ve engelleme denetim kaydına (JSON satırları) yazılır.

use super::sistem::{proje_kok_dizini, turk_sistem_veri_dizini};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

/// Kabuk komutları için varsayılan süre sınırı.
pub const KABUK_ZAMAN_ASIMI: Duration = Duration::from_secs(60);
/// `cargo check` / `cargo build` için süre sınırı.
pub const CARGO_ZAMAN_ASIMI: Duration = Duration::from_secs(15 * 60);

/// Güvenlik katmanının dizin ayarları.
#[derive(Debug, Clone)]
pub struct GuvenlikAyari {
    /// Yazmaya izin verilen kökler (kanonik).
    pub izinli_kokler: Vec<PathBuf>,
    /// Üzerine yazılan dosyaların yedeklendiği dizin.
    pub yedek_dizini: PathBuf,
    /// Denetim kaydı dosyası (JSON satırları).
    pub denetim_dosyasi: PathBuf,
}

impl GuvenlikAyari {
    fn varsayilan() -> Self {
        let veri = turk_sistem_veri_dizini();
        let mut kokler = Vec::new();
        let calisma = std::env::var_os("TURK_CALISMA_KOKU")
            .map(PathBuf::from)
            .unwrap_or_else(proje_kok_dizini);
        kokler.push(kanonik_ya_da_ayni(&calisma));
        kokler.push(kanonik_ya_da_ayni(&veri));
        Self {
            izinli_kokler: kokler,
            yedek_dizini: veri.join("yedek"),
            denetim_dosyasi: veri.join("denetim.jsonl"),
        }
    }
}

fn ayar_kilidi() -> &'static RwLock<GuvenlikAyari> {
    static AYAR: OnceLock<RwLock<GuvenlikAyari>> = OnceLock::new();
    AYAR.get_or_init(|| RwLock::new(GuvenlikAyari::varsayilan()))
}

/// Geçerli ayarların kopyası.
pub fn ayar() -> GuvenlikAyari {
    ayar_kilidi()
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|z| z.into_inner().clone())
}

/// Ayarları değiştirir (uygulama başlangıcı ve testler için).
pub fn ayar_degistir(yeni: GuvenlikAyari) {
    let mut g = ayar_kilidi().write().unwrap_or_else(|z| z.into_inner());
    *g = GuvenlikAyari {
        izinli_kokler: yeni
            .izinli_kokler
            .iter()
            .map(|k| kanonik_ya_da_ayni(k))
            .collect(),
        ..yeni
    };
}

/// Testler için: bütün yazmaları süreç başına bir geçici dizine yönlendirir ve onu döndürür.
#[doc(hidden)]
pub fn test_ortami() -> PathBuf {
    static DIZIN: OnceLock<PathBuf> = OnceLock::new();
    DIZIN
        .get_or_init(|| {
            let d = std::env::temp_dir().join(format!("turk_sistem_test_{}", std::process::id()));
            let _ = std::fs::create_dir_all(&d);
            let d = kanonik_ya_da_ayni(&d);
            let mut a = ayar();
            a.izinli_kokler.push(d.clone());
            a.yedek_dizini = d.join("yedek");
            a.denetim_dosyasi = d.join("denetim.jsonl");
            ayar_degistir(a);
            d
        })
        .clone()
}

fn kanonik_ya_da_ayni(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| mantiksal_normalle(p))
}

/// `..` ve `.` bileşenlerini diske bakmadan çözer.
fn mantiksal_normalle(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            diger => out.push(diger.as_os_str()),
        }
    }
    out
}

/// Henüz var olmayabilecek bir yolu kanonikleştirir: var olan en yakın atayı
/// kanonikleştirip kalan bileşenleri ekler. Sembolik bağlantıyla kökten kaçış böylece yakalanır.
pub fn kanonik_hedef(yol: &Path) -> PathBuf {
    let mutlak = if yol.is_absolute() {
        yol.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(yol)
    };
    let mutlak = mantiksal_normalle(&mutlak);
    let mut ata = mutlak.as_path();
    let mut kalan: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(k) = std::fs::canonicalize(ata) {
            let mut sonuc = k;
            for parca in kalan.iter().rev() {
                sonuc.push(parca);
            }
            return sonuc;
        }
        match (ata.parent(), ata.file_name()) {
            (Some(ust), Some(ad)) => {
                kalan.push(ad.to_os_string());
                ata = ust;
            }
            _ => return mutlak,
        }
    }
}

/// Yazma hedefinin izinli bir kök altında olduğunu doğrular; kanonik yolu döndürür.
pub fn yazma_yolu_dogrula(yol: &Path) -> Result<PathBuf, String> {
    let hedef = kanonik_hedef(yol);
    let a = ayar();
    if a.izinli_kokler.iter().any(|k| hedef.starts_with(k)) {
        Ok(hedef)
    } else {
        let mesaj = format!(
            "Güvenlik: {} çalışma kökü dışında; yazma engellendi. İzinli kökler: {}",
            hedef.display(),
            a.izinli_kokler
                .iter()
                .map(|k| k.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        denetim_kaydet("engellendi", "yol_siniri", &hedef.display().to_string());
        Err(mesaj)
    }
}

/// Dosya varsa yedek dizinine kopyalar; yedeğin yolunu döndürür.
pub fn yedek_al(yol: &Path) -> Result<Option<PathBuf>, String> {
    if !yol.is_file() {
        return Ok(None);
    }
    let dizin = ayar().yedek_dizini;
    std::fs::create_dir_all(&dizin)
        .map_err(|e| format!("Yedek dizini açılamadı ({}): {e}", dizin.display()))?;
    let ad = yol
        .file_name()
        .map(|a| a.to_string_lossy().into_owned())
        .unwrap_or_else(|| "dosya".into());
    let damga = chrono::Local::now().format("%Y%m%d-%H%M%S%.3f");
    let hedef = dizin.join(format!("{damga}_{ad}"));
    std::fs::copy(yol, &hedef).map_err(|e| format!("Yedek alınamadı ({}): {e}", yol.display()))?;
    denetim_kaydet(
        "yedek",
        "dosya",
        &format!("{} -> {}", yol.display(), hedef.display()),
    );
    Ok(Some(hedef))
}

/// Denetim kaydına bir satır ekler. Kayıt yazılamazsa sessizce geçer (log'a yazar).
pub fn denetim_kaydet(olay: &str, arac: &str, ayrinti: &str) {
    let dosya = ayar().denetim_dosyasi;
    let satir = serde_json::json!({
        "zaman": chrono::Local::now().to_rfc3339(),
        "olay": olay,
        "arac": arac,
        "ayrinti": ayrinti,
    });
    let sonuc = (|| -> std::io::Result<()> {
        if let Some(ust) = dosya.parent() {
            std::fs::create_dir_all(ust)?;
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&dosya)?;
        writeln!(f, "{satir}")
    })();
    if let Err(e) = sonuc {
        log::warn!("denetim kaydı yazılamadı ({}): {e}", dosya.display());
    }
}

/// Komutu süre sınırıyla çalıştırır; süre dolarsa süreci sonlandırır ve hata döndürür.
pub fn zaman_asimli_calistir(komut: &mut Command, sure: Duration) -> Result<Output, String> {
    let mut cocuk = komut
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Süreç başlatılamadı: {e}"))?;

    fn oku(mut akis: impl Read + Send + 'static) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut tampon = Vec::new();
            let _ = akis.read_to_end(&mut tampon);
            tampon
        })
    }
    let stdout = cocuk.stdout.take().map(oku);
    let stderr = cocuk.stderr.take().map(oku);

    let baslangic = Instant::now();
    let durum = loop {
        match cocuk.try_wait() {
            Ok(Some(d)) => break d,
            Ok(None) if baslangic.elapsed() >= sure => {
                let _ = cocuk.kill();
                let _ = cocuk.wait();
                return Err(format!(
                    "Zaman aşımı: komut {} saniyede bitmedi ve sonlandırıldı.",
                    sure.as_secs()
                ));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(e) => return Err(format!("Süreç beklenemedi: {e}")),
        }
    };
    Ok(Output {
        status: durum,
        stdout: stdout.and_then(|h| h.join().ok()).unwrap_or_default(),
        stderr: stderr.and_then(|h| h.join().ok()).unwrap_or_default(),
    })
}

/// Türkçe girdiler için küçük harf: `İ` → `i` (Unicode'un `i̇` biçimi yerine), gerisi
/// `to_lowercase`. Böylece «İzmir» «izmir» ile, «İSTANBUL» «istanbul» ile eşleşir.
pub fn kucuk_harf(metin: &str) -> String {
    let mut out = String::with_capacity(metin.len());
    for c in metin.chars() {
        if c == 'İ' {
            out.push('i');
        } else {
            out.extend(c.to_lowercase());
        }
    }
    out
}

/// Küçük harfe çevrilmiş `aranan`ı `metin` içinde büyük/küçük harf duyarsız arar ve
/// eşleşmenin özgün metindeki bayt aralığını döndürür.
///
/// Küçük harfe çevirmek bazı harflerde bayt uzunluğunu değiştirir (`İ` 2 bayt, `i` 1 bayt),
/// bu yüzden küçük harfli kopyada bulunan dizin özgün metinde kullanılamaz. Bu işlev
/// dizinleri özgün metnin karakter sınırlarına eşler. `aranan` `kucuk_harf` biçiminde olmalı.
pub fn harf_duyarsiz_bul(metin: &str, aranan: &str) -> Option<(usize, usize)> {
    if aranan.is_empty() {
        return Some((0, 0));
    }
    let mut kucuk = String::with_capacity(metin.len());
    // kucuk'un her baytı için: onu üreten özgün karakterin (başlangıç, bitiş) baytı
    let mut harita: Vec<(usize, usize)> = Vec::with_capacity(metin.len());
    for (i, c) in metin.char_indices() {
        let bitis = i + c.len_utf8();
        let onceki = kucuk.len();
        if c == 'İ' {
            kucuk.push('i');
        } else {
            kucuk.extend(c.to_lowercase());
        }
        for _ in onceki..kucuk.len() {
            harita.push((i, bitis));
        }
    }
    let poz = kucuk.find(aranan)?;
    let bas = harita[poz].0;
    let son = harita[poz + aranan.len() - 1].1;
    Some((bas, son))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harf_duyarsiz_bul_turkce_i() {
        let m = "İSTANBUL çalıştır: echo selam";
        let (_, son) = harf_duyarsiz_bul(m, "çalıştır:").unwrap();
        assert_eq!(m[son..].trim(), "echo selam");
        let m2 = "İİİ komut: ls";
        let (_, son) = harf_duyarsiz_bul(m2, "komut:").unwrap();
        assert_eq!(m2[son..].trim(), "ls");
        assert_eq!(harf_duyarsiz_bul("abc", "x"), None);
    }

    #[test]
    fn harf_duyarsiz_bul_ozgun_sinirlar() {
        let m = "İzmir";
        let (bas, son) = harf_duyarsiz_bul(m, "izmir").unwrap();
        assert_eq!(&m[bas..son], "İzmir");
        // genişleyen harf: "ẞ" -> "ß" ayrı, "ǅ" -> "ǆ"; sınırlar yine karakter sınırı
        let m = "AǅB";
        let (bas, son) = harf_duyarsiz_bul(m, "ǆb").unwrap();
        assert_eq!(&m[bas..son], "ǅB");
    }

    #[test]
    fn kucuk_harf_turkce() {
        assert_eq!(kucuk_harf("İzmir İSTANBUL"), "izmir istanbul");
    }

    #[test]
    fn yol_siniri_kok_disini_engeller() {
        let kok = test_ortami();
        assert!(yazma_yolu_dogrula(&kok.join("a/b.txt")).is_ok());
        assert!(yazma_yolu_dogrula(&kok.join("../disari.txt")).is_err());
        #[cfg(unix)]
        assert!(yazma_yolu_dogrula(Path::new("/etc/turk_test")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn yol_siniri_sembolik_baglantiyi_cozer() {
        let kok = test_ortami();
        let bag = kok.join("kacis_bag");
        let _ = std::fs::remove_file(&bag);
        std::os::unix::fs::symlink("/tmp", &bag).unwrap();
        assert!(yazma_yolu_dogrula(&bag.join("x.txt")).is_err());
        let _ = std::fs::remove_file(&bag);
    }

    #[test]
    fn zaman_asimi_sureci_sonlandirir() {
        #[cfg(unix)]
        let mut k = {
            let mut k = Command::new("sh");
            k.args(["-c", "sleep 5"]);
            k
        };
        #[cfg(windows)]
        let mut k = {
            let mut k = Command::new("cmd");
            k.args(["/C", "ping -n 6 127.0.0.1 >NUL"]);
            k
        };
        let t = Instant::now();
        let sonuc = zaman_asimli_calistir(&mut k, Duration::from_millis(300));
        assert!(sonuc.unwrap_err().contains("Zaman aşımı"));
        assert!(t.elapsed() < Duration::from_secs(4));
    }

    #[test]
    fn yedek_ve_denetim_kaydi() {
        let kok = test_ortami();
        let dosya = kok.join("yedeklenecek.txt");
        std::fs::write(&dosya, "eski").unwrap();
        let yedek = yedek_al(&dosya).unwrap().unwrap();
        assert_eq!(std::fs::read_to_string(&yedek).unwrap(), "eski");
        denetim_kaydet("test", "birim", "ayrinti");
        let kayit = std::fs::read_to_string(ayar().denetim_dosyasi).unwrap();
        assert!(kayit.lines().any(|l| l.contains("\"olay\":\"test\"")));
    }
}

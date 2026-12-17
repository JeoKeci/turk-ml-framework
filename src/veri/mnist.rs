//! MNIST el yazısı rakam verisini indirip TÜRK'ün beklediği CSV biçimine
//! (784 piksel sütunu + `label`) çevirir: `turk veri mnist [cikti.csv] [satir]`.
//!
//! Dosyalar Google Cloud Storage'daki herkese açık MNIST kopyasından indirilir
//! (yann.lecun.com sık sık erişilemez durumda). Başka bir ayna ya da yerel
//! dizin için `TURK_MNIST_KAYNAK` ortam değişkeni kullanılabilir:
//! `https://...` adresi ya da `.gz` dosyalarının bulunduğu bir dizin.

use crate::error::{Result, TurkError};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

/// Varsayılan MNIST kaynağı.
pub const VARSAYILAN_KAYNAK: &str = "https://storage.googleapis.com/cvdf-datasets/mnist";

const GORUNTU_DOSYASI: &str = "train-images-idx3-ubyte.gz";
const ETIKET_DOSYASI: &str = "train-labels-idx1-ubyte.gz";
const PIKSEL: usize = 28 * 28;
/// MNIST eğitim kümesindeki örnek sayısı.
pub const AZAMI_SATIR: usize = 60_000;

/// MNIST eğitim kümesini indirir ve `cikti` CSV'sine ilk `satir` örneği yazar.
/// Yazılan satır sayısını döndürür.
pub fn mnist_csv_indir(cikti: &Path, satir: usize) -> Result<usize> {
    if satir == 0 {
        return Err(TurkError::ValueError(
            "MNIST satır sayısı en az 1 olmalı (indirme başlamadan reddedildi)".into(),
        ));
    }
    let kaynak =
        std::env::var("TURK_MNIST_KAYNAK").unwrap_or_else(|_| VARSAYILAN_KAYNAK.to_string());
    let goruntuler = gz_ac(&oku(&kaynak, GORUNTU_DOSYASI)?)?;
    let etiketler = gz_ac(&oku(&kaynak, ETIKET_DOSYASI)?)?;
    csv_yaz(&goruntuler, &etiketler, cikti, satir)
}

/// Ham (açılmış) IDX baytlarından CSV yazar.
pub fn csv_yaz(goruntuler: &[u8], etiketler: &[u8], cikti: &Path, satir: usize) -> Result<usize> {
    let (n_goruntu, pikseller) = idx_ayristir(goruntuler, 0x0000_0803, 16)?;
    // Başlıktaki satır/sütun 28×28 değilse CSV sütunları kayar; sessizce yanlış veri üretme
    let boyut = |i: usize| {
        u32::from_be_bytes([
            goruntuler[i],
            goruntuler[i + 1],
            goruntuler[i + 2],
            goruntuler[i + 3],
        ])
    };
    if (boyut(8), boyut(12)) != (28, 28) {
        return Err(TurkError::DataError(format!(
            "MNIST görüntüleri 28×28 olmalı, dosyada {}×{}",
            boyut(8),
            boyut(12)
        )));
    }
    let (n_etiket, etiket_baytlari) = idx_ayristir(etiketler, 0x0000_0801, 8)?;
    if n_goruntu != n_etiket {
        return Err(TurkError::DataError(format!(
            "MNIST: {n_goruntu} görüntü ama {n_etiket} etiket var"
        )));
    }
    if pikseller.len() < n_goruntu * PIKSEL || etiket_baytlari.len() < n_etiket {
        return Err(TurkError::DataError("MNIST dosyası eksik/bozuk".into()));
    }
    if n_goruntu == 0 {
        return Err(TurkError::DataError(
            "MNIST dosyasında hiç örnek yok".into(),
        ));
    }
    let n = satir.clamp(1, n_goruntu);

    let dosya = File::create(cikti)
        .map_err(|e| TurkError::IOError(format!("'{}' oluşturulamadı: {e}", cikti.display())))?;
    let mut w = BufWriter::new(dosya);
    let yaz_hata = |e: std::io::Error| TurkError::IOError(format!("CSV yazılamadı: {e}"));
    for i in 0..PIKSEL {
        write!(w, "pixel_{i},").map_err(yaz_hata)?;
    }
    writeln!(w, "label").map_err(yaz_hata)?;
    for i in 0..n {
        for &p in &pikseller[i * PIKSEL..(i + 1) * PIKSEL] {
            // 0..255 → 0..1, en fazla 4 basamak (dosya boyutu küçük kalsın)
            if p == 0 {
                w.write_all(b"0,").map_err(yaz_hata)?;
            } else {
                write!(w, "{:.4},", f64::from(p) / 255.0).map_err(yaz_hata)?;
            }
        }
        writeln!(w, "{}", etiket_baytlari[i]).map_err(yaz_hata)?;
    }
    w.flush().map_err(yaz_hata)?;
    Ok(n)
}

/// IDX başlığını doğrular; (örnek sayısı, veri gövdesi) döndürür.
fn idx_ayristir(baytlar: &[u8], sihirli: u32, baslik: usize) -> Result<(usize, &[u8])> {
    if baytlar.len() < baslik {
        return Err(TurkError::DataError("MNIST IDX dosyası çok kısa".into()));
    }
    let oku_u32 =
        |i: usize| u32::from_be_bytes([baytlar[i], baytlar[i + 1], baytlar[i + 2], baytlar[i + 3]]);
    if oku_u32(0) != sihirli {
        return Err(TurkError::DataError(format!(
            "MNIST IDX başlığı beklenmedik: {:#010x} (beklenen {sihirli:#010x})",
            oku_u32(0)
        )));
    }
    Ok((oku_u32(4) as usize, &baytlar[baslik..]))
}

fn gz_ac(sikistirilmis: &[u8]) -> Result<Vec<u8>> {
    let mut cikis = Vec::new();
    flate2::read::GzDecoder::new(sikistirilmis)
        .read_to_end(&mut cikis)
        .map_err(|e| TurkError::DataError(format!("MNIST arşivi açılamadı: {e}")))?;
    Ok(cikis)
}

fn oku(kaynak: &str, dosya: &str) -> Result<Vec<u8>> {
    if kaynak.starts_with("http://") || kaynak.starts_with("https://") {
        let url = format!("{}/{dosya}", kaynak.trim_end_matches('/'));
        eprintln!("  ↓ {url}");
        let yanit = ureq::AgentBuilder::new()
            .try_proxy_from_env(true)
            .build()
            .get(&url)
            .call()
            .map_err(|e| {
                TurkError::IOError(format!(
                    "{url} indirilemedi: {e}\n  İpucu: bağlantınızı kontrol edin ya da \
                     TURK_MNIST_KAYNAK ile başka bir ayna veya .gz dosyalarının bulunduğu \
                     bir dizin verin."
                ))
            })?;
        let mut govde = Vec::new();
        yanit
            .into_reader()
            .take(64 * 1024 * 1024)
            .read_to_end(&mut govde)
            .map_err(|e| TurkError::IOError(format!("{url} okunamadı: {e}")))?;
        Ok(govde)
    } else {
        let yol = Path::new(kaynak).join(dosya);
        std::fs::read(&yol)
            .map_err(|e| TurkError::IOError(format!("'{}' okunamadı: {e}", yol.display())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gz(veri: &[u8]) -> Vec<u8> {
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        e.write_all(veri).unwrap();
        e.finish().unwrap()
    }

    fn sahte_mnist(n: usize) -> (Vec<u8>, Vec<u8>) {
        let mut g = Vec::new();
        g.extend(0x0000_0803u32.to_be_bytes());
        g.extend((n as u32).to_be_bytes());
        g.extend(28u32.to_be_bytes());
        g.extend(28u32.to_be_bytes());
        for i in 0..n {
            g.extend(std::iter::repeat_n(
                if i % 2 == 0 { 0u8 } else { 255 },
                PIKSEL,
            ));
        }
        let mut e = Vec::new();
        e.extend(0x0000_0801u32.to_be_bytes());
        e.extend((n as u32).to_be_bytes());
        e.extend((0..n).map(|i| (i % 10) as u8));
        (g, e)
    }

    #[test]
    fn yerel_dizinden_csv_uretir() {
        let dizin = tempfile::tempdir().unwrap();
        let (g, e) = sahte_mnist(5);
        std::fs::write(dizin.path().join(GORUNTU_DOSYASI), gz(&g)).unwrap();
        std::fs::write(dizin.path().join(ETIKET_DOSYASI), gz(&e)).unwrap();
        let cikti = dizin.path().join("m.csv");
        let n = csv_yaz(
            &gz_ac(&oku(dizin.path().to_str().unwrap(), GORUNTU_DOSYASI).unwrap()).unwrap(),
            &gz_ac(&oku(dizin.path().to_str().unwrap(), ETIKET_DOSYASI).unwrap()).unwrap(),
            &cikti,
            3,
        )
        .unwrap();
        assert_eq!(n, 3);
        let metin = std::fs::read_to_string(&cikti).unwrap();
        let satirlar: Vec<&str> = metin.lines().collect();
        assert_eq!(satirlar.len(), 4);
        assert!(satirlar[0].ends_with("pixel_783,label"));
        assert_eq!(satirlar[2].split(',').count(), PIKSEL + 1);
        assert!(satirlar[2].starts_with("1.0000,"));
        assert!(satirlar[3].ends_with(",2"));
        // TÜRK'ün CSV okuyucusu dosyayı kabul etmeli
        let akis =
            crate::veri::csv_akisi::CsvVeriAkisi::yeni(cikti.to_str().unwrap(), None).unwrap();
        assert_eq!(akis.ozellik_sayisi(), PIKSEL);
    }

    #[test]
    fn bos_mnist_reddedilir() {
        let (g, e) = sahte_mnist(0);
        let dizin = tempfile::tempdir().unwrap();
        assert!(csv_yaz(&g, &e, &dizin.path().join("m.csv"), 10).is_err());
    }

    #[test]
    fn bozuk_baslik_reddedilir() {
        assert!(idx_ayristir(&[0, 0, 8, 1, 0, 0, 0, 1], 0x0803, 8).is_err());
        assert!(idx_ayristir(&[0, 0], 0x0801, 8).is_err());
    }

    #[test]
    fn eksik_govde_reddedilir() {
        let (mut g, e) = sahte_mnist(3);
        g.truncate(g.len() - 10);
        let dizin = tempfile::tempdir().unwrap();
        let hata = csv_yaz(&g, &e, &dizin.path().join("m.csv"), 3).unwrap_err();
        assert!(hata.to_string().contains("eksik"), "{hata}");
    }

    #[test]
    fn goruntu_etiket_sayisi_uyusmazligi_reddedilir() {
        let (g, _) = sahte_mnist(3);
        let (_, e) = sahte_mnist(2);
        let dizin = tempfile::tempdir().unwrap();
        let hata = csv_yaz(&g, &e, &dizin.path().join("m.csv"), 3).unwrap_err();
        assert!(
            hata.to_string().contains("3 görüntü ama 2 etiket"),
            "{hata}"
        );
    }

    #[test]
    fn yanlis_boyutlu_goruntu_reddedilir() {
        let (mut g, e) = sahte_mnist(2);
        g[8..12].copy_from_slice(&32u32.to_be_bytes());
        let dizin = tempfile::tempdir().unwrap();
        let hata = csv_yaz(&g, &e, &dizin.path().join("m.csv"), 2).unwrap_err();
        assert!(hata.to_string().contains("32×28"), "{hata}");
    }

    #[test]
    fn bozuk_gz_reddedilir() {
        assert!(gz_ac(b"gz degil").is_err());
    }

    #[test]
    fn sifir_satir_indirmeden_reddedilir() {
        let hata = mnist_csv_indir(Path::new("kullanilmaz.csv"), 0).unwrap_err();
        assert!(hata.to_string().contains("en az 1"), "{hata}");
    }
}

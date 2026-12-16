//! 0.7.2: `kullan "dosya.turk"` ile çok dosyalı betikler.

use std::path::Path;
use turk::betik::{dosya_calistir, BetikOlay};
use turk::dil::TurkDil;
use turk::error::TurkError;

fn calistir(yol: &Path) -> Result<Vec<String>, TurkError> {
    let kaynak = std::fs::read_to_string(yol).unwrap();
    let mut dil = TurkDil::new();
    let mut cikti = Vec::new();
    dosya_calistir(&mut dil, yol, &kaynak, false, &mut |olay| {
        if let BetikOlay::Yazdir(m) = olay {
            cikti.push(m.to_string());
        }
    })?;
    Ok(cikti)
}

fn dosyalar(dosyalar: &[(&str, &str)]) -> tempfile::TempDir {
    let dizin = tempfile::tempdir().unwrap();
    for (ad, icerik) in dosyalar {
        let yol = dizin.path().join(ad);
        std::fs::create_dir_all(yol.parent().unwrap()).unwrap();
        std::fs::write(yol, icerik).unwrap();
    }
    dizin
}

#[test]
fn islevler_ve_degiskenler_alinir_dosya_bir_kez_yuklenir() {
    let d = dosyalar(&[
        (
            "ana.turk",
            "kullan \"lib/yardimci\"\nkullan \"lib/yardimci.turk\"\nkullan \"lib/diger.turk\"\n\
             yazdir(kare(3), ORAN, sayac, ikiz(2))",
        ),
        // Yol, kullanan dosyanın dizinine göre çözülür
        (
            "lib/yardimci.turk",
            "ORAN = 0.5\nsayac = 0\nsayac = sayac + 1\nyazdir(\"yüklendi\")\n\
             islev kare(x) { dondur x * x }",
        ),
        (
            "lib/diger.turk",
            "kullan \"yardimci.turk\"\nislev ikiz(x) { dondur kare(x) * 2 }",
        ),
    ]);
    let cikti = calistir(&d.path().join("ana.turk")).unwrap();
    assert_eq!(cikti, vec!["yüklendi", "9 0.5 1 8"]);
}

#[test]
fn dongusel_ice_aktarma_hatasi() {
    let d = dosyalar(&[
        ("a.turk", "kullan \"b.turk\""),
        ("b.turk", "x = 1\nkullan \"a.turk\""),
        ("kendi.turk", "kullan \"kendi.turk\""),
    ]);
    let e = calistir(&d.path().join("a.turk")).unwrap_err().to_string();
    assert!(
        e.contains("Satır 2: Döngüsel içe aktarma: a.turk → b.turk → a.turk"),
        "{e}"
    );
    assert!(
        e.contains("b.turk] "),
        "hata hangi dosyada olduğunu söylemeli: {e}"
    );
    let e = calistir(&d.path().join("kendi.turk"))
        .unwrap_err()
        .to_string();
    assert!(e.contains("kendi.turk → kendi.turk"), "{e}");
}

#[test]
fn ice_aktarilan_dosyadaki_hata_dosya_adini_tasir() {
    let d = dosyalar(&[
        ("ana.turk", "kullan \"bozuk.turk\""),
        ("bozuk.turk", "a = 1\nb = a +\n"),
        ("ana2.turk", "x = 1\nkullan \"tanimsiz.turk\""),
        ("tanimsiz.turk", "\nyazdir(bilinmez)"),
        ("yok.turk", "kullan \"olmayan.turk\""),
    ]);
    let e = calistir(&d.path().join("ana.turk"))
        .unwrap_err()
        .to_string();
    assert!(e.contains("bozuk.turk] Satır 2, sütun 8"), "{e}");
    let e = calistir(&d.path().join("ana2.turk")).unwrap_err();
    // Hatanın türü korunur (yakala içinde hata.tur aynı kalır)
    assert!(matches!(e, TurkError::RuntimeError(_)), "{e:?}");
    let e = e.to_string();
    assert!(
        e.contains("tanimsiz.turk] Satır 2: Tanımsız değişken 'bilinmez'"),
        "{e}"
    );
    let e = calistir(&d.path().join("yok.turk"))
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("Satır 1: kullan:") && e.contains("bulunamadı"),
        "{e}"
    );
}

#[test]
fn hata_yakalanirsa_dosya_yine_denenebilir() {
    let d = dosyalar(&[
        (
            "ana.turk",
            "dene {\n    kullan \"bozuk.turk\"\n} yakala h {\n    yazdir(h.tur)\n}\n\
             dene {\n    kullan \"bozuk.turk\"\n} yakala {\n    yazdir(\"yine hata\")\n}",
        ),
        ("bozuk.turk", "x = 1 / 0"),
    ]);
    // Yarıda kalan dosya "yüklendi" sayılmaz: ikinci `kullan` yeniden dener
    let cikti = calistir(&d.path().join("ana.turk")).unwrap();
    assert_eq!(cikti.len(), 2, "{cikti:?}");
    assert_eq!(cikti[1], "yine hata");
}

#[test]
fn cok_dosyali_ornek_proje_calisir() {
    let cikti = calistir(Path::new("examples/cok_dosyali/ana.turk")).unwrap();
    assert_eq!(cikti.len(), 3, "{cikti:?}");
    for (satir, gizli) in cikti.iter().zip(["gizli=8:", "gizli=32:"]) {
        assert!(satir.starts_with(gizli), "{satir}");
        let dogruluk: f64 = satir.rsplit(' ').next().unwrap().parse().unwrap();
        assert!(dogruluk > 0.75, "doğrulama doğruluğu düşük: {satir}");
    }
    assert_eq!(cikti[2], "Süre (sn) ölçüldü: doğru");
}

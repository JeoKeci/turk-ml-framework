//! `turk bicimle` komutunun uçtan uca davranışı: yerinde yazma, `--denetle`,
//! klasör tarama ve hatalı dosyaya dokunmama.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn turk(args: &[&str], dizin: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_turk"))
        .args(args)
        .current_dir(dizin)
        .output()
        .expect("turk çalıştırılamadı")
}

fn metin(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

#[test]
fn yerinde_bicimler_ve_ikinci_calistirmada_degistirmez() {
    let d = tempfile::tempdir().unwrap();
    fs::write(d.path().join("a.turk"), "x=1\neğer x>0 {\nyazdir(x)\n}").unwrap();
    let o = turk(&["bicimle", "a.turk"], d.path());
    assert!(o.status.success(), "{}", metin(&o));
    assert_eq!(
        fs::read_to_string(d.path().join("a.turk")).unwrap(),
        "x = 1\neğer x > 0 {\n    yazdir(x)\n}\n"
    );
    let o = turk(&["bicimle", "--denetle", "a.turk"], d.path());
    assert!(o.status.success(), "{}", metin(&o));
    // Geçici dosya geride kalmaz
    let adlar: Vec<_> = fs::read_dir(d.path()).unwrap().flatten().collect();
    assert_eq!(adlar.len(), 1);
}

#[test]
fn denetle_dosyaya_yazmaz_ve_hata_kodu_verir() {
    let d = tempfile::tempdir().unwrap();
    let yol = d.path().join("a.turk");
    fs::write(&yol, "x=1\n").unwrap();
    let o = turk(&["bicimle", "--denetle", "a.turk"], d.path());
    assert!(!o.status.success());
    assert!(metin(&o).contains("biçimsiz: a.turk"), "{}", metin(&o));
    assert_eq!(fs::read_to_string(&yol).unwrap(), "x=1\n");
}

#[test]
fn klasor_tarar_hatali_dosyaya_dokunmaz() {
    let d = tempfile::tempdir().unwrap();
    fs::create_dir_all(d.path().join("alt")).unwrap();
    fs::create_dir_all(d.path().join(".gizli")).unwrap();
    fs::write(d.path().join("alt/iyi.turk"), "y=2\n").unwrap();
    fs::write(d.path().join("alt/türkçe.türk"), "z=3\n").unwrap();
    fs::write(d.path().join("alt/not.txt"), "a=1\n").unwrap();
    fs::write(d.path().join(".gizli/g.turk"), "a=1\n").unwrap();
    fs::write(d.path().join("bozuk.turk"), "x = (1 +\n").unwrap();

    let o = turk(&["bicimle", "."], d.path());
    assert!(!o.status.success(), "bozuk dosya hata kodu vermeli");
    let cikti = metin(&o);
    assert!(
        cikti.contains("bozuk.turk") && cikti.contains("Kapanmayan"),
        "{cikti}"
    );
    assert_eq!(
        fs::read_to_string(d.path().join("bozuk.turk")).unwrap(),
        "x = (1 +\n"
    );
    // Hatalı dosya ötekilerin biçimlenmesini engellemez
    assert_eq!(
        fs::read_to_string(d.path().join("alt/iyi.turk")).unwrap(),
        "y = 2\n"
    );
    assert_eq!(
        fs::read_to_string(d.path().join("alt/türkçe.türk")).unwrap(),
        "z = 3\n"
    );
    // .turk olmayan ve gizli klasördeki dosyalar atlanır
    assert_eq!(
        fs::read_to_string(d.path().join("alt/not.txt")).unwrap(),
        "a=1\n"
    );
    assert_eq!(
        fs::read_to_string(d.path().join(".gizli/g.turk")).unwrap(),
        "a=1\n"
    );
}

#[test]
fn yol_ya_da_secenek_hatalari() {
    let d = tempfile::tempdir().unwrap();
    let o = turk(&["bicimle"], d.path());
    assert!(!o.status.success());
    assert!(metin(&o).contains("belirtilmedi"), "{}", metin(&o));
    let o = turk(&["bicimle", "--yaz", "a.turk"], d.path());
    assert!(!o.status.success());
    assert!(metin(&o).contains("--yaz"), "{}", metin(&o));
    let o = turk(&["bicimle", "yok.turk"], d.path());
    assert!(!o.status.success());
    assert!(metin(&o).contains("yok.turk"), "{}", metin(&o));
}

#[test]
fn var_olan_gecici_dosyanin_ve_salt_okunur_dosyanin_uzerine_yazmaz() {
    let d = tempfile::tempdir().unwrap();
    fs::write(d.path().join("a.turk"), "x=1\n").unwrap();
    fs::write(d.path().join(".a.turk.bicimle.tmp"), "başkasının").unwrap();
    let o = turk(&["bicimle", "a.turk"], d.path());
    assert!(!o.status.success());
    assert!(metin(&o).contains("geçici dosya"), "{}", metin(&o));
    assert_eq!(
        fs::read_to_string(d.path().join("a.turk")).unwrap(),
        "x=1\n"
    );
    assert_eq!(
        fs::read_to_string(d.path().join(".a.turk.bicimle.tmp")).unwrap(),
        "başkasının"
    );

    let yol = d.path().join("b.turk");
    fs::write(&yol, "y=2\n").unwrap();
    let mut izin = fs::metadata(&yol).unwrap().permissions();
    izin.set_readonly(true);
    fs::set_permissions(&yol, izin).unwrap();
    let o = turk(&["bicimle", "b.turk"], d.path());
    assert!(!o.status.success());
    assert!(metin(&o).contains("salt okunur"), "{}", metin(&o));
    assert_eq!(fs::read_to_string(&yol).unwrap(), "y=2\n");
}

#[cfg(unix)]
#[test]
fn sembolik_baglantinin_gosterdigi_dosyayi_yazar() {
    let d = tempfile::tempdir().unwrap();
    fs::create_dir(d.path().join("asil")).unwrap();
    fs::write(d.path().join("asil/a.turk"), "x=1\n").unwrap();
    std::os::unix::fs::symlink("asil/a.turk", d.path().join("bag.turk")).unwrap();
    let o = turk(&["bicimle", "bag.turk"], d.path());
    assert!(o.status.success(), "{}", metin(&o));
    assert!(fs::symlink_metadata(d.path().join("bag.turk"))
        .unwrap()
        .file_type()
        .is_symlink());
    assert_eq!(
        fs::read_to_string(d.path().join("asil/a.turk")).unwrap(),
        "x = 1\n"
    );
}

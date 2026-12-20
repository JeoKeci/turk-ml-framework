//! `turk denetle` uyarıları: gösterilir, çıkış kodunu değiştirmez; `--kati` ile hata olur.

use std::fs;
use std::process::{Command, Output};

fn turk(args: &[&str], dizin: &std::path::Path) -> Output {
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

const UYARILI: &str = "islev f(a, b) {\n    dondur a\n    yazdir(2)\n}\nyazdir(f(1, 2))\n";

#[test]
fn uyarilar_gosterilir_cikis_kodu_degismez() {
    let d = tempfile::tempdir().unwrap();
    fs::write(d.path().join("a.turk"), UYARILI).unwrap();
    let o = turk(&["denetle", "a.turk"], d.path());
    let m = metin(&o);
    assert!(o.status.success(), "{m}");
    assert!(m.contains("Satır 1: 'f' işlevinin 'b' parametresi"), "{m}");
    assert!(m.contains("Satır 2: 'döndür' sonrasındaki kod"), "{m}");
    assert!(m.contains("2 uyarı"), "{m}");
}

#[test]
fn kati_uyariyi_hata_sayar() {
    let d = tempfile::tempdir().unwrap();
    fs::write(d.path().join("a.turk"), UYARILI).unwrap();
    fs::write(d.path().join("temiz.turk"), "yazdir(1)\n").unwrap();
    let o = turk(&["denetle", "--kati", "a.turk"], d.path());
    assert!(!o.status.success(), "{}", metin(&o));
    assert!(metin(&o).contains("--kati"), "{}", metin(&o));
    let o = turk(&["check", "temiz.turk", "--kati"], d.path());
    assert!(o.status.success(), "{}", metin(&o));
}

#[test]
fn bilinmeyen_secenek_reddedilir() {
    let d = tempfile::tempdir().unwrap();
    fs::write(d.path().join("a.turk"), "yazdir(1)\n").unwrap();
    let o = turk(&["denetle", "--sessiz", "a.turk"], d.path());
    assert!(!o.status.success());
    assert!(metin(&o).contains("--sessiz"), "{}", metin(&o));
}

#[test]
fn json_cikti_son_satirda_ve_konumlu() {
    let d = tempfile::tempdir().unwrap();
    fs::write(d.path().join("a.turk"), UYARILI).unwrap();
    fs::write(d.path().join("b.turk"), "x = (1 +\n").unwrap();
    fs::write(d.path().join("c.turk"), "yazdir(\"t\\\"ırnak\", y)\n").unwrap();

    let o = turk(&["denetle", "--json", "a.turk"], d.path());
    assert!(o.status.success(), "{}", metin(&o));
    let cikti = String::from_utf8_lossy(&o.stdout);
    assert_eq!(
        cikti.trim_end().lines().last().unwrap(),
        "{\"bulgular\":[\
         {\"tur\":\"uyari\",\"satir\":1,\"sutun\":null,\"dosya\":null,\"mesaj\":\"'f' işlevinin 'b' parametresi hiç kullanılmıyor (bilerekse adını '_b' yapın)\"},\
         {\"tur\":\"uyari\",\"satir\":2,\"sutun\":null,\"dosya\":null,\"mesaj\":\"'döndür' sonrasındaki kod hiç çalışmaz (ulaşılamayan kod)\"}]}"
    );
    // --kati ile uyarı çıkış kodunu 1 yapar
    let o = turk(&["denetle", "--json", "--kati", "a.turk"], d.path());
    assert!(!o.status.success());

    let o = turk(&["denetle", "--json", "b.turk"], d.path());
    assert!(!o.status.success());
    let cikti = String::from_utf8_lossy(&o.stdout);
    assert_eq!(
        cikti.trim_end().lines().last().unwrap(),
        "{\"bulgular\":[{\"tur\":\"hata\",\"satir\":1,\"sutun\":5,\"dosya\":null,\"mesaj\":\"Kapanmayan '('\"}]}"
    );
    // JSON modunda insan için ayrıca hata metni basılmaz
    assert!(
        !String::from_utf8_lossy(&o.stderr).contains("Hata:"),
        "{}",
        metin(&o)
    );

    let o = turk(&["denetle", "--json", "c.turk"], d.path());
    let son = String::from_utf8_lossy(&o.stdout)
        .trim_end()
        .lines()
        .last()
        .unwrap()
        .to_string();
    assert!(
        son.contains("\"satir\":1") && son.contains("Tanımsız değişken 'y'"),
        "{son}"
    );
}

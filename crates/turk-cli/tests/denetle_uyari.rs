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

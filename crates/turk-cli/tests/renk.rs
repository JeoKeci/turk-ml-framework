//! Çıktı terminale gitmiyorsa renk kodu yazılmaz; betiğin kendi çıktısı değişmez.

use std::fs;
use std::process::Command;

#[test]
fn yonlendirilen_ciktida_renk_kodu_yok() {
    let d = tempfile::tempdir().unwrap();
    fs::write(d.path().join("iyi.turk"), "yazdir(\"a\x1b[31mb\")\n").unwrap();
    fs::write(d.path().join("hatali.turk"), "yogunn(1)\n").unwrap();
    let calistir = |args: &[&str]| {
        let o = Command::new(env!("CARGO_BIN_EXE_turk"))
            .args(args)
            .current_dir(d.path())
            .output()
            .unwrap();
        String::from_utf8([o.stdout, o.stderr].concat()).unwrap()
    };

    for args in [["denetle", "iyi.turk"], ["calistir", "hatali.turk"]] {
        let m = calistir(&args);
        assert!(m.contains('✓') || m.contains('✗'), "{m}");
        assert!(!m.contains('\x1b'), "{m:?}");
    }
    let m = calistir(&["calistir", "--sessiz", "iyi.turk"]);
    assert!(m.contains("a\x1b[31mb"), "{m:?}");
    assert_eq!(m.matches('\x1b').count(), 1, "{m:?}");
}

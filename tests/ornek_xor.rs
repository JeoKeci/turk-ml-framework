//! Yeni kullanıcının ilk çalıştırdığı XOR örnekleri gerçekten öğrenmeli.
//!
//! Aynı tohum f32 ve f64 derlemelerinde farklı ağırlıklar üretir; bu test CI'da
//! ikisinde de çalışır.

use turk::betik::{calistir, BetikOlay};
use turk::dil::TurkDil;

/// Betiğin eğittiği modelin XOR tablosundaki dört çıktısı.
fn xor_ciktilari(kaynak: &str) -> Vec<f64> {
    let kaynak = format!(
        "{kaynak}\nxor_sonuc = tahmin([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])\nyazdir(xor_sonuc)\n"
    );
    let mut cikti = String::new();
    calistir(&mut TurkDil::new(), &kaynak, false, &mut |olay| {
        if let BetikOlay::Yazdir(m) = olay {
            cikti = m.to_string();
        }
    })
    .unwrap_or_else(|e| panic!("betik çalışmadı: {e}"));
    cikti
        .lines()
        .map(|s| {
            let deger = s.rsplit('→').next().unwrap().trim();
            deger.trim_matches(['[', ']']).parse().unwrap()
        })
        .collect()
}

// Tek test: `tohum(...)` süreç genelindeki üreteci ayarlar, betikler sırayla çalışmalı.
#[test]
fn xor_ornekleri_ogrenir() {
    let ilk = include_str!("../examples/xor.turk");
    let ders = include_str!("../examples/egitim/01_ilk_model.turk");
    assert!(ilk.contains("tohum(42)"));

    let mut betikler = vec![("01_ilk_model.turk".to_string(), ders.to_string())];
    // Örnek tek bir şanslı tohuma dayanmamalı
    for t in [42, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
        let k = ilk.replace("tohum(42)", &format!("tohum({t})"));
        betikler.push((format!("xor.turk, tohum {t}"), k));
    }
    for (ad, kaynak) in betikler {
        let c = xor_ciktilari(&kaynak);
        assert_eq!(c.len(), 4, "{ad}: {c:?}");
        let dogru = c[0] < 0.1 && c[1] > 0.9 && c[2] > 0.9 && c[3] < 0.1;
        assert!(dogru, "{ad}: XOR öğrenilmedi: {c:?}");
    }
}

//! TÜRK yorumlayıcısı için performans ölçümleri: sözdizimi, anlamsal denetim ve çalıştırma.
//!
//! Çalıştırma: `cargo bench --bench betik_benchmarks`
use criterion::{black_box, criterion_group, criterion_main, Criterion};
use turk::betik;
use turk::dil::TurkDil;

/// Özyinelemeli işlev çağrıları (çağrı yükü, kapsam yönetimi).
const FIB: &str = r#"
işlev fib(n) {
    eğer n < 2 { döndür n }
    döndür fib(n - 1) + fib(n - 2)
}
sonuc = fib(18)
"#;

/// Sıkı döngü: değişken okuma/yazma ve aritmetik.
const DONGU: &str = r#"
toplam = 0
her i için aralik(20000) {
    eğer i % 3 == 0 {
        toplam = toplam + i * 2
    } değilse {
        toplam = toplam - 1
    }
}
"#;

/// Liste ve sözlük işlemleri: değerler değişmez, her ekleme yeni değer üretir.
const VERI_YAPILARI: &str = r#"
l = []
her i için aralik(2000) {
    l = l.ekle(i * i)
}
ayar = {"oran": 0.01, "epoch": 20}
t = 0
her i için aralik(2000) {
    t = t + l[i] % 7 + ayar.epoch
}
"#;

/// Metin işlemleri.
const METIN: &str = r#"
s = ""
her i için aralik(500) {
    s = s + metin(i) + ","
}
parcalar = s.bol(",")
n = 0
her p için parcalar {
    eğer p.icerir("7") { n = n + 1 }
}
"#;

/// Yapı ve yöntem çağrıları.
const YAPI: &str = r#"
yapı Nokta {
    x: Sayı
    y: Sayı = 0
    işlev uzaklik2() -> Sayı {
        döndür bu.x * bu.x + bu.y * bu.y
    }
}
t = 0
her i için aralik(3000) {
    p = Nokta(i, i + 1)
    t = t + p.uzaklik2()
}
"#;

fn uzun_kaynak() -> String {
    // Sözdizimi ve denetim ölçümleri için bütün iş yüklerini birkaç kez art arda koy.
    let mut s = String::new();
    for _ in 0..10 {
        for k in [DONGU, VERI_YAPILARI, METIN] {
            s.push_str(k);
            s.push('\n');
        }
    }
    s.push_str(FIB);
    s.push_str(YAPI);
    s
}

fn calistir(kaynak: &str) {
    let mut dil = TurkDil::new();
    betik::calistir(&mut dil, kaynak, false, &mut |_| {}).expect("betik çalışmalı");
}

fn bench_calistirma(c: &mut Criterion) {
    let mut g = c.benchmark_group("betik_calistir");
    g.sample_size(20);
    for (ad, kaynak) in [
        ("fib18", FIB),
        ("dongu_20k", DONGU),
        ("liste_sozluk_2k", VERI_YAPILARI),
        ("metin_500", METIN),
        ("yapi_3k", YAPI),
    ] {
        g.bench_function(ad, |b| b.iter(|| calistir(black_box(kaynak))));
    }
    g.finish();
}

fn bench_on_isleme(c: &mut Criterion) {
    let kaynak = uzun_kaynak();
    c.bench_function("betik_sozdizimi", |b| {
        b.iter(|| betik::sozdizimi_denetle(black_box(&kaynak)).unwrap())
    });
    c.bench_function("betik_anlamsal_denetim", |b| {
        b.iter(|| betik::anlamsal_denetle(black_box(&kaynak), None).unwrap())
    });
}

criterion_group!(benches, bench_calistirma, bench_on_isleme);
criterion_main!(benches);

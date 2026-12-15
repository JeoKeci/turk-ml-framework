//! Cihazlar arası eşdeğerlik: aynı tohumla `cpu`, `paralel` ve (varsa) `gpu`
//! cihazında eğitilen modeller aynı sonucu vermeli.
//!
//! - `paralel` matris çarpımı CPU ile **bit bit aynı** sonuç verir; eğitim de
//!   bit bit aynı olmalı.
//! - `gpu` modülü yalnızca GPU'lu derlemede (`--features gpu` ya da `cuda`)
//!   derlenir ve bir GPU ister. GPU f32 hesapladığı ve toplama sırası farklı
//!   olduğu için sonuçlar toleransla karşılaştırılır. Hız testi `#[ignore]`:
//!   `cargo test --features gpu --test cihaz_esdegerligi -- --include-ignored`
//! - CI gerçek GPU yerine yazılımsal Vulkan (Mesa lavapipe) kullanır:
//!   `TURK_YAZILIM_GPU=1` ile doğruluk testleri her PR'da koşar.

use ndarray::Array2;
use rand::{Rng, SeedableRng};
use turk::cnn::{Conv2D, Flatten};
use turk::dikkat::OzDikkat;
use turk::initializers::Zeros;
use turk::rastgele::tohum_ayarla;
use turk::*;

fn veri(n: usize, d: usize, c: usize, tohum: u64) -> (Array2<Float>, Array2<Float>) {
    let mut g = rand::rngs::StdRng::seed_from_u64(tohum);
    let x = Array2::from_shape_fn((n, d), |_| g.gen_range(-1.0..1.0));
    let y = Array2::from_shape_fn((n, c), |_| g.gen_range(0.0..1.0));
    (x, y)
}

fn yogun(i: usize, o: usize, a: Activation) -> Dense {
    Dense::new(
        i,
        o,
        a,
        Box::new(GlorotUniform::new()),
        Box::new(Zeros::new()),
        true,
    )
    .unwrap()
}

/// Aynı tohumla model kurar, `cihaz` üzerinde eğitir; (kayıplar, ağırlıklar).
fn egit(
    kur: fn() -> Sequential,
    cihaz: Cihaz,
    x: &Array2<Float>,
    y: &Array2<Float>,
) -> (Vec<Float>, Vec<Array2<Float>>) {
    // Tohum süreç geneli: aynı anda koşan testler birbirinin tohumunu bozmasın
    static KILIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _kilit = KILIT.lock().unwrap_or_else(|e| e.into_inner());
    tohum_ayarla(Some(7));
    let mut m = kur();
    m.set_cihaz(cihaz);
    let h = m.fit(&x.view(), &y.view(), 4, 32, None).unwrap();
    tohum_ayarla(None);
    let w = m
        .layers
        .iter()
        .filter_map(|l| l.get_weights().ok())
        .collect();
    (h.train_losses.clone(), w)
}

fn mlp() -> Sequential {
    let mut m = Sequential::new();
    m.add(yogun(64, 128, Activation::Relu));
    m.add(Dropout::new(0.1));
    m.add(yogun(128, 64, Activation::Gelu));
    m.add(yogun(64, 4, Activation::Sigmoid));
    m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
    m
}

fn cnn() -> Sequential {
    let mut m = Sequential::new();
    m.add(Conv2D::new(12, 12, 2, 8, 3, Activation::Relu).unwrap());
    m.add(Flatten::new(10 * 10 * 8));
    m.add(yogun(800, 4, Activation::Sigmoid));
    // CNN GPU'da bütünüyle f32 eğitilir (Adam adımı dahil). ε = 1e-8 ile
    // gradyanı sıfıra çok yakın ağırlıkların adımı m/√v'nin işaretine bağlı
    // kalır ve f32 / f64 farkı ±lr'lik adımlara dönüşür: en büyük ağırlık
    // farkı 1.05e-3 ölçüldü. ε = 1e-3 ile aynı karşılaştırma 8.7e-7 verdi
    // (bkz. tests/gpu_egitim.rs, AdamW).
    m.compile(Adam::new(0.01, 0.9, 0.999, 1e-3));
    m
}

fn dikkat() -> Sequential {
    let mut m = Sequential::new();
    m.add(OzDikkat::new(16, 32, 8, false).unwrap());
    m.add(yogun(32, 4, Activation::Sigmoid));
    m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
    m
}

type Kurucu = (&'static str, fn() -> Sequential, usize);
const MODELLER: [Kurucu; 3] = [
    ("mlp", mlp, 64),
    ("cnn", cnn, 12 * 12 * 2),
    ("dikkat", dikkat, 16 * 8),
];

#[test]
#[cfg(feature = "parallel")]
fn paralel_egitim_cpu_ile_bit_bit_ayni() {
    for (ad, kur, d) in MODELLER {
        let (x, y) = veri(256, d, 4, 1);
        let (k_cpu, w_cpu) = egit(kur, Cihaz::Cpu, &x, &y);
        let (k_par, w_par) = egit(kur, Cihaz::Paralel, &x, &y);
        assert_eq!(k_cpu, k_par, "{ad}: kayıp eğrisi farklı");
        assert_eq!(w_cpu, w_par, "{ad}: ağırlıklar farklı");
        assert!(k_cpu.last() < k_cpu.first(), "{ad}: öğrenmedi {k_cpu:?}");
    }
}

#[test]
fn katman_tek_basina_cpu_kullanir() {
    // Sequential dışında etkin cihaz cpu'dur
    assert_eq!(turk::hesap::etkin_cihaz(), Cihaz::Cpu);
    let mut m = mlp();
    m.set_cihaz(Cihaz::Paralel);
    let (x, _) = veri(8, 64, 4, 2);
    m.predict(&x.view()).unwrap();
    assert_eq!(turk::hesap::etkin_cihaz(), Cihaz::Cpu);
}

#[test]
fn gpu_yoksa_model_gpu_ile_calismaz() {
    if Cihaz::gpu_secilebilir() {
        return; // GPU'lu makinede aşağıdaki GPU testleri koşar
    }
    let mut m = mlp();
    m.set_cihaz(Cihaz::Gpu);
    let (x, y) = veri(8, 64, 4, 3);
    let e = m.fit(&x.view(), &y.view(), 1, 4, None).unwrap_err();
    assert!(e.to_string().contains("GPU"), "{e}");
    assert!(m.predict(&x.view()).is_err());
}

#[cfg(any(feature = "cuda", feature = "gpu"))]
mod gpu {
    use super::*;

    fn gpu_var() {
        assert!(
            Cihaz::gpu_secilebilir(),
            "GPU bulunamadı: {:?} (yazılımsal Vulkan ile denemek için TURK_YAZILIM_GPU=1)",
            turk::hesap::gpu_durumu()
        );
        eprintln!("GPU: {:?}", turk::hesap::gpu_durumu());
    }

    /// GPU f32 hesaplar: matris çarpımında göreli hata ~√k · 6e-8.
    const CARPIM_TOL: Float = 1e-4;

    fn yakin(a: &Array2<Float>, b: &Array2<Float>, tol: Float, ad: &str) {
        assert_eq!(a.dim(), b.dim(), "{ad}");
        let olcek = b.iter().fold(1.0 as Float, |m, v| m.max(v.abs()));
        let fark = a
            .iter()
            .zip(b.iter())
            .fold(0.0 as Float, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            fark <= tol * olcek,
            "{ad}: en büyük fark {fark}, ölçek {olcek}"
        );
    }

    #[test]
    fn gpu_matris_carpimi_cpu_ile_ayni() {
        gpu_var();
        let sekiller = [
            (1, 1, 1),
            (3, 5, 7),
            (63, 65, 64),
            (128, 784, 256),
            (257, 63, 129),
            (512, 512, 512),
            (0, 4, 3),
        ];
        for (m, k, n) in sekiller {
            let (a, _) = veri(m, k, 1, 1);
            let (b, _) = veri(k, n, 1, 2);
            let g = turk::hesap::gpu_carp(&a.view(), &b.view()).unwrap();
            yakin(&g, &a.dot(&b), CARPIM_TOL, &format!("{m}x{k}x{n}"));
            // Devrik görünümler (geri yayılımdaki gibi)
            let (at, _) = veri(k, m, 1, 3);
            let g = turk::hesap::gpu_carp(&at.t(), &b.view()).unwrap();
            yakin(
                &g,
                &at.t().dot(&b),
                CARPIM_TOL,
                &format!("devrik {m}x{k}x{n}"),
            );
        }
    }

    #[test]
    fn gpu_egitim_cpu_ile_ayni_sonuc() {
        gpu_var();
        // Küçük çarpımlar da GPU'da yapılsın: eğitim gerçekten GPU'dan geçer
        turk::hesap::gpu_esigini_ayarla(0);
        for (ad, kur, d) in MODELLER {
            let (x, y) = veri(256, d, 4, 1);
            let (k_cpu, w_cpu) = egit(kur, Cihaz::Cpu, &x, &y);
            let (k_gpu, w_gpu) = egit(kur, Cihaz::Gpu, &x, &y);
            eprintln!("{ad}: cpu {k_cpu:?}\n{ad}: gpu {k_gpu:?}");
            for (a, b) in k_gpu.iter().zip(&k_cpu) {
                assert!(
                    (a - b).abs() <= 1e-4 * b.abs(),
                    "{ad}: {k_gpu:?} vs {k_cpu:?}"
                );
            }
            for (a, b) in w_gpu.iter().zip(&w_cpu) {
                yakin(a, b, 1e-3, ad);
            }
            assert!(
                k_gpu.last() < k_gpu.first(),
                "{ad}: GPU'da öğrenmedi {k_gpu:?}"
            );
        }
    }

    #[test]
    fn gpu_zaman_damgalari_tutarli() {
        gpu_var();
        if !turk::hesap::gpu_zaman_damgasi_var() {
            eprintln!("bu GPU zaman damgası desteklemiyor; döküm beklenmiyor");
            return;
        }
        let (a, _) = veri(256, 256, 1, 4);
        let (b, _) = veri(256, 256, 1, 5);
        turk::hesap::gpu_carp(&a.view(), &b.view()).unwrap();
        // Diğer GPU testleri aynı anda çalışabilir; döküm herhangi bir
        // çarpıma ait olabilir, ama her zaman tutarlı olmalı.
        let [kopya, cekirdek, sonuc] =
            turk::hesap::son_gpu_zamani().expect("zaman damgası destekleniyor ama döküm yok");
        for (ad, s) in [("kopya", kopya), ("çekirdek", cekirdek), ("sonuç", sonuc)] {
            assert!(s.is_finite() && s >= 0.0, "{ad} süresi geçersiz: {s}");
        }
        assert!(cekirdek > 0.0, "çekirdek süresi sıfır");
    }

    #[test]
    #[ignore = "gerçek GPU gerekir (yazılımsal sürücüde anlamsız)"]
    fn gpu_buyuk_carpimda_cpudan_hizli() {
        gpu_var();
        let satirlar = turk::hesap::cihaz_olcumu(2048, 5).unwrap();
        eprintln!("{}", turk::hesap::olcum_metni(2048, &satirlar));
        let cpu = satirlar.iter().find(|s| s.cihaz == Cihaz::Cpu).unwrap();
        let gpu = satirlar.iter().find(|s| s.cihaz == Cihaz::Gpu).unwrap();
        assert!(gpu.sure < cpu.sure, "GPU CPU'dan yavaş: {gpu:?} vs {cpu:?}");
    }
}

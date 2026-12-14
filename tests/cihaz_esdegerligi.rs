//! Cihazlar arası eşdeğerlik: aynı tohumla `cpu`, `paralel` ve (varsa) `gpu`
//! cihazında eğitilen modeller aynı sonucu vermeli.
//!
//! - `paralel` matris çarpımı CPU ile **bit bit aynı** sonuç verir; eğitim de
//!   bit bit aynı olmalı.
//! - `gpu` testleri gerçek bir NVIDIA GPU ister ve varsayılan olarak
//!   çalışmaz: `cargo test --features cuda --test cihaz_esdegerligi -- --ignored`.
//!   GPU'da toplama sırası farklı olduğu için sonuç toleransla karşılaştırılır.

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
    m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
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

#[cfg(feature = "cuda")]
mod gpu {
    use super::*;

    const GPU_GEREKIR: &str = "gerçek NVIDIA GPU gerekir";

    fn gpu_var() {
        assert!(
            Cihaz::gpu_secilebilir(),
            "GPU bulunamadı: {:?}",
            turk::hesap::gpu_durumu()
        );
    }

    fn yakin(a: &Array2<Float>, b: &Array2<Float>, tol: Float, ad: &str) {
        assert_eq!(a.dim(), b.dim(), "{ad}");
        let olcek = b.iter().fold(1.0 as Float, |m, v| m.max(v.abs()));
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() <= tol * olcek, "{ad}: {x} != {y}");
        }
    }

    fn tol() -> Float {
        if std::mem::size_of::<Float>() == 4 {
            1e-4
        } else {
            1e-10
        }
    }

    #[test]
    #[ignore = "gerçek NVIDIA GPU gerekir"]
    fn gpu_matris_carpimi_cpu_ile_ayni() {
        gpu_var();
        let _ = GPU_GEREKIR;
        let sekiller = [
            (1, 1, 1),
            (3, 5, 7),
            (128, 784, 256),
            (257, 63, 129),
            (1024, 1024, 1024),
            (0, 4, 3),
        ];
        for (m, k, n) in sekiller {
            let (a, _) = veri(m, k, 1, 1);
            let (b, _) = veri(k, n, 1, 2);
            let g = turk::hesap::gpu_carp(&a.view(), &b.view()).unwrap();
            yakin(&g, &a.dot(&b), tol(), &format!("{m}x{k}x{n}"));
            // Devrik görünümler (geri yayılımdaki gibi)
            let (at, _) = veri(k, m, 1, 3);
            let g = turk::hesap::gpu_carp(&at.t(), &b.view()).unwrap();
            yakin(&g, &at.t().dot(&b), tol(), &format!("devrik {m}x{k}x{n}"));
        }
    }

    #[test]
    #[ignore = "gerçek NVIDIA GPU gerekir"]
    fn gpu_egitim_cpu_ile_ayni_sonuc() {
        gpu_var();
        for (ad, kur, d) in MODELLER {
            let (x, y) = veri(256, d, 4, 1);
            let (k_cpu, w_cpu) = egit(kur, Cihaz::Cpu, &x, &y);
            let (k_gpu, w_gpu) = egit(kur, Cihaz::Gpu, &x, &y);
            for (a, b) in k_gpu.iter().zip(&k_cpu) {
                assert!(
                    (a - b).abs() <= 1e3 * tol() * (1.0 + b.abs()),
                    "{ad}: {k_gpu:?} vs {k_cpu:?}"
                );
            }
            for (a, b) in w_gpu.iter().zip(&w_cpu) {
                yakin(a, b, 1e3 * tol(), ad);
            }
        }
    }

    #[test]
    #[ignore = "gerçek NVIDIA GPU gerekir"]
    fn gpu_buyuk_carpimda_cpudan_hizli() {
        gpu_var();
        let satirlar = turk::hesap::cihaz_olcumu(2048, 5).unwrap();
        eprintln!("{}", turk::hesap::olcum_metni(2048, &satirlar));
        let cpu = satirlar.iter().find(|s| s.cihaz == Cihaz::Cpu).unwrap();
        let gpu = satirlar.iter().find(|s| s.cihaz == Cihaz::Gpu).unwrap();
        assert!(gpu.sure < cpu.sure, "GPU CPU'dan yavaş: {gpu:?} vs {cpu:?}");
    }
}

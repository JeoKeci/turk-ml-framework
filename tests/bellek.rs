//! Bellek sızıntısı testleri: uzun eğitimde ve büyük (akışlı) veri
//! kümesinde sürecin bellek kullanımı (RSS) büyümeye devam etmemeli.
//! Bu dosya tek test içerir; aynı süreçte koşan başka testler ölçümü
//! bozmasın diye ayrı bir test ikilisidir.
#![cfg(target_os = "linux")]

use ndarray::Array2;
use rand::{Rng, SeedableRng};
use turk::initializers::Zeros;
use turk::utils::bellek_kullanimi;
use turk::*;

fn batch(tohum: u64, n: usize) -> (Array2<Float>, Array2<Float>) {
    let mut g = rand::rngs::StdRng::seed_from_u64(tohum);
    let x = Array2::from_shape_fn((n, 32), |_| g.gen_range(-1.0..1.0));
    let y = Array2::from_shape_fn((n, 4), |_| g.gen_range(0.0..1.0));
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

#[test]
fn uzun_akisli_egitimde_bellek_sabit_kalir() {
    let mut m = Sequential::new();
    m.add(yogun(32, 64, Activation::Relu));
    m.add(Dropout::new(0.2));
    m.add(yogun(64, 4, Activation::Sigmoid));
    m.compile_boxed(Box::new(Adam::new(0.001, 0.9, 0.999, 1e-8)));
    m.set_gradyan_kirpma(Some(1.0)).unwrap();

    // Her epoch 100 batch × 64 satır, bellekte tutulmadan üretilir;
    // 20 epoch = 2000 batch, 128 000 satır.
    let epoch_egit = |m: &mut Sequential, epochs: usize| {
        m.fit_streaming_with_checkpoint(
            || Ok((0..100u64).map(|i| Ok(batch(i, 64)))),
            epochs,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    };

    // Isınma: ayırıcı ve optimizer durumu ilk epoch'larda oturur
    epoch_egit(&mut m, 3);
    let once = bellek_kullanimi().expect("Linux'ta RSS okunabilmeli");
    epoch_egit(&mut m, 20);
    let sonra = bellek_kullanimi().unwrap();

    let artis = sonra.saturating_sub(once);
    eprintln!(
        "RSS: ısınma sonrası {:.1} MiB, 20 epoch sonra {:.1} MiB (artış {:.2} MiB)",
        once as f64 / 1048576.0,
        sonra as f64 / 1048576.0,
        artis as f64 / 1048576.0
    );
    // Batch başına sızıntı 1 KiB bile olsa 2000 batch'te ~2 MiB eder.
    assert!(
        artis < 2 * 1024 * 1024,
        "bellek {:.2} MiB arttı: olası sızıntı",
        artis as f64 / 1048576.0
    );
}

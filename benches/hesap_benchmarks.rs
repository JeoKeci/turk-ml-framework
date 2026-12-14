//! Aşama 2 hesaplama ölçümleri: matris çarpımı, Dense/Conv katmanları ve
//! uçtan uca eğitim, `cpu` ve `paralel` cihazlarında (CUDA derlemesinde `gpu`).
//!
//! Çalıştırma: `cargo bench --bench hesap_benchmarks`
//! (yalnızca bir grup: `cargo bench --bench hesap_benchmarks -- matmul`)
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use rand::{Rng, SeedableRng};
use turk::aktivasyon::Activation;
use turk::cnn::{Conv1D, Conv2D};
use turk::initializers::{GlorotUniform, Zeros};
use turk::layer::{Dense, Layer};
use turk::{Adam, Cihaz, Float, Sequential};

fn rastgele(r: usize, c: usize, tohum: u64) -> Array2<Float> {
    let mut g = rand::rngs::StdRng::seed_from_u64(tohum);
    Array2::from_shape_fn((r, c), |_| g.gen_range(-1.0..1.0))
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

fn cihazlar() -> Vec<Cihaz> {
    let mut v = vec![Cihaz::Cpu, Cihaz::Paralel];
    if Cihaz::gpu_secilebilir() {
        v.push(Cihaz::Gpu);
    }
    v
}

fn bench_matmul(c: &mut Criterion) {
    for n in [256usize, 1024] {
        let mut g = c.benchmark_group(format!("matmul_{n}"));
        let a = rastgele(n, n, 1);
        let b = rastgele(n, n, 2);
        for cihaz in cihazlar() {
            g.bench_function(cihaz.kisa(), |bn| {
                bn.iter(|| {
                    let r = match cihaz {
                        Cihaz::Gpu => turk::hesap::gpu_carp(&a.view(), &b.view()),
                        c => turk::hesap::carp_cihazda(c, &a.view(), &b.view()),
                    };
                    black_box(r.unwrap())
                })
            });
        }
        g.finish();
    }
}

fn bench_dense(c: &mut Criterion) {
    let mut g = c.benchmark_group("dense_ileri_geri_128x784x256");
    let x = rastgele(128, 784, 1);
    let dy = rastgele(128, 256, 2);
    let mut d = yogun(784, 256, Activation::Relu);
    g.bench_function("cpu", |b| {
        b.iter(|| {
            let y = d.forward(&x.view()).unwrap();
            let gr = d.backward(&x.view(), &dy.view()).unwrap();
            black_box((y, gr));
        })
    });
    g.finish();
}

fn bench_conv(c: &mut Criterion) {
    let mut g = c.benchmark_group("conv");
    let x = rastgele(32, 28 * 28, 3);
    let mut conv = Conv2D::new(28, 28, 1, 16, 3, Activation::Relu).unwrap();
    let dy = rastgele(32, 26 * 26 * 16, 4);
    g.bench_function("conv2d_ileri_geri_32x28x28x1_16k3", |b| {
        b.iter(|| {
            let y = conv.forward(&x.view()).unwrap();
            let gr = conv.backward(&x.view(), &dy.view()).unwrap();
            black_box((y, gr));
        })
    });
    let x1 = rastgele(32, 100 * 8, 5);
    let mut c1 = Conv1D::new(8, 32, 5, 1, 100, Activation::Relu).unwrap();
    let dy1 = rastgele(32, 96 * 32, 6);
    g.bench_function("conv1d_ileri_geri_32x100x8_32k5", |b| {
        b.iter(|| {
            let y = c1.forward(&x1.view()).unwrap();
            let gr = c1.backward(&x1.view(), &dy1.view()).unwrap();
            black_box((y, gr));
        })
    });
    g.finish();
}

fn mlp(cihaz: Cihaz) -> Sequential {
    let mut m = Sequential::new();
    m.add(yogun(784, 512, Activation::Relu));
    m.add(yogun(512, 256, Activation::Relu));
    m.add(yogun(256, 10, Activation::Sigmoid));
    m.compile(Adam::new(0.001, 0.9, 0.999, 1e-8));
    m.set_cihaz(cihaz);
    m
}

fn bench_egitim(c: &mut Criterion) {
    let mut g = c.benchmark_group("mlp_egitim_1epoch_2048x784");
    g.sample_size(10);
    let x = rastgele(2048, 784, 7);
    let y = rastgele(2048, 10, 8).mapv(|v| (v + 1.0) / 2.0);
    for cihaz in cihazlar() {
        let mut m = mlp(cihaz);
        g.bench_with_input(BenchmarkId::from_parameter(cihaz.kisa()), &cihaz, |b, _| {
            b.iter(|| {
                let h = m.fit(&x.view(), &y.view(), 1, 128, None).unwrap();
                black_box(h);
            })
        });
    }
    g.finish();
}

criterion_group!(benches, bench_matmul, bench_dense, bench_conv, bench_egitim);
criterion_main!(benches);

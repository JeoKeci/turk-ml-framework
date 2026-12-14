//! Sayısal gradyan kontrolü: her katmanın ve kayıp fonksiyonunun analitik
//! gradyanı merkezi farkla hesaplanan türevle karşılaştırılır.
//! (Huber işareti ve softmax + seyrek çapraz entropi hataları böyle bulundu.)
#![cfg(not(feature = "f32"))]

use ndarray::{arr2, Array2};
use rand::{Rng, SeedableRng};
use turk::initializers::Zeros;
use turk::*;

const EPS: Float = 1e-5;
const TOL: Float = 1e-4;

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

fn yakin(ad: &str, analitik: Float, sayisal: Float) {
    let olcek = analitik.abs().max(sayisal.abs()).max(1e-3);
    assert!(
        (analitik - sayisal).abs() / olcek < TOL,
        "{ad}: analitik {analitik} ≠ sayısal {sayisal}"
    );
}

/// Kayıp = Σ çıktı ⊙ r; dx, dW ve db sayısal türevle karşılaştırılır.
/// Ağırlıklar `update(±EPS, lr=1)` ile oynatılır (SGD adımı w -= lr·g).
fn katman_kontrol(ad: &str, mut k: Box<dyn Layer>, giris: usize, batch: usize) {
    k.set_training(true);
    let x = rastgele(batch, giris, 11);
    let cikti = k.forward(&x.view()).unwrap();
    let r = rastgele(cikti.nrows(), cikti.ncols(), 12);
    let (gx, gw, gb) = k.backward(&x.view(), &r.view()).unwrap();
    let f = |k: &mut Box<dyn Layer>, x: &Array2<Float>| (k.forward(&x.view()).unwrap() * &r).sum();

    for i in 0..12 {
        let idx = (i % batch, (i * 7) % giris);
        let mut xp = x.clone();
        xp[idx] += EPS;
        let a = f(&mut k.clone_box(), &xp);
        xp[idx] -= 2.0 * EPS;
        let b = f(&mut k.clone_box(), &xp);
        yakin(&format!("{ad} dx{idx:?}"), gx[idx], (a - b) / (2.0 * EPS));
    }

    let w = k.get_weights().unwrap();
    let bias = k.get_biases().unwrap();
    let oynat = |dw: Array2<Float>, db: Array2<Float>| {
        let mut kk = k.clone_box();
        kk.update(&dw.view(), &db.view(), 1.0).unwrap();
        f(&mut kk, &x)
    };
    for i in 0..w.len().min(12) {
        let idx = ((i * 5) % w.nrows(), (i * 3) % w.ncols());
        let mut d = Array2::zeros(w.dim());
        d[idx] = -EPS;
        let a = oynat(d.clone(), Array2::zeros(bias.dim()));
        d[idx] = EPS;
        let b = oynat(d, Array2::zeros(bias.dim()));
        yakin(&format!("{ad} dW{idx:?}"), gw[idx], (a - b) / (2.0 * EPS));
    }
    for j in 0..bias.len().min(6) {
        let mut d = Array2::zeros(bias.dim());
        d[[0, j]] = -EPS;
        let a = oynat(Array2::zeros(w.dim()), d.clone());
        d[[0, j]] = EPS;
        let b = oynat(Array2::zeros(w.dim()), d);
        yakin(&format!("{ad} db[{j}]"), gb[[0, j]], (a - b) / (2.0 * EPS));
    }
}

#[test]
fn katman_gradyanlari() {
    for (ad, a) in [
        ("tanh", Activation::Tanh),
        ("sigmoid", Activation::Sigmoid),
        ("softmax", Activation::Softmax),
        ("linear", Activation::Linear),
        ("elu", Activation::Elu(1.0)),
        ("swish", Activation::Swish),
        ("selu", Activation::Selu),
        ("leakyrelu", Activation::LeakyRelu(0.1)),
        ("gelu", Activation::Gelu),
        ("mish", Activation::Mish),
    ] {
        katman_kontrol(&format!("Dense {ad}"), Box::new(yogun(5, 4, a)), 5, 3);
    }
    katman_kontrol(
        "Conv2D",
        Box::new(Conv2D::new(5, 5, 2, 3, 3, Activation::Tanh).unwrap()),
        50,
        2,
    );
    katman_kontrol(
        "MaxPool2D",
        Box::new(MaxPool2D::new(4, 4, 2, 2).unwrap()),
        32,
        2,
    );
    katman_kontrol(
        "Conv1D",
        Box::new(Conv1D::new(2, 3, 3, 1, 6, Activation::Tanh).unwrap()),
        12,
        2,
    );
    katman_kontrol(
        "Conv1D adım 2",
        Box::new(Conv1D::new(2, 3, 3, 2, 7, Activation::Tanh).unwrap()),
        14,
        2,
    );
    katman_kontrol(
        "Conv2D softmax",
        Box::new(Conv2D::new(4, 4, 1, 2, 3, Activation::Softmax).unwrap()),
        16,
        2,
    );
    katman_kontrol(
        "Conv1D softmax",
        Box::new(Conv1D::new(2, 3, 3, 1, 5, Activation::Softmax).unwrap()),
        10,
        2,
    );
    katman_kontrol("BatchNorm", Box::new(BatchNormalization::new(4)), 4, 5);
    katman_kontrol("PReLU", Box::new(PReLU::alfa_ile(6, 0.3).unwrap()), 6, 4);
}

/// Dense + kayıp: dL/dW sayısal türevle karşılaştırılır.
fn kayip_kontrol(ad: &str, akt: Activation, kayip: &str, y: Array2<Float>) {
    let kayip = loss::create_loss(kayip).unwrap();
    let k = yogun(4, y.ncols().max(3), akt);
    let k = if y.ncols() == 1 && kayip.name() != "sparse_categorical_crossentropy" {
        yogun(4, 1, akt)
    } else {
        k
    };
    let x = rastgele(y.nrows(), 4, 21);
    let mut kk = k.clone();
    let p = kk.forward(&x.view()).unwrap();
    let g = kayip.gradient(&y.view(), &p.view()).unwrap();
    let (_, gw, _) = k.backward(&x.view(), &g.view()).unwrap();
    let l = |dw: Array2<Float>| {
        let mut m = k.clone();
        m.update(&dw.view(), &Array2::zeros((1, gw.ncols())).view(), 1.0)
            .unwrap();
        kayip
            .loss(&y.view(), &m.forward(&x.view()).unwrap().view())
            .unwrap()
    };
    for i in 0..gw.nrows() {
        for j in 0..gw.ncols() {
            let mut d = Array2::zeros(gw.dim());
            d[[i, j]] = -EPS;
            let a = l(d.clone());
            d[[i, j]] = EPS;
            let b = l(d);
            yakin(
                &format!("{ad} dW[{i},{j}]"),
                gw[[i, j]],
                (a - b) / (2.0 * EPS),
            );
        }
    }
}

#[test]
fn kayip_gradyanlari() {
    let onehot = arr2(&[
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ]);
    let seyrek = arr2(&[[0.0], [1.0], [2.0], [1.0]]);
    let coklu = arr2(&[
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ]);
    let tek = arr2(&[[1.0], [0.0], [0.5], [-0.3]]);
    kayip_kontrol(
        "softmax + capraz",
        Activation::Softmax,
        "capraz_entropi",
        onehot.clone(),
    );
    kayip_kontrol(
        "softmax + seyrek",
        Activation::Softmax,
        "seyrek_capraz_entropi",
        seyrek,
    );
    kayip_kontrol("softmax + mse", Activation::Softmax, "mse", onehot.clone());
    kayip_kontrol("softmax + huber", Activation::Softmax, "huber", onehot);
    kayip_kontrol(
        "sigmoid + ikili",
        Activation::Sigmoid,
        "ikili_capraz_entropi",
        coklu.clone(),
    );
    kayip_kontrol("sigmoid + mse", Activation::Sigmoid, "mse", coklu.clone());
    kayip_kontrol("linear + mae", Activation::Linear, "mae", coklu.clone());
    kayip_kontrol(
        "linear + huber (çok sütun)",
        Activation::Linear,
        "huber",
        coklu.mapv(|v| v * 3.0),
    );
    kayip_kontrol(
        "linear + huber (tek sütun)",
        Activation::Linear,
        "huber",
        tek,
    );
    let dagilim = arr2(&[
        [0.2, 0.3, 0.5],
        [0.0, 1.0, 0.0],
        [0.6, 0.1, 0.3],
        [0.1, 0.1, 0.8],
    ]);
    kayip_kontrol("softmax + kl", Activation::Softmax, "kl", dagilim);
    kayip_kontrol("linear + hinge", Activation::Linear, "hinge", coklu.clone());
    kayip_kontrol("sigmoid + odak", Activation::Sigmoid, "odak", coklu);
}

/// Embedding: token indeksleri türevlenemez, girdi gradyanı açıkça sıfırdır;
/// tablo gradyanı sayısal türevle karşılaştırılır (tekrarlanan token dahil).
#[test]
fn embedding_gradyani() {
    let mut k = Embedding::new(6, 3, 4).unwrap();
    let x = arr2(&[[0.0, 2.0, 2.0, 5.0], [1.0, 0.0, 4.0, 2.0]]);
    let cikti = k.forward(&x.view()).unwrap();
    let r = rastgele(cikti.nrows(), cikti.ncols(), 21);
    let (gx, gw, _) = k.backward(&x.view(), &r.view()).unwrap();
    assert!(gx.iter().all(|&v| v == 0.0), "indeks gradyanı sıfır olmalı");

    let f = |kk: &mut Embedding| (kk.forward(&x.view()).unwrap() * &r).sum();
    for satir in 0..6 {
        for sutun in 0..3 {
            let oynat = |d: Float| {
                let mut kk = k.clone();
                let mut dw = Array2::zeros((6, 3));
                dw[[satir, sutun]] = d;
                kk.update(&dw.view(), &Array2::zeros((0, 0)).view(), 1.0)
                    .unwrap();
                f(&mut kk)
            };
            let sayisal = (oynat(-EPS) - oynat(EPS)) / (2.0 * EPS);
            yakin(
                &format!("Embedding dW[{satir},{sutun}]"),
                gw[[satir, sutun]],
                sayisal,
            );
        }
    }
    // Hiç görülmeyen token (3) gradyan almaz
    assert!(gw.row(3).iter().all(|&v| v == 0.0));
}

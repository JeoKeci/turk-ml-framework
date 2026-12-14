//! Gerçek eğitim testleri: her optimizer, kayıp ve aktivasyon küçük ama
//! gerçek bir problemi (XOR) çözebilmeli. Matematiksel doğrulama testleri
//! formülü, bu testler uçtan uca eğitimi doğrular.

use ndarray::{arr2, Array2};
use turk::initializers::Zeros;
use turk::*;

fn xor() -> (Array2<Float>, Array2<Float>) {
    (
        arr2(&[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        arr2(&[[0.0], [1.0], [1.0], [0.0]]),
    )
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

/// XOR'u verilen optimizer, gizli aktivasyon ve kayıpla eğitir; dört
/// örneğin hepsi doğru sınıflanmalı.
fn xor_cozer(ad: &str, opt: Box<dyn Optimizer>, gizli: Activation, kayip: Box<dyn Loss>) {
    rastgele::tohum_ayarla(Some(3));
    let mut m = Sequential::new();
    m.add(yogun(2, 8, gizli));
    m.add(yogun(8, 1, Activation::Sigmoid));
    m.compile_with_loss(opt, kayip);
    let (x, y) = xor();
    m.fit(&x.view(), &y.view(), 1500, 4, None).unwrap();
    rastgele::tohum_ayarla(None);
    let t = m.predict(&x.view()).unwrap();
    for i in 0..4 {
        let tahmin = if t[[i, 0]] > 0.5 { 1.0 } else { 0.0 };
        assert_eq!(tahmin, y[[i, 0]], "{ad}: XOR {i} yanlış, çıktı {:?}", t.column(0));
    }
}

#[test]
fn butun_optimizerlar_xor_cozer() {
    let optimizerlar: Vec<(&str, Box<dyn Optimizer>)> = vec![
        ("sgd momentum", Box::new(SGD::new(0.5, Some(0.9), false))),
        ("nesterov", Box::new(SGD::new(0.5, Some(0.9), true))),
        ("adam", Box::new(Adam::new(0.05, 0.9, 0.999, 1e-8))),
        ("adamw", Box::new(AdamW::new(0.05, 0.9, 0.999, 1e-8, 0.001))),
        ("rmsprop", Box::new(RMSProp::new(0.01, 0.9, 1e-8))),
        ("nadam", Box::new(Nadam::new(0.05, 0.9, 0.999, 1e-8))),
        ("adagrad", Box::new(AdaGrad::new(0.3, 1e-10))),
    ];
    for (ad, opt) in optimizerlar {
        xor_cozer(
            ad,
            opt,
            Activation::Tanh,
            Box::new(loss::BinaryCrossentropy),
        );
    }
}

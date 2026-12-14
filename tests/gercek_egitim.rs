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
        assert_eq!(
            tahmin,
            y[[i, 0]],
            "{ad}: XOR {i} yanlış, çıktı {:?}",
            t.column(0)
        );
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

#[test]
fn odak_kaybi_xor_cozer() {
    xor_cozer(
        "odak",
        Box::new(Adam::new(0.05, 0.9, 0.999, 1e-8)),
        Activation::Tanh,
        Box::new(loss::FocalLoss::default()),
    );
}

/// Hinge: ±1 etiketli XOR, doğrusal çıkış; işaret doğru sınıfı vermeli.
#[test]
fn hinge_xor_cozer() {
    rastgele::tohum_ayarla(Some(3));
    let mut m = Sequential::new();
    m.add(yogun(2, 8, Activation::Tanh));
    m.add(yogun(8, 1, Activation::Linear));
    m.compile_with_loss(
        Box::new(Adam::new(0.05, 0.9, 0.999, 1e-8)),
        Box::new(loss::Hinge),
    );
    let (x, y) = xor();
    let y = y.mapv(|v| 2.0 * v - 1.0);
    m.fit(&x.view(), &y.view(), 800, 4, None).unwrap();
    rastgele::tohum_ayarla(None);
    let t = m.predict(&x.view()).unwrap();
    for i in 0..4 {
        assert_eq!(t[[i, 0]].signum(), y[[i, 0]], "hinge: {:?}", t.column(0));
    }
}

/// KL: yumuşak etiketli 3 sınıflı problem; softmax çıkışı hedef dağılıma yaklaşmalı.
#[test]
fn kl_yumusak_etiketleri_ogrenir() {
    rastgele::tohum_ayarla(Some(5));
    let x = arr2(&[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]);
    let y = arr2(&[[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]]);
    let mut m = Sequential::new();
    m.add(yogun(2, 8, Activation::Tanh));
    m.add(yogun(8, 3, Activation::Softmax));
    m.compile_with_loss(
        Box::new(Adam::new(0.05, 0.9, 0.999, 1e-8)),
        Box::new(loss::KLDivergence),
    );
    let gecmis = m.fit(&x.view(), &y.view(), 600, 3, None).unwrap();
    rastgele::tohum_ayarla(None);
    let son = gecmis.last_train_loss().unwrap();
    assert!(son < 1e-3, "KL kaybı düşmeli: {son}");
    let t = m.predict(&x.view()).unwrap();
    assert!((t - &y).iter().all(|d| d.abs() < 0.03));
}

/// PReLU katmanı: XOR çözülür, α öğrenilir ve kaydet/yükle ile korunur.
#[test]
fn prelu_xor_cozer_ve_kaydedilir() {
    rastgele::tohum_ayarla(Some(3));
    let mut m = Sequential::new();
    m.add(yogun(2, 8, Activation::Linear));
    m.add(PReLU::new(8).unwrap());
    m.add(yogun(8, 1, Activation::Sigmoid));
    m.compile_with_loss(
        Box::new(Adam::new(0.05, 0.9, 0.999, 1e-8)),
        Box::new(loss::BinaryCrossentropy),
    );
    let (x, y) = xor();
    m.fit(&x.view(), &y.view(), 1500, 4, None).unwrap();
    rastgele::tohum_ayarla(None);
    let alfa = m.layers[1].weights_as_vec();
    assert!(
        alfa.iter().any(|&a| (a - 0.25).abs() > 1e-3),
        "α öğrenilmeli: {alfa:?}"
    );
    let t = m.predict(&x.view()).unwrap();
    for i in 0..4 {
        assert_eq!(
            (t[[i, 0]] > 0.5) as i32 as Float,
            y[[i, 0]],
            "{:?}",
            t.column(0)
        );
    }
    let mut geri = Sequential::new();
    geri.load_from_json_str(&m.to_json_string().unwrap())
        .unwrap();
    assert_eq!(geri.layers[1].weights_as_vec(), alfa);
    assert_eq!(geri.predict(&x.view()).unwrap(), t);
}

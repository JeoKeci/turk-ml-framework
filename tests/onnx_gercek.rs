//! Standart protobuf ONNX dışa aktarma (#58).
//!
//! Her senaryo: model kur → `.onnx` yaz → TÜRK ile geri oku → tahminler aynı
//! (ONNX ağırlıkları float32 olduğundan küçük tolerans). `ONNX_DOGRULAMA_DIZIN`
//! ortam değişkeni verilirse dosyalar girdi ve TÜRK'ün beklenen çıktısıyla
//! birlikte oraya yazılır; `scripts/onnx_dogrula.py` onları ONNX denetleyicisi
//! ve ONNX Runtime ile doğrular (CI'daki `onnx` işi).

use ndarray::Array2;
use turk::initializers::Zeros;
use turk::layer::{BatchNormalization, Dropout, PReLU};
use turk::*;

fn yogun(g: usize, c: usize, a: Activation) -> Dense {
    Dense::new(
        g,
        c,
        a,
        Box::new(GlorotUniform::new()),
        Box::new(Zeros::new()),
        true,
    )
    .unwrap()
}

fn girdi(n: usize, d: usize) -> Array2<Float> {
    Array2::from_shape_fn((n, d), |(i, j)| {
        ((i * 7 + j * 3) % 11) as Float * 0.37 - 1.8
    })
}

fn senaryolar() -> Vec<(&'static str, Sequential)> {
    rastgele::tohum_ayarla(Some(3));
    let mut v = Vec::new();

    let aktivasyonlar = [
        ("relu", Activation::Relu),
        ("sigmoid", Activation::Sigmoid),
        ("tanh", Activation::Tanh),
        ("softmax", Activation::Softmax),
        ("leaky_relu", Activation::LeakyRelu(0.05)),
        ("elu", Activation::Elu(0.7)),
        ("selu", Activation::Selu),
        ("swish", Activation::Swish),
        ("mish", Activation::Mish),
        ("gelu", Activation::Gelu),
    ];
    for (ad, a) in aktivasyonlar {
        let mut m = Sequential::new();
        m.add(yogun(4, 6, a));
        m.add(yogun(6, 3, Activation::Linear));
        v.push((ad, m));
    }

    // BatchNorm (eğitilmiş hareketli istatistiklerle) + Dropout + PReLU
    let mut m = Sequential::new();
    m.add(yogun(4, 5, Activation::Linear));
    m.add(BatchNormalization::new(5));
    m.add(PReLU::alfa_ile(5, 0.2).unwrap());
    m.add(Dropout::new(0.3));
    m.add(yogun(5, 2, Activation::Sigmoid));
    m.compile_boxed(Box::new(Adam::new(0.05, 0.9, 0.999, 1e-8)));
    let x = girdi(16, 4);
    let y = Array2::from_shape_fn((16, 2), |(i, k)| ((i + k) % 2) as Float);
    for _ in 0..5 {
        m.train_epoch_from_batches(std::iter::once(Ok((x.clone(), y.clone()))), None)
            .unwrap();
    }
    v.push(("bn_prelu_dropout", m));

    // Uçlarda Dropout: girdi/çıktı boyutu komşu katmandan gelmeli
    let mut m = Sequential::new();
    m.add(Dropout::new(0.2));
    m.add(yogun(4, 3, Activation::Tanh));
    m.add(Dropout::new(0.2));
    v.push(("uclarda_dropout", m));
    rastgele::tohum_ayarla(None);
    v
}

fn tahmin(m: &mut Sequential, x: &Array2<Float>) -> Array2<Float> {
    if !m.is_compiled() {
        m.compile_boxed(Box::new(SGD::new(0.1, None, false)));
    }
    m.set_training_mode(false);
    m.predict(&x.view()).unwrap()
}

#[test]
fn onnx_protobuf_gidis_donus_ve_dogrulama_dosyalari() {
    let dizin = tempfile::tempdir().unwrap();
    let dogrulama = std::env::var("ONNX_DOGRULAMA_DIZIN").ok();
    for (ad, mut m) in senaryolar() {
        let x = girdi(
            5,
            if ad == "uclarda_dropout" {
                4
            } else {
                m.layers[0].input_size()
            },
        );
        let beklenen = tahmin(&mut m, &x);

        let yol = dizin.path().join(format!("{ad}.onnx"));
        let yol = yol.to_str().unwrap();
        export_onnx(&m, yol).unwrap();
        let baytlar = std::fs::read(yol).unwrap();
        assert_ne!(baytlar.first(), Some(&b'{'), "{ad}: protobuf değil");

        let mut geri = import_onnx(yol).unwrap();
        assert_eq!(geri.layers.len(), m.layers.len(), "{ad}");
        let bulunan = tahmin(&mut geri, &x);
        for (a, b) in beklenen.iter().zip(bulunan.iter()) {
            assert!((a - b).abs() <= 1e-5 + 1e-5 * a.abs(), "{ad}: {a} != {b}");
        }

        if let Some(d) = &dogrulama {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(format!("{d}/{ad}.onnx"), &baytlar).unwrap();
            let json = serde_json::json!({
                "girdi": x.outer_iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
                "beklenen": beklenen.outer_iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
            });
            std::fs::write(format!("{d}/{ad}.json"), json.to_string()).unwrap();
        }
    }
}

#[test]
fn standart_karsiligi_olmayan_katman_acik_hata_verir() {
    let mut dil = TurkDil::new();
    for s in [
        "model_olustur()",
        "katman_ekle(gommeli(kelime=20, boyut=4, sekans=6))",
        "katman_ekle(yogun(24, 1, sigmoid))",
    ] {
        dil.calistir(s).unwrap();
    }
    let dizin = tempfile::tempdir().unwrap();
    let m = dil.model.as_ref().unwrap();
    let e = export_onnx(m, dizin.path().join("m.onnx").to_str().unwrap())
        .unwrap_err()
        .to_string();
    assert!(e.contains("Embedding") && e.contains(".onnx.json"), "{e}");
    // JSON biçimi bütün katmanları yazmaya devam eder.
    let json_yol = dizin.path().join("m.onnx.json");
    export_onnx(m, json_yol.to_str().unwrap()).unwrap();
    assert_eq!(
        import_onnx(json_yol.to_str().unwrap())
            .unwrap()
            .layers
            .len(),
        2
    );
}

#[test]
fn turk_disi_onnx_acik_hata_verir() {
    let dizin = tempfile::tempdir().unwrap();
    let yol = dizin.path().join("yabanci.onnx");
    // Yalnız ir_version alanı olan geçerli ama TÜRK bilgisi taşımayan model.
    std::fs::write(&yol, [0x08, 0x08]).unwrap();
    let e = import_onnx(yol.to_str().unwrap()).unwrap_err().to_string();
    assert!(e.contains("TÜRK"), "{e}");
    std::fs::write(&yol, [0x3a, 0x7f, 0x01]).unwrap();
    assert!(import_onnx(yol.to_str().unwrap()).is_err());
}

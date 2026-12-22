//! Eğitime devam ettirme doğrulaması: N + N adım kesintisiz eğitim ile
//! "N adım → kaydet → yeni modele yükle → N adım" aynı ağırlıkları vermelidir.
//! Bu ancak optimizer durumu (momentler, hız, adım sayaçları) ve bütün
//! ayarları (momentum, beta, weight decay) checkpoint'te saklanırsa tutar.

use ndarray::Array2;
use rand::{Rng, SeedableRng};
use turk::initializers::Zeros;
use turk::*;

fn rastgele(r: usize, c: usize, tohum: u64) -> Array2<Float> {
    let mut g = rand::rngs::StdRng::seed_from_u64(tohum);
    Array2::from_shape_fn((r, c), |_| g.gen_range(-1.0..1.0))
}

/// Sabit sıralı batch'ler: karıştırma yok, iki yol aynı veriyi aynı sırayla görür.
fn batchler() -> Vec<(Array2<Float>, Array2<Float>)> {
    (0..4)
        .map(|i| (rastgele(8, 3, 100 + i), rastgele(8, 2, 200 + i)))
        .collect()
}

fn model(optimizer: Box<dyn Optimizer>) -> Sequential {
    rastgele::tohum_ayarla(Some(7));
    let mut m = Sequential::new();
    m.add(
        Dense::new(
            3,
            5,
            Activation::Tanh,
            Box::new(GlorotUniform::new()),
            Box::new(Zeros::new()),
            true,
        )
        .unwrap(),
    );
    m.add(
        Dense::new(
            5,
            2,
            Activation::Linear,
            Box::new(GlorotUniform::new()),
            Box::new(Zeros::new()),
            true,
        )
        .unwrap(),
    );
    m.compile_boxed(optimizer);
    rastgele::tohum_ayarla(None);
    m
}

fn epoch(m: &mut Sequential, adet: usize) {
    for _ in 0..adet {
        let b = batchler().into_iter().map(Ok);
        m.train_epoch_from_batches(b, None).unwrap();
    }
}

fn agirliklar(m: &Sequential) -> Vec<Float> {
    m.layers
        .iter()
        .flat_map(|k| {
            let mut v = k.weights_as_vec();
            v.extend(k.biases_as_vec());
            v
        })
        .collect()
}

fn optimizerler() -> Vec<(&'static str, Box<dyn Optimizer>)> {
    vec![
        ("sgd", Box::new(SGD::new(0.05, None, false))),
        ("sgd momentum", Box::new(SGD::new(0.05, Some(0.9), false))),
        ("sgd nesterov", Box::new(SGD::new(0.05, Some(0.9), true))),
        ("adam", Box::new(Adam::new(0.01, 0.8, 0.99, 1e-7))),
        ("adamw", Box::new(AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.1))),
        ("rmsprop", Box::new(RMSProp::new(0.01, 0.8, 1e-8))),
        ("nadam", Box::new(Nadam::new(0.01, 0.8, 0.99, 1e-7))),
        ("adagrad", Box::new(AdaGrad::new(0.05, 1e-9))),
    ]
}

#[derive(Clone, Copy, Debug)]
enum Bicim {
    Json,
    Ikili,
}

fn kaydet_yukle(m: &Sequential, bicim: Bicim) -> Sequential {
    let mut yeni = Sequential::new();
    match bicim {
        Bicim::Json => yeni
            .load_from_json_str(&m.to_json_string().unwrap())
            .unwrap(),
        Bicim::Ikili => yeni
            .load_from_ikili_bytes(&m.to_ikili_bytes().unwrap())
            .unwrap(),
    }
    yeni
}

#[test]
fn devam_kesintisiz_egitimle_ayni_sonucu_verir() {
    for bicim in [Bicim::Json, Bicim::Ikili] {
        for (ad, opt) in optimizerler() {
            let baslangic = model(opt);

            let mut kesintisiz = baslangic.clone();
            epoch(&mut kesintisiz, 6);

            let mut ilk_yari = baslangic.clone();
            epoch(&mut ilk_yari, 3);
            let mut devam = kaydet_yukle(&ilk_yari, bicim);
            assert_eq!(
                devam.optimizer.as_ref().unwrap().kayit(),
                ilk_yari.optimizer.as_ref().unwrap().kayit(),
                "{ad} ({bicim:?}): optimizer kaydı yüklemeden sonra aynı olmalı"
            );
            epoch(&mut devam, 3);

            let (a, b) = (agirliklar(&kesintisiz), agirliklar(&devam));
            assert_eq!(a, b, "{ad} ({bicim:?}): devam ettirilen eğitim saptı");
        }
    }
}

/// Testin işe yaradığının kanıtı: optimizer durumu atılırsa (eski davranış)
/// durumlu optimizer'larda sonuç farklıdır.
#[test]
fn durum_atilirsa_sonuc_sapar() {
    for (ad, opt) in optimizerler() {
        if ad == "sgd" {
            continue; // durumsuz: zaten aynı kalır
        }
        let baslangic = model(opt);
        let mut kesintisiz = baslangic.clone();
        epoch(&mut kesintisiz, 6);

        let mut ilk_yari = baslangic.clone();
        epoch(&mut ilk_yari, 3);
        let mut json: serde_json::Value =
            serde_json::from_str(&ilk_yari.to_json_string().unwrap()).unwrap();
        json.as_object_mut().unwrap().remove("optimizer_durumu");
        let mut eski = Sequential::new();
        eski.load_from_json_str(&json.to_string()).unwrap();
        epoch(&mut eski, 3);

        let fark = agirliklar(&kesintisiz)
            .iter()
            .zip(agirliklar(&eski))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, Float::max);
        assert!(
            fark > 1e-4,
            "{ad}: durumsuz devam farkı {fark} beklenenden küçük"
        );
    }
}

/// Eski (optimizer_durumu alanı olmayan) dosyalar hâlâ yüklenir; ayarlar
/// artık `optimizer_params` içinde de yazıldığı için korunur ve momentumlu
/// SGD Nesterov'a dönüşmez.
#[test]
fn eski_dosya_ayarlari_korur() {
    let mut m = model(Box::new(SGD::new(0.05, Some(0.9), false)));
    epoch(&mut m, 1);
    let mut json: serde_json::Value = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
    json.as_object_mut().unwrap().remove("optimizer_durumu");
    let mut y = Sequential::new();
    y.load_from_json_str(&json.to_string()).unwrap();
    let k = y.optimizer.as_ref().unwrap().kayit().unwrap();
    assert_eq!(k.momentum, Some(0.9));
    assert!(!k.nesterov, "momentumlu SGD Nesterov'a dönmemeli");
    assert!(
        k.katmanlar.is_empty(),
        "eski dosyada durum yok, sıfırdan başlar"
    );

    let mut m = model(Box::new(AdamW::new(0.01, 0.8, 0.95, 1e-6, 0.3)));
    epoch(&mut m, 1);
    let mut json: serde_json::Value = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
    json.as_object_mut().unwrap().remove("optimizer_durumu");
    let mut y = Sequential::new();
    y.load_from_json_str(&json.to_string()).unwrap();
    let k = y.optimizer.as_ref().unwrap().kayit().unwrap();
    assert_eq!(
        (k.beta1, k.beta2, k.epsilon, k.weight_decay),
        (Some(0.8), Some(0.95), Some(1e-6), Some(0.3))
    );

    // RMSProp'un rho değeri eski alanda (beta1) da yazılır
    let mut m = model(Box::new(RMSProp::new(0.01, 0.7, 1e-6)));
    epoch(&mut m, 1);
    let mut json: serde_json::Value = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
    json.as_object_mut().unwrap().remove("optimizer_durumu");
    let mut y = Sequential::new();
    y.load_from_json_str(&json.to_string()).unwrap();
    let k = y.optimizer.as_ref().unwrap().kayit().unwrap();
    assert_eq!((k.decay, k.epsilon), (Some(0.7), Some(1e-6)));
}

/// Bozuk optimizer durumu sessizce kabul edilmez, panik de olmaz.
#[test]
fn bozuk_durum_anlasilir_hata_verir() {
    let mut m = model(Box::new(Adam::new(0.01, 0.9, 0.999, 1e-8)));
    epoch(&mut m, 1);
    let mut json: serde_json::Value = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
    json["optimizer_durumu"]["katmanlar"][0]["t"] = serde_json::json!(-1);
    let mut y = Sequential::new();
    let hata = y.load_from_json_str(&json.to_string()).unwrap_err();
    assert!(
        hata.to_string().contains("Optimizer durumu bozuk"),
        "beklenmeyen hata: {hata}"
    );
}

/// En iyi checkpoint'e geri dönüş, eğitimde kullanılan optimizer ayarlarını
/// varsayılanlara sıfırlamamalı ve o andaki durumu geri getirmeli.
#[test]
fn en_iyi_checkpoint_optimizer_ayarlarini_korur() {
    let dizin = tempfile::tempdir().unwrap();
    let yol = dizin.path().join("en_iyi.json");
    let yol = yol.to_str().unwrap();

    let mut m = model(Box::new(AdamW::new(0.01, 0.8, 0.95, 1e-6, 0.3)));
    let x = rastgele(16, 3, 1);
    let y = rastgele(16, 2, 2);
    let (xv, yv) = (rastgele(8, 3, 3), rastgele(8, 2, 4));
    m.fit_with_checkpoint(
        &x.view(),
        &y.view(),
        5,
        4,
        Some((&xv.view(), &yv.view())),
        None,
        Some(yol),
        None,
    )
    .unwrap();

    let k = m.optimizer.as_ref().unwrap().kayit().unwrap();
    assert_eq!(k.tur, "adamw");
    assert_eq!(
        (k.beta1, k.beta2, k.epsilon, k.weight_decay),
        (Some(0.8), Some(0.95), Some(1e-6), Some(0.3))
    );
    assert!(
        !k.katmanlar.is_empty() && k.katmanlar.iter().all(|d| d.t > 0),
        "en iyi epoch'taki Adam momentleri geri gelmeli"
    );
}
/// JSON kaydı eğitilmiş ağırlıkları bit bit korur. (serde_json'un varsayılan
/// ayrıştırıcısı bazı f64 değerlerde son basamağı kaydırıyordu; Cargo.toml'da
/// `float_roundtrip` özelliği bunu düzeltir.)
#[test]
fn json_kaydi_agirliklari_bit_bit_korur() {
    let mut a = model(Box::new(SGD::new(0.05, None, false)));
    epoch(&mut a, 3);
    let b = kaydet_yukle(&a, Bicim::Json);
    assert_eq!(agirliklar(&a), agirliklar(&b));
}

fn akisla_egit(m: &mut Sequential, epochs: usize) {
    m.fit_streaming_with_checkpoint(
        || Ok(batchler().into_iter().map(Ok)),
        epochs,
        None,
        None,
        None,
        None,
    )
    .unwrap();
}

/// Öğrenme oranı planı ve gradyan kırpma ile de devam, kesintisiz eğitimle
/// bit bit aynıdır: plan kaldığı epoch'tan sürer.
#[test]
fn plan_ve_kirpma_ile_devam() {
    for bicim in [Bicim::Json, Bicim::Ikili] {
        let mut baslangic = model(Box::new(AdamW::new(0.05, 0.9, 0.999, 1e-8, 0.01)));
        // Planın süresi ilk uygulandığında sabitlenir; parça parça eğitimde
        // bütün süre baştan verilir.
        let mut plan = OgrenmePlani::yeni(2, Azalma::Kosinus { min_carpan: 0.1 }).unwrap();
        plan.toplam = Some(8);
        baslangic
            .set_gradyan_kirpma(Some(0.5))
            .unwrap()
            .set_ogrenme_plani(Some(plan));

        let mut kesintisiz = baslangic.clone();
        akisla_egit(&mut kesintisiz, 8);

        let mut ilk = baslangic.clone();
        akisla_egit(&mut ilk, 3);
        let mut devam = kaydet_yukle(&ilk, bicim);
        assert_eq!(devam.egitim, ilk.egitim, "{bicim:?}: eğitim durumu");
        devam.set_gradyan_kirpma(Some(0.5)).unwrap();
        akisla_egit(&mut devam, 5);

        assert_eq!(devam.egitim.tamamlanan_epoch, 8);
        assert_eq!(agirliklar(&kesintisiz), agirliklar(&devam), "{bicim:?}");
        // Son epoch'un oranı plandan gelir: 0.05 · çarpan(7)
        let plan = devam.egitim.plan.unwrap();
        let beklenen = 0.05 * plan.carpan(7);
        let oo = devam.optimizer.as_ref().unwrap().learning_rate();
        assert!((oo - beklenen).abs() < 1e-12, "{oo} ≠ {beklenen}");
    }
}

/// Kırpma bütün gradyanları birlikte ölçekler: SGD(lr=1) adımının toplam
/// normu tam olarak eşik kadar olur.
#[test]
fn gradyan_kirpma_global_normu_sinirlar() {
    let mut m = model(Box::new(SGD::new(1.0, None, false)));
    m.set_gradyan_kirpma(Some(1e-3)).unwrap();
    let once = agirliklar(&m);
    let (x, y) = &batchler()[0];
    m.train_epoch_from_batches(std::iter::once(Ok((x.clone(), y.clone()))), None)
        .unwrap();
    let norm_once = m.son_gradyan_normu.unwrap();
    assert!(norm_once > 1e-3, "test anlamlı olsun: {norm_once}");
    let adim: Float = once
        .iter()
        .zip(agirliklar(&m))
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<Float>()
        .sqrt();
    // Adım, 1 dolayındaki ağırlıkların farkından bulunur: hata payı duyarlığın yuvarlamasıdır
    let pay = (10.0 * Float::EPSILON).max(1e-9);
    assert!((adim - 1e-3).abs() < pay, "adım normu {adim}");

    assert!(m.set_gradyan_kirpma(Some(0.0)).is_err());
    assert!(m.set_gradyan_kirpma(Some(Float::NAN)).is_err());
}

/// Ağırlık sayısı tutmayan dosya rastgele ağırlıkla sessizce açılmaz.
#[test]
fn bozuk_agirlik_dosyasi_hata_verir() {
    let m = model(Box::new(SGD::new(0.05, None, false)));
    let mut json: serde_json::Value = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
    json["layers"][0]["weights"].as_array_mut().unwrap().pop();
    let mut y = Sequential::new();
    let hata = y.load_from_json_str(&json.to_string()).unwrap_err();
    assert!(hata.to_string().contains("bozuk"), "{hata}");
}

/// Checkpoint yazılamazsa (burada yol bir klasör), eğitim sonunda diskte o
/// yolda duran şey yüklenmemeli; eğitilen model korunur ve hata verilmez.
#[test]
fn yazilamayan_checkpoint_egitilen_modeli_degistirmez() {
    let dizin = tempfile::tempdir().unwrap();
    let yol = dizin.path().join("klasor");
    std::fs::create_dir(&yol).unwrap();
    let yol = yol.to_str().unwrap();

    let mut m = model(Box::new(AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0)));
    let x = rastgele(16, 3, 1);
    let y = rastgele(16, 2, 2);
    let (xv, yv) = (rastgele(8, 3, 3), rastgele(8, 2, 4));
    let sonuc = m.fit_with_checkpoint(
        &x.view(),
        &y.view(),
        3,
        4,
        Some((&xv.view(), &yv.view())),
        None,
        Some(yol),
        None,
    );
    assert!(
        sonuc.is_ok(),
        "checkpoint hatası eğitimi bozmamalı: {sonuc:?}"
    );
    assert!(std::path::Path::new(yol).is_dir());
}

/// Kayıt var olan dosyanın yerine geçer ve geride geçici dosya bırakmaz.
#[test]
fn model_kaydi_atomik_ve_gecici_dosya_birakmaz() {
    let dizin = tempfile::tempdir().unwrap();
    let yol = dizin.path().join("model.json");
    std::fs::write(&yol, "eski").unwrap();
    let yol_s = yol.to_str().unwrap();

    let m = model(Box::new(AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0)));
    m.save(yol_s).unwrap();
    m.modeli_ikili_kaydet(dizin.path().join("model.bin").to_str().unwrap())
        .unwrap();

    assert_ne!(std::fs::read_to_string(&yol).unwrap(), "eski");
    let mut yuklenen = turk::Sequential::new();
    yuklenen.load(yol_s).unwrap();
    let adlar: Vec<String> = std::fs::read_dir(dizin.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(adlar.len(), 2, "geçici dosya kalmamalı: {adlar:?}");
}

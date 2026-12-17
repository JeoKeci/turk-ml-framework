//! İkili model biçimi uyumluluğu (#51).
//!
//! `tests/veri/eski_ikili/*.bin` dosyaları `bincode` 1.3.3 ile, TÜRK'ün
//! 0.7.x'e kadar yazdığı biçimde üretildi; yanlarındaki `.json` aynı modelin
//! JSON kaydıdır. `bincode` bağımlılığı kaldırıldıktan sonra da bu dosyalar
//! aynı ağırlıklarla okunmalıdır. `sema_*` dosyaları eski şema sürümleridir
//! (`egitim` / `optimizer_durumu` / `kayip` alanları olmadan).
#![cfg(not(feature = "f32"))]

use ndarray::Array2;
use turk::*;

const DIZIN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/veri/eski_ikili");

fn json_model(ad: &str) -> Sequential {
    let mut m = Sequential::new();
    let metin = std::fs::read_to_string(format!("{DIZIN}/{ad}.json")).unwrap();
    m.load_from_json_str(&metin).unwrap();
    m
}

fn ikili_model(ad: &str) -> Sequential {
    let mut m = Sequential::new();
    m.modeli_ikili_yukle(&format!("{DIZIN}/{ad}.bin")).unwrap();
    m
}

fn tahmin(m: &mut Sequential, x: &Array2<Float>) -> Array2<Float> {
    m.set_training_mode(false);
    m.predict(&x.view()).unwrap()
}

fn girdi() -> Array2<Float> {
    Array2::from_shape_fn((5, 3), |(i, j)| (i as Float - 2.0) * 0.3 + j as Float * 0.1)
}

#[test]
fn eski_bincode_dosyasi_ayni_agirliklarla_okunur() {
    let x = girdi();
    let beklenen = tahmin(&mut json_model("yogun_bn_adam"), &x);
    assert_eq!(tahmin(&mut ikili_model("yogun_bn_adam"), &x), beklenen);

    let mut j = json_model("gomme_dikkat_sgd");
    let mut b = ikili_model("gomme_dikkat_sgd");
    let belirtec = Array2::from_shape_fn((2, 6), |(i, k)| ((i * 7 + k * 3) % 20) as Float);
    assert_eq!(tahmin(&mut b, &belirtec), tahmin(&mut j, &belirtec));
    assert_eq!(b.loss_name(), "binary_crossentropy");
}

#[test]
fn eski_sema_surumleri_okunur() {
    let x = girdi();
    let beklenen = tahmin(&mut json_model("yogun_bn_adam"), &x);
    for ad in ["sema_v3", "sema_v2", "sema_eski"] {
        let mut m = ikili_model(ad);
        assert_eq!(tahmin(&mut m, &x), beklenen, "{ad}");
        assert_eq!(m.loss_name(), "mse", "{ad}");
    }
}

#[test]
fn eski_dosyadan_egitime_devam_jsonla_ayni() {
    // Optimizer durumu (Adam momentleri) da eski ikili dosyadan aynen gelir.
    let x = girdi();
    let y = Array2::from_shape_fn((5, 2), |(i, k)| ((i + k) % 2) as Float);
    let mut j = json_model("yogun_bn_adam");
    let mut b = ikili_model("yogun_bn_adam");
    for m in [&mut j, &mut b] {
        // Dropout maskesi iki yolda da aynı olsun.
        rastgele::tohum_ayarla(Some(5));
        m.train_epoch_from_batches(std::iter::once(Ok((x.clone(), y.clone()))), None)
            .unwrap();
    }
    rastgele::tohum_ayarla(None);
    assert_eq!(tahmin(&mut b, &x), tahmin(&mut j, &x));
}

#[test]
fn yeni_kayit_imzali_ve_geri_okunur() {
    let m = ikili_model("yogun_bn_adam");
    let dir = tempfile::tempdir().unwrap();
    let yol = dir.path().join("yeni.bin");
    let yol = yol.to_str().unwrap();
    m.modeli_ikili_kaydet(yol).unwrap();
    let baytlar = std::fs::read(yol).unwrap();
    assert!(baytlar.starts_with(b"TURKIKL\0"));
    assert_eq!(&baytlar[8..12], &1u32.to_le_bytes());

    let x = girdi();
    let mut geri = Sequential::new();
    geri.modeli_ikili_yukle(yol).unwrap();
    assert_eq!(
        tahmin(&mut geri, &x),
        tahmin(&mut ikili_model("yogun_bn_adam"), &x)
    );
}

#[test]
fn bozuk_ve_gelecek_surum_dosyalar_acik_hata_verir() {
    let mut m = Sequential::new();
    let tam = std::fs::read(format!("{DIZIN}/yogun_bn_adam.bin")).unwrap();
    // Not: eski düzende alanlar sona eklendiği için tam yarı (959 bayt) tam
    // olarak geçerli bir şema-v2 kaydıdır; bu yüzden alan ortasından kesilir.
    assert!(m.load_from_ikili_bytes(&tam[..tam.len() / 2 - 3]).is_err());
    let yeni = ikili_model("yogun_bn_adam").to_ikili_bytes().unwrap();
    for n in [4, 10, yeni.len() / 2, yeni.len() - 1] {
        assert!(m.load_from_ikili_bytes(&yeni[..n]).is_err(), "kesik {n}");
    }

    let mut gelecek = b"TURKIKL\0".to_vec();
    gelecek.extend_from_slice(&2u32.to_le_bytes());
    gelecek.extend_from_slice(&tam);
    let e = m.load_from_ikili_bytes(&gelecek).unwrap_err().to_string();
    assert!(e.contains("sürümü 2"), "{e}");
}

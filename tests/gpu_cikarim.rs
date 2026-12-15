//! Kalıcı GPU tensörleriyle çıkarım (0.6.2): `predict` GPU'da uçtan uca
//! çalıştığında CPU ile aynı sonucu vermeli; ağırlık hangi yolla değişirse
//! değişsin bayat GPU kopyası kullanılmamalı.
//!
//! GPU ister. CI'da yazılımsal Vulkan ile koşar:
//! `TURK_YAZILIM_GPU=1 cargo test --features gpu --test gpu_cikarim`
#![cfg(feature = "gpu")]

use ndarray::Array2;
use rand::{Rng, SeedableRng};
use turk::hesap::gpu::{agirlik_yukleme_sayisi, GpuOturum, GpuTensor};
use turk::initializers::Zeros;
use turk::*;

/// Bu dosyadaki testler süreç geneli sayaç ve eşik kullanır: sırayla koşsunlar.
static KILIT: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn hazirla() -> std::sync::MutexGuard<'static, ()> {
    let kilit = KILIT.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        Cihaz::gpu_secilebilir(),
        "GPU bulunamadı: {:?} (yazılımsal Vulkan ile denemek için TURK_YAZILIM_GPU=1)",
        turk::hesap::gpu_durumu()
    );
    // Küçük modeller de GPU yolundan geçsin
    turk::hesap::gpu_esigini_ayarla(0);
    kilit
}

fn rastgele(n: usize, d: usize, olcek: Float, tohum: u64) -> Array2<Float> {
    let mut g = rand::rngs::StdRng::seed_from_u64(tohum);
    Array2::from_shape_fn((n, d), |_| g.gen_range(-olcek..olcek))
}

fn yogun(i: usize, o: usize, a: Activation) -> Dense {
    let mut d = Dense::new(
        i,
        o,
        a,
        Box::new(GlorotUniform::new()),
        Box::new(Zeros::new()),
        true,
    )
    .unwrap();
    // Sıfır olmayan bias: çekirdekteki bias toplamı da denensin
    d.biases = rastgele(1, o, 0.5, (i * 31 + o) as u64);
    d
}

/// En büyük mutlak fark, çıktının en büyük mutlak değerine göre.
fn yakin(gpu: &Array2<Float>, cpu: &Array2<Float>, tol: Float, ad: &str) {
    assert_eq!(gpu.dim(), cpu.dim(), "{ad}");
    assert!(
        gpu.iter().all(|v| v.is_finite()),
        "{ad}: GPU çıktısında NaN/sonsuz"
    );
    let olcek = cpu.iter().fold(1e-6 as Float, |m, v| m.max(v.abs()));
    let fark = gpu
        .iter()
        .zip(cpu.iter())
        .fold(0.0 as Float, |m, (x, y)| m.max((x - y).abs()));
    assert!(
        fark <= tol * olcek,
        "{ad}: en büyük fark {fark}, ölçek {olcek}"
    );
}

/// Aynı modeli CPU'da ve GPU'da tahmin ettirir; GPU yolunun gerçekten
/// kullanıldığını ağırlık yükleme sayacıyla doğrular.
fn karsilastir(m: &Sequential, x: &Array2<Float>, tol: Float, ad: &str) {
    let mut cpu = m.clone();
    cpu.set_cihaz(Cihaz::Cpu);
    let beklenen = cpu.predict(&x.view()).unwrap();

    let mut gpu = m.clone();
    gpu.set_cihaz(Cihaz::Gpu);
    let once = agirlik_yukleme_sayisi();
    let sonuc = gpu.predict(&x.view()).unwrap();
    assert!(
        agirlik_yukleme_sayisi() > once,
        "{ad}: GPU çıkarım yolu kullanılmadı"
    );
    yakin(&sonuc, &beklenen, tol, ad);
}

const AKTIVASYONLAR: [Activation; 11] = [
    Activation::Linear,
    Activation::Relu,
    Activation::LeakyRelu(0.1),
    Activation::Sigmoid,
    Activation::Tanh,
    Activation::Elu(0.7),
    Activation::Selu,
    Activation::Swish,
    Activation::Gelu,
    Activation::Mish,
    Activation::Softmax,
];

#[test]
fn gpu_cikarim_tum_aktivasyonlarda_cpu_ile_ayni() {
    let _k = hazirla();
    // 64'ün katı olmayan boyutlar: karo kenarları da denensin
    let x = rastgele(130, 37, 1.0, 1);
    for akt in AKTIVASYONLAR {
        let mut m = Sequential::new();
        m.add(yogun(37, 70, akt));
        m.add(Dropout::new(0.3));
        m.add(yogun(70, 9, Activation::Softmax));
        m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
        karsilastir(&m, &x, 1e-4, &format!("{akt:?}"));

        // Tek katman: aktivasyon çıktısı doğrudan karşılaştırılsın
        let mut m = Sequential::new();
        m.add(yogun(37, 70, akt));
        m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
        karsilastir(&m, &x, 1e-4, &format!("tek {akt:?}"));
    }
}

#[test]
fn gpu_cikarim_buyuk_degerlerde_tasmaz() {
    let _k = hazirla();
    // |z| onlarca: exp taşması NaN üretmemeli
    let x = rastgele(17, 20, 40.0, 2);
    for akt in AKTIVASYONLAR {
        let mut m = Sequential::new();
        m.add(yogun(20, 33, akt));
        m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
        karsilastir(&m, &x, 1e-4, &format!("büyük {akt:?}"));
    }
}

#[test]
fn gpu_softmax_genis_satir_ve_tek_ornek() {
    let _k = hazirla();
    // 256'dan geniş satır (her iş parçacığı birden çok sütun) ve tek satır
    for (n, d, c) in [(1, 64, 1000), (3, 16, 1), (65, 8, 300)] {
        let x = rastgele(n, d, 2.0, 3);
        let mut m = Sequential::new();
        m.add(yogun(d, c, Activation::Softmax));
        m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
        karsilastir(&m, &x, 1e-4, &format!("softmax {n}x{d}->{c}"));
    }
}

#[test]
fn agirlik_dogrudan_degisince_gpu_kopyasi_yenilenir() {
    let _k = hazirla();
    let x = rastgele(40, 12, 1.0, 4);
    let mut d = yogun(12, 5, Activation::Tanh);
    let ileri = |d: &mut Dense| {
        let mut o = GpuOturum::yeni().unwrap();
        let t = GpuTensor::yukle(&x.view()).unwrap();
        let y = d.gpu_ileri(&mut o, &t).unwrap();
        o.oku(&y).unwrap()
    };

    let ilk = ileri(&mut d);
    yakin(&ilk, &d.clone().forward(&x.view()).unwrap(), 1e-4, "ilk");

    // Değişmeyen ağırlık: yeniden yüklenmez
    let once = agirlik_yukleme_sayisi();
    ileri(&mut d);
    assert_eq!(
        agirlik_yukleme_sayisi(),
        once,
        "değişmeyen ağırlık yeniden yüklendi"
    );

    // Alan doğrudan değiştirilir (gradyan denetimi bunu yapar)
    d.weights[[3, 2]] += 0.25;
    d.biases[[0, 4]] -= 0.5;
    let sonra = ileri(&mut d);
    assert_eq!(
        agirlik_yukleme_sayisi(),
        once + 1,
        "değişen ağırlık yüklenmedi"
    );
    yakin(
        &sonra,
        &d.clone().forward(&x.view()).unwrap(),
        1e-4,
        "değişince",
    );
    assert!(
        (&sonra - &ilk).iter().any(|v| v.abs() > 1e-3),
        "bayat ağırlıkla hesaplandı"
    );
}

#[test]
fn gpu_desteklemeyen_katmanda_katman_katman_calisir() {
    let _k = hazirla();
    let x = rastgele(32, 10, 1.0, 5);
    let mut m = Sequential::new();
    m.add(yogun(10, 16, Activation::Relu));
    m.add(BatchNormalization::new(16));
    m.add(yogun(16, 3, Activation::Sigmoid));
    m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));

    let mut cpu = m.clone();
    cpu.set_cihaz(Cihaz::Cpu);
    let beklenen = cpu.predict(&x.view()).unwrap();
    let mut gpu = m.clone();
    gpu.set_cihaz(Cihaz::Gpu);
    let once = agirlik_yukleme_sayisi();
    let sonuc = gpu.predict(&x.view()).unwrap();
    assert_eq!(
        agirlik_yukleme_sayisi(),
        once,
        "desteklenmeyen katmanla kalıcı GPU yolu seçilmemeliydi"
    );
    yakin(&sonuc, &beklenen, 1e-4, "batchnorm");
}

#[test]
fn gpu_cikarim_egitim_sonrasi_ve_degerlendirmede_dogru() {
    let _k = hazirla();
    let x = rastgele(96, 8, 1.0, 6);
    let y = rastgele(96, 2, 1.0, 7).mapv(|v| v.abs());
    let mut m = Sequential::new();
    m.add(yogun(8, 24, Activation::Gelu));
    m.add(yogun(24, 2, Activation::Sigmoid));
    m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
    m.set_cihaz(Cihaz::Gpu);
    let once = m.predict(&x.view()).unwrap();
    m.fit(&x.view(), &y.view(), 3, 32, None).unwrap();
    // Eğitim ağırlıkları değiştirdi: tahmin yeni ağırlıklarla yapılmalı
    let sonra = m.predict(&x.view()).unwrap();
    let mut cpu = m.clone();
    cpu.set_cihaz(Cihaz::Cpu);
    yakin(
        &sonra,
        &cpu.predict(&x.view()).unwrap(),
        1e-4,
        "eğitim sonrası",
    );
    assert!((&sonra - &once).iter().any(|v| v.abs() > 1e-4));
    let kayip_gpu = m.evaluate(&x.view(), &y.view()).unwrap();
    let kayip_cpu = cpu.evaluate(&x.view(), &y.view()).unwrap();
    assert!(
        (kayip_gpu - kayip_cpu).abs() <= 1e-4 * kayip_cpu.abs().max(1e-6),
        "{kayip_gpu} vs {kayip_cpu}"
    );
}

#[test]
fn bos_girdi() {
    let _k = hazirla();
    let x = Array2::<Float>::zeros((0, 6));
    let mut m = Sequential::new();
    m.add(yogun(6, 4, Activation::Softmax));
    m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
    m.set_cihaz(Cihaz::Gpu);
    assert_eq!(m.predict(&x.view()).unwrap().dim(), (0, 4));
}

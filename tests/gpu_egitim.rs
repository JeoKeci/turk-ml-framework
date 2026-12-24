//! GPU'da eğitim (0.6.3): `fit` bir epoch'u bütünüyle GPU'da çalıştırdığında
//! kayıp eğrisi ve ağırlıklar CPU ile aynı olmalı (f32 hesap farkı kadar).
//! Karıştırma ve Dropout maskeleri aynı üreteçten geldiği için iki yol aynı
//! batch'leri ve aynı maskeleri görür.
//!
//! GPU ister. CI'da yazılımsal Vulkan ile koşar:
//! `TURK_YAZILIM_GPU=1 cargo test --features gpu --test gpu_egitim`
#![cfg(feature = "gpu")]

use ndarray::Array2;
use rand::{Rng, SeedableRng};
use turk::hesap::gpu::egitim::gpu_epoch_sayisi;
use turk::initializers::Zeros;
use turk::loss::{BinaryCrossentropy, CategoricalCrossEntropy, Loss};
use turk::optimizer::{AdamW, Optimizer};
use turk::rastgele::tohum_ayarla;
use turk::*;

/// Testler süreç geneli tohum, sayaç ve eşik kullanır: sırayla koşsunlar.
static KILIT: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn kilit() -> std::sync::MutexGuard<'static, ()> {
    let k = KILIT.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        Cihaz::gpu_secilebilir(),
        "GPU bulunamadı: {:?} (yazılımsal Vulkan ile denemek için TURK_YAZILIM_GPU=1)",
        turk::hesap::gpu_durumu()
    );
    turk::hesap::gpu_esigini_ayarla(0);
    k
}

fn veri(n: usize, d: usize, c: usize, tohum: u64) -> (Array2<Float>, Array2<Float>) {
    let mut g = rand::rngs::StdRng::seed_from_u64(tohum);
    let x = Array2::from_shape_fn((n, d), |_| g.gen_range(-1.0..1.0));
    let y = Array2::from_shape_fn((n, c), |_| g.gen_range(0.0..1.0));
    (x, y)
}

/// Satır başına tek sıcak hedef (kategorik çapraz entropi için).
fn tek_sicak(n: usize, c: usize, tohum: u64) -> Array2<Float> {
    let mut g = rand::rngs::StdRng::seed_from_u64(tohum);
    let mut y = Array2::zeros((n, c));
    for i in 0..n {
        y[[i, g.gen_range(0..c)]] = 1.0;
    }
    y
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

type Kurucu = Box<dyn Fn() -> Sequential>;
type OptKurucu = fn() -> Box<dyn Optimizer>;

/// Aynı tohumla kurulan modeli `cihaz` üzerinde eğitir.
fn egit(
    kur: &Kurucu,
    cihaz: Cihaz,
    x: &Array2<Float>,
    y: &Array2<Float>,
    epoch: usize,
    batch: usize,
) -> (Sequential, Vec<Float>) {
    tohum_ayarla(Some(11));
    let mut m = kur();
    m.set_cihaz(cihaz);
    let h = m.fit(&x.view(), &y.view(), epoch, batch, None).unwrap();
    tohum_ayarla(None);
    (m, h.train_losses.clone())
}

fn agirliklar(m: &Sequential) -> Vec<Array2<Float>> {
    m.layers
        .iter()
        .filter_map(|l| l.get_weights().ok())
        .filter(|w| !w.is_empty())
        .collect()
}

fn yakin(a: &Array2<Float>, b: &Array2<Float>, tol: Float, ad: &str) {
    assert_eq!(a.dim(), b.dim(), "{ad}");
    let olcek = b.iter().fold(1e-3 as Float, |m, v| m.max(v.abs()));
    let fark = a
        .iter()
        .zip(b.iter())
        .fold(0.0 as Float, |m, (x, y)| m.max((x - y).abs()));
    assert!(
        fark <= tol * olcek,
        "{ad}: en büyük fark {fark}, ölçek {olcek}"
    );
}

/// CPU ve GPU'da eğitir, kayıp eğrilerini ve ağırlıkları karşılaştırır ve
/// GPU'da her epoch'un gerçekten GPU yolundan geçtiğini doğrular.
fn karsilastir(
    ad: &str,
    kur: Kurucu,
    x: &Array2<Float>,
    y: &Array2<Float>,
    epoch: usize,
    batch: usize,
) {
    let (m_cpu, k_cpu) = egit(&kur, Cihaz::Cpu, x, y, epoch, batch);
    let once = gpu_epoch_sayisi();
    let (m_gpu, k_gpu) = egit(&kur, Cihaz::Gpu, x, y, epoch, batch);
    assert_eq!(
        gpu_epoch_sayisi() - once,
        epoch,
        "{ad}: epoch'lar GPU eğitim yolundan geçmedi"
    );
    for (a, b) in k_gpu.iter().zip(&k_cpu) {
        assert!(
            (a - b).abs() <= 1e-4 * b.abs().max(1e-6),
            "{ad}: kayıp eğrisi farklı\n gpu {k_gpu:?}\n cpu {k_cpu:?}"
        );
    }
    for (i, (a, b)) in agirliklar(&m_gpu)
        .iter()
        .zip(&agirliklar(&m_cpu))
        .enumerate()
    {
        yakin(a, b, 1e-3, &format!("{ad}: katman {i} ağırlıkları"));
    }
    assert!(k_gpu.last() < k_gpu.first(), "{ad}: öğrenmedi {k_gpu:?}");
}

fn mlp(opt: fn() -> Box<dyn Optimizer>, kayip: fn() -> Box<dyn Loss>, son: Activation) -> Kurucu {
    Box::new(move || {
        let mut m = Sequential::new();
        m.add(yogun(12, 40, Activation::Relu));
        m.add(Dropout::new(0.2));
        m.add(yogun(40, 24, Activation::Gelu));
        m.add(yogun(24, 5, son));
        m.compile_with_loss(opt(), kayip());
        m
    })
}

fn mse() -> Box<dyn Loss> {
    Box::new(MSE)
}

#[test]
fn optimizerlar_cpu_ile_ayni() {
    let _k = kilit();
    // 130 örnek, batch 32: son batch küçük
    let (x, y) = veri(130, 12, 5, 1);
    let optimizerlar: [(&str, OptKurucu); 6] = [
        ("sgd", || Box::new(SGD::new(0.1, None, false))),
        ("sgd momentum", || {
            Box::new(SGD::new(0.05, Some(0.9), false))
        }),
        ("sgd nesterov", || Box::new(SGD::new(0.05, Some(0.9), true))),
        ("sgd azalma", || {
            Box::new(SGD::new(0.1, Some(0.5), false).with_decay(0.01))
        }),
        ("adam", || Box::new(Adam::new(0.01, 0.9, 0.999, 1e-8))),
        // Adam'da gradyanı sıfıra çok yakın ağırlıkların adımı m/√v oranının
        // işaretine bağlıdır; ε = 1e-8 ile f32 ve f64 gradyanlarının en küçük
        // farkı bu ağırlıklarda ±lr'lik farklı adımlara dönüşür (AdamW'da
        // göreli 2e-3 ölçüldü). ε = 1e-3 ile aynı karşılaştırma 8e-7 verdi:
        // fark uygulamadan değil, Adam'ın bu duyarlılığından.
        ("adamw", || {
            Box::new(AdamW::new(0.01, 0.9, 0.999, 1e-3, 0.05))
        }),
    ];
    for (ad, opt) in optimizerlar {
        karsilastir(ad, mlp(opt, mse, Activation::Sigmoid), &x, &y, 4, 32);
    }
}

#[test]
fn kayiplar_ve_aktivasyonlar_cpu_ile_ayni() {
    let _k = kilit();
    let (x, y) = veri(96, 12, 5, 2);
    let adam: fn() -> Box<dyn Optimizer> = || Box::new(Adam::new(0.01, 0.9, 0.999, 1e-8));
    karsilastir(
        "ikili çapraz entropi",
        mlp(adam, || Box::new(BinaryCrossentropy), Activation::Sigmoid),
        &x,
        &y.mapv(|v| if v > 0.5 { 1.0 } else { 0.0 }),
        3,
        16,
    );
    karsilastir(
        "kategorik çapraz entropi + softmax",
        mlp(
            adam,
            || Box::new(CategoricalCrossEntropy),
            Activation::Softmax,
        ),
        &x,
        &tek_sicak(96, 5, 3),
        3,
        16,
    );
    // Satır toplamı 1 olmayan hedef: birleşik türev p·Σy − y olmalı
    karsilastir(
        "kategorik çapraz entropi + ölçekli hedef",
        mlp(
            adam,
            || Box::new(CategoricalCrossEntropy),
            Activation::Softmax,
        ),
        &x,
        &tek_sicak(96, 5, 3).mapv(|v| v * 2.5),
        3,
        16,
    );
    for akt in [
        Activation::LeakyRelu(0.1),
        Activation::Tanh,
        Activation::Elu(0.7),
        Activation::Selu,
        Activation::Swish,
        Activation::Mish,
        Activation::Linear,
    ] {
        let kur: Kurucu = Box::new(move || {
            let mut m = Sequential::new();
            m.add(yogun(12, 20, akt));
            m.add(yogun(20, 5, Activation::Linear));
            m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
            m
        });
        karsilastir(&format!("{akt:?}"), kur, &x, &y, 3, 32);
    }
}

/// Ağırlıkları verilen tek Dense katmanı, bias sıfır, SGD.
fn tek_katman(w: Array2<Float>, akt: Activation, kayip: fn() -> Box<dyn Loss>) -> Kurucu {
    Box::new(move || {
        let mut m = Sequential::new();
        m.add(yogun(w.nrows(), w.ncols(), akt));
        m.layers[0].set_weights(&w.view()).unwrap();
        m.compile_with_loss(Box::new(SGD::new(4.0, None, false)), kayip());
        m
    })
}

/// Kendinden emin yanlış tahmin: doğru sınıfın olasılığı (≈ 9e-14) kayıbın
/// 1e-7 kırpma eşiğinin çok altında. Gradyan burada kaybolmamalı ve CPU'nun
/// birleşik türeviyle (p − y) aynı kalmalı.
#[test]
fn emin_yanlis_tahminde_gradyan_kaybolmaz() {
    let _k = kilit();
    // Softmax: x = ±1, z = (±15, ∓15); hedef her örnekte öteki sınıf
    let x = Array2::from_shape_fn((8, 1), |(i, _)| if i % 2 == 0 { 1.0 } else { -1.0 });
    let y = Array2::from_shape_fn((8, 2), |(i, j)| if i % 2 == j { 0.0 } else { 1.0 });
    let kur = tek_katman(
        Array2::from_shape_vec((1, 2), vec![15.0, -15.0]).unwrap(),
        Activation::Softmax,
        || Box::new(CategoricalCrossEntropy),
    );
    karsilastir("emin yanlış softmax", kur, &x, &y, 3, 4);

    // Sigmoid: z = −30, hedef 1
    let bir = Array2::<Float>::ones((8, 1));
    let kur = tek_katman(
        Array2::from_elem((1, 1), -30.0),
        Activation::Sigmoid,
        || Box::new(BinaryCrossentropy),
    );
    karsilastir("emin yanlış sigmoid", kur, &bir, &bir, 3, 4);

    // Sigmoid: z = +30, hedef 0. f32'de σ(30) tam 1'dir, σ' ise 0. Kayıp değeri
    // karşılaştırılmaz: 1 − 1e-7 f32'de başka yuvarlandığından %1 kadar farklıdır.
    let kur = tek_katman(Array2::from_elem((1, 1), 30.0), Activation::Sigmoid, || {
        Box::new(BinaryCrossentropy)
    });
    let sifir = Array2::<Float>::zeros((8, 1));
    let (m_cpu, _) = egit(&kur, Cihaz::Cpu, &bir, &sifir, 1, 4);
    let once = gpu_epoch_sayisi();
    let (m_gpu, _) = egit(&kur, Cihaz::Gpu, &bir, &sifir, 1, 4);
    assert_eq!(gpu_epoch_sayisi() - once, 1);
    let (w_cpu, w_gpu) = (agirliklar(&m_cpu), agirliklar(&m_gpu));
    yakin(&w_gpu[0], &w_cpu[0], 1e-4, "sigmoid z = +30");
    // İki batch, lr = 4, p − y ≈ 1 → W = 30 − 8
    assert!((w_gpu[0][[0, 0]] - 22.0).abs() < 1e-3, "W = {:?}", w_gpu[0]);
}

#[test]
fn gradyan_kirpma_ve_dondurulmus_katman() {
    let _k = kilit();
    let (x, y) = veri(64, 12, 5, 4);
    // Kırpma her adımda devreye girsin
    let kur: Kurucu = Box::new(|| {
        let mut m = Sequential::new();
        m.add(yogun(12, 30, Activation::Tanh));
        m.add(yogun(30, 5, Activation::Sigmoid));
        m.compile(SGD::new(0.5, Some(0.9), false));
        m.set_gradyan_kirpma(Some(0.05)).unwrap();
        m
    });
    karsilastir("kırpma", kur, &x, &y, 3, 16);

    let kur: Kurucu = Box::new(|| {
        let mut m = Sequential::new();
        m.add(yogun(12, 30, Activation::Tanh));
        m.add(yogun(30, 5, Activation::Sigmoid));
        m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
        m.layers[0].set_trainable(false);
        m
    });
    let (x2, y2) = (x.clone(), y.clone());
    tohum_ayarla(Some(11));
    let ilk = agirliklar(&kur())[0].clone();
    tohum_ayarla(None);
    karsilastir("dondurulmuş", kur, &x2, &y2, 3, 16);
    // Dondurulmuş katman değişmemeli
    let (m, _) = egit(
        &(Box::new(|| {
            let mut m = Sequential::new();
            m.add(yogun(12, 30, Activation::Tanh));
            m.add(yogun(30, 5, Activation::Sigmoid));
            m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
            m.layers[0].set_trainable(false);
            m
        }) as Kurucu),
        Cihaz::Gpu,
        &x,
        &y,
        2,
        16,
    );
    assert_eq!(agirliklar(&m)[0], ilk, "dondurulmuş katman değişti");
}

#[test]
fn egitime_devam_optimizer_durumu_korunur() {
    let _k = kilit();
    let (x, y) = veri(80, 12, 5, 5);
    let kur = mlp(
        || Box::new(Adam::new(0.01, 0.9, 0.999, 1e-8)),
        mse,
        Activation::Sigmoid,
    );
    // İki ayrı fit çağrısı: ikincisi Adam momentlerini ve adım sayacını
    // birincisinden devralmalı
    let iki_fit = |cihaz| {
        tohum_ayarla(Some(11));
        let mut m = kur();
        m.set_cihaz(cihaz);
        m.fit(&x.view(), &y.view(), 2, 16, None).unwrap();
        let h = m.fit(&x.view(), &y.view(), 2, 16, None).unwrap();
        tohum_ayarla(None);
        (m, h.train_losses.clone())
    };
    let (m_cpu, k_cpu) = iki_fit(Cihaz::Cpu);
    let (m_gpu, k_gpu) = iki_fit(Cihaz::Gpu);
    for (a, b) in k_gpu.iter().zip(&k_cpu) {
        assert!((a - b).abs() <= 1e-4 * b.abs(), "{k_gpu:?} vs {k_cpu:?}");
    }
    let (o_cpu, o_gpu) = (
        m_cpu.optimizer.as_ref().unwrap().kayit().unwrap(),
        m_gpu.optimizer.as_ref().unwrap().kayit().unwrap(),
    );
    assert_eq!(o_cpu.katmanlar.len(), o_gpu.katmanlar.len());
    for (a, b) in o_gpu.katmanlar.iter().zip(&o_cpu.katmanlar) {
        assert_eq!((a.katman, a.t), (b.katman, b.t), "adım sayacı farklı");
        yakin(&a.m_w, &b.m_w, 1e-3, "Adam m");
        yakin(&a.v_w, &b.v_w, 1e-3, "Adam v");
    }
    // GPU eğitimi sonrası tahmin CPU ağırlıklarıyla tutarlı
    let p_gpu = m_gpu.clone().predict(&x.view()).unwrap();
    let p_cpu = m_cpu.clone().predict(&x.view()).unwrap();
    yakin(&p_gpu, &p_cpu, 1e-3, "tahmin");
}

#[test]
fn uzun_egitimde_kayip_egrisi_ayni() {
    let _k = kilit();
    // Plan ölçütü: 50 epoch MLP, kayıp eğrisi göreli 1e-3 içinde
    let (x, y) = veri(200, 12, 5, 6);
    let kur = mlp(
        || Box::new(Adam::new(0.005, 0.9, 0.999, 1e-8)),
        mse,
        Activation::Sigmoid,
    );
    let (_, k_cpu) = egit(&kur, Cihaz::Cpu, &x, &y, 50, 32);
    let (_, k_gpu) = egit(&kur, Cihaz::Gpu, &x, &y, 50, 32);
    // f32 derlemesinde CPU referansı da f32'dir ve 50 epoch boyunca kendi
    // yuvarlamasını biriktirir (f64 derlemesinde GPU, f64 CPU ile 2e-6 içinde
    // kaldı; f32 CPU ile fark 1.6e-3'e çıktı).
    let tol = if std::mem::size_of::<Float>() == 8 {
        1e-3
    } else {
        5e-3
    };
    for (e, (a, b)) in k_gpu.iter().zip(&k_cpu).enumerate() {
        assert!((a - b).abs() <= tol * b.abs(), "epoch {e}: gpu {a} cpu {b}");
    }
}

#[test]
fn iraksama_cpu_gibi_hata_verir() {
    let _k = kilit();
    let (x, y) = veri(64, 12, 5, 7);
    let mut m = Sequential::new();
    m.add(yogun(12, 30, Activation::Relu));
    m.add(yogun(30, 5, Activation::Linear));
    m.compile(SGD::new(1e6, None, false));
    m.set_cihaz(Cihaz::Gpu);
    let once = agirliklar(&m);
    let e = m
        .fit(&(x.mapv(|v| v * 1e3)).view(), &y.view(), 5, 16, None)
        .unwrap_err();
    assert!(e.to_string().contains("ıraksadı"), "{e}");
    // Iraksayan epoch'un ağırlıkları modele yazılmaz
    assert_eq!(agirliklar(&m), once);
}

#[test]
fn desteklenmeyen_katmanda_katman_katman_egitir() {
    let _k = kilit();
    let (x, y) = veri(64, 12, 5, 8);
    let kur: Kurucu = Box::new(|| {
        let mut m = Sequential::new();
        m.add(yogun(12, 16, Activation::Relu));
        m.add(BatchNormalization::new(16));
        m.add(yogun(16, 5, Activation::Sigmoid));
        m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
        m
    });
    let once = gpu_epoch_sayisi();
    let (_, k_gpu) = egit(&kur, Cihaz::Gpu, &x, &y, 2, 16);
    assert_eq!(
        gpu_epoch_sayisi(),
        once,
        "BatchNorm'lu model GPU yolunu kullanmamalıydı"
    );
    let (_, k_cpu) = egit(&kur, Cihaz::Cpu, &x, &y, 2, 16);
    for (a, b) in k_gpu.iter().zip(&k_cpu) {
        assert!((a - b).abs() <= 1e-4 * b.abs());
    }
}

/// Küçük bir CNN: Conv2D → MaxPool2D (kenarda havuza girmeyen satır/sütun
/// kalır) → Conv2D → Flatten → Dropout → Dense.
fn cnn(opt: OptKurucu, son: Activation, kayip: fn() -> Box<dyn Loss>) -> Kurucu {
    Box::new(move || {
        let mut m = Sequential::new();
        // 12×12×2 → 10×10×6 → (havuz 3) 3×3×6 → 2×2×5 → 20
        m.add(Conv2D::new(12, 12, 2, 6, 3, Activation::Relu).unwrap());
        m.add(MaxPool2D::new(10, 10, 6, 3).unwrap());
        m.add(Conv2D::new(3, 3, 6, 5, 2, Activation::Tanh).unwrap());
        m.add(Flatten::new(20));
        m.add(Dropout::new(0.2));
        m.add(yogun(20, 4, son));
        m.compile_with_loss(opt(), kayip());
        m
    })
}

#[test]
fn cnn_cpu_ile_ayni() {
    let _k = kilit();
    // 70 örnek, batch 32: ilk evrişimde 32·100 = 3200 satır, ağırlık
    // gradyanı birden çok parçada toplanır; son batch küçük
    let (x, _) = veri(70, 12 * 12 * 2, 1, 9);
    let y = tek_sicak(70, 4, 10);
    let adam: OptKurucu = || Box::new(Adam::new(0.01, 0.9, 0.999, 1e-8));
    karsilastir(
        "cnn adam + softmax",
        cnn(adam, Activation::Softmax, || {
            Box::new(CategoricalCrossEntropy)
        }),
        &x,
        &y,
        3,
        32,
    );
    karsilastir(
        "cnn sgd momentum + mse",
        cnn(
            || Box::new(SGD::new(0.05, Some(0.9), false)),
            Activation::Sigmoid,
            mse,
        ),
        &x,
        &y,
        3,
        32,
    );
}

#[test]
fn conv1d_ve_dondurulmus_evrisim() {
    let _k = kilit();
    // Conv1D adımlı (stride 2): 20 uzunluk, 3 kanal, çekirdek 4 → 9 konum
    let (x, y) = veri(48, 20 * 3, 3, 11);
    let kur: Kurucu = Box::new(|| {
        let mut m = Sequential::new();
        m.add(Conv1D::new(3, 4, 4, 2, 20, Activation::Gelu).unwrap());
        m.add(Conv1D::new(4, 2, 3, 1, 9, Activation::Relu).unwrap());
        m.add(yogun(14, 3, Activation::Sigmoid));
        m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
        m
    });
    karsilastir("conv1d", kur, &x, &y, 3, 16);

    // İlk evrişim dondurulmuş: değişmemeli, sonrakiler CPU ile aynı öğrenmeli
    let kur: Kurucu = Box::new(|| {
        let mut m = Sequential::new();
        m.add(Conv1D::new(3, 4, 4, 2, 20, Activation::Gelu).unwrap());
        m.add(Conv1D::new(4, 2, 3, 1, 9, Activation::Relu).unwrap());
        m.add(yogun(14, 3, Activation::Sigmoid));
        m.compile(Adam::new(0.01, 0.9, 0.999, 1e-8));
        m.layers[0].set_trainable(false);
        m
    });
    tohum_ayarla(Some(11));
    let ilk = agirliklar(&kur())[0].clone();
    tohum_ayarla(None);
    let (m, _) = egit(&kur, Cihaz::Gpu, &x, &y, 2, 16);
    assert_eq!(agirliklar(&m)[0], ilk, "dondurulmuş evrişim değişti");
    karsilastir("dondurulmuş conv1d", kur, &x, &y, 3, 16);
}

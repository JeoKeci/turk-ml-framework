use crate::error::{Result, TurkError};
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;

/// Optimizer trait'i - Tüm optimizasyon algoritmaları bu trait'i implemente etmelidir
use crate::dtype::Float;
pub trait Optimizer: fmt::Debug + Send + Sync {
    /// Ağırlık ve bias değerlerini gradyanlarına göre günceller
    fn update(
        &self,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()>;

    /// Katman başına durum (momentum, Adam momentleri, adım sayacı) tutan
    /// güncelleme. Eğitim döngüsü bunu çağırır; `katman` modeldeki katman
    /// indeksidir. Varsayılan uygulama durumsuz [`Optimizer::update`]'tir.
    fn update_katman(
        &mut self,
        katman: usize,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        let _ = katman;
        self.update(weights, biases, grad_weights, grad_biases)
    }

    /// Öğrenme oranını döndürür
    fn learning_rate(&self) -> Float;

    /// Öğrenme oranını ayarlar
    fn set_learning_rate(&mut self, learning_rate: Float);

    /// Optimizer durumunu sıfırlar
    fn reset(&mut self);

    /// Optimizer'ı klonlar
    fn clone_box(&self) -> Box<dyn Optimizer>;

    /// Optimizer'ın tipini döndürür
    fn optimizer_type(&self) -> &'static str;

    /// Ayarları ve birikmiş durumu içeren tam kayıt (checkpoint için).
    ///
    /// `None` dönen (ör. kullanıcı tanımlı) optimizer'lar yalnızca öğrenme
    /// oranıyla kaydedilir; checkpoint'ten devam ederken durumları sıfırlanır.
    fn kayit(&self) -> Option<OptimizerKaydi> {
        None
    }
}

/// Optimizer için Clone trait'i implementasyonu
impl Clone for Box<dyn Optimizer> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

/// Bir katmanın optimizer durumu (ağırlık ve bias için birinci/ikinci moment).
#[derive(Debug, Clone)]
struct Momentler {
    m_w: Array2<Float>,
    m_b: Array2<Float>,
    v_w: Array2<Float>,
    v_b: Array2<Float>,
    t: i32,
}

impl Momentler {
    fn yeni(w: &Array2<Float>, b: &Array2<Float>) -> Self {
        Self {
            m_w: Array2::zeros(w.dim()),
            m_b: Array2::zeros(b.dim()),
            v_w: Array2::zeros(w.dim()),
            v_b: Array2::zeros(b.dim()),
            t: 0,
        }
    }

    /// Kayıtlı durum katmanın şekline uymuyorsa (katman değişti) sıfırdan başlar.
    fn al<'a>(
        durum: &'a mut HashMap<usize, Momentler>,
        katman: usize,
        w: &Array2<Float>,
        b: &Array2<Float>,
    ) -> &'a mut Momentler {
        let gecerli = durum
            .get(&katman)
            .map(|m| m.m_w.dim() == w.dim() && m.m_b.dim() == b.dim())
            .unwrap_or(false);
        if !gecerli {
            durum.insert(katman, Momentler::yeni(w, b));
        }
        durum.get_mut(&katman).expect("az önce eklendi")
    }
}

/// Bir katmanın kaydedilebilir optimizer durumu (checkpoint için).
///
/// SGD momentumunda hız `m_w`/`m_b`, RMSProp'ta kare gradyan ortalaması
/// `v_w`/`v_b`, Adam/AdamW'da birinci ve ikinci momentler ve adım sayacı `t`
/// tutulur. Kullanılmayan alanlar sıfır matristir.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KatmanDurumu {
    /// Modeldeki katman indeksi
    pub katman: usize,
    pub m_w: Array2<Float>,
    pub m_b: Array2<Float>,
    pub v_w: Array2<Float>,
    pub v_b: Array2<Float>,
    /// Bu katmanda atılan Adam adımı sayısı (sapma düzeltmesi için)
    pub t: i32,
}

/// Optimizer'ın tam kaydı: türü, bütün ayarları ve eğitim sırasında biriken
/// durumu. Checkpoint dosyasına yazılır; [`optimizer_kayittan`] ile aynı
/// optimizer kaldığı yerden geri kurulur.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizerKaydi {
    /// "sgd", "adam", "adamw" veya "rmsprop"
    pub tur: String,
    pub learning_rate: Float,
    /// SGD momentumu
    pub momentum: Option<Float>,
    /// SGD Nesterov
    #[serde(default)]
    pub nesterov: bool,
    pub beta1: Option<Float>,
    pub beta2: Option<Float>,
    pub epsilon: Option<Float>,
    pub weight_decay: Option<Float>,
    /// SGD: öğrenme oranı azalması; RMSProp: kare ortalama bozunumu (rho)
    pub decay: Option<Float>,
    /// SGD adım sayacı (öğrenme oranı azalması için)
    #[serde(default)]
    pub iterations: u64,
    /// Katman indeksine göre sıralı durum
    #[serde(default)]
    pub katmanlar: Vec<KatmanDurumu>,
}

impl OptimizerKaydi {
    fn yeni(tur: &str, learning_rate: Float) -> Self {
        Self {
            tur: tur.to_string(),
            learning_rate,
            momentum: None,
            nesterov: false,
            beta1: None,
            beta2: None,
            epsilon: None,
            weight_decay: None,
            decay: None,
            iterations: 0,
            katmanlar: Vec::new(),
        }
    }
}

fn durumu_kaydet(durum: &HashMap<usize, Momentler>) -> Vec<KatmanDurumu> {
    let mut katmanlar: Vec<KatmanDurumu> = durum
        .iter()
        .map(|(&katman, m)| KatmanDurumu {
            katman,
            m_w: m.m_w.clone(),
            m_b: m.m_b.clone(),
            v_w: m.v_w.clone(),
            v_b: m.v_b.clone(),
            t: m.t,
        })
        .collect();
    katmanlar.sort_by_key(|k| k.katman);
    katmanlar
}

fn durumu_yukle(katmanlar: &[KatmanDurumu]) -> Result<HashMap<usize, Momentler>> {
    let mut durum = HashMap::with_capacity(katmanlar.len());
    for k in katmanlar {
        if k.m_w.dim() != k.v_w.dim() || k.m_b.dim() != k.v_b.dim() {
            return Err(TurkError::deserialization_error(&format!(
                "Optimizer durumu bozuk: katman {} moment boyutları uyuşmuyor \
                 (m_w {:?}, v_w {:?}, m_b {:?}, v_b {:?})",
                k.katman,
                k.m_w.dim(),
                k.v_w.dim(),
                k.m_b.dim(),
                k.v_b.dim()
            )));
        }
        let sonlu = [&k.m_w, &k.m_b, &k.v_w, &k.v_b]
            .iter()
            .all(|a| a.iter().all(|x| x.is_finite()));
        if !sonlu || k.t < 0 {
            return Err(TurkError::deserialization_error(&format!(
                "Optimizer durumu bozuk: katman {} NaN/sonsuz değer ya da negatif adım sayısı içeriyor",
                k.katman
            )));
        }
        if durum
            .insert(
                k.katman,
                Momentler {
                    m_w: k.m_w.clone(),
                    m_b: k.m_b.clone(),
                    v_w: k.v_w.clone(),
                    v_b: k.v_b.clone(),
                    t: k.t,
                },
            )
            .is_some()
        {
            return Err(TurkError::deserialization_error(&format!(
                "Optimizer durumu bozuk: katman {} iki kez kaydedilmiş",
                k.katman
            )));
        }
    }
    Ok(durum)
}

/// Kayıttan optimizer'ı ayarları ve birikmiş durumuyla birlikte kurar.
///
/// Eğitime checkpoint'ten devam ederken kullanılır: Adam momentleri, SGD hızı
/// ve adım sayaçları kaydedildiği andaki değerleriyle geri gelir.
pub fn optimizer_kayittan(k: &OptimizerKaydi) -> Result<Box<dyn Optimizer>> {
    let durum = durumu_yukle(&k.katmanlar)?;
    let lr = k.learning_rate;
    match k.tur.to_lowercase().as_str() {
        "sgd" => {
            let mut o = SGD::new(lr, k.momentum, k.nesterov);
            o.decay = k.decay.unwrap_or(0.0);
            o.iterations = k.iterations as usize;
            o.durum = durum;
            Ok(Box::new(o))
        }
        "adam" => {
            let mut o = Adam::new(
                lr,
                k.beta1.unwrap_or(0.9),
                k.beta2.unwrap_or(0.999),
                k.epsilon.unwrap_or(1e-8),
            );
            o.durum = durum;
            Ok(Box::new(o))
        }
        "adamw" => {
            let mut o = AdamW::new(
                lr,
                k.beta1.unwrap_or(0.9),
                k.beta2.unwrap_or(0.999),
                k.epsilon.unwrap_or(1e-8),
                k.weight_decay.unwrap_or(0.01),
            );
            o.durum = durum;
            Ok(Box::new(o))
        }
        "rmsprop" => {
            let mut o = RMSProp::new(lr, k.decay.unwrap_or(0.9), k.epsilon.unwrap_or(1e-8));
            o.durum = durum;
            Ok(Box::new(o))
        }
        "nadam" => {
            let mut o = Nadam::new(
                lr,
                k.beta1.unwrap_or(0.9),
                k.beta2.unwrap_or(0.999),
                k.epsilon.unwrap_or(1e-8),
            );
            o.durum = durum;
            Ok(Box::new(o))
        }
        "adagrad" => {
            let mut o = AdaGrad::new(lr, k.epsilon.unwrap_or(1e-10));
            o.durum = durum;
            Ok(Box::new(o))
        }
        diger => Err(TurkError::ValueError(format!(
            "Bilinmeyen optimizer: {diger}"
        ))),
    }
}

fn boyut_kontrol(
    weights: &Array2<Float>,
    biases: &Array2<Float>,
    grad_weights: &ArrayView2<Float>,
    grad_biases: &ArrayView2<Float>,
) -> Result<()> {
    if weights.shape() != grad_weights.shape() || biases.shape() != grad_biases.shape() {
        return Err(TurkError::shape_mismatch(&format!(
            "Parametre ve gradyan boyutları uyuşmuyor: w {:?} / gw {:?}, b {:?} / gb {:?}",
            weights.shape(),
            grad_weights.shape(),
            biases.shape(),
            grad_biases.shape()
        )));
    }
    Ok(())
}

/// Adam / AdamW adımı (Kingma & Ba 2015; AdamW: Loshchilov & Hutter 2019 —
/// ağırlık bozunumu gradyandan ayrık, yalnızca ağırlıklara uygulanır).
#[allow(clippy::too_many_arguments)]
fn adam_adimi(
    m: &mut Momentler,
    lr: Float,
    beta1: Float,
    beta2: Float,
    epsilon: Float,
    weight_decay: Float,
    weights: &mut Array2<Float>,
    biases: &mut Array2<Float>,
    grad_weights: &ArrayView2<Float>,
    grad_biases: &ArrayView2<Float>,
) {
    m.t += 1;
    let d1 = 1.0 - beta1.powi(m.t);
    let d2 = 1.0 - beta2.powi(m.t);
    m.m_w
        .zip_mut_with(grad_weights, |mm, &g| *mm = beta1 * *mm + (1.0 - beta1) * g);
    m.m_b
        .zip_mut_with(grad_biases, |mm, &g| *mm = beta1 * *mm + (1.0 - beta1) * g);
    m.v_w.zip_mut_with(grad_weights, |vv, &g| {
        *vv = beta2 * *vv + (1.0 - beta2) * g * g
    });
    m.v_b.zip_mut_with(grad_biases, |vv, &g| {
        *vv = beta2 * *vv + (1.0 - beta2) * g * g
    });
    ndarray::Zip::from(&mut *weights)
        .and(&m.m_w)
        .and(&m.v_w)
        .for_each(|w, &mm, &vv| {
            *w -= lr * ((mm / d1) / ((vv / d2).sqrt() + epsilon) + weight_decay * *w);
        });
    ndarray::Zip::from(&mut *biases)
        .and(&m.m_b)
        .and(&m.v_b)
        .for_each(|b, &mm, &vv| {
            *b -= lr * (mm / d1) / ((vv / d2).sqrt() + epsilon);
        });
}

/// Stokastik Gradyan İnişi (SGD) optimizer
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SGD {
    /// Öğrenme oranı
    learning_rate: Float,
    /// Momentum değeri (isteğe bağlı)
    momentum: Option<Float>,
    /// Nesterov momentum'u kullan
    nesterov: bool,
    /// İterasyon sayısı
    iterations: usize,
    /// Öğrenme oranının azalma oranı
    decay: Float,
    /// Katman başına durum (eğitim sırasında tutulur, kaydedilmez)
    #[serde(skip)]
    durum: HashMap<usize, Momentler>,
    /// Son güncellenen katman (yeni adımı tanımak için)
    #[serde(skip)]
    son_katman: Option<usize>,
}

impl SGD {
    /// Yeni bir SGD optimizer oluşturur
    pub fn new(learning_rate: Float, momentum: Option<Float>, nesterov: bool) -> Self {
        Self {
            learning_rate,
            momentum,
            nesterov,
            iterations: 0,
            decay: 0.0,
            durum: HashMap::new(),
            son_katman: None,
        }
    }

    /// Varsayılan parametrelerle yeni bir SGD optimizer oluşturur
    pub fn default() -> Self {
        Self::new(0.01, None, false)
    }

    /// Adım başına ters zamanlı azalma: `lr_t = lr / (1 + decay · t)`,
    /// `t` = atılan adım sayısı (Keras `decay` ile aynı tanım).
    pub fn with_decay(mut self, decay: Float) -> Self {
        self.decay = decay;
        self
    }

    /// Ayarları ve adım sayacı aynı, birikmiş durumu boş kopya.
    fn bos_kopya(&self) -> Self {
        let mut k = Self::new(self.learning_rate, self.momentum, self.nesterov);
        k.decay = self.decay;
        k.iterations = self.iterations;
        k
    }
}

impl Optimizer for SGD {
    fn update_katman(
        &mut self,
        katman: usize,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        boyut_kontrol(weights, biases, grad_weights, grad_biases)?;
        // Geri yayılım katmanları azalan indeksle günceller; indeks
        // küçülmüyorsa yeni bir adım başlamıştır. (Önceden sayaç yalnızca
        // katman 0 güncellenince artıyordu: ilk katman dondurulunca hiç
        // artmıyor, decay hiç işlemiyordu.)
        if self.son_katman.is_none_or(|son| katman >= son) {
            self.iterations += 1;
        }
        self.son_katman = Some(katman);
        let lr =
            self.learning_rate / (1.0 + self.decay * self.iterations.saturating_sub(1) as Float);
        let Some(momentum) = self.momentum else {
            weights.scaled_add(-lr, grad_weights);
            biases.scaled_add(-lr, grad_biases);
            return Ok(());
        };
        // Hız `m_w` / `m_b` alanlarında tutulur
        let m = Momentler::al(&mut self.durum, katman, weights, biases);
        m.m_w
            .zip_mut_with(grad_weights, |v, &g| *v = momentum * *v - lr * g);
        m.m_b
            .zip_mut_with(grad_biases, |v, &g| *v = momentum * *v - lr * g);
        if self.nesterov {
            ndarray::Zip::from(&mut *weights)
                .and(&m.m_w)
                .and(grad_weights)
                .for_each(|w, &v, &g| *w += momentum * v - lr * g);
            ndarray::Zip::from(&mut *biases)
                .and(&m.m_b)
                .and(grad_biases)
                .for_each(|b, &v, &g| *b += momentum * v - lr * g);
        } else {
            *weights += &m.m_w;
            *biases += &m.m_b;
        }
        Ok(())
    }

    /// Durumsuz tek adım: her çağrı sıfır durumdan atılan ilk adımdır
    /// (momentum/moment birikmez). Eğitimde durumlu [`Optimizer::update_katman`]
    /// kullanılır; bu yöntem aynı formülü boş durumlu bir kopya ile çalıştırır.
    fn update(
        &self,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        self.bos_kopya()
            .update_katman(0, weights, biases, grad_weights, grad_biases)
    }

    fn optimizer_type(&self) -> &'static str {
        "sgd"
    }

    fn learning_rate(&self) -> Float {
        self.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: Float) {
        self.learning_rate = learning_rate;
    }

    fn clone_box(&self) -> Box<dyn Optimizer> {
        Box::new(self.clone())
    }

    fn kayit(&self) -> Option<OptimizerKaydi> {
        let mut k = OptimizerKaydi::yeni("sgd", self.learning_rate);
        k.momentum = self.momentum;
        k.nesterov = self.nesterov;
        k.decay = Some(self.decay);
        k.iterations = self.iterations as u64;
        k.katmanlar = durumu_kaydet(&self.durum);
        Some(k)
    }

    fn reset(&mut self) {
        self.son_katman = None;
        self.durum.clear();
    }
}

/// Adam optimizer
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Adam {
    /// Öğrenme oranı
    learning_rate: Float,
    /// Beta1 (ilk moment için momentum faktörü)
    beta1: Float,
    /// Beta2 (ikinci moment için momentum faktörü)
    beta2: Float,
    /// Epsilon (sayısal stabilite için)
    epsilon: Float,
    /// Katman başına durum (eğitim sırasında tutulur, kaydedilmez)
    #[serde(skip)]
    durum: HashMap<usize, Momentler>,
}

impl Adam {
    /// Yeni bir Adam optimizer oluşturur
    pub fn new(learning_rate: Float, beta1: Float, beta2: Float, epsilon: Float) -> Self {
        Self {
            learning_rate,
            beta1,
            beta2,
            epsilon,
            durum: HashMap::new(),
        }
    }

    /// Varsayılan parametrelerle yeni bir Adam optimizer oluşturur
    pub fn default() -> Self {
        Self::new(0.001, 0.9, 0.999, 1e-8)
    }

    /// Ayarları aynı, birikmiş durumu boş kopya.
    fn bos_kopya(&self) -> Self {
        Self::new(self.learning_rate, self.beta1, self.beta2, self.epsilon)
    }
}

impl Optimizer for Adam {
    fn update_katman(
        &mut self,
        katman: usize,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        boyut_kontrol(weights, biases, grad_weights, grad_biases)?;
        let m = Momentler::al(&mut self.durum, katman, weights, biases);
        adam_adimi(
            m,
            self.learning_rate,
            self.beta1,
            self.beta2,
            self.epsilon,
            0.0,
            weights,
            biases,
            grad_weights,
            grad_biases,
        );
        Ok(())
    }

    /// Durumsuz tek adım: her çağrı sıfır durumdan atılan ilk adımdır
    /// (momentum/moment birikmez). Eğitimde durumlu [`Optimizer::update_katman`]
    /// kullanılır; bu yöntem aynı formülü boş durumlu bir kopya ile çalıştırır.
    fn update(
        &self,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        self.bos_kopya()
            .update_katman(0, weights, biases, grad_weights, grad_biases)
    }

    fn learning_rate(&self) -> Float {
        self.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: Float) {
        self.learning_rate = learning_rate;
    }

    fn kayit(&self) -> Option<OptimizerKaydi> {
        let mut k = OptimizerKaydi::yeni("adam", self.learning_rate);
        k.beta1 = Some(self.beta1);
        k.beta2 = Some(self.beta2);
        k.epsilon = Some(self.epsilon);
        k.katmanlar = durumu_kaydet(&self.durum);
        Some(k)
    }

    fn reset(&mut self) {
        self.durum.clear();
    }

    fn clone_box(&self) -> Box<dyn Optimizer> {
        Box::new(self.clone())
    }

    fn optimizer_type(&self) -> &'static str {
        "Adam"
    }
}

/// AdamW optimizer (Adam + Ağırlık bozunumu)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdamW {
    /// Öğrenme oranı
    learning_rate: Float,
    /// Beta1 (ilk moment için momentum faktörü)
    beta1: Float,
    /// Beta2 (ikinci moment için momentum faktörü)
    beta2: Float,
    /// Epsilon (sayısal stabilite için)
    epsilon: Float,
    /// Ağırlık bozunumu
    weight_decay: Float,
    /// Katman başına durum (eğitim sırasında tutulur, kaydedilmez)
    #[serde(skip)]
    durum: HashMap<usize, Momentler>,
}

impl AdamW {
    /// Yeni bir AdamW optimizer oluşturur
    pub fn new(
        learning_rate: Float,
        beta1: Float,
        beta2: Float,
        epsilon: Float,
        weight_decay: Float,
    ) -> Self {
        Self {
            learning_rate,
            beta1,
            beta2,
            epsilon,
            weight_decay,
            durum: HashMap::new(),
        }
    }

    /// Varsayılan parametrelerle yeni bir AdamW optimizer oluşturur
    pub fn default() -> Self {
        Self::new(0.001, 0.9, 0.999, 1e-8, 0.01)
    }

    /// Ayarları aynı, birikmiş durumu boş kopya.
    fn bos_kopya(&self) -> Self {
        Self::new(
            self.learning_rate,
            self.beta1,
            self.beta2,
            self.epsilon,
            self.weight_decay,
        )
    }
}

impl Optimizer for AdamW {
    fn update_katman(
        &mut self,
        katman: usize,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        boyut_kontrol(weights, biases, grad_weights, grad_biases)?;
        let m = Momentler::al(&mut self.durum, katman, weights, biases);
        adam_adimi(
            m,
            self.learning_rate,
            self.beta1,
            self.beta2,
            self.epsilon,
            self.weight_decay,
            weights,
            biases,
            grad_weights,
            grad_biases,
        );
        Ok(())
    }

    /// Durumsuz tek adım: her çağrı sıfır durumdan atılan ilk adımdır
    /// (momentum/moment birikmez). Eğitimde durumlu [`Optimizer::update_katman`]
    /// kullanılır; bu yöntem aynı formülü boş durumlu bir kopya ile çalıştırır.
    fn update(
        &self,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        self.bos_kopya()
            .update_katman(0, weights, biases, grad_weights, grad_biases)
    }

    fn learning_rate(&self) -> Float {
        self.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: Float) {
        self.learning_rate = learning_rate;
    }

    fn kayit(&self) -> Option<OptimizerKaydi> {
        let mut k = OptimizerKaydi::yeni("adamw", self.learning_rate);
        k.beta1 = Some(self.beta1);
        k.beta2 = Some(self.beta2);
        k.epsilon = Some(self.epsilon);
        k.weight_decay = Some(self.weight_decay);
        k.katmanlar = durumu_kaydet(&self.durum);
        Some(k)
    }

    fn reset(&mut self) {
        self.durum.clear();
    }

    fn clone_box(&self) -> Box<dyn Optimizer> {
        Box::new(self.clone())
    }

    fn optimizer_type(&self) -> &'static str {
        "AdamW"
    }
}

/// RMSProp optimizer
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RMSProp {
    /// Öğrenme oranı
    learning_rate: Float,
    /// Bozunum oranı
    decay: Float,
    /// Epsilon (sayısal stabilite için)
    epsilon: Float,
    /// Katman başına durum (eğitim sırasında tutulur, kaydedilmez)
    #[serde(skip)]
    durum: HashMap<usize, Momentler>,
}

impl RMSProp {
    /// Yeni bir RMSProp optimizer oluşturur
    pub fn new(learning_rate: Float, decay: Float, epsilon: Float) -> Self {
        Self {
            learning_rate,
            decay,
            epsilon,
            durum: HashMap::new(),
        }
    }

    /// Varsayılan parametrelerle yeni bir RMSProp optimizer oluşturur
    pub fn default() -> Self {
        Self::new(0.001, 0.9, 1e-8)
    }

    /// Ayarları aynı, birikmiş durumu boş kopya.
    fn bos_kopya(&self) -> Self {
        Self::new(self.learning_rate, self.decay, self.epsilon)
    }
}

impl Optimizer for RMSProp {
    fn update_katman(
        &mut self,
        katman: usize,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        boyut_kontrol(weights, biases, grad_weights, grad_biases)?;
        let (rho, lr, eps) = (self.decay, self.learning_rate, self.epsilon);
        // Kare gradyan ortalaması `v_w` / `v_b` alanlarında tutulur
        let m = Momentler::al(&mut self.durum, katman, weights, biases);
        m.v_w
            .zip_mut_with(grad_weights, |c, &g| *c = rho * *c + (1.0 - rho) * g * g);
        m.v_b
            .zip_mut_with(grad_biases, |c, &g| *c = rho * *c + (1.0 - rho) * g * g);
        ndarray::Zip::from(&mut *weights)
            .and(&m.v_w)
            .and(grad_weights)
            .for_each(|w, &c, &g| *w -= lr * g / (c.sqrt() + eps));
        ndarray::Zip::from(&mut *biases)
            .and(&m.v_b)
            .and(grad_biases)
            .for_each(|b, &c, &g| *b -= lr * g / (c.sqrt() + eps));
        Ok(())
    }

    /// Durumsuz tek adım: her çağrı sıfır durumdan atılan ilk adımdır
    /// (momentum/moment birikmez). Eğitimde durumlu [`Optimizer::update_katman`]
    /// kullanılır; bu yöntem aynı formülü boş durumlu bir kopya ile çalıştırır.
    fn update(
        &self,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        self.bos_kopya()
            .update_katman(0, weights, biases, grad_weights, grad_biases)
    }

    fn learning_rate(&self) -> Float {
        self.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: Float) {
        self.learning_rate = learning_rate;
    }

    fn kayit(&self) -> Option<OptimizerKaydi> {
        let mut k = OptimizerKaydi::yeni("rmsprop", self.learning_rate);
        k.decay = Some(self.decay);
        k.epsilon = Some(self.epsilon);
        k.katmanlar = durumu_kaydet(&self.durum);
        Some(k)
    }

    fn reset(&mut self) {
        self.durum.clear();
    }

    fn clone_box(&self) -> Box<dyn Optimizer> {
        Box::new(self.clone())
    }

    fn optimizer_type(&self) -> &'static str {
        "RMSProp"
    }
}

/// Nadam: Nesterov momentumlu Adam (Dozat 2016).
///
/// `m̂ = β1·m/(1−β1^(t+1)) + (1−β1)·g/(1−β1^t)`, `v̂ = v/(1−β2^t)`,
/// `w ← w − lr·m̂/(√v̂ + ε)`. Momentum çizelgesi (ψ) kullanılmaz; optax
/// `nadam` ile aynı biçimdir.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Nadam {
    learning_rate: Float,
    beta1: Float,
    beta2: Float,
    epsilon: Float,
    #[serde(skip)]
    durum: HashMap<usize, Momentler>,
}

impl Nadam {
    pub fn new(learning_rate: Float, beta1: Float, beta2: Float, epsilon: Float) -> Self {
        Self {
            learning_rate,
            beta1,
            beta2,
            epsilon,
            durum: HashMap::new(),
        }
    }

    pub fn default() -> Self {
        Self::new(0.002, 0.9, 0.999, 1e-8)
    }
}

impl Optimizer for Nadam {
    fn update_katman(
        &mut self,
        katman: usize,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        boyut_kontrol(weights, biases, grad_weights, grad_biases)?;
        let (lr, b1, b2, eps) = (self.learning_rate, self.beta1, self.beta2, self.epsilon);
        let m = Momentler::al(&mut self.durum, katman, weights, biases);
        m.t += 1;
        let d1 = 1.0 - b1.powi(m.t);
        let d1_sonraki = 1.0 - b1.powi(m.t + 1);
        let d2 = 1.0 - b2.powi(m.t);
        let adim = |p: &mut Array2<Float>,
                    mm: &mut Array2<Float>,
                    vv: &mut Array2<Float>,
                    g: &ArrayView2<Float>| {
            ndarray::Zip::from(p)
                .and(mm)
                .and(vv)
                .and(g)
                .for_each(|p, m, v, &g| {
                    *m = b1 * *m + (1.0 - b1) * g;
                    *v = b2 * *v + (1.0 - b2) * g * g;
                    let m_hat = b1 * *m / d1_sonraki + (1.0 - b1) * g / d1;
                    *p -= lr * m_hat / ((*v / d2).sqrt() + eps);
                });
        };
        adim(weights, &mut m.m_w, &mut m.v_w, grad_weights);
        adim(biases, &mut m.m_b, &mut m.v_b, grad_biases);
        Ok(())
    }

    /// Durumsuz tek adım (bkz. [`Optimizer::update`]).
    fn update(
        &self,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        Self::new(self.learning_rate, self.beta1, self.beta2, self.epsilon).update_katman(
            0,
            weights,
            biases,
            grad_weights,
            grad_biases,
        )
    }

    fn learning_rate(&self) -> Float {
        self.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: Float) {
        self.learning_rate = learning_rate;
    }

    fn reset(&mut self) {
        self.durum.clear();
    }

    fn clone_box(&self) -> Box<dyn Optimizer> {
        Box::new(self.clone())
    }

    fn optimizer_type(&self) -> &'static str {
        "nadam"
    }

    fn kayit(&self) -> Option<OptimizerKaydi> {
        let mut k = OptimizerKaydi::yeni("nadam", self.learning_rate);
        k.beta1 = Some(self.beta1);
        k.beta2 = Some(self.beta2);
        k.epsilon = Some(self.epsilon);
        k.katmanlar = durumu_kaydet(&self.durum);
        Some(k)
    }
}

/// AdaGrad (Duchi vd. 2011): `G ← G + g²`, `w ← w − lr·g/(√G + ε)`.
/// Kare gradyan toplamı `v_w`/`v_b` alanlarında tutulur.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaGrad {
    learning_rate: Float,
    epsilon: Float,
    #[serde(skip)]
    durum: HashMap<usize, Momentler>,
}

impl AdaGrad {
    pub fn new(learning_rate: Float, epsilon: Float) -> Self {
        Self {
            learning_rate,
            epsilon,
            durum: HashMap::new(),
        }
    }

    pub fn default() -> Self {
        Self::new(0.01, 1e-10)
    }
}

impl Optimizer for AdaGrad {
    fn update_katman(
        &mut self,
        katman: usize,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        boyut_kontrol(weights, biases, grad_weights, grad_biases)?;
        let (lr, eps) = (self.learning_rate, self.epsilon);
        let m = Momentler::al(&mut self.durum, katman, weights, biases);
        m.t += 1;
        let adim = |p: &mut Array2<Float>, gg: &mut Array2<Float>, g: &ArrayView2<Float>| {
            ndarray::Zip::from(p).and(gg).and(g).for_each(|p, gg, &g| {
                *gg += g * g;
                *p -= lr * g / (gg.sqrt() + eps);
            });
        };
        adim(weights, &mut m.v_w, grad_weights);
        adim(biases, &mut m.v_b, grad_biases);
        Ok(())
    }

    /// Durumsuz tek adım (bkz. [`Optimizer::update`]).
    fn update(
        &self,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        Self::new(self.learning_rate, self.epsilon).update_katman(
            0,
            weights,
            biases,
            grad_weights,
            grad_biases,
        )
    }

    fn learning_rate(&self) -> Float {
        self.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: Float) {
        self.learning_rate = learning_rate;
    }

    fn reset(&mut self) {
        self.durum.clear();
    }

    fn clone_box(&self) -> Box<dyn Optimizer> {
        Box::new(self.clone())
    }

    fn optimizer_type(&self) -> &'static str {
        "adagrad"
    }

    fn kayit(&self) -> Option<OptimizerKaydi> {
        let mut k = OptimizerKaydi::yeni("adagrad", self.learning_rate);
        k.epsilon = Some(self.epsilon);
        k.katmanlar = durumu_kaydet(&self.durum);
        Some(k)
    }
}

/// Optimizer tipine göre optimizer oluşturur
pub fn create_optimizer(optimizer_type: &str) -> Result<Box<dyn Optimizer>> {
    match optimizer_type.to_lowercase().as_str() {
        "sgd" => Ok(Box::new(SGD::default())),
        "adam" => Ok(Box::new(Adam::default())),
        "adamw" => Ok(Box::new(AdamW::default())),
        "rmsprop" => Ok(Box::new(RMSProp::default())),
        "nadam" => Ok(Box::new(Nadam::default())),
        "adagrad" => Ok(Box::new(AdaGrad::default())),
        _ => Err(TurkError::ValueError(format!(
            "Bilinmeyen optimizer: {}",
            optimizer_type
        ))),
    }
}

/// Model yükleme için parametrelerden optimizer oluşturur
pub fn create_optimizer_from_params(
    optimizer_type: &str,
    learning_rate: Float,
    momentum: Option<Float>,
    beta1: Option<Float>,
    beta2: Option<Float>,
    epsilon: Option<Float>,
    weight_decay: Option<Float>,
) -> Result<Box<dyn Optimizer>> {
    match optimizer_type.to_lowercase().as_str() {
        "sgd" => {
            // Eski kayıtlar Nesterov bilgisini taşımaz; momentum varsa klasik
            // momentum kullanılır (önceden her momentumlu SGD Nesterov'a dönüyordu).
            Ok(Box::new(SGD::new(learning_rate, momentum, false)))
        }
        "adam" => {
            let beta1_val = beta1.unwrap_or(0.9);
            let beta2_val = beta2.unwrap_or(0.999);
            let epsilon_val = epsilon.unwrap_or(1e-8);
            Ok(Box::new(Adam::new(
                learning_rate,
                beta1_val,
                beta2_val,
                epsilon_val,
            )))
        }
        "adamw" => {
            let beta1_val = beta1.unwrap_or(0.9);
            let beta2_val = beta2.unwrap_or(0.999);
            let epsilon_val = epsilon.unwrap_or(1e-8);
            let weight_decay_val = weight_decay.unwrap_or(0.01);
            Ok(Box::new(AdamW::new(
                learning_rate,
                beta1_val,
                beta2_val,
                epsilon_val,
                weight_decay_val,
            )))
        }
        "rmsprop" => {
            let decay = beta1.unwrap_or(0.9);
            let epsilon_val = epsilon.unwrap_or(1e-8);
            Ok(Box::new(RMSProp::new(learning_rate, decay, epsilon_val)))
        }
        "nadam" => Ok(Box::new(Nadam::new(
            learning_rate,
            beta1.unwrap_or(0.9),
            beta2.unwrap_or(0.999),
            epsilon.unwrap_or(1e-8),
        ))),
        "adagrad" => Ok(Box::new(AdaGrad::new(
            learning_rate,
            epsilon.unwrap_or(1e-10),
        ))),
        _ => Err(TurkError::ValueError(format!(
            "Bilinmeyen optimizer: {}",
            optimizer_type
        ))),
    }
}

#[cfg(test)]
mod tests {
    use ndarray::arr2;

    fn adim(opt: &mut dyn Optimizer, katman: usize, w: &mut Array2<Float>, g: Float) {
        let mut b = Array2::zeros((1, 1));
        let gw = Array2::from_elem(w.dim(), g);
        let gb = Array2::zeros((1, 1));
        opt.update_katman(katman, w, &mut b, &gw.view(), &gb.view())
            .unwrap();
    }

    #[test]
    fn adam_momenti_adimlar_arasinda_korunur() {
        let mut adam = Adam::new(0.1, 0.9, 0.999, 1e-8);
        let mut w = arr2(&[[0.0]]);
        adim(&mut adam, 0, &mut w, 1.0);
        assert!(
            (w[[0, 0]] + 0.1).abs() < 1e-6,
            "ilk adım ≈ -lr: {}",
            w[[0, 0]]
        );
        // Sıfır gradyanda bile birikmiş moment ağırlığı hareket ettirir
        let once = w[[0, 0]];
        adim(&mut adam, 0, &mut w, 0.0);
        let fark = once - w[[0, 0]];
        assert!((fark - 0.067).abs() < 0.002, "ikinci adım ≈ 0.067: {fark}");
    }

    #[test]
    fn adam_katmanlar_ayri_durum_tutar() {
        let mut adam = Adam::new(0.1, 0.9, 0.999, 1e-8);
        let mut w0 = arr2(&[[0.0]]);
        let mut w1 = arr2(&[[0.0, 0.0]]);
        adim(&mut adam, 0, &mut w0, 1.0);
        adim(&mut adam, 1, &mut w1, 0.0);
        // Katman 1 yalnızca sıfır gradyan gördü: hareket etmemeli
        assert_eq!(w1, arr2(&[[0.0, 0.0]]));
    }

    #[test]
    fn adam_ikinci_dereceden_fonksiyonda_yakinsar() {
        // f(w) = (w - 3)^2, f'(w) = 2(w - 3)
        let mut adam = Adam::new(0.1, 0.9, 0.999, 1e-8);
        let mut w = arr2(&[[0.0]]);
        for _ in 0..500 {
            let g = 2.0 * (w[[0, 0]] - 3.0);
            adim(&mut adam, 0, &mut w, g);
        }
        assert!((w[[0, 0]] - 3.0).abs() < 0.01, "w = {}", w[[0, 0]]);
    }

    #[test]
    fn kayittan_kurulum_bozuk_durumu_reddeder() {
        let mut adam = Adam::new(0.1, 0.9, 0.999, 1e-8);
        let mut w = arr2(&[[0.0, 0.0]]);
        adim(&mut adam, 0, &mut w, 1.0);
        let saglam = adam.kayit().unwrap();
        assert!(optimizer_kayittan(&saglam).is_ok());

        let mut boyut = saglam.clone();
        boyut.katmanlar[0].v_w = Array2::zeros((3, 3));
        let mut nan = saglam.clone();
        nan.katmanlar[0].m_w[[0, 0]] = Float::NAN;
        let mut cift = saglam.clone();
        cift.katmanlar.push(cift.katmanlar[0].clone());
        let mut tur = saglam.clone();
        tur.tur = "bilinmeyen".into();
        for bozuk in [boyut, nan, cift, tur] {
            assert!(optimizer_kayittan(&bozuk).is_err(), "{:?}", bozuk.tur);
        }
    }

    /// `update` durumlu yolla aynı formülü kullanır ve durum biriktirmez:
    /// her çağrı sıfır durumdan ilk adımdır.
    #[test]
    fn durumsuz_update_ilk_durumlu_adima_esit() {
        let optlar: Vec<Box<dyn Optimizer>> = vec![
            Box::new(SGD::new(0.1, None, false)),
            Box::new(SGD::new(0.1, Some(0.9), false)),
            Box::new(SGD::new(0.1, Some(0.9), true)),
            Box::new(Adam::new(0.1, 0.8, 0.99, 1e-7)),
            Box::new(AdamW::new(0.1, 0.9, 0.999, 1e-8, 0.2)),
            Box::new(RMSProp::new(0.1, 0.8, 1e-8)),
        ];
        let gw = arr2(&[[0.3, -0.7], [1.2, 0.05]]);
        let gb = arr2(&[[0.4, -0.1]]);
        for opt in optlar {
            let ad = opt.optimizer_type();
            let (w0, b0) = (arr2(&[[1.0, -2.0], [0.5, 3.0]]), arr2(&[[0.1, 0.2]]));

            let mut durumlu = opt.clone_box();
            let (mut wd, mut bd) = (w0.clone(), b0.clone());
            durumlu
                .update_katman(0, &mut wd, &mut bd, &gw.view(), &gb.view())
                .unwrap();

            let (mut wu, mut bu) = (w0.clone(), b0.clone());
            opt.update(&mut wu, &mut bu, &gw.view(), &gb.view())
                .unwrap();
            assert_eq!((&wu, &bu), (&wd, &bd), "{ad}: update ≠ ilk durumlu adım");

            // İkinci çağrı da ilk adım gibi davranır (durum birikmez)
            let (mut w2, mut b2) = (w0.clone(), b0.clone());
            opt.update(&mut w2, &mut b2, &gw.view(), &gb.view())
                .unwrap();
            assert_eq!((&w2, &b2), (&wd, &bd), "{ad}: update durum biriktirdi");
            assert!(opt.kayit().unwrap().katmanlar.is_empty());
        }
    }

    /// Decay sayacı ilk katman dondurulmuş olsa da adım başına bir artar.
    #[test]
    fn sgd_decay_sayaci_katmandan_bagimsiz() {
        let mut sgd = SGD::new(1.0, None, false).with_decay(1.0);
        // Her adımda yalnızca katman 2 ve 1 güncellenir (katman 0 donuk)
        let mut w = arr2(&[[0.0]]);
        let mut adimlar = Vec::new();
        for _ in 0..3 {
            let once = w[[0, 0]];
            adim(&mut sgd, 2, &mut arr2(&[[0.0]]), 1.0);
            adim(&mut sgd, 1, &mut w, 1.0);
            adimlar.push(once - w[[0, 0]]);
        }
        // lr / (1 + t): 1, 1/2, 1/3
        for (a, b) in adimlar.iter().zip([1.0, 0.5, 1.0 / 3.0]) {
            assert!((a - b).abs() < 1e-6, "{adimlar:?}");
        }
        assert_eq!(sgd.kayit().unwrap().iterations, 3);
    }

    /// Nadam ve AdaGrad, Python'da makale formülüyle ayrıca hesaplanmış
    /// üç adımlık referansla karşılaştırılır (g = 1, −0.5, 2; w0 = 0.5).
    #[test]
    fn nadam_adagrad_referans() {
        let referans: [(Box<dyn Optimizer>, [f64; 3]); 2] = [
            (
                Box::new(Nadam::new(0.1, 0.9, 0.999, 1e-8)),
                [0.3526315804210526, 0.3691179412468127, 0.26667132665097587],
            ),
            (
                Box::new(AdaGrad::new(0.1, 1e-10)),
                [0.40000000001, 0.4447213595559958, 0.35743420346540833],
            ),
        ];
        for (mut opt, beklenen) in referans {
            let mut w = arr2(&[[0.5]]);
            for (g, b) in [1.0, -0.5, 2.0].into_iter().zip(beklenen) {
                adim(opt.as_mut(), 0, &mut w, g);
                let tol = if std::mem::size_of::<Float>() == 4 {
                    1e-5
                } else {
                    1e-12
                };
                assert!(
                    (w[[0, 0]] - b as Float).abs() < tol,
                    "{}: {} ≠ {b}",
                    opt.optimizer_type(),
                    w[[0, 0]]
                );
            }
        }
    }

    #[test]
    fn nadam_adagrad_yakinsar() {
        for mut opt in [
            Box::new(Nadam::new(0.1, 0.9, 0.999, 1e-8)) as Box<dyn Optimizer>,
            Box::new(AdaGrad::new(0.5, 1e-10)),
        ] {
            let mut w = arr2(&[[0.0]]);
            for _ in 0..500 {
                let g = 2.0 * (w[[0, 0]] - 3.0);
                adim(opt.as_mut(), 0, &mut w, g);
            }
            assert!(
                (w[[0, 0]] - 3.0).abs() < 0.01,
                "{}: {}",
                opt.optimizer_type(),
                w[[0, 0]]
            );
        }
    }

    #[test]
    fn sgd_momentum_hiz_biriktirir() {
        let mut sgd = SGD::new(0.1, Some(0.9), false);
        let mut w = arr2(&[[0.0]]);
        adim(&mut sgd, 0, &mut w, 1.0); // v = -0.1
        adim(&mut sgd, 0, &mut w, 1.0); // v = -0.19
        assert!((w[[0, 0]] + 0.29).abs() < 1e-9, "w = {}", w[[0, 0]]);
    }

    #[test]
    fn rmsprop_durumlu_adim() {
        let mut rms = RMSProp::new(0.01, 0.9, 1e-8);
        let mut w = arr2(&[[0.0]]);
        adim(&mut rms, 0, &mut w, 1.0);
        // cache = 0.1 → adım = 0.01 / sqrt(0.1)
        assert!((w[[0, 0]] + 0.01 / 0.1f64.sqrt() as Float).abs() < 1e-6);
        rms.reset();
        let mut w2 = arr2(&[[0.0]]);
        adim(&mut rms, 0, &mut w2, 1.0);
        assert!(
            (w2[[0, 0]] - w[[0, 0]]).abs() < 1e-9,
            "reset durumu temizlemeli"
        );
    }

    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn test_sgd() {
        let mut weights = array![[1.0, 2.0], [3.0, 4.0]];
        let mut biases = array![[0.5, 0.5]];
        let grad_weights = array![[0.1, 0.2], [0.3, 0.4]];
        let grad_biases = array![[0.05, 0.05]];

        let sgd = SGD::new(0.1, None, false);
        sgd.update(
            &mut weights,
            &mut biases,
            &grad_weights.view(),
            &grad_biases.view(),
        )
        .unwrap();

        // weights -= lr * grad_weights
        assert_abs_diff_eq!(weights[[0, 0]], 0.99, epsilon = 1e-5);
        assert_abs_diff_eq!(weights[[0, 1]], 1.98, epsilon = 1e-5);
        assert_abs_diff_eq!(weights[[1, 0]], 2.97, epsilon = 1e-5);
        assert_abs_diff_eq!(weights[[1, 1]], 3.96, epsilon = 1e-5);

        // biases -= lr * grad_biases
        assert_abs_diff_eq!(biases[[0, 0]], 0.495, epsilon = 1e-5);
        assert_abs_diff_eq!(biases[[0, 1]], 0.495, epsilon = 1e-5);
    }

    #[test]
    fn test_sgd_momentum() {
        let mut weights = array![[1.0, 2.0], [3.0, 4.0]];
        let mut biases = array![[0.5, 0.5]];
        let grad_weights = array![[0.1, 0.2], [0.3, 0.4]];
        let grad_biases = array![[0.05, 0.05]];

        let sgd = SGD::new(0.1, Some(0.9), false);
        sgd.update(
            &mut weights,
            &mut biases,
            &grad_weights.view(),
            &grad_biases.view(),
        )
        .unwrap();

        // Momentum için ilk adım: v = -lr * grad
        // weights += v
        assert_abs_diff_eq!(weights[[0, 0]], 0.99, epsilon = 1e-5);
        assert_abs_diff_eq!(weights[[0, 1]], 1.98, epsilon = 1e-5);
        assert_abs_diff_eq!(weights[[1, 0]], 2.97, epsilon = 1e-5);
        assert_abs_diff_eq!(weights[[1, 1]], 3.96, epsilon = 1e-5);
    }

    #[test]
    fn test_adam() {
        let mut weights = array![[1.0, 2.0], [3.0, 4.0]];
        let mut biases = array![[0.5, 0.5]];
        let grad_weights = array![[0.1, 0.2], [0.3, 0.4]];
        let grad_biases = array![[0.05, 0.05]];

        let adam = Adam::new(0.001, 0.9, 0.999, 1e-8);
        adam.update(
            &mut weights,
            &mut biases,
            &grad_weights.view(),
            &grad_biases.view(),
        )
        .unwrap();

        // Adam ilk adımda değişiklik küçük olacaktır
        // Sadece bir şeylerin değiştiğini kontrol edelim
        assert!(weights[[0, 0]] < 1.0);
        assert!(weights[[0, 1]] < 2.0);
        assert!(weights[[1, 0]] < 3.0);
        assert!(weights[[1, 1]] < 4.0);
    }

    #[test]
    fn test_adamw() {
        let mut weights = array![[1.0, 2.0], [3.0, 4.0]];
        let mut biases = array![[0.5, 0.5]];
        let grad_weights = array![[0.1, 0.2], [0.3, 0.4]];
        let grad_biases = array![[0.05, 0.05]];

        let adamw = AdamW::new(0.001, 0.9, 0.999, 1e-8, 0.01);
        adamw
            .update(
                &mut weights,
                &mut biases,
                &grad_weights.view(),
                &grad_biases.view(),
            )
            .unwrap();

        // AdamW ilk adımda değişiklik küçük olacaktır
        // Sadece bir şeylerin değiştiğini kontrol edelim
        assert!(weights[[0, 0]] < 1.0);
        assert!(weights[[0, 1]] < 2.0);
        assert!(weights[[1, 0]] < 3.0);
        assert!(weights[[1, 1]] < 4.0);
    }

    #[test]
    fn test_rmsprop() {
        let mut weights = array![[1.0, 2.0], [3.0, 4.0]];
        let mut biases = array![[0.5, 0.5]];
        let grad_weights = array![[0.1, 0.2], [0.3, 0.4]];
        let grad_biases = array![[0.05, 0.05]];

        let rmsprop = RMSProp::new(0.001, 0.9, 1e-8);
        rmsprop
            .update(
                &mut weights,
                &mut biases,
                &grad_weights.view(),
                &grad_biases.view(),
            )
            .unwrap();

        // RMSProp ilk adımda değişiklik küçük olacaktır
        // Sadece bir şeylerin değiştiğini kontrol edelim
        assert!(weights[[0, 0]] < 1.0);
        assert!(weights[[0, 1]] < 2.0);
        assert!(weights[[1, 0]] < 3.0);
        assert!(weights[[1, 1]] < 4.0);
    }

    #[test]
    fn test_optimizer_factory() {
        let sgd = create_optimizer("sgd").unwrap();
        assert_eq!(sgd.learning_rate(), 0.01);

        let adam = create_optimizer("adam").unwrap();
        assert_eq!(adam.learning_rate(), 0.001);

        let adamw = create_optimizer("adamw").unwrap();
        assert_eq!(adamw.learning_rate(), 0.001);

        let rmsprop = create_optimizer("rmsprop").unwrap();
        assert_eq!(rmsprop.learning_rate(), 0.001);

        let result = create_optimizer("unknown");
        assert!(result.is_err());
    }

    #[test]
    fn test_optimizer_from_params() {
        let sgd =
            create_optimizer_from_params("sgd", 0.05, Some(0.9), None, None, None, None).unwrap();
        assert_eq!(sgd.learning_rate(), 0.05);

        let adam = create_optimizer_from_params(
            "adam",
            0.01,
            None,
            Some(0.8),
            Some(0.99),
            Some(1e-6),
            None,
        )
        .unwrap();
        assert_eq!(adam.learning_rate(), 0.01);

        let adamw =
            create_optimizer_from_params("adamw", 0.02, None, None, None, None, Some(0.005))
                .unwrap();
        assert_eq!(adamw.learning_rate(), 0.02);

        let rmsprop =
            create_optimizer_from_params("rmsprop", 0.03, None, Some(0.85), None, Some(1e-7), None)
                .unwrap();
        assert_eq!(rmsprop.learning_rate(), 0.03);
    }
}

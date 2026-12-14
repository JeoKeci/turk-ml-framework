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
    /// Hızlar (momentum için)
    velocity_weights: Option<Array2<Float>>,
    /// Hızlar (bias için)
    velocity_biases: Option<Array2<Float>>,
    /// İterasyon sayısı
    iterations: usize,
    /// Öğrenme oranının azalma oranı
    decay: Float,
    /// Katman başına durum (eğitim sırasında tutulur, kaydedilmez)
    #[serde(skip)]
    durum: HashMap<usize, Momentler>,
}

impl SGD {
    /// Yeni bir SGD optimizer oluşturur
    pub fn new(learning_rate: Float, momentum: Option<Float>, nesterov: bool) -> Self {
        Self {
            learning_rate,
            momentum,
            nesterov,
            velocity_weights: None,
            velocity_biases: None,
            iterations: 0,
            decay: 0.0,
            durum: HashMap::new(),
        }
    }

    /// Varsayılan parametrelerle yeni bir SGD optimizer oluşturur
    pub fn default() -> Self {
        Self::new(0.01, None, false)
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
        let lr = self.learning_rate / (1.0 + self.decay * self.iterations as Float);
        if katman == 0 {
            self.iterations += 1;
        }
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

    fn update(
        &self,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        // Boyut kontrolü
        if weights.shape() != grad_weights.shape() {
            return Err(TurkError::shape_mismatch(&format!(
                "Ağırlık ve gradyan boyutları uyuşmuyor: {:?} vs {:?}",
                weights.shape(),
                grad_weights.shape()
            )));
        }

        if biases.shape() != grad_biases.shape() {
            return Err(TurkError::shape_mismatch(&format!(
                "Bias ve gradyan boyutları uyuşmuyor: {:?} vs {:?}",
                biases.shape(),
                grad_biases.shape()
            )));
        }

        // Öğrenme oranını hesapla (decay ile)
        let actual_lr = self.learning_rate / (1.0 + self.decay * self.iterations as Float);

        // Gradyanları öğrenme oranıyla çarp
        let weight_updates = grad_weights * actual_lr;
        let bias_updates = grad_biases * actual_lr;

        // Momentum kullanılıyorsa
        if let Some(momentum) = self.momentum {
            let mut self_mut = self.clone();

            // Velocity'i ilk kez oluştur (lazy initialization)
            if self_mut.velocity_weights.is_none() {
                self_mut.velocity_weights = Some(Array2::zeros(weights.dim()));
            }

            if self_mut.velocity_biases.is_none() {
                self_mut.velocity_biases = Some(Array2::zeros(biases.dim()));
            }

            let v_w = self_mut.velocity_weights.as_mut().unwrap();
            let v_b = self_mut.velocity_biases.as_mut().unwrap();

            // Nesterov momentum kullanılıyorsa
            if self.nesterov {
                // v = momentum * v - lr * grad
                *v_w = &(v_w.clone() * momentum) - &weight_updates;
                *v_b = &(v_b.clone() * momentum) - &bias_updates;

                // params = params + momentum * v - lr * grad
                *weights = &*weights + &(&*v_w * momentum) - &weight_updates;
                *biases = &*biases + &(&*v_b * momentum) - &bias_updates;
            } else {
                // v = momentum * v - lr * grad
                *v_w = &(v_w.clone() * momentum) - &weight_updates;
                *v_b = &(v_b.clone() * momentum) - &bias_updates;

                // params = params + v
                *weights = &*weights + &*v_w;
                *biases = &*biases + &*v_b;
            }
        } else {
            // Normal SGD: params = params - lr * grad
            *weights = &*weights - &weight_updates;
            *biases = &*biases - &bias_updates;
        }

        Ok(())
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
        self.durum.clear();
        self.velocity_weights = None;
        self.velocity_biases = None;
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
    /// İlk moment (weights)
    m_weights: Option<Array2<Float>>,
    /// İlk moment (biases)
    m_biases: Option<Array2<Float>>,
    /// İkinci moment (weights)
    v_weights: Option<Array2<Float>>,
    /// İkinci moment (biases)
    v_biases: Option<Array2<Float>>,
    /// Adım sayacı
    t: usize,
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
            m_weights: None,
            m_biases: None,
            v_weights: None,
            v_biases: None,
            t: 0,
            durum: HashMap::new(),
        }
    }

    /// Varsayılan parametrelerle yeni bir Adam optimizer oluşturur
    pub fn default() -> Self {
        Self::new(0.001, 0.9, 0.999, 1e-8)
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

    fn update(
        &self,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        // Boyut kontrolü
        if weights.shape() != grad_weights.shape() {
            return Err(TurkError::shape_mismatch(&format!(
                "Ağırlık ve gradyan boyutları uyuşmuyor: {:?} vs {:?}",
                weights.shape(),
                grad_weights.shape()
            )));
        }

        if biases.shape() != grad_biases.shape() {
            return Err(TurkError::shape_mismatch(&format!(
                "Bias ve gradyan boyutları uyuşmuyor: {:?} vs {:?}",
                biases.shape(),
                grad_biases.shape()
            )));
        }

        let mut self_mut = self.clone();
        self_mut.t += 1;

        // İlk momenti ilk kez oluştur
        if self_mut.m_weights.is_none() {
            self_mut.m_weights = Some(Array2::zeros(weights.dim()));
        }

        if self_mut.m_biases.is_none() {
            self_mut.m_biases = Some(Array2::zeros(biases.dim()));
        }

        // İkinci momenti ilk kez oluştur
        if self_mut.v_weights.is_none() {
            self_mut.v_weights = Some(Array2::zeros(weights.dim()));
        }

        if self_mut.v_biases.is_none() {
            self_mut.v_biases = Some(Array2::zeros(biases.dim()));
        }

        let m_w = self_mut.m_weights.as_mut().unwrap();
        let m_b = self_mut.m_biases.as_mut().unwrap();
        let v_w = self_mut.v_weights.as_mut().unwrap();
        let v_b = self_mut.v_biases.as_mut().unwrap();

        // İlk moment güncellemesi (momentumlu gradyan)
        *m_w = &(m_w.clone() * self.beta1) + &(grad_weights * (1.0 - self.beta1));
        *m_b = &(m_b.clone() * self.beta1) + &(grad_biases * (1.0 - self.beta1));

        // İkinci moment güncellemesi (gradyanın karesi)
        *v_w = &(v_w.clone() * self.beta2) + &(grad_weights.mapv(|g| g * g) * (1.0 - self.beta2));
        *v_b = &(v_b.clone() * self.beta2) + &(grad_biases.mapv(|g| g * g) * (1.0 - self.beta2));

        // Bias düzeltmesi
        let m_w_hat = &*m_w / (1.0 - self.beta1.powi(self_mut.t as i32));
        let m_b_hat = &*m_b / (1.0 - self.beta1.powi(self_mut.t as i32));
        let v_w_hat = &*v_w / (1.0 - self.beta2.powi(self_mut.t as i32));
        let v_b_hat = &*v_b / (1.0 - self.beta2.powi(self_mut.t as i32));

        // Parametre güncellemesi
        *weights = &*weights
            - (self.learning_rate * &m_w_hat / &(v_w_hat.mapv(|v| v.sqrt()) + self.epsilon));
        *biases = &*biases
            - (self.learning_rate * &m_b_hat / &(v_b_hat.mapv(|v| v.sqrt()) + self.epsilon));

        Ok(())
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
        self.m_weights = None;
        self.m_biases = None;
        self.v_weights = None;
        self.v_biases = None;
        self.t = 0;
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
    /// İlk moment (weights)
    m_weights: Option<Array2<Float>>,
    /// İlk moment (biases)
    m_biases: Option<Array2<Float>>,
    /// İkinci moment (weights)
    v_weights: Option<Array2<Float>>,
    /// İkinci moment (biases)
    v_biases: Option<Array2<Float>>,
    /// Adım sayacı
    t: usize,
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
            m_weights: None,
            m_biases: None,
            v_weights: None,
            v_biases: None,
            t: 0,
            durum: HashMap::new(),
        }
    }

    /// Varsayılan parametrelerle yeni bir AdamW optimizer oluşturur
    pub fn default() -> Self {
        Self::new(0.001, 0.9, 0.999, 1e-8, 0.01)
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

    fn update(
        &self,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        // Boyut kontrolü
        if weights.shape() != grad_weights.shape() {
            return Err(TurkError::shape_mismatch(&format!(
                "Ağırlık ve gradyan boyutları uyuşmuyor: {:?} vs {:?}",
                weights.shape(),
                grad_weights.shape()
            )));
        }

        if biases.shape() != grad_biases.shape() {
            return Err(TurkError::shape_mismatch(&format!(
                "Bias ve gradyan boyutları uyuşmuyor: {:?} vs {:?}",
                biases.shape(),
                grad_biases.shape()
            )));
        }

        let mut self_mut = self.clone();
        self_mut.t += 1;

        // İlk momenti ilk kez oluştur
        if self_mut.m_weights.is_none() {
            self_mut.m_weights = Some(Array2::zeros(weights.dim()));
        }

        if self_mut.m_biases.is_none() {
            self_mut.m_biases = Some(Array2::zeros(biases.dim()));
        }

        // İkinci momenti ilk kez oluştur
        if self_mut.v_weights.is_none() {
            self_mut.v_weights = Some(Array2::zeros(weights.dim()));
        }

        if self_mut.v_biases.is_none() {
            self_mut.v_biases = Some(Array2::zeros(biases.dim()));
        }

        let m_w = self_mut.m_weights.as_mut().unwrap();
        let m_b = self_mut.m_biases.as_mut().unwrap();
        let v_w = self_mut.v_weights.as_mut().unwrap();
        let v_b = self_mut.v_biases.as_mut().unwrap();

        // Ağırlık bozunumu (weight decay) uygulaması - AdamW'nin özelliği
        let weight_decay_term = &*weights * self.weight_decay;

        // İlk moment güncellemesi (momentumlu gradyan)
        *m_w = &(m_w.clone() * self.beta1) + &(grad_weights * (1.0 - self.beta1));
        *m_b = &(m_b.clone() * self.beta1) + &(grad_biases * (1.0 - self.beta1));

        // İkinci moment güncellemesi (gradyanın karesi)
        *v_w = &(v_w.clone() * self.beta2) + &(grad_weights.mapv(|g| g * g) * (1.0 - self.beta2));
        *v_b = &(v_b.clone() * self.beta2) + &(grad_biases.mapv(|g| g * g) * (1.0 - self.beta2));

        // Bias düzeltmesi
        let m_w_hat = &*m_w / (1.0 - self.beta1.powi(self_mut.t as i32));
        let m_b_hat = &*m_b / (1.0 - self.beta1.powi(self_mut.t as i32));
        let v_w_hat = &*v_w / (1.0 - self.beta2.powi(self_mut.t as i32));
        let v_b_hat = &*v_b / (1.0 - self.beta2.powi(self_mut.t as i32));

        // Parametre güncellemesi (AdamW'ye özel olarak weight decay terimi eklenmiş)
        *weights = &*weights
            - (self.learning_rate
                * (&m_w_hat / &(v_w_hat.mapv(|v| v.sqrt()) + self.epsilon) + &weight_decay_term));
        *biases = &*biases
            - (self.learning_rate * &m_b_hat / &(v_b_hat.mapv(|v| v.sqrt()) + self.epsilon));

        Ok(())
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
        self.m_weights = None;
        self.m_biases = None;
        self.v_weights = None;
        self.v_biases = None;
        self.t = 0;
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
    /// Kare gradyan ortalaması (weights)
    cache_weights: Option<Array2<Float>>,
    /// Kare gradyan ortalaması (biases)
    cache_biases: Option<Array2<Float>>,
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
            cache_weights: None,
            cache_biases: None,
            durum: HashMap::new(),
        }
    }

    /// Varsayılan parametrelerle yeni bir RMSProp optimizer oluşturur
    pub fn default() -> Self {
        Self::new(0.001, 0.9, 1e-8)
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

    fn update(
        &self,
        weights: &mut Array2<Float>,
        biases: &mut Array2<Float>,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
    ) -> Result<()> {
        // Boyut kontrolü
        if weights.shape() != grad_weights.shape() {
            return Err(TurkError::shape_mismatch(&format!(
                "Ağırlık ve gradyan boyutları uyuşmuyor: {:?} vs {:?}",
                weights.shape(),
                grad_weights.shape()
            )));
        }

        if biases.shape() != grad_biases.shape() {
            return Err(TurkError::shape_mismatch(&format!(
                "Bias ve gradyan boyutları uyuşmuyor: {:?} vs {:?}",
                biases.shape(),
                grad_biases.shape()
            )));
        }

        // Cache'i ilk kez oluştur (lazy initialization)
        let mut self_mut = self.clone();

        if self_mut.cache_weights.is_none() {
            self_mut.cache_weights = Some(Array2::zeros(weights.dim()));
        }

        if self_mut.cache_biases.is_none() {
            self_mut.cache_biases = Some(Array2::zeros(biases.dim()));
        }

        let cache_w = self_mut.cache_weights.as_mut().unwrap();
        let cache_b = self_mut.cache_biases.as_mut().unwrap();

        // Cache güncellemesi (gradyanın karesi)
        *cache_w =
            &(cache_w.clone() * self.decay) + &(grad_weights.mapv(|g| g * g) * (1.0 - self.decay));
        *cache_b =
            &(cache_b.clone() * self.decay) + &(grad_biases.mapv(|g| g * g) * (1.0 - self.decay));

        // Parametre güncellemesi
        *weights = &*weights
            - &(self.learning_rate * grad_weights / &(cache_w.mapv(|c| (c + self.epsilon).sqrt())));
        *biases = &*biases
            - &(self.learning_rate * grad_biases / &(cache_b.mapv(|c| (c + self.epsilon).sqrt())));

        Ok(())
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
        self.cache_weights = None;
        self.cache_biases = None;
    }

    fn clone_box(&self) -> Box<dyn Optimizer> {
        Box::new(self.clone())
    }

    fn optimizer_type(&self) -> &'static str {
        "RMSProp"
    }
}

/// Optimizer tipine göre optimizer oluşturur
pub fn create_optimizer(optimizer_type: &str) -> Result<Box<dyn Optimizer>> {
    match optimizer_type.to_lowercase().as_str() {
        "sgd" => Ok(Box::new(SGD::default())),
        "adam" => Ok(Box::new(Adam::default())),
        "adamw" => Ok(Box::new(AdamW::default())),
        "rmsprop" => Ok(Box::new(RMSProp::default())),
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

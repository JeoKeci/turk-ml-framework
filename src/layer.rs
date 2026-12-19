use crate::aktivasyon::Activation;
use crate::error::{Result, TurkError};
use crate::initializers::{GlorotUniform, Initializer, Zeros};
use log::{debug, warn};
use ndarray::{Array2, ArrayView2, Axis, Zip};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;

/// Katman özellikleri
use crate::dtype::Float;

/// Geri yayılım sonucu: girdi, ağırlık ve bias gradyanları.
pub type KatmanGradyanlari = (Array2<Float>, Array2<Float>, Array2<Float>);

pub trait Layer: fmt::Debug + Send + Sync {
    /// İleri yayılım
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>>;

    /// Geri yayılım
    fn backward(
        &self,
        input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)>;

    /// Ağırlıkları ve bias değerlerini günceller
    fn update(
        &mut self,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
        learning_rate: Float,
    ) -> Result<()>;

    /// Ağırlıkları döndürür
    fn get_weights(&self) -> Result<Array2<Float>>;

    /// Bias değerlerini döndürür
    fn get_biases(&self) -> Result<Array2<Float>>;

    /// Aktivasyon fonksiyonunu döndürür
    fn activation_type(&self) -> Activation;

    /// Katman tipini döndürür
    fn layer_type(&self) -> &'static str;

    /// Giriş boyutunu döndürür
    fn input_size(&self) -> usize;

    /// Çıkış boyutunu döndürür
    fn output_size(&self) -> usize;

    /// Eğitilebilir parametrelerin sayısını döndürür
    fn param_count(&self) -> usize;

    /// Eğitim/çıkarım modunu ayarlar
    fn set_trainable(&mut self, trainable: bool);

    /// Katmanın eğitilebilir olup olmadığını döndürür
    fn is_trainable(&self) -> bool;

    /// Dropout / BatchNorm için eğitim vs çıkarım modu.
    /// Varsayılan: no-op (Dense vb.).
    fn set_training(&mut self, _training: bool) {}

    /// Katmanı klonlar
    fn clone_box(&self) -> Box<dyn Layer>;

    /// Katmanı sıfırlar
    fn reset(&mut self);

    /// Ağırlıkları vektör olarak döndürür (serileştirme için)
    fn weights_as_vec(&self) -> Vec<Float>;

    /// Bias değerlerini vektör olarak döndürür (serileştirme için)
    fn biases_as_vec(&self) -> Vec<Float>;

    /// Dropout oranını döndürür (eğer varsa)
    fn dropout_rate(&self) -> Option<Float>;

    /// Batch normalizasyon kullanılıp kullanılmadığını döndürür
    fn use_batch_norm(&self) -> Option<bool>;

    /// Ağırlık değerlerini ayarlar
    fn set_weights(&mut self, weights: &ArrayView2<Float>) -> Result<()>;

    /// Bias değerlerini ayarlar
    fn set_biases(&mut self, biases: &ArrayView2<Float>) -> Result<()>;

    /// Display için kullanılacak metod
    fn to_string(&self) -> String {
        format!("Layer: {}", self.layer_type())
    }

    /// Serileştirme için ek sayısal metadata (CNN boyutları vb.)
    fn layer_metadata(&self) -> HashMap<String, Float> {
        HashMap::new()
    }

    /// Kayıbın aktivasyon girdisine (z) göre gradyanı hazır verildiğinde geri
    /// yayılım; aktivasyon türevi atlanır. Model bunu softmax + çapraz entropi
    /// ve sigmoid + ikili çapraz entropi için kullanır (`Loss::logit_gradyani`).
    /// Varsayılan `None`: katman bunu desteklemez, model `backward`'a düşer.
    fn backward_logit(
        &self,
        _input: &ArrayView2<Float>,
        _grad_z: &ArrayView2<Float>,
    ) -> Option<Result<KatmanGradyanlari>> {
        None
    }

    /// Katman, çıkarım modunda [`Layer::gpu_ileri`] ile tamamen GPU'da
    /// çalışabilir mi? Varsayılan: hayır (model o zaman CPU yolunu kullanır;
    /// matris çarpımları yine etkin cihazda yapılır).
    #[cfg(feature = "gpu")]
    fn gpu_destekler(&self) -> bool {
        false
    }

    /// GPU'da eğitim için katmanın tarifi (ağırlıkların kopyası dahil). `None`:
    /// katman GPU'da eğitilemez, model o zaman katman katman eğitilir.
    #[cfg(feature = "gpu")]
    fn gpu_egitim_tarifi(&self) -> Option<crate::hesap::gpu::egitim::KatmanTarifi> {
        None
    }

    /// Çıkarım ileri geçişi, veri GPU'da kalarak. Yalnızca
    /// [`Layer::gpu_destekler`] `true` döndüğünde çağrılır.
    #[cfg(feature = "gpu")]
    fn gpu_ileri(
        &mut self,
        _oturum: &mut crate::hesap::gpu::GpuOturum,
        _girdi: &crate::hesap::gpu::GpuTensor,
    ) -> Result<crate::hesap::gpu::GpuTensor> {
        Err(TurkError::LayerError(format!(
            "{} katmanının GPU ileri geçişi yok",
            self.layer_type()
        )))
    }
}

impl Clone for Box<dyn Layer> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

/// Tam bağlantılı (Dense) katman
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dense {
    pub weights: Array2<Float>,
    pub biases: Array2<Float>,
    pub activation: Activation,
    pub input_shape: Option<(usize, usize)>,
    pub output_shape: Option<(usize, usize)>,
    pub kernel_initializer: String,
    pub bias_initializer: String,
    pub dropout_rate: Float,
    pub trainable: bool,
    pub batch_norm: bool,
    /// Son ileri geçişin girdisi ve aktivasyon öncesi değeri. Geri yayılım
    /// aynı girdiyle çağrılırsa `x·W + b` yeniden hesaplanmaz. Ağırlıklar
    /// `set_weights`, `set_biases` ya da `update` ile değişince silinir;
    /// `weights` alanını doğrudan değiştiren kod `forward`'ı yeniden çağırmalı.
    #[serde(skip)]
    onbellek: Option<(Array2<Float>, Array2<Float>)>,
    /// GPU'ya yüklenmiş ağırlıklar (içerik parmak iziyle doğrulanır; ağırlık
    /// nasıl değişirse değişsin bayat kopya kullanılmaz).
    #[cfg(feature = "gpu")]
    #[serde(skip)]
    gpu_agirlik: Option<crate::hesap::gpu::GpuAgirliklari>,
}

impl Dense {
    /// Yeni bir Dense katmanı oluşturur
    pub fn new(
        input_size: usize,
        output_size: usize,
        activation: Activation,
        kernel_initializer: Box<dyn Initializer>,
        bias_initializer: Box<dyn Initializer>,
        use_bias: bool,
    ) -> Result<Self> {
        if input_size == 0 || output_size == 0 {
            return Err(TurkError::LayerError(format!(
                "Yoğun katman boyutları sıfır olamaz: girdi={input_size}, çıktı={output_size}"
            )));
        }
        let weights = kernel_initializer.initialize((input_size, output_size))?;
        let biases = if use_bias {
            bias_initializer.initialize((1, output_size))?
        } else {
            Array2::zeros((1, output_size))
        };

        Ok(Self {
            weights,
            biases,
            activation,
            input_shape: None,
            output_shape: None,
            kernel_initializer: "glorot_uniform".to_string(),
            bias_initializer: "zeros".to_string(),
            dropout_rate: 0.0,
            trainable: true,
            batch_norm: false,
            onbellek: None,
            #[cfg(feature = "gpu")]
            gpu_agirlik: None,
        })
    }

    /// Aktivasyon girdisine göre gradyandan (`dz`) girdi, ağırlık ve bias
    /// gradyanları, etkin cihazda.
    fn dz_gradyanlari(
        &self,
        input: &ArrayView2<Float>,
        dz: &ArrayView2<Float>,
    ) -> Result<KatmanGradyanlari> {
        let grad_weights = crate::hesap::carp(&input.t(), dz)?;
        let grad_biases = dz.sum_axis(Axis(0)).insert_axis(Axis(0));
        let grad_input = crate::hesap::carp(dz, &self.weights.t())?;
        Ok((grad_input, grad_weights, grad_biases))
    }
}

impl Layer for Dense {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        // Boyut kontrolü
        if input.ncols() != self.weights.nrows() {
            return Err(TurkError::shape_mismatch(&format!(
                "Dense katmanı forward geçişinde boyut uyuşmazlığı: giriş = {}, ağırlıklar = {}",
                input.ncols(),
                self.weights.nrows()
            )));
        }

        // X·W + b, etkin cihazda (bkz. crate::hesap)
        let z = crate::hesap::carp(input, &self.weights.view())? + &self.biases;
        let activated = self.activation.forward(&z);
        self.onbellek = Some((input.to_owned(), z));

        Ok(activated)
    }

    fn backward(
        &self,
        input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        // Aktivasyon girdisi: son ileri geçiş aynı girdiyle yapıldıysa oradan
        // alınır (bir matris çarpımı tasarrufu), yoksa yeniden hesaplanır.
        let yeniden;
        let z = match &self.onbellek {
            Some((x, z)) if x.view() == *input && z.nrows() == input.nrows() => z,
            _ => {
                yeniden = crate::hesap::carp(input, &self.weights.view())? + &self.biases;
                &yeniden
            }
        };

        // Aktivasyon türevi - paralelleştirelim
        let mut dz = Array2::zeros(z.dim());

        match self.activation {
            // Basit aktivasyonlar için doğrudan paralelleştirilmiş hesaplama
            Activation::Relu => {
                Zip::from(&mut dz)
                    .and(z)
                    .and(grad_output)
                    .for_each(|dz_val, &z_val, &grad_val| {
                        *dz_val = if z_val > 0.0 { grad_val } else { 0.0 };
                    });
            }
            Activation::Sigmoid => {
                Zip::from(&mut dz)
                    .and(z)
                    .and(grad_output)
                    .for_each(|dz_val, &z_val, &grad_val| {
                        let sigmoid = 1.0 / (1.0 + (-z_val).exp());
                        *dz_val = sigmoid * (1.0 - sigmoid) * grad_val;
                    });
            }
            Activation::Tanh => {
                Zip::from(&mut dz)
                    .and(z)
                    .and(grad_output)
                    .for_each(|dz_val, &z_val, &grad_val| {
                        let tanh_val = z_val.tanh();
                        *dz_val = (1.0 - tanh_val * tanh_val) * grad_val;
                    });
            }
            Activation::Linear => {
                dz.assign(grad_output);
            }
            // Diğer aktivasyonlar için normal hesaplayıp sonra çarpalım
            // Diğerleri (softmax'ın tam Jacobian'ı dahil)
            _ => {
                dz = self.activation.geri_yay(z, grad_output);
            }
        }

        self.dz_gradyanlari(input, &dz.view())
    }

    fn backward_logit(
        &self,
        input: &ArrayView2<Float>,
        grad_z: &ArrayView2<Float>,
    ) -> Option<Result<KatmanGradyanlari>> {
        Some(self.dz_gradyanlari(input, grad_z))
    }

    fn update(
        &mut self,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
        learning_rate: Float,
    ) -> Result<()> {
        if !self.is_trainable() {
            return Ok(());
        }

        // Boyut kontrolü
        if grad_weights.dim() != self.weights.dim() {
            return Err(TurkError::shape_mismatch(&format!(
                "Ağırlık güncelleme boyut uyuşmazlığı: gradyan = {:?}, ağırlıklar = {:?}",
                grad_weights.dim(),
                self.weights.dim()
            )));
        }

        if grad_biases.dim() != self.biases.dim() {
            return Err(TurkError::shape_mismatch(&format!(
                "Bias güncelleme boyut uyuşmazlığı: gradyan = {:?}, bias = {:?}",
                grad_biases.dim(),
                self.biases.dim()
            )));
        }

        self.onbellek = None;
        // Güncelleme (SGD)
        self.weights -= &(learning_rate * grad_weights);
        self.biases -= &(learning_rate * grad_biases);

        Ok(())
    }

    fn get_weights(&self) -> Result<Array2<Float>> {
        Ok(self.weights.clone())
    }

    fn get_biases(&self) -> Result<Array2<Float>> {
        Ok(self.biases.clone())
    }

    fn activation_type(&self) -> Activation {
        self.activation
    }

    fn layer_type(&self) -> &'static str {
        "Dense"
    }

    #[cfg(feature = "gpu")]
    fn gpu_destekler(&self) -> bool {
        true
    }

    #[cfg(feature = "gpu")]
    fn gpu_egitim_tarifi(&self) -> Option<crate::hesap::gpu::egitim::KatmanTarifi> {
        Some(crate::hesap::gpu::egitim::KatmanTarifi::Yogun {
            w: self.weights.clone(),
            b: self.biases.clone(),
            akt: self.activation,
            egitilebilir: self.trainable,
        })
    }

    #[cfg(feature = "gpu")]
    fn gpu_ileri(
        &mut self,
        oturum: &mut crate::hesap::gpu::GpuOturum,
        girdi: &crate::hesap::gpu::GpuTensor,
    ) -> Result<crate::hesap::gpu::GpuTensor> {
        if girdi.sutun() != self.weights.nrows() {
            return Err(TurkError::shape_mismatch(&format!(
                "Dense katmanı GPU ileri geçişinde boyut uyuşmazlığı: giriş = {}, ağırlıklar = {}",
                girdi.sutun(),
                self.weights.nrows()
            )));
        }
        // Geri yayılım önbelleği bu girdiye ait değil
        self.onbellek = None;
        let a = crate::hesap::gpu::agirliklari_hazirla(
            &mut self.gpu_agirlik,
            &self.weights.view(),
            &self.biases.view(),
        )?;
        oturum.yogun(girdi, &a.w, &a.b, self.activation)
    }

    fn input_size(&self) -> usize {
        self.weights.nrows()
    }

    fn output_size(&self) -> usize {
        self.weights.ncols()
    }

    fn param_count(&self) -> usize {
        self.weights.len() + self.biases.len()
    }

    fn set_trainable(&mut self, trainable: bool) {
        self.trainable = trainable;
    }

    fn is_trainable(&self) -> bool {
        self.trainable
    }

    fn clone_box(&self) -> Box<dyn Layer> {
        Box::new(self.clone())
    }

    fn reset(&mut self) {
        debug!("Dense katmanı sıfırlanıyor");
        let kernel_initializer = Box::new(GlorotUniform::new());
        let bias_initializer = Box::new(Zeros::new());

        if let Ok(weights) =
            kernel_initializer.initialize((self.weights.nrows(), self.weights.ncols()))
        {
            self.weights = weights;
        }

        if let Ok(biases) = bias_initializer.initialize((1, self.biases.ncols())) {
            self.biases = biases;
        }
    }

    fn weights_as_vec(&self) -> Vec<Float> {
        self.weights.iter().cloned().collect()
    }

    fn biases_as_vec(&self) -> Vec<Float> {
        self.biases.iter().cloned().collect()
    }

    fn dropout_rate(&self) -> Option<Float> {
        if self.dropout_rate > 0.0 {
            Some(self.dropout_rate)
        } else {
            None
        }
    }

    fn use_batch_norm(&self) -> Option<bool> {
        None
    }

    fn set_weights(&mut self, weights: &ArrayView2<Float>) -> Result<()> {
        if weights.dim() != self.weights.dim() {
            return Err(TurkError::shape_mismatch(&format!(
                "Ağırlık ayarlama boyut uyuşmazlığı: yeni = {:?}, mevcut = {:?}",
                weights.dim(),
                self.weights.dim()
            )));
        }
        self.onbellek = None;

        self.weights.assign(weights);
        Ok(())
    }

    fn set_biases(&mut self, biases: &ArrayView2<Float>) -> Result<()> {
        if biases.dim() != self.biases.dim() {
            return Err(TurkError::shape_mismatch(&format!(
                "Bias ayarlama boyut uyuşmazlığı: yeni = {:?}, mevcut = {:?}",
                biases.dim(),
                self.biases.dim()
            )));
        }
        self.onbellek = None;

        self.biases.assign(biases);
        Ok(())
    }
}

impl fmt::Display for Dense {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "Dense({}, {}, {})",
            self.weights.nrows(),
            self.weights.ncols(),
            self.activation
        )
    }
}

/// Dropout katmanı
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dropout {
    pub rate: Float,
    pub mask: Option<Array2<Float>>,
    pub input_shape: Option<(usize, usize)>,
    pub output_shape: Option<(usize, usize)>,
    pub trainable: bool,
    pub training: bool,
}

impl Dropout {
    /// Yeni bir Dropout katmanı oluşturur
    pub fn new(rate: Float) -> Self {
        if !(0.0..1.0).contains(&rate) {
            warn!(
                "Dropout oranı [0, 1) aralığında olmalıdır, alınan: {}",
                rate
            );
        }

        let rate = rate.clamp(0.0, 0.999);

        Self {
            rate,
            mask: None,
            input_shape: None,
            output_shape: None,
            trainable: false,
            training: true,
        }
    }

    /// Eğitim modunu ayarlar
    pub fn set_training(&mut self, training: bool) {
        self.training = training;
    }
}

impl Layer for Dropout {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        if !self.training || self.rate <= 0.0 {
            return Ok(input.to_owned());
        }

        use ndarray_rand::{rand_distr::Uniform, RandomExt};

        // Rastgele maske oluştur
        let mut mask = Array2::random_using(
            input.dim(),
            Uniform::new(0.0, 1.0),
            &mut crate::rastgele::uretec(),
        );

        mask.mapv_inplace(|v| if v > self.rate { 1.0 } else { 0.0 });

        // Ölçeklendirme (eğitim ve çıkarım arasındaki değerleri dengelemek için)
        let scale = 1.0 / (1.0 - self.rate);

        let mut output = Array2::zeros(input.dim());
        Zip::from(&mut output)
            .and(input)
            .and(&mask)
            .for_each(|o, &i, &m| {
                *o = i * m * scale;
            });

        // Maske referansını kaydet
        self.mask = Some(mask);

        Ok(output)
    }

    fn backward(
        &self,
        _input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        if !self.training || self.rate <= 0.0 {
            return Ok((
                grad_output.to_owned(),
                Array2::zeros((0, 0)),
                Array2::zeros((0, 0)),
            ));
        }

        if let Some(ref mask) = self.mask {
            // Aynı maskeyi kullan - paralelleştir
            let scale = 1.0 / (1.0 - self.rate);

            let mut grad_input = Array2::zeros(grad_output.dim());
            Zip::from(&mut grad_input)
                .and(grad_output)
                .and(mask)
                .for_each(|g_i, &g_o, &m| {
                    *g_i = g_o * m * scale;
                });

            // Dropout katmanında eğitilebilir parametre olmadığından,
            // ağırlık ve bias gradyanları boş dizilerdir
            Ok((grad_input, Array2::zeros((0, 0)), Array2::zeros((0, 0))))
        } else {
            Err(TurkError::LayerError(
                "Dropout maskesi oluşturulmamış".to_string(),
            ))
        }
    }

    fn update(
        &mut self,
        _grad_weights: &ArrayView2<Float>,
        _grad_biases: &ArrayView2<Float>,
        _learning_rate: Float,
    ) -> Result<()> {
        // Dropout katmanında eğitilebilir parametre olmadığından güncelleme yapmaz
        Ok(())
    }

    fn get_weights(&self) -> Result<Array2<Float>> {
        // Dropout katmanında ağırlık yoktur
        Ok(Array2::zeros((0, 0)))
    }

    fn get_biases(&self) -> Result<Array2<Float>> {
        // Dropout katmanında bias yoktur
        Ok(Array2::zeros((0, 0)))
    }

    fn activation_type(&self) -> Activation {
        Activation::Linear
    }

    fn layer_type(&self) -> &'static str {
        "Dropout"
    }

    /// Çıkarımda Dropout birim dönüşümdür.
    #[cfg(feature = "gpu")]
    fn gpu_destekler(&self) -> bool {
        !self.training || self.rate <= 0.0
    }

    #[cfg(feature = "gpu")]
    fn gpu_egitim_tarifi(&self) -> Option<crate::hesap::gpu::egitim::KatmanTarifi> {
        Some(crate::hesap::gpu::egitim::KatmanTarifi::Dropout {
            oran: if self.training { self.rate } else { 0.0 },
        })
    }

    #[cfg(feature = "gpu")]
    fn gpu_ileri(
        &mut self,
        _oturum: &mut crate::hesap::gpu::GpuOturum,
        girdi: &crate::hesap::gpu::GpuTensor,
    ) -> Result<crate::hesap::gpu::GpuTensor> {
        Ok(girdi.clone())
    }

    fn input_size(&self) -> usize {
        if let Some((_, cols)) = self.input_shape {
            cols
        } else {
            0
        }
    }

    fn output_size(&self) -> usize {
        if let Some((_, cols)) = self.output_shape {
            cols
        } else {
            0
        }
    }

    fn param_count(&self) -> usize {
        0 // Dropout katmanında eğitilebilir parametre yoktur
    }

    fn set_trainable(&mut self, trainable: bool) {
        self.trainable = trainable;
    }

    fn is_trainable(&self) -> bool {
        self.trainable
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
    }

    fn clone_box(&self) -> Box<dyn Layer> {
        Box::new(self.clone())
    }

    fn reset(&mut self) {
        self.mask = None;
    }

    fn weights_as_vec(&self) -> Vec<Float> {
        Vec::new() // Dropout katmanında ağırlık yoktur
    }

    fn biases_as_vec(&self) -> Vec<Float> {
        Vec::new() // Dropout katmanında bias yoktur
    }

    fn dropout_rate(&self) -> Option<Float> {
        Some(self.rate)
    }

    fn use_batch_norm(&self) -> Option<bool> {
        None
    }

    fn set_weights(&mut self, _weights: &ArrayView2<Float>) -> Result<()> {
        // Dropout katmanında ağırlık olmadığından, işlem yapmaz
        Ok(())
    }

    fn set_biases(&mut self, _biases: &ArrayView2<Float>) -> Result<()> {
        // Dropout katmanında bias olmadığından, işlem yapmaz
        Ok(())
    }
}

impl fmt::Display for Dropout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Dropout(rate={})", self.rate)
    }
}

/// Batch Normalizasyon katmanı
///
/// İleri yayılımda her mini-batch'in özellik bazlı ortalamasını ve varyansını
/// hesaplayarak girdileri normalleştirir, ardından öğrenilebilir gamma (ölçek)
/// ve beta (kaydırma) parametreleri uygular.
///
/// Formül: y = gamma * (x - mu) / sqrt(var + eps) + beta
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchNormalization {
    /// Özellik sayısı (features)
    pub num_features: usize,
    /// Sayısal kararlılık için epsilon
    pub epsilon: Float,
    /// Hareketli ortalama momentum (çıkarım için)
    pub momentum: Float,
    /// Ölçekleme parametresi (gamma), shape: (1, num_features)
    pub gamma: Array2<Float>,
    /// Kaydırma parametresi (beta), shape: (1, num_features)
    pub beta: Array2<Float>,
    /// Hareketli ortalama (çıkarım modu)
    pub running_mean: Array2<Float>,
    /// Hareketli varyans (çıkarım modu)
    pub running_var: Array2<Float>,
    /// Eğitim modu mu?
    pub training: bool,
    /// Eğitilebilir mi?
    pub trainable: bool,
    /// Son forward geçişinin normalize edilmiş çıktısı (backward için)
    #[serde(skip)]
    pub last_x_norm: Option<Array2<Float>>,
    /// Son forward geçişinin standart sapması (backward için)
    #[serde(skip)]
    pub last_std: Option<Array2<Float>>,
    /// Son forward geçişinin batch ortalaması
    #[serde(skip)]
    pub last_mean: Option<Array2<Float>>,
}

impl BatchNormalization {
    /// `num_features` özellik boyutu için yeni bir BatchNormalization katmanı oluşturur.
    pub fn new(num_features: usize) -> Self {
        Self::with_params(num_features, 1e-5, 0.1)
    }

    pub fn with_params(num_features: usize, epsilon: Float, momentum: Float) -> Self {
        Self {
            num_features,
            epsilon,
            momentum,
            gamma: Array2::ones((1, num_features)),
            beta: Array2::zeros((1, num_features)),
            running_mean: Array2::zeros((1, num_features)),
            running_var: Array2::ones((1, num_features)),
            training: true,
            trainable: true,
            last_x_norm: None,
            last_std: None,
            last_mean: None,
        }
    }

    pub fn set_training(&mut self, training: bool) {
        self.training = training;
    }
}

impl Layer for BatchNormalization {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        let (n, d) = input.dim();
        if d != self.num_features {
            return Err(TurkError::shape_mismatch(&format!(
                "BatchNorm: beklenen {d2} özellik, gelen {d}",
                d2 = self.num_features
            )));
        }

        if self.training && n > 1 {
            // Batch ortalaması: shape (1, d)
            let mean = input.mean_axis(Axis(0)).unwrap().insert_axis(Axis(0));

            // Batch varyansı: shape (1, d)
            let diff = input - &mean;
            let var = (&diff * &diff)
                .mean_axis(Axis(0))
                .unwrap()
                .insert_axis(Axis(0));

            let std = (&var + self.epsilon).mapv(Float::sqrt);
            let x_norm = &diff / &std;

            // Hareketli istatistikleri güncelle
            self.running_mean = &self.running_mean * (1.0 - self.momentum) + &mean * self.momentum;
            self.running_var = &self.running_var * (1.0 - self.momentum) + &var * self.momentum;

            // Geri yayılım için sakla
            self.last_x_norm = Some(x_norm.clone());
            self.last_std = Some(std);
            self.last_mean = Some(mean);

            Ok(&x_norm * &self.gamma + &self.beta)
        } else {
            // Çıkarım modu ya da tek örnekli eğitim batch'i: hareketli istatistikler.
            let std = (&self.running_var + self.epsilon).mapv(Float::sqrt);
            let x_norm = (input - &self.running_mean) / &std;
            if self.training {
                // Tek örnekli batch'te (ör. veri sayısı batch'e bölünmediğinde son
                // batch) backward bu forward'ın değerleriyle çalışmalı; önceki
                // batch'in önbelleği kalırsa gradyan satır sayısı tutmaz.
                // `last_mean = None`: istatistikler sabit, batch terimleri yok.
                self.last_x_norm = Some(x_norm.clone());
                self.last_std = Some(std);
                self.last_mean = None;
            }
            Ok(&x_norm * &self.gamma + &self.beta)
        }
    }

    fn backward(
        &self,
        _input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        let n = grad_output.nrows() as Float;

        let x_norm = self.last_x_norm.as_ref().ok_or_else(|| {
            TurkError::LayerError("BatchNorm: forward çağrılmadan backward yapılamaz".into())
        })?;
        let std = self.last_std.as_ref().ok_or_else(|| {
            TurkError::LayerError("BatchNorm: standart sapma kaydedilmemiş".into())
        })?;

        // gamma gradyanı: sum(grad * x_norm, axis=0), shape (1, d)
        let d_gamma = (grad_output * x_norm)
            .sum_axis(Axis(0))
            .insert_axis(Axis(0));

        // beta gradyanı: sum(grad, axis=0), shape (1, d)
        let d_beta = grad_output.sum_axis(Axis(0)).insert_axis(Axis(0));

        // Giriş gradyanı: standart BN backward formülü
        // d_x_norm = grad * gamma
        let d_x_norm = grad_output * &self.gamma;

        // Hareketli (sabit) istatistiklerle yapılan forward: y = gamma·(x−μ)/σ + β,
        // μ ve σ girdiye bağlı değil.
        if self.last_mean.is_none() {
            return Ok((&d_x_norm / std, d_gamma, d_beta));
        }

        // d_var = sum(d_x_norm * (x - mu) * -0.5 * std^{-3}, axis=0)
        let d_var = (&d_x_norm * x_norm * (-0.5 / std))
            .sum_axis(Axis(0))
            .insert_axis(Axis(0));

        // d_mu = sum(d_x_norm * -1/std, axis=0) + d_var * mean(-2*(x-mu))
        let d_mu = (&d_x_norm / (-std)).sum_axis(Axis(0)).insert_axis(Axis(0));

        // grad_input = d_x_norm/std + d_var * 2*(x-mu)/n + d_mu/n
        let grad_input = &d_x_norm / std + &d_var * x_norm * (2.0 / n) + &d_mu / n;

        // d_gamma shape: (1, d) — biases slot olarak d_beta kullanıyoruz
        Ok((grad_input, d_gamma, d_beta))
    }

    fn update(
        &mut self,
        grad_gamma: &ArrayView2<Float>,
        grad_beta: &ArrayView2<Float>,
        learning_rate: Float,
    ) -> Result<()> {
        if !self.trainable {
            return Ok(());
        }
        self.gamma = &self.gamma - &(grad_gamma * learning_rate);
        self.beta = &self.beta - &(grad_beta * learning_rate);
        Ok(())
    }

    fn get_weights(&self) -> Result<Array2<Float>> {
        Ok(self.gamma.clone())
    }
    fn get_biases(&self) -> Result<Array2<Float>> {
        Ok(self.beta.clone())
    }

    fn set_weights(&mut self, w: &ArrayView2<Float>) -> Result<()> {
        self.gamma = w.to_owned();
        Ok(())
    }
    fn set_biases(&mut self, b: &ArrayView2<Float>) -> Result<()> {
        self.beta = b.to_owned();
        Ok(())
    }

    fn activation_type(&self) -> Activation {
        Activation::Linear
    }
    fn layer_type(&self) -> &'static str {
        "BatchNormalization"
    }

    fn input_size(&self) -> usize {
        self.num_features
    }
    fn output_size(&self) -> usize {
        self.num_features
    }

    fn param_count(&self) -> usize {
        self.num_features * 2
    }

    fn set_trainable(&mut self, t: bool) {
        self.trainable = t;
    }
    fn is_trainable(&self) -> bool {
        self.trainable
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
    }

    fn clone_box(&self) -> Box<dyn Layer> {
        Box::new(self.clone())
    }
    fn reset(&mut self) {
        self.last_x_norm = None;
        self.last_std = None;
        self.last_mean = None;
    }

    fn weights_as_vec(&self) -> Vec<Float> {
        self.gamma.iter().copied().collect()
    }
    fn biases_as_vec(&self) -> Vec<Float> {
        self.beta.iter().copied().collect()
    }

    /// Hareketli ortalama/varyans da kaydedilir: bunlar olmadan yüklenen model
    /// çıkarımda eğitilmemiş istatistiklerle (0 / 1) çalışır ve tahminler değişir.
    fn layer_metadata(&self) -> HashMap<String, Float> {
        let mut m = HashMap::new();
        m.insert("bn_epsilon".into(), self.epsilon);
        m.insert("bn_momentum".into(), self.momentum);
        for (i, v) in self.running_mean.iter().enumerate() {
            m.insert(format!("bn_ort_{i}"), *v);
        }
        for (i, v) in self.running_var.iter().enumerate() {
            m.insert(format!("bn_var_{i}"), *v);
        }
        m
    }

    fn dropout_rate(&self) -> Option<Float> {
        None
    }
    fn use_batch_norm(&self) -> Option<bool> {
        Some(true)
    }
}

impl fmt::Display for BatchNormalization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BatchNormalization(features={}, eps={}, momentum={})",
            self.num_features, self.epsilon, self.momentum
        )
    }
}

/// Kelime gömme (Embedding) katmanı — lookup tablosu.
///
/// Girdi: `(batch, sekans)` tamsayı token indeksleri (Float olarak).
/// Çıktı: `(batch, sekans * boyut)` — her token için `boyut` boyutlu vektör ardışık yazılır.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Embedding {
    pub kelime_sayisi: usize,
    pub boyut: usize,
    pub sekans: usize,
    pub weights: Array2<Float>,
    pub trainable: bool,
    /// Kimlik 0 (`<dolgu>`) her zaman sıfır vektör verir ve öğrenilmez.
    /// Böylece sonraki `dikkat(..., maske=evet)` dolgu adımlarını tanır.
    #[serde(default)]
    pub dolgu: bool,
    #[serde(skip)]
    last_indices: Option<Array2<usize>>,
}

impl Embedding {
    pub fn new(kelime_sayisi: usize, boyut: usize, sekans: usize) -> Result<Self> {
        if kelime_sayisi == 0 || boyut == 0 || sekans == 0 {
            return Err(TurkError::LayerError(
                "Embedding: kelime_sayisi, boyut ve sekans sıfır olamaz".into(),
            ));
        }
        let init = GlorotUniform::new();
        let weights = init.initialize((kelime_sayisi, boyut))?;
        Ok(Self {
            kelime_sayisi,
            boyut,
            sekans,
            weights,
            trainable: true,
            dolgu: false,
            last_indices: None,
        })
    }

    pub fn yeni(kelime_sayisi: usize, boyut: usize) -> Result<Self> {
        Self::new(kelime_sayisi, boyut, 1)
    }

    /// Girdi değerini sözlük kimliğine çevirir. Tam sayı olmayan ya da
    /// `0..kelime_sayisi` dışındaki değerler hata verir (önceden sessizce en
    /// yakın geçerli kimliğe kırpılıyordu ve yanlış girdi fark edilmiyordu).
    fn kimlik(&self, raw: Float) -> Result<usize> {
        if raw.fract() != 0.0 || raw < 0.0 || raw >= self.kelime_sayisi as Float {
            return Err(TurkError::ValueError(format!(
                "Gömme katmanı: geçersiz sözcük kimliği {raw} (0..{} arası tam sayı bekleniyor)",
                self.kelime_sayisi - 1
            )));
        }
        Ok(raw as usize)
    }
}

impl Layer for Embedding {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        if input.ncols() != self.sekans {
            return Err(TurkError::ShapeMismatch(format!(
                "Embedding: beklenen sekans {}, gelen {}",
                self.sekans,
                input.ncols()
            )));
        }
        let batch = input.nrows();
        let mut out = Array2::zeros((batch, self.sekans * self.boyut));
        let mut indices = Array2::zeros((batch, self.sekans));
        for n in 0..batch {
            for t in 0..self.sekans {
                let idx = self.kimlik(input[[n, t]])?;
                indices[[n, t]] = idx;
                if self.dolgu && idx == 0 {
                    continue; // sıfır vektör
                }
                for d in 0..self.boyut {
                    out[[n, t * self.boyut + d]] = self.weights[[idx, d]];
                }
            }
        }
        self.last_indices = Some(indices);
        Ok(out)
    }

    fn backward(
        &self,
        input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        let indices = self.last_indices.as_ref().ok_or_else(|| {
            TurkError::LayerError("Embedding: forward çağrılmadan backward yapılamaz".into())
        })?;
        if grad_output.ncols() != self.sekans * self.boyut {
            return Err(TurkError::ShapeMismatch(format!(
                "Embedding backward: beklenen {}, gelen {}",
                self.sekans * self.boyut,
                grad_output.ncols()
            )));
        }
        let batch = input.nrows();
        let mut grad_weights = Array2::zeros(self.weights.dim());
        // Token indeksleri türevlenemez — girdi gradyanı sıfır
        let grad_input = Array2::zeros(input.dim());
        for n in 0..batch {
            for t in 0..self.sekans {
                let idx = indices[[n, t]];
                if self.dolgu && idx == 0 {
                    continue;
                }
                for d in 0..self.boyut {
                    grad_weights[[idx, d]] += grad_output[[n, t * self.boyut + d]];
                }
            }
        }
        let grad_biases = Array2::zeros((0, 0));
        Ok((grad_input, grad_weights, grad_biases))
    }

    fn update(
        &mut self,
        grad_weights: &ArrayView2<Float>,
        _grad_biases: &ArrayView2<Float>,
        learning_rate: Float,
    ) -> Result<()> {
        if !self.trainable || grad_weights.is_empty() {
            return Ok(());
        }
        if grad_weights.dim() != self.weights.dim() {
            return Err(TurkError::ShapeMismatch(
                "Embedding update: ağırlık gradyanı boyutu uyuşmuyor".into(),
            ));
        }
        self.weights = &self.weights - &(grad_weights.to_owned() * learning_rate);
        Ok(())
    }

    fn get_weights(&self) -> Result<Array2<Float>> {
        Ok(self.weights.clone())
    }
    fn get_biases(&self) -> Result<Array2<Float>> {
        Ok(Array2::zeros((0, 0)))
    }
    fn set_weights(&mut self, w: &ArrayView2<Float>) -> Result<()> {
        if w.dim() != self.weights.dim() {
            return Err(TurkError::ShapeMismatch(
                "Embedding set_weights: boyut uyuşmazlığı".into(),
            ));
        }
        self.weights = w.to_owned();
        Ok(())
    }
    fn set_biases(&mut self, _: &ArrayView2<Float>) -> Result<()> {
        Ok(())
    }
    fn activation_type(&self) -> Activation {
        Activation::Linear
    }
    fn layer_type(&self) -> &'static str {
        "Embedding"
    }
    fn input_size(&self) -> usize {
        self.sekans
    }
    fn output_size(&self) -> usize {
        self.sekans * self.boyut
    }
    fn param_count(&self) -> usize {
        self.weights.len()
    }
    fn set_trainable(&mut self, t: bool) {
        self.trainable = t;
    }
    fn is_trainable(&self) -> bool {
        self.trainable
    }
    fn clone_box(&self) -> Box<dyn Layer> {
        Box::new(self.clone())
    }
    fn reset(&mut self) {
        self.last_indices = None;
    }
    fn weights_as_vec(&self) -> Vec<Float> {
        self.weights.iter().copied().collect()
    }
    fn biases_as_vec(&self) -> Vec<Float> {
        vec![]
    }
    fn dropout_rate(&self) -> Option<Float> {
        None
    }
    fn use_batch_norm(&self) -> Option<bool> {
        None
    }
    fn layer_metadata(&self) -> HashMap<String, Float> {
        let mut m = HashMap::new();
        m.insert("kelime_sayisi".into(), self.kelime_sayisi as Float);
        m.insert("boyut".into(), self.boyut as Float);
        m.insert("sekans".into(), self.sekans as Float);
        if self.dolgu {
            m.insert("dolgu".into(), 1.0);
        }
        m
    }
}

/// PReLU (He vd. 2015): `x > 0 ? x : α_j·x`; α özellik başına öğrenilir.
///
/// Ağırlık olarak α (1×n) tutulur; bias yoktur. Başlangıç α = 0.25 (makale
/// ve PyTorch varsayılanı).
#[derive(Debug, Clone)]
pub struct PReLU {
    alfa: Array2<Float>,
    trainable: bool,
}

impl PReLU {
    pub fn new(ozellik: usize) -> Result<Self> {
        Self::alfa_ile(ozellik, 0.25)
    }

    pub fn alfa_ile(ozellik: usize, alfa: Float) -> Result<Self> {
        if ozellik == 0 {
            return Err(TurkError::LayerError(
                "PReLU: özellik sayısı sıfır olamaz".into(),
            ));
        }
        Ok(Self {
            alfa: Array2::from_elem((1, ozellik), alfa),
            trainable: true,
        })
    }

    fn boyut_kontrol(&self, input: &ArrayView2<Float>) -> Result<()> {
        if input.ncols() != self.alfa.ncols() {
            return Err(TurkError::ShapeMismatch(format!(
                "PReLU: {} özellik bekleniyordu, {} geldi",
                self.alfa.ncols(),
                input.ncols()
            )));
        }
        Ok(())
    }
}

impl Layer for PReLU {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        self.boyut_kontrol(input)?;
        let mut out = input.to_owned();
        for mut satir in out.rows_mut() {
            satir.zip_mut_with(&self.alfa.row(0), |x, &a| {
                if *x <= 0.0 {
                    *x *= a
                }
            });
        }
        Ok(out)
    }

    fn backward(
        &self,
        input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        self.boyut_kontrol(input)?;
        if grad_output.dim() != input.dim() {
            return Err(TurkError::ShapeMismatch(
                "PReLU backward: gradyan ve girdi boyutu farklı".into(),
            ));
        }
        let mut grad_input = grad_output.to_owned();
        let mut grad_alfa = Array2::zeros(self.alfa.dim());
        for ((mut gi, x), g) in grad_input
            .rows_mut()
            .into_iter()
            .zip(input.rows())
            .zip(grad_output.rows())
        {
            for j in 0..x.len() {
                if x[j] <= 0.0 {
                    gi[j] *= self.alfa[[0, j]];
                    grad_alfa[[0, j]] += g[j] * x[j];
                }
            }
        }
        Ok((grad_input, grad_alfa, Array2::zeros((0, 0))))
    }

    fn update(
        &mut self,
        grad_weights: &ArrayView2<Float>,
        _grad_biases: &ArrayView2<Float>,
        learning_rate: Float,
    ) -> Result<()> {
        if !self.trainable {
            return Ok(());
        }
        if grad_weights.dim() != self.alfa.dim() {
            return Err(TurkError::ShapeMismatch(
                "PReLU update: α gradyanı boyutu uyuşmuyor".into(),
            ));
        }
        self.alfa.scaled_add(-learning_rate, grad_weights);
        Ok(())
    }

    fn get_weights(&self) -> Result<Array2<Float>> {
        Ok(self.alfa.clone())
    }
    fn get_biases(&self) -> Result<Array2<Float>> {
        Ok(Array2::zeros((0, 0)))
    }
    fn set_weights(&mut self, w: &ArrayView2<Float>) -> Result<()> {
        if w.dim() != self.alfa.dim() {
            return Err(TurkError::ShapeMismatch(format!(
                "PReLU set_weights: {:?} bekleniyordu, {:?} geldi",
                self.alfa.dim(),
                w.dim()
            )));
        }
        self.alfa = w.to_owned();
        Ok(())
    }
    fn set_biases(&mut self, _: &ArrayView2<Float>) -> Result<()> {
        Ok(())
    }
    fn activation_type(&self) -> Activation {
        Activation::Linear
    }
    fn layer_type(&self) -> &'static str {
        "PReLU"
    }
    fn input_size(&self) -> usize {
        self.alfa.ncols()
    }
    fn output_size(&self) -> usize {
        self.alfa.ncols()
    }
    fn param_count(&self) -> usize {
        self.alfa.len()
    }
    fn set_trainable(&mut self, t: bool) {
        self.trainable = t;
    }
    fn is_trainable(&self) -> bool {
        self.trainable
    }
    fn clone_box(&self) -> Box<dyn Layer> {
        Box::new(self.clone())
    }
    fn reset(&mut self) {}
    fn weights_as_vec(&self) -> Vec<Float> {
        self.alfa.iter().copied().collect()
    }
    fn biases_as_vec(&self) -> Vec<Float> {
        vec![]
    }
    fn dropout_rate(&self) -> Option<Float> {
        None
    }
    fn use_batch_norm(&self) -> Option<bool> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::Array;

    #[test]
    fn test_dense_layer() {
        use crate::initializers::{GlorotUniform, Zeros};
        let mut dense = Dense::new(
            2,
            3,
            Activation::Relu,
            Box::new(GlorotUniform::new()),
            Box::new(Zeros::new()),
            true,
        )
        .unwrap();
        let input = Array::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();

        let output = dense.forward(&input.view()).unwrap();

        // Çıktı boyutları kontrol et
        assert_eq!(output.dim(), (2, 3));

        // Geri yayılım
        let grad_output = Array::ones((2, 3));
        let (grad_input, grad_weights, grad_biases) =
            dense.backward(&input.view(), &grad_output.view()).unwrap();

        // Gradyan boyutları kontrol et
        assert_eq!(grad_input.dim(), (2, 2));
        assert_eq!(grad_weights.dim(), (2, 3));
        assert_eq!(grad_biases.dim(), (1, 3));
    }

    #[test]
    fn test_dropout_layer() {
        let mut dropout = Dropout::new(0.5);
        let input = Array::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

        // Eğitim modu
        dropout.set_training(true);
        let output_train = dropout.forward(&input.view()).unwrap();

        // Çıktı boyutları kontrol et
        assert_eq!(output_train.dim(), (2, 3));

        // Çıkarım modu
        dropout.set_training(false);
        let output_inference = dropout.forward(&input.view()).unwrap();

        // Çıkarımda dropout etkisi olmamalı
        assert_eq!(output_inference, input);
    }

    #[test]
    fn test_activation_functions() {
        let x = Array::from_shape_vec((2, 2), vec![-1.0, 0.0, 1.0, 2.0]).unwrap();

        // ReLU
        let relu = Activation::Relu;
        let relu_output = relu.forward(&x);
        assert_eq!(relu_output[[0, 0]], 0.0); // -1 -> 0
        assert_eq!(relu_output[[0, 1]], 0.0); // 0 -> 0
        assert_eq!(relu_output[[1, 0]], 1.0); // 1 -> 1
        assert_eq!(relu_output[[1, 1]], 2.0); // 2 -> 2

        // Sigmoid
        let sigmoid = Activation::Sigmoid;
        let sigmoid_output = sigmoid.forward(&x);
        assert_abs_diff_eq!(sigmoid_output[[0, 0]], 0.26894142, epsilon = 1e-6); // sigmoid(-1)
        assert_abs_diff_eq!(sigmoid_output[[0, 1]], 0.5, epsilon = 1e-6); // sigmoid(0)
        assert_abs_diff_eq!(sigmoid_output[[1, 0]], 0.7310586, epsilon = 1e-6); // sigmoid(1)
        assert_abs_diff_eq!(sigmoid_output[[1, 1]], 0.8807971, epsilon = 1e-6); // sigmoid(2)

        // Tanh
        let tanh = Activation::Tanh;
        let tanh_output = tanh.forward(&x);
        assert_abs_diff_eq!(tanh_output[[0, 0]], -0.7615942, epsilon = 1e-6); // tanh(-1)
        assert_abs_diff_eq!(tanh_output[[0, 1]], 0.0, epsilon = 1e-6); // tanh(0)
        assert_abs_diff_eq!(tanh_output[[1, 0]], 0.7615942, epsilon = 1e-6); // tanh(1)
        assert_abs_diff_eq!(tanh_output[[1, 1]], 0.9640276, epsilon = 1e-6); // tanh(2)
    }
}

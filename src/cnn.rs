//! Evrişimli katmanlar — Conv2D, MaxPool2D, Flatten
//!
//! Tüm tensörler `(batch, ozellikler)` `Array2` formatında tutulur;
//! görüntü boyutları katman metadata'sında saklanır.

use std::collections::HashMap;

use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::aktivasyon::Activation;
use crate::error::{Result, TurkError};
use crate::initializers::{GlorotUniform, Initializer, Zeros};
use crate::layer::Layer;

use crate::dtype::Float;
fn hwc_idx(h: usize, w: usize, c: usize, width: usize, channels: usize) -> usize {
    (h * width + w) * channels + c
}

fn conv_cikis_boyutu(girdi: usize, cekirdek: usize) -> usize {
    girdi.saturating_sub(cekirdek).saturating_add(1)
}

fn havuz_cikis_boyutu(girdi: usize, havuz: usize) -> usize {
    if havuz == 0 {
        return 0;
    }
    girdi / havuz
}

/// Bir parçada (im2col) en çok bu kadar eleman tutulur; büyük batch'ler
/// örnek gruplarına bölünür.
const PARCA_ESIGI: usize = 1 << 22;

/// im2col evrişimi. `kaynak[p*k + j]`, çıkış konumu `p`'nin `j`. yama
/// elemanının girdi satırındaki indeksidir (her örnek için aynı). Yamalar
/// `(örnek·p, k)` matrisine toplanır ve ağırlıkla tek matris çarpımı yapılır
/// (etkin cihazda, bkz. [`crate::hesap`]).
fn evrisim_ileri(
    x: &ArrayView2<Float>,
    kaynak: &[usize],
    p: usize,
    w: &Array2<Float>,
    b: &Array2<Float>,
) -> Result<Array2<Float>> {
    let k = w.nrows();
    let oc = w.ncols();
    let batch = x.nrows();
    let mut cikti = Array2::<Float>::zeros((batch, p * oc));
    let grup = (PARCA_ESIGI / (p * k).max(1)).clamp(1, batch.max(1));
    let mut n0 = 0;
    while n0 < batch {
        let n1 = (n0 + grup).min(batch);
        let yamalar = im2col(x, n0, n1, kaynak, p, k);
        let z = crate::hesap::carp(&yamalar.view(), &w.view())? + b;
        // (örnek·p, oc) satır öncelikli = (örnek, p·oc)
        let z = z
            .into_shape(((n1 - n0), p * oc))
            .map_err(|e| TurkError::ShapeMismatch(e.to_string()))?;
        cikti.slice_mut(ndarray::s![n0..n1, ..]).assign(&z);
        n0 = n1;
    }
    Ok(cikti)
}

/// [`evrisim_ileri`]'nin geri yayılımı: `(girdi gradyanı, ağırlık gradyanı,
/// bias gradyanı)`.
fn evrisim_geri(
    x: &Array2<Float>,
    dz: &Array2<Float>,
    kaynak: &[usize],
    p: usize,
    w: &Array2<Float>,
) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
    let k = w.nrows();
    let oc = w.ncols();
    let batch = x.nrows();
    let mut gx = Array2::<Float>::zeros(x.dim());
    let mut gw = Array2::<Float>::zeros(w.dim());
    let mut gb = Array2::<Float>::zeros((1, oc));
    let grup = (PARCA_ESIGI / (p * k).max(1)).clamp(1, batch.max(1));
    let mut n0 = 0;
    while n0 < batch {
        let n1 = (n0 + grup).min(batch);
        let yamalar = im2col(&x.view(), n0, n1, kaynak, p, k);
        let d = dz
            .slice(ndarray::s![n0..n1, ..])
            .to_owned()
            .into_shape(((n1 - n0) * p, oc))
            .map_err(|e| TurkError::ShapeMismatch(e.to_string()))?;
        gw += &crate::hesap::carp(&yamalar.t(), &d.view())?;
        gb += &d.sum_axis(ndarray::Axis(0)).insert_axis(ndarray::Axis(0));
        let dyama = crate::hesap::carp(&d.view(), &w.t())?;
        // col2im: her yama elemanının gradyanı kaynağına eklenir
        for (i, n) in (n0..n1).enumerate() {
            let mut satir = gx.row_mut(n);
            for pi in 0..p {
                let ds = dyama.row(i * p + pi);
                let ks = &kaynak[pi * k..(pi + 1) * k];
                for (j, &src) in ks.iter().enumerate() {
                    satir[src] += ds[j];
                }
            }
        }
        n0 = n1;
    }
    Ok((gx, gw, gb))
}

fn im2col(
    x: &ArrayView2<Float>,
    n0: usize,
    n1: usize,
    kaynak: &[usize],
    p: usize,
    k: usize,
) -> Array2<Float> {
    let mut yamalar = Array2::<Float>::zeros(((n1 - n0) * p, k));
    for (i, n) in (n0..n1).enumerate() {
        let xs = x.row(n);
        for pi in 0..p {
            let mut hedef = yamalar.row_mut(i * p + pi);
            let ks = &kaynak[pi * k..(pi + 1) * k];
            for (j, &src) in ks.iter().enumerate() {
                hedef[j] = xs[src];
            }
        }
    }
    yamalar
}

/// 2B evrişim katmanı (valid padding, stride=1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conv2D {
    pub in_h: usize,
    pub in_w: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub activation: Activation,
    pub weights: Array2<Float>,
    pub biases: Array2<Float>,
    pub trainable: bool,
    #[serde(skip)]
    last_input: Option<Array2<Float>>,
    #[serde(skip)]
    last_pre_activation: Option<Array2<Float>>,
}

impl Conv2D {
    pub fn new(
        in_h: usize,
        in_w: usize,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        activation: Activation,
    ) -> Result<Self> {
        if kernel_size == 0 || in_h == 0 || in_w == 0 || in_channels == 0 || out_channels == 0 {
            return Err(TurkError::LayerError(
                "Conv2D: boyutlar sıfır olamaz".into(),
            ));
        }
        if kernel_size > in_h || kernel_size > in_w {
            return Err(TurkError::LayerError(format!(
                "Conv2D: çekirdek ({kernel_size}) girdiden ({in_h}x{in_w}) büyük olamaz"
            )));
        }
        let out_h = conv_cikis_boyutu(in_h, kernel_size);
        let out_w = conv_cikis_boyutu(in_w, kernel_size);
        if out_h == 0 || out_w == 0 {
            return Err(TurkError::LayerError(
                "Conv2D: çıkış boyutu sıfır — kernel girişten büyük olabilir".into(),
            ));
        }

        let k_elems = kernel_size * kernel_size * in_channels;
        let w_init = GlorotUniform::new();
        let b_init = Zeros::new();
        let weights = w_init.initialize((k_elems, out_channels))?;
        let biases = b_init.initialize((1, out_channels))?;

        Ok(Self {
            in_h,
            in_w,
            in_channels,
            out_channels,
            kernel_size,
            out_h,
            out_w,
            activation,
            weights,
            biases,
            trainable: true,
            last_input: None,
            last_pre_activation: None,
        })
    }

    fn girdi_boyutu_flat(&self) -> usize {
        self.in_h * self.in_w * self.in_channels
    }

    fn cikti_boyutu_flat(&self) -> usize {
        self.out_h * self.out_w * self.out_channels
    }

    /// im2col indeks tablosu; yama sütun sırası ağırlık satır sırasıyla
    /// (`kh`, `kw`, `ic`) aynıdır.
    fn kaynak_tablosu(&self) -> Vec<usize> {
        let k = self.kernel_size;
        let ic_n = self.in_channels;
        let mut t = Vec::with_capacity(self.out_h * self.out_w * k * k * ic_n);
        for oh in 0..self.out_h {
            for ow in 0..self.out_w {
                for kh in 0..k {
                    for kw in 0..k {
                        let bas = hwc_idx(oh + kh, ow + kw, 0, self.in_w, ic_n);
                        t.extend(bas..bas + ic_n);
                    }
                }
            }
        }
        t
    }
}

impl Layer for Conv2D {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        if input.ncols() != self.girdi_boyutu_flat() {
            return Err(TurkError::ShapeMismatch(format!(
                "Conv2D: beklenen {} özellik, gelen {}",
                self.girdi_boyutu_flat(),
                input.ncols()
            )));
        }
        let pre = evrisim_ileri(
            input,
            &self.kaynak_tablosu(),
            self.out_h * self.out_w,
            &self.weights,
            &self.biases,
        )?;
        self.last_input = Some(input.to_owned());
        self.last_pre_activation = Some(pre.clone());
        Ok(self.activation.forward(&pre))
    }

    fn backward(
        &self,
        _input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        let input = self.last_input.as_ref().ok_or_else(|| {
            TurkError::LayerError("Conv2D: forward çağrılmadan backward yapılamaz".into())
        })?;
        let pre = self
            .last_pre_activation
            .as_ref()
            .ok_or_else(|| TurkError::LayerError("Conv2D: pre_activation kaydedilmemiş".into()))?;

        let dz = self.activation.geri_yay(pre, grad_output);

        evrisim_geri(
            input,
            &dz,
            &self.kaynak_tablosu(),
            self.out_h * self.out_w,
            &self.weights,
        )
    }

    fn update(
        &mut self,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
        learning_rate: Float,
    ) -> Result<()> {
        if !self.trainable {
            return Ok(());
        }
        self.weights = &self.weights - &(grad_weights * learning_rate);
        self.biases = &self.biases - &(grad_biases * learning_rate);
        Ok(())
    }

    fn get_weights(&self) -> Result<Array2<Float>> {
        Ok(self.weights.clone())
    }
    fn get_biases(&self) -> Result<Array2<Float>> {
        Ok(self.biases.clone())
    }
    fn set_weights(&mut self, w: &ArrayView2<Float>) -> Result<()> {
        self.weights = w.to_owned();
        Ok(())
    }
    fn set_biases(&mut self, b: &ArrayView2<Float>) -> Result<()> {
        self.biases = b.to_owned();
        Ok(())
    }

    fn activation_type(&self) -> Activation {
        self.activation
    }
    fn layer_type(&self) -> &'static str {
        "Conv2D"
    }

    #[cfg(feature = "gpu")]
    fn gpu_egitim_tarifi(&self) -> Option<crate::hesap::gpu::egitim::KatmanTarifi> {
        Some(crate::hesap::gpu::egitim::KatmanTarifi::Evrisim {
            w: self.weights.clone(),
            b: self.biases.clone(),
            akt: self.activation,
            egitilebilir: self.trainable,
            kaynak: self.kaynak_tablosu(),
            girdi: self.girdi_boyutu_flat(),
            p: self.out_h * self.out_w,
        })
    }
    fn input_size(&self) -> usize {
        self.girdi_boyutu_flat()
    }
    fn output_size(&self) -> usize {
        self.cikti_boyutu_flat()
    }
    fn param_count(&self) -> usize {
        self.weights.len() + self.biases.len()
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
        self.last_input = None;
        self.last_pre_activation = None;
    }
    fn weights_as_vec(&self) -> Vec<Float> {
        self.weights.iter().copied().collect()
    }
    fn biases_as_vec(&self) -> Vec<Float> {
        self.biases.iter().copied().collect()
    }
    fn dropout_rate(&self) -> Option<Float> {
        None
    }
    fn use_batch_norm(&self) -> Option<bool> {
        None
    }

    fn layer_metadata(&self) -> HashMap<String, Float> {
        let mut m = HashMap::new();
        m.insert("in_h".into(), self.in_h as Float);
        m.insert("in_w".into(), self.in_w as Float);
        m.insert("in_c".into(), self.in_channels as Float);
        m.insert("out_c".into(), self.out_channels as Float);
        m.insert("kernel".into(), self.kernel_size as Float);
        m.insert("out_h".into(), self.out_h as Float);
        m.insert("out_w".into(), self.out_w as Float);
        m
    }
}

/// 2B max pooling katmanı.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaxPool2D {
    pub in_h: usize,
    pub in_w: usize,
    pub channels: usize,
    pub pool_size: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub trainable: bool,
    #[serde(skip)]
    last_input: Option<Array2<Float>>,
    #[serde(skip)]
    max_indices: Option<Vec<usize>>,
}

impl MaxPool2D {
    pub fn new(in_h: usize, in_w: usize, channels: usize, pool_size: usize) -> Result<Self> {
        if pool_size == 0 {
            return Err(TurkError::LayerError(
                "MaxPool2D: havuz boyutu sıfır olamaz".into(),
            ));
        }
        let out_h = havuz_cikis_boyutu(in_h, pool_size);
        let out_w = havuz_cikis_boyutu(in_w, pool_size);
        if out_h == 0 || out_w == 0 {
            return Err(TurkError::LayerError(
                "MaxPool2D: çıkış boyutu sıfır".into(),
            ));
        }
        Ok(Self {
            in_h,
            in_w,
            channels,
            pool_size,
            out_h,
            out_w,
            trainable: false,
            last_input: None,
            max_indices: None,
        })
    }

    fn girdi_flat(&self) -> usize {
        self.in_h * self.in_w * self.channels
    }
    fn cikti_flat(&self) -> usize {
        self.out_h * self.out_w * self.channels
    }
}

impl Layer for MaxPool2D {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        if input.ncols() != self.girdi_flat() {
            return Err(TurkError::ShapeMismatch(format!(
                "MaxPool2D: beklenen {}, gelen {}",
                self.girdi_flat(),
                input.ncols()
            )));
        }
        let (batch, _) = input.dim();
        let mut output = Array2::zeros((batch, self.cikti_flat()));
        let mut indices = Vec::with_capacity(batch * self.cikti_flat());

        for n in 0..batch {
            for oh in 0..self.out_h {
                for ow in 0..self.out_w {
                    for c in 0..self.channels {
                        let mut max_val = Float::NEG_INFINITY;
                        let mut max_idx = 0usize;
                        for ph in 0..self.pool_size {
                            for pw in 0..self.pool_size {
                                let ih = oh * self.pool_size + ph;
                                let iw = ow * self.pool_size + pw;
                                let in_idx = hwc_idx(ih, iw, c, self.in_w, self.channels);
                                let v = input[[n, in_idx]];
                                if v > max_val {
                                    max_val = v;
                                    max_idx = in_idx;
                                }
                            }
                        }
                        let out_idx = hwc_idx(oh, ow, c, self.out_w, self.channels);
                        output[[n, out_idx]] = max_val;
                        indices.push(max_idx);
                    }
                }
            }
        }

        self.last_input = Some(input.to_owned());
        self.max_indices = Some(indices);
        Ok(output)
    }

    fn backward(
        &self,
        _input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        let input = self.last_input.as_ref().ok_or_else(|| {
            TurkError::LayerError("MaxPool2D: forward çağrılmadan backward yapılamaz".into())
        })?;
        let max_indices = self.max_indices.as_ref().ok_or_else(|| {
            TurkError::LayerError("MaxPool2D: max indeksleri kaydedilmemiş".into())
        })?;

        let (batch, _) = grad_output.dim();
        let mut grad_input = Array2::zeros(input.dim());

        for n in 0..batch {
            for o in 0..self.cikti_flat() {
                let flat_out = n * self.cikti_flat() + o;
                let in_idx = max_indices[flat_out];
                grad_input[[n, in_idx]] += grad_output[[n, o]];
            }
        }

        Ok((grad_input, Array2::zeros((0, 0)), Array2::zeros((0, 0))))
    }

    fn update(&mut self, _: &ArrayView2<Float>, _: &ArrayView2<Float>, _: Float) -> Result<()> {
        Ok(())
    }
    fn get_weights(&self) -> Result<Array2<Float>> {
        Ok(Array2::zeros((0, 0)))
    }
    fn get_biases(&self) -> Result<Array2<Float>> {
        Ok(Array2::zeros((0, 0)))
    }
    fn set_weights(&mut self, _: &ArrayView2<Float>) -> Result<()> {
        Ok(())
    }
    fn set_biases(&mut self, _: &ArrayView2<Float>) -> Result<()> {
        Ok(())
    }
    fn activation_type(&self) -> Activation {
        Activation::Linear
    }
    fn layer_type(&self) -> &'static str {
        "MaxPool2D"
    }

    #[cfg(feature = "gpu")]
    fn gpu_egitim_tarifi(&self) -> Option<crate::hesap::gpu::egitim::KatmanTarifi> {
        Some(crate::hesap::gpu::egitim::KatmanTarifi::Havuz {
            in_h: self.in_h,
            in_w: self.in_w,
            kanal: self.channels,
            boy: self.pool_size,
            out_h: self.out_h,
            out_w: self.out_w,
        })
    }
    fn input_size(&self) -> usize {
        self.girdi_flat()
    }
    fn output_size(&self) -> usize {
        self.cikti_flat()
    }
    fn param_count(&self) -> usize {
        0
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
        self.last_input = None;
        self.max_indices = None;
    }
    fn weights_as_vec(&self) -> Vec<Float> {
        vec![]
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
        m.insert("in_h".into(), self.in_h as Float);
        m.insert("in_w".into(), self.in_w as Float);
        m.insert("in_c".into(), self.channels as Float);
        m.insert("pool".into(), self.pool_size as Float);
        m.insert("out_h".into(), self.out_h as Float);
        m.insert("out_w".into(), self.out_w as Float);
        m
    }
}

/// Düzleştirme — boyut doğrulaması yapar, veriyi olduğu gibi iletir.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Flatten {
    pub size: usize,
}

impl Flatten {
    pub fn new(size: usize) -> Self {
        Self { size }
    }
}

impl Layer for Flatten {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        if input.ncols() != self.size {
            return Err(TurkError::ShapeMismatch(format!(
                "Flatten: beklenen {}, gelen {}",
                self.size,
                input.ncols()
            )));
        }
        Ok(input.to_owned())
    }

    fn backward(
        &self,
        _input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        Ok((
            grad_output.to_owned(),
            Array2::zeros((0, 0)),
            Array2::zeros((0, 0)),
        ))
    }

    fn update(&mut self, _: &ArrayView2<Float>, _: &ArrayView2<Float>, _: Float) -> Result<()> {
        Ok(())
    }
    fn get_weights(&self) -> Result<Array2<Float>> {
        Ok(Array2::zeros((0, 0)))
    }
    fn get_biases(&self) -> Result<Array2<Float>> {
        Ok(Array2::zeros((0, 0)))
    }
    fn set_weights(&mut self, _: &ArrayView2<Float>) -> Result<()> {
        Ok(())
    }
    fn set_biases(&mut self, _: &ArrayView2<Float>) -> Result<()> {
        Ok(())
    }
    fn activation_type(&self) -> Activation {
        Activation::Linear
    }
    fn layer_type(&self) -> &'static str {
        "Flatten"
    }

    #[cfg(feature = "gpu")]
    fn gpu_egitim_tarifi(&self) -> Option<crate::hesap::gpu::egitim::KatmanTarifi> {
        Some(crate::hesap::gpu::egitim::KatmanTarifi::Ozdes)
    }
    fn input_size(&self) -> usize {
        self.size
    }
    fn output_size(&self) -> usize {
        self.size
    }
    fn param_count(&self) -> usize {
        0
    }
    fn set_trainable(&mut self, _: bool) {}
    fn is_trainable(&self) -> bool {
        false
    }
    fn clone_box(&self) -> Box<dyn Layer> {
        Box::new(self.clone())
    }
    fn reset(&mut self) {}
    fn weights_as_vec(&self) -> Vec<Float> {
        vec![]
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
        m.insert("size".into(), self.size as Float);
        m
    }
}

/// 1B evrişim katmanı (valid padding).
///
/// Girdi düzeni: `(batch, uzunluk * giris_kanal)` — zaman adımı t için kanallar
/// `t * giris_kanal .. (t+1) * giris_kanal` aralığında ardışıktır.
/// Çıkış: `(batch, out_len * cikis_kanal)` aynı düzenle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conv1D {
    pub giris_kanal: usize,
    pub cikis_kanal: usize,
    pub cekirdek: usize,
    pub adim: usize,
    pub uzunluk: usize,
    pub out_len: usize,
    pub activation: Activation,
    /// Ağırlıklar: `(cekirdek * giris_kanal, cikis_kanal)`
    pub weights: Array2<Float>,
    pub biases: Array2<Float>,
    pub trainable: bool,
    #[serde(skip)]
    last_input: Option<Array2<Float>>,
    #[serde(skip)]
    last_pre_activation: Option<Array2<Float>>,
}

impl Conv1D {
    pub fn new(
        giris_kanal: usize,
        cikis_kanal: usize,
        cekirdek: usize,
        adim: usize,
        uzunluk: usize,
        activation: Activation,
    ) -> Result<Self> {
        if giris_kanal == 0 || cikis_kanal == 0 || cekirdek == 0 || adim == 0 || uzunluk == 0 {
            return Err(TurkError::LayerError(
                "Conv1D: boyutlar / adım sıfır olamaz".into(),
            ));
        }
        if uzunluk < cekirdek {
            return Err(TurkError::LayerError(format!(
                "Conv1D: uzunluk ({uzunluk}) çekirdekten ({cekirdek}) küçük olamaz"
            )));
        }
        let out_len = (uzunluk - cekirdek) / adim + 1;
        if out_len == 0 {
            return Err(TurkError::LayerError("Conv1D: çıkış uzunluğu sıfır".into()));
        }
        let w_init = GlorotUniform::new();
        let b_init = Zeros::new();
        let weights = w_init.initialize((cekirdek * giris_kanal, cikis_kanal))?;
        let biases = b_init.initialize((1, cikis_kanal))?;
        Ok(Self {
            giris_kanal,
            cikis_kanal,
            cekirdek,
            adim,
            uzunluk,
            out_len,
            activation,
            weights,
            biases,
            trainable: true,
            last_input: None,
            last_pre_activation: None,
        })
    }

    fn girdi_flat(&self) -> usize {
        self.uzunluk * self.giris_kanal
    }
    fn cikti_flat(&self) -> usize {
        self.out_len * self.cikis_kanal
    }

    /// im2col indeks tablosu; yama sütun sırası ağırlık satır sırasıyla
    /// (`k`, `ic`) aynıdır.
    fn kaynak_tablosu(&self) -> Vec<usize> {
        let mut t = Vec::with_capacity(self.out_len * self.cekirdek * self.giris_kanal);
        for ot in 0..self.out_len {
            let bas = ot * self.adim * self.giris_kanal;
            t.extend(bas..bas + self.cekirdek * self.giris_kanal);
        }
        t
    }
}

impl Layer for Conv1D {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        if input.ncols() != self.girdi_flat() {
            return Err(TurkError::ShapeMismatch(format!(
                "Conv1D: beklenen {} özellik, gelen {}",
                self.girdi_flat(),
                input.ncols()
            )));
        }
        let pre = evrisim_ileri(
            input,
            &self.kaynak_tablosu(),
            self.out_len,
            &self.weights,
            &self.biases,
        )?;
        self.last_input = Some(input.to_owned());
        self.last_pre_activation = Some(pre.clone());
        Ok(self.activation.forward(&pre))
    }

    fn backward(
        &self,
        _input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        let input = self.last_input.as_ref().ok_or_else(|| {
            TurkError::LayerError("Conv1D: forward çağrılmadan backward yapılamaz".into())
        })?;
        let pre = self
            .last_pre_activation
            .as_ref()
            .ok_or_else(|| TurkError::LayerError("Conv1D: pre_activation kaydedilmemiş".into()))?;
        let dz = self.activation.geri_yay(pre, grad_output);
        evrisim_geri(
            input,
            &dz,
            &self.kaynak_tablosu(),
            self.out_len,
            &self.weights,
        )
    }

    fn update(
        &mut self,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
        learning_rate: Float,
    ) -> Result<()> {
        if !self.trainable {
            return Ok(());
        }
        self.weights = &self.weights - &(grad_weights.to_owned() * learning_rate);
        self.biases = &self.biases - &(grad_biases.to_owned() * learning_rate);
        Ok(())
    }

    fn get_weights(&self) -> Result<Array2<Float>> {
        Ok(self.weights.clone())
    }
    fn get_biases(&self) -> Result<Array2<Float>> {
        Ok(self.biases.clone())
    }
    fn set_weights(&mut self, w: &ArrayView2<Float>) -> Result<()> {
        self.weights = w.to_owned();
        Ok(())
    }
    fn set_biases(&mut self, b: &ArrayView2<Float>) -> Result<()> {
        self.biases = b.to_owned();
        Ok(())
    }
    fn activation_type(&self) -> Activation {
        self.activation
    }
    fn layer_type(&self) -> &'static str {
        "Conv1D"
    }

    #[cfg(feature = "gpu")]
    fn gpu_egitim_tarifi(&self) -> Option<crate::hesap::gpu::egitim::KatmanTarifi> {
        Some(crate::hesap::gpu::egitim::KatmanTarifi::Evrisim {
            w: self.weights.clone(),
            b: self.biases.clone(),
            akt: self.activation,
            egitilebilir: self.trainable,
            kaynak: self.kaynak_tablosu(),
            girdi: self.girdi_flat(),
            p: self.out_len,
        })
    }
    fn input_size(&self) -> usize {
        self.girdi_flat()
    }
    fn output_size(&self) -> usize {
        self.cikti_flat()
    }
    fn param_count(&self) -> usize {
        self.weights.len() + self.biases.len()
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
        self.last_input = None;
        self.last_pre_activation = None;
    }
    fn weights_as_vec(&self) -> Vec<Float> {
        self.weights.iter().copied().collect()
    }
    fn biases_as_vec(&self) -> Vec<Float> {
        self.biases.iter().copied().collect()
    }
    fn dropout_rate(&self) -> Option<Float> {
        None
    }
    fn use_batch_norm(&self) -> Option<bool> {
        None
    }
    fn layer_metadata(&self) -> HashMap<String, Float> {
        let mut m = HashMap::new();
        m.insert("giris_kanal".into(), self.giris_kanal as Float);
        m.insert("cikis_kanal".into(), self.cikis_kanal as Float);
        m.insert("cekirdek".into(), self.cekirdek as Float);
        m.insert("adim".into(), self.adim as Float);
        m.insert("uzunluk".into(), self.uzunluk as Float);
        m.insert("out_len".into(), self.out_len as Float);
        m
    }
}

#[cfg(test)]
mod tests {
    use rand::{Rng, SeedableRng};

    fn rastgele(r: usize, c: usize, tohum: u64) -> Array2<Float> {
        let mut g = rand::rngs::StdRng::seed_from_u64(tohum);
        Array2::from_shape_fn((r, c), |_| g.gen_range(-1.0..1.0))
    }

    /// Eski döngü uygulaması: (girdi, kaynak tablosu) üzerinden doğrudan toplam.
    fn dongu_ileri_geri(
        x: &Array2<Float>,
        dz: &Array2<Float>,
        kaynak: &[usize],
        p: usize,
        w: &Array2<Float>,
        b: &Array2<Float>,
    ) -> [Array2<Float>; 4] {
        let (k, oc) = w.dim();
        let batch = x.nrows();
        let mut z = Array2::zeros((batch, p * oc));
        let mut gx = Array2::zeros(x.dim());
        let mut gw = Array2::zeros(w.dim());
        let mut gb = Array2::zeros((1, oc));
        for n in 0..batch {
            for pi in 0..p {
                for c in 0..oc {
                    let mut t = b[[0, c]];
                    let d = dz[[n, pi * oc + c]];
                    gb[[0, c]] += d;
                    for j in 0..k {
                        let src = kaynak[pi * k + j];
                        t += x[[n, src]] * w[[j, c]];
                        gw[[j, c]] += d * x[[n, src]];
                        gx[[n, src]] += d * w[[j, c]];
                    }
                    z[[n, pi * oc + c]] = t;
                }
            }
        }
        [z, gx, gw, gb]
    }

    fn yakin(a: &Array2<Float>, b: &Array2<Float>, ad: &str) {
        assert_eq!(a.dim(), b.dim(), "{ad}");
        let tol: Float = if std::mem::size_of::<Float>() == 4 {
            1e-4
        } else {
            1e-11
        };
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{ad}: {x} != {y}");
        }
    }

    #[test]
    fn im2col_evrisimi_dongu_ile_ayni() {
        let conv2 = Conv2D::new(7, 6, 3, 4, 3, Activation::Linear).unwrap();
        let conv1 = Conv1D::new(3, 5, 4, 2, 11, Activation::Linear).unwrap();
        let durumlar: Vec<(Vec<usize>, usize, &Array2<Float>, &Array2<Float>, usize)> = vec![
            (
                conv2.kaynak_tablosu(),
                conv2.out_h * conv2.out_w,
                &conv2.weights,
                &conv2.biases,
                7 * 6 * 3,
            ),
            (
                conv1.kaynak_tablosu(),
                conv1.out_len,
                &conv1.weights,
                &conv1.biases,
                11 * 3,
            ),
        ];
        for (kaynak, p, w, b, girdi) in durumlar {
            let oc = w.ncols();
            let mut b = b.clone();
            b.mapv_inplace(|_| 0.3);
            let x = rastgele(5, girdi, 1);
            let dz = rastgele(5, p * oc, 2);
            let [z, gx, gw, gb] = dongu_ileri_geri(&x, &dz, &kaynak, p, w, &b);
            yakin(
                &evrisim_ileri(&x.view(), &kaynak, p, w, &b).unwrap(),
                &z,
                "ileri",
            );
            let (gx2, gw2, gb2) = evrisim_geri(&x, &dz, &kaynak, p, w).unwrap();
            yakin(&gx2, &gx, "girdi gradyanı");
            yakin(&gw2, &gw, "ağırlık gradyanı");
            yakin(&gb2, &gb, "bias gradyanı");
            // Paralel cihazda da aynı
            let _k = crate::hesap::kapsam(crate::cihaz::Cihaz::Paralel);
            yakin(
                &evrisim_ileri(&x.view(), &kaynak, p, w, &b).unwrap(),
                &z,
                "paralel ileri",
            );
        }
    }

    #[test]
    fn buyuk_batch_parcalara_bolunur() {
        // PARCA_ESIGI'ni aşan batch: parçalı sonuç tek seferlik ile aynı olmalı
        let conv = Conv2D::new(28, 28, 1, 2, 3, Activation::Linear).unwrap();
        let kaynak = conv.kaynak_tablosu();
        let p = conv.out_h * conv.out_w;
        let batch = PARCA_ESIGI / (p * 9) + 3;
        let x = rastgele(batch, 28 * 28, 3);
        let tam = evrisim_ileri(&x.view(), &kaynak, p, &conv.weights, &conv.biases).unwrap();
        let son = evrisim_ileri(
            &x.slice(ndarray::s![batch - 2.., ..]),
            &kaynak,
            p,
            &conv.weights,
            &conv.biases,
        )
        .unwrap();
        assert_eq!(tam.slice(ndarray::s![batch - 2.., ..]), son);
    }

    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::arr2;

    #[test]
    fn test_conv2d_forward_boyut() {
        let mut conv = Conv2D::new(4, 4, 1, 2, 3, Activation::Relu).unwrap();
        assert_eq!(conv.input_size(), 16);
        assert_eq!(conv.output_size(), 2 * 2 * 2);

        let x = arr2(&[
            [
                1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16.,
            ],
            [0.; 16],
        ]);
        let y = conv.forward(&x.view()).unwrap();
        assert_eq!(y.shape(), &[2, 8]);
    }

    #[test]
    fn test_maxpool2d_forward() {
        let mut pool = MaxPool2D::new(4, 4, 1, 2).unwrap();
        let x = arr2(&[[
            1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16.,
        ]]);
        let y = pool.forward(&x.view()).unwrap();
        assert_eq!(y.shape(), &[1, 4]);
        assert_abs_diff_eq!(y[[0, 0]], 6.0, epsilon = 1e-9);
    }

    #[test]
    fn test_cnn_zinciri_mnist_boyut() {
        // 28x28x1 -> conv3 -> 26x26x8 -> pool2 -> 13x13x8 -> conv3 -> 11x11x16 -> pool2 -> 5x5x16
        let mut c1 = Conv2D::new(28, 28, 1, 8, 3, Activation::Relu).unwrap();
        let mut p1 = MaxPool2D::new(26, 26, 8, 2).unwrap();
        let mut c2 = Conv2D::new(13, 13, 8, 16, 3, Activation::Relu).unwrap();
        let mut p2 = MaxPool2D::new(11, 11, 16, 2).unwrap();

        let x = ndarray::Array2::from_shape_vec((1, 784), vec![0.1; 784]).unwrap();
        let o1 = c1.forward(&x.view()).unwrap();
        let o2 = p1.forward(&o1.view()).unwrap();
        let o3 = c2.forward(&o2.view()).unwrap();
        let o4 = p2.forward(&o3.view()).unwrap();
        assert_eq!(o4.ncols(), 5 * 5 * 16);
    }

    #[test]
    fn test_conv2d_backward_gradyan_akisi() {
        let mut conv = Conv2D::new(3, 3, 1, 1, 2, Activation::Linear).unwrap();
        let x = arr2(&[[1., 2., 3., 4., 5., 6., 7., 8., 9.]]);
        let y = conv.forward(&x.view()).unwrap();
        let grad = Array2::ones(y.dim());
        let (g_in, g_w, g_b) = conv.backward(&x.view(), &grad.view()).unwrap();
        assert_eq!(g_in.shape(), x.shape());
        assert!(g_w.iter().any(|&v| v.abs() > 1e-12));
        assert!(g_b.iter().any(|&v| v.abs() > 1e-12));
    }
}

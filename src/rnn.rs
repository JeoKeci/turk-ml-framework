//! Tekrarlayan (recurrent) katmanlar: basit RNN, LSTM ve GRU.
//!
//! Girdi düzeni, [`crate::layer::Embedding`] ve [`crate::cnn::Conv1D`] ile aynıdır:
//! `(batch, sekans * giris)` — `t` zaman adımının özellikleri
//! `t * giris .. (t + 1) * giris` aralığındadır.
//!
//! Çıkış:
//! - `dizi_dondur = false` (varsayılan): son gizli durum, `(batch, gizli)`
//! - `dizi_dondur = true`: tüm gizli durumlar, `(batch, sekans * gizli)` —
//!   üst üste RNN katmanı koymak için.
//!
//! Ağırlıklar tek matriste tutulur: satırlar `[x_t ; h_{t-1}]` (giris + gizli),
//! sütunlar kapılar (basit: 1 × gizli, GRU: 3 × gizli `[r | z | n]`,
//! LSTM: 4 × gizli `[i | f | g | o]`). Böylece mevcut optimizer'lar katmanı
//! tek bir ağırlık + bias çifti olarak günceller.

use crate::aktivasyon::Activation;
use crate::dtype::Float;
use crate::error::{Result, TurkError};
use crate::initializers::{GlorotUniform, Initializer};
use crate::layer::Layer;
use ndarray::{concatenate, s, Array2, ArrayView2, Axis};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Tekrarlayan hücre türü.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HucreTuru {
    /// Elman RNN: `h = tanh([x, h] W + b)`
    Basit,
    /// Uzun-kısa süreli bellek (Hochreiter & Schmidhuber 1997)
    Lstm,
    /// Kapılı tekrarlayan birim (Cho vd. 2014)
    Gru,
}

impl HucreTuru {
    fn kapi_sayisi(self) -> usize {
        match self {
            HucreTuru::Basit => 1,
            HucreTuru::Gru => 3,
            HucreTuru::Lstm => 4,
        }
    }

    fn katman_adi(self) -> &'static str {
        match self {
            HucreTuru::Basit => "SimpleRNN",
            HucreTuru::Lstm => "LSTM",
            HucreTuru::Gru => "GRU",
        }
    }

    fn kod(self) -> Float {
        match self {
            HucreTuru::Basit => 0.0,
            HucreTuru::Lstm => 1.0,
            HucreTuru::Gru => 2.0,
        }
    }
}

/// Bir zaman adımının geri yayılım için saklanan ara değerleri.
#[derive(Debug, Clone)]
struct Adim {
    /// `[x_t, h_{t-1}]`
    xh: Array2<Float>,
    h_onceki: Array2<Float>,
    h: Array2<Float>,
    /// LSTM: i, f, g, o; GRU: r, z, n
    kapilar: Vec<Array2<Float>>,
    /// LSTM: c_{t-1}, c_t
    c_onceki: Option<Array2<Float>>,
    c: Option<Array2<Float>>,
    /// GRU: `[x_t, r ⊙ h_{t-1}]`
    xrh: Option<Array2<Float>>,
}

/// Tekrarlayan katman (RNN / LSTM / GRU).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tekrarlayan {
    pub hucre: HucreTuru,
    pub giris: usize,
    pub gizli: usize,
    pub sekans: usize,
    pub dizi_dondur: bool,
    /// `(giris + gizli, kapi_sayisi * gizli)`
    pub weights: Array2<Float>,
    /// `(1, kapi_sayisi * gizli)`
    pub biases: Array2<Float>,
    pub trainable: bool,
    #[serde(skip)]
    adimlar: Vec<Adim>,
}

fn sigmoid(x: Float) -> Float {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

impl Tekrarlayan {
    pub fn new(
        hucre: HucreTuru,
        giris: usize,
        gizli: usize,
        sekans: usize,
        dizi_dondur: bool,
    ) -> Result<Self> {
        if giris == 0 || gizli == 0 || sekans == 0 {
            return Err(TurkError::LayerError(format!(
                "{}: giris, gizli ve sekans sıfır olamaz",
                hucre.katman_adi()
            )));
        }
        let k = hucre.kapi_sayisi();
        let weights = GlorotUniform::new().initialize((giris + gizli, k * gizli))?;
        let mut biases = Array2::zeros((1, k * gizli));
        if hucre == HucreTuru::Lstm {
            // Unutma kapısı bias'ı 1: eğitimin başında bellek korunur
            // (Jozefowicz vd. 2015)
            biases.slice_mut(s![.., gizli..2 * gizli]).fill(1.0);
        }
        Ok(Self {
            hucre,
            giris,
            gizli,
            sekans,
            dizi_dondur,
            weights,
            biases,
            trainable: true,
            adimlar: Vec::new(),
        })
    }

    fn cikti_boyutu(&self) -> usize {
        if self.dizi_dondur {
            self.sekans * self.gizli
        } else {
            self.gizli
        }
    }

    fn kapi(&self, z: &Array2<Float>, i: usize) -> Array2<Float> {
        z.slice(s![.., i * self.gizli..(i + 1) * self.gizli])
            .to_owned()
    }

    fn ileri_adim(
        &self,
        x: &ArrayView2<Float>,
        h_onceki: &Array2<Float>,
        c_onceki: Option<&Array2<Float>>,
    ) -> Adim {
        let xh = concatenate(Axis(1), &[x.view(), h_onceki.view()]).expect("aynı satır sayısı");
        match self.hucre {
            HucreTuru::Basit => {
                let h = (xh.dot(&self.weights) + &self.biases).mapv(Float::tanh);
                Adim {
                    xh,
                    h_onceki: h_onceki.clone(),
                    h,
                    kapilar: Vec::new(),
                    c_onceki: None,
                    c: None,
                    xrh: None,
                }
            }
            HucreTuru::Lstm => {
                let z = xh.dot(&self.weights) + &self.biases;
                let i = self.kapi(&z, 0).mapv(sigmoid);
                let f = self.kapi(&z, 1).mapv(sigmoid);
                let g = self.kapi(&z, 2).mapv(Float::tanh);
                let o = self.kapi(&z, 3).mapv(sigmoid);
                let c_onceki = c_onceki.cloned().expect("LSTM hücre durumu");
                let c = &f * &c_onceki + &i * &g;
                let h = &o * &c.mapv(Float::tanh);
                Adim {
                    xh,
                    h_onceki: h_onceki.clone(),
                    h,
                    kapilar: vec![i, f, g, o],
                    c_onceki: Some(c_onceki),
                    c: Some(c),
                    xrh: None,
                }
            }
            HucreTuru::Gru => {
                let h2 = 2 * self.gizli;
                let a_rz =
                    xh.dot(&self.weights.slice(s![.., ..h2])) + self.biases.slice(s![.., ..h2]);
                let r = a_rz.slice(s![.., ..self.gizli]).mapv(sigmoid);
                let z = a_rz.slice(s![.., self.gizli..]).mapv(sigmoid);
                let rh = &r * h_onceki;
                let xrh = concatenate(Axis(1), &[x.view(), rh.view()]).expect("aynı satır sayısı");
                let n = (xrh.dot(&self.weights.slice(s![.., h2..]))
                    + self.biases.slice(s![.., h2..]))
                .mapv(Float::tanh);
                let h = &z.mapv(|v| 1.0 - v) * &n + &z * h_onceki;
                Adim {
                    xh,
                    h_onceki: h_onceki.clone(),
                    h,
                    kapilar: vec![r, z, n],
                    c_onceki: None,
                    c: None,
                    xrh: Some(xrh),
                }
            }
        }
    }

    /// Bir adımın geri yayılımı. `dh`: bu adımın gizli durumuna gelen toplam
    /// gradyan; `dc`: (LSTM) sonraki adımdan gelen hücre gradyanı.
    /// Dönüş: (dx_t, dh_{t-1}, dc_{t-1}); dW ve db'ye ekler.
    fn geri_adim(
        &self,
        adim: &Adim,
        dh: &Array2<Float>,
        dc: Option<&Array2<Float>>,
        dw: &mut Array2<Float>,
        db: &mut Array2<Float>,
    ) -> (Array2<Float>, Array2<Float>, Option<Array2<Float>>) {
        let d = self.giris;
        match self.hucre {
            HucreTuru::Basit => {
                let da = dh * &adim.h.mapv(|h| 1.0 - h * h);
                *dw += &adim.xh.t().dot(&da);
                *db += &da.sum_axis(Axis(0)).insert_axis(Axis(0));
                let dxh = da.dot(&self.weights.t());
                (
                    dxh.slice(s![.., ..d]).to_owned(),
                    dxh.slice(s![.., d..]).to_owned(),
                    None,
                )
            }
            HucreTuru::Lstm => {
                let (i, f, g, o) = (
                    &adim.kapilar[0],
                    &adim.kapilar[1],
                    &adim.kapilar[2],
                    &adim.kapilar[3],
                );
                let c = adim.c.as_ref().expect("LSTM c");
                let c_onceki = adim.c_onceki.as_ref().expect("LSTM c_onceki");
                let tc = c.mapv(Float::tanh);
                let mut dc_t = dh * o * &tc.mapv(|t| 1.0 - t * t);
                if let Some(dc) = dc {
                    dc_t += dc;
                }
                let d_o = dh * &tc;
                let d_i = &dc_t * g;
                let d_g = &dc_t * i;
                let d_f = &dc_t * c_onceki;
                let dz = concatenate(
                    Axis(1),
                    &[
                        (&d_i * &i.mapv(|v| v * (1.0 - v))).view(),
                        (&d_f * &f.mapv(|v| v * (1.0 - v))).view(),
                        (&d_g * &g.mapv(|v| 1.0 - v * v)).view(),
                        (&d_o * &o.mapv(|v| v * (1.0 - v))).view(),
                    ],
                )
                .expect("aynı satır sayısı");
                *dw += &adim.xh.t().dot(&dz);
                *db += &dz.sum_axis(Axis(0)).insert_axis(Axis(0));
                let dxh = dz.dot(&self.weights.t());
                (
                    dxh.slice(s![.., ..d]).to_owned(),
                    dxh.slice(s![.., d..]).to_owned(),
                    Some(&dc_t * f),
                )
            }
            HucreTuru::Gru => {
                let h2 = 2 * self.gizli;
                let (r, z, n) = (&adim.kapilar[0], &adim.kapilar[1], &adim.kapilar[2]);
                let xrh = adim.xrh.as_ref().expect("GRU xrh");
                let h_onceki = &adim.h_onceki;

                let dn = dh * &z.mapv(|v| 1.0 - v);
                let dz = dh * &(h_onceki - n);
                let mut dh_onceki = dh * z;

                // Aday durum: n = tanh([x, r⊙h] Wn + bn)
                let da_n = &dn * &n.mapv(|v| 1.0 - v * v);
                dw.slice_mut(s![.., h2..])
                    .scaled_add(1.0, &xrh.t().dot(&da_n));
                db.slice_mut(s![.., h2..])
                    .scaled_add(1.0, &da_n.sum_axis(Axis(0)).insert_axis(Axis(0)));
                let dxrh = da_n.dot(&self.weights.slice(s![.., h2..]).t());
                let mut dx = dxrh.slice(s![.., ..d]).to_owned();
                let d_rh = dxrh.slice(s![.., d..]).to_owned();
                let dr = &d_rh * h_onceki;
                dh_onceki += &(&d_rh * r);

                // Sıfırlama ve güncelleme kapıları
                let da_rz = concatenate(
                    Axis(1),
                    &[
                        (&dr * &r.mapv(|v| v * (1.0 - v))).view(),
                        (&dz * &z.mapv(|v| v * (1.0 - v))).view(),
                    ],
                )
                .expect("aynı satır sayısı");
                dw.slice_mut(s![.., ..h2])
                    .scaled_add(1.0, &adim.xh.t().dot(&da_rz));
                db.slice_mut(s![.., ..h2])
                    .scaled_add(1.0, &da_rz.sum_axis(Axis(0)).insert_axis(Axis(0)));
                let dxh = da_rz.dot(&self.weights.slice(s![.., ..h2]).t());
                dx += &dxh.slice(s![.., ..d]);
                dh_onceki += &dxh.slice(s![.., d..]);
                (dx, dh_onceki, None)
            }
        }
    }
}

impl Layer for Tekrarlayan {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        let beklenen = self.sekans * self.giris;
        if input.ncols() != beklenen {
            return Err(TurkError::ShapeMismatch(format!(
                "{}: beklenen {} özellik (sekans {} × giris {}), gelen {}",
                self.hucre.katman_adi(),
                beklenen,
                self.sekans,
                self.giris,
                input.ncols()
            )));
        }
        let batch = input.nrows();
        let mut h = Array2::zeros((batch, self.gizli));
        let mut c = (self.hucre == HucreTuru::Lstm).then(|| Array2::zeros((batch, self.gizli)));
        let mut adimlar = Vec::with_capacity(self.sekans);
        let mut cikti = Array2::zeros((batch, self.cikti_boyutu()));
        for t in 0..self.sekans {
            let x_t = input.slice(s![.., t * self.giris..(t + 1) * self.giris]);
            let adim = self.ileri_adim(&x_t, &h, c.as_ref());
            h = adim.h.clone();
            c = adim.c.clone();
            if self.dizi_dondur {
                cikti
                    .slice_mut(s![.., t * self.gizli..(t + 1) * self.gizli])
                    .assign(&h);
            }
            adimlar.push(adim);
        }
        if !self.dizi_dondur {
            cikti.assign(&h);
        }
        self.adimlar = adimlar;
        Ok(cikti)
    }

    fn backward(
        &self,
        input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        if self.adimlar.len() != self.sekans {
            return Err(TurkError::LayerError(format!(
                "{}: forward çağrılmadan backward yapılamaz",
                self.hucre.katman_adi()
            )));
        }
        if grad_output.ncols() != self.cikti_boyutu() {
            return Err(TurkError::ShapeMismatch(format!(
                "{} backward: beklenen {} gradyan sütunu, gelen {}",
                self.hucre.katman_adi(),
                self.cikti_boyutu(),
                grad_output.ncols()
            )));
        }
        let batch = input.nrows();
        let mut grad_input = Array2::zeros(input.dim());
        let mut dw = Array2::zeros(self.weights.dim());
        let mut db = Array2::zeros(self.biases.dim());
        let mut dh_sonraki: Array2<Float> = Array2::zeros((batch, self.gizli));
        let mut dc_sonraki: Option<Array2<Float>> = None;

        // Zamanda geri yayılım (BPTT)
        for t in (0..self.sekans).rev() {
            let mut dh = dh_sonraki;
            if self.dizi_dondur {
                dh += &grad_output.slice(s![.., t * self.gizli..(t + 1) * self.gizli]);
            } else if t == self.sekans - 1 {
                dh += grad_output;
            }
            let (dx, dh_onceki, dc_onceki) =
                self.geri_adim(&self.adimlar[t], &dh, dc_sonraki.as_ref(), &mut dw, &mut db);
            grad_input
                .slice_mut(s![.., t * self.giris..(t + 1) * self.giris])
                .assign(&dx);
            dh_sonraki = dh_onceki;
            dc_sonraki = dc_onceki;
        }
        Ok((grad_input, dw, db))
    }

    fn update(
        &mut self,
        grad_weights: &ArrayView2<Float>,
        grad_biases: &ArrayView2<Float>,
        learning_rate: Float,
    ) -> Result<()> {
        if self.trainable {
            self.weights.scaled_add(-learning_rate, grad_weights);
            self.biases.scaled_add(-learning_rate, grad_biases);
        }
        Ok(())
    }

    fn get_weights(&self) -> Result<Array2<Float>> {
        Ok(self.weights.clone())
    }
    fn get_biases(&self) -> Result<Array2<Float>> {
        Ok(self.biases.clone())
    }
    fn set_weights(&mut self, w: &ArrayView2<Float>) -> Result<()> {
        if w.dim() != self.weights.dim() {
            return Err(TurkError::ShapeMismatch(format!(
                "{}: ağırlık boyutu {:?} bekleniyordu, {:?} geldi",
                self.hucre.katman_adi(),
                self.weights.dim(),
                w.dim()
            )));
        }
        self.weights = w.to_owned();
        Ok(())
    }
    fn set_biases(&mut self, b: &ArrayView2<Float>) -> Result<()> {
        if b.dim() != self.biases.dim() {
            return Err(TurkError::ShapeMismatch(format!(
                "{}: bias boyutu {:?} bekleniyordu, {:?} geldi",
                self.hucre.katman_adi(),
                self.biases.dim(),
                b.dim()
            )));
        }
        self.biases = b.to_owned();
        Ok(())
    }
    fn activation_type(&self) -> Activation {
        Activation::Tanh
    }
    fn layer_type(&self) -> &'static str {
        self.hucre.katman_adi()
    }
    fn input_size(&self) -> usize {
        self.sekans * self.giris
    }
    fn output_size(&self) -> usize {
        self.cikti_boyutu()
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
        self.adimlar.clear();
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
        m.insert("hucre".into(), self.hucre.kod());
        m.insert("giris".into(), self.giris as Float);
        m.insert("gizli".into(), self.gizli as Float);
        m.insert("sekans".into(), self.sekans as Float);
        m.insert(
            "dizi_dondur".into(),
            if self.dizi_dondur { 1.0 } else { 0.0 },
        );
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    #[cfg(not(feature = "f32"))]
    fn rastgele(satir: usize, sutun: usize, tohum: u64) -> Array2<Float> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(tohum);
        Array2::from_shape_fn((satir, sutun), |_| rng.gen_range(-1.0..1.0))
    }

    #[cfg(not(feature = "f32"))]
    /// Kayıp L = Σ (çıktı ⊙ R) ile analitik gradyanı sonlu farklarla karşılaştırır.
    fn gradyan_kontrolu(hucre: HucreTuru, dizi_dondur: bool) {
        let (giris, gizli, sekans, batch) = (3, 4, 5, 2);
        let mut katman = Tekrarlayan::new(hucre, giris, gizli, sekans, dizi_dondur).unwrap();
        katman.weights = rastgele(giris + gizli, hucre.kapi_sayisi() * gizli, 1) * 0.5;
        katman.biases = rastgele(1, hucre.kapi_sayisi() * gizli, 2) * 0.1;
        let x = rastgele(batch, sekans * giris, 3);
        let r = rastgele(batch, katman.output_size(), 4);

        let kayip = |k: &mut Tekrarlayan, x: &Array2<Float>| -> Float {
            (k.forward(&x.view()).unwrap() * &r).sum()
        };

        katman.forward(&x.view()).unwrap();
        let (gx, gw, gb) = katman.backward(&x.view(), &r.view()).unwrap();

        let eps = 1e-5;
        let tol = 1e-4;
        let kontrol = |analitik: Float, sayisal: Float, ne: &str| {
            let olcek = analitik.abs().max(sayisal.abs()).max(1.0);
            assert!(
                (analitik - sayisal).abs() / olcek < tol,
                "{hucre:?} {ne}: analitik {analitik} ≠ sayısal {sayisal}"
            );
        };

        for idx in [
            (0, 0),
            (2, gw.ncols() / 2 + 1),
            (giris + 1, 3),
            (giris + gizli - 1, gw.ncols() - 1),
        ] {
            let mut k = katman.clone();
            k.weights[idx] += eps;
            let arti = kayip(&mut k, &x);
            k.weights[idx] -= 2.0 * eps;
            let eksi = kayip(&mut k, &x);
            kontrol(gw[idx], (arti - eksi) / (2.0 * eps), &format!("dW{idx:?}"));
        }
        for j in [0, gb.ncols() / 2, gb.ncols() - 1] {
            let mut k = katman.clone();
            k.biases[[0, j]] += eps;
            let arti = kayip(&mut k, &x);
            k.biases[[0, j]] -= 2.0 * eps;
            let eksi = kayip(&mut k, &x);
            kontrol(gb[[0, j]], (arti - eksi) / (2.0 * eps), &format!("db[{j}]"));
        }
        for idx in [(0, 0), (1, 7), (0, sekans * giris - 1)] {
            let mut xp = x.clone();
            xp[idx] += eps;
            let arti = kayip(&mut katman.clone(), &xp);
            xp[idx] -= 2.0 * eps;
            let eksi = kayip(&mut katman.clone(), &xp);
            kontrol(gx[idx], (arti - eksi) / (2.0 * eps), &format!("dx{idx:?}"));
        }
    }

    #[test]
    #[cfg(not(feature = "f32"))]
    fn basit_rnn_gradyan() {
        gradyan_kontrolu(HucreTuru::Basit, false);
        gradyan_kontrolu(HucreTuru::Basit, true);
    }

    #[test]
    #[cfg(not(feature = "f32"))]
    fn lstm_gradyan() {
        gradyan_kontrolu(HucreTuru::Lstm, false);
        gradyan_kontrolu(HucreTuru::Lstm, true);
    }

    #[test]
    #[cfg(not(feature = "f32"))]
    fn gru_gradyan() {
        gradyan_kontrolu(HucreTuru::Gru, false);
        gradyan_kontrolu(HucreTuru::Gru, true);
    }

    #[test]
    fn cikti_boyutlari() {
        let mut k = Tekrarlayan::new(HucreTuru::Lstm, 2, 3, 4, false).unwrap();
        assert_eq!(
            k.forward(&Array2::zeros((5, 8)).view()).unwrap().dim(),
            (5, 3)
        );
        let mut k = Tekrarlayan::new(HucreTuru::Gru, 2, 3, 4, true).unwrap();
        assert_eq!(
            k.forward(&Array2::zeros((5, 8)).view()).unwrap().dim(),
            (5, 12)
        );
        assert!(k.forward(&Array2::zeros((5, 7)).view()).is_err());
    }

    #[test]
    fn lstm_unutma_kapisi_bias_bir() {
        let k = Tekrarlayan::new(HucreTuru::Lstm, 2, 3, 4, false).unwrap();
        assert!(k.biases.slice(s![.., 3..6]).iter().all(|&b| b == 1.0));
        assert!(k.biases.slice(s![.., ..3]).iter().all(|&b| b == 0.0));
    }

    /// Hafıza görevi: etiket, 6 adımlık dizinin İLK elemanıdır (sonraki adımlar
    /// gürültü). Yalnızca bilgiyi zamanda taşıyabilen bir katman çözer.
    fn hafiza_verisi(n: usize) -> (Array2<Float>, Array2<Float>) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let x = Array2::from_shape_fn((n, 6), |_| if rng.gen_bool(0.5) { 1.0 } else { 0.0 });
        let y = x.slice(s![.., 0..1]).to_owned();
        (x, y)
    }

    fn hafiza_ogrenir(hucre: HucreTuru) {
        use crate::katman_kayit::KatmanKayit;
        use crate::model::Sequential;
        use crate::optimizer::Adam;

        let (x, y) = hafiza_verisi(128);
        let ad = match hucre {
            HucreTuru::Basit => "rnn",
            HucreTuru::Lstm => "lstm",
            HucreTuru::Gru => "gru",
        };
        let kayit = KatmanKayit::varsayilan();
        let mut model = Sequential::new();
        model
            .add_boxed(
                kayit
                    .dsl_olustur_tamam(&format!("{ad}(giris=1, gizli=8, sekans=6)"))
                    .unwrap(),
            )
            .add_boxed(kayit.dsl_olustur_tamam("yogun(8, 1, \"sigmoid\")").unwrap())
            .compile_with_loss(
                Box::new(Adam::new(0.02, 0.9, 0.999, 1e-8)),
                Box::new(crate::loss::MSE),
            );
        model.fit(&x.view(), &y.view(), 60, 16, None).unwrap();
        let tahmin = model.predict(&x.view()).unwrap();
        let dogru = tahmin
            .iter()
            .zip(y.iter())
            .filter(|(t, y)| (**t > 0.5) == (**y > 0.5))
            .count();
        assert!(dogru >= 120, "{hucre:?} hafıza görevi: {dogru}/128 doğru");

        // Kaydet → yükle → aynı çıktılar
        let json = model.to_json_string().unwrap();
        let mut yuklenen = Sequential::new();
        yuklenen.load_from_json_str(&json).unwrap();
        let tahmin2 = yuklenen.predict(&x.view()).unwrap();
        for (a, b) in tahmin.iter().zip(tahmin2.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "{hucre:?}: yükleme sonrası çıktı değişti"
            );
        }
    }

    #[test]
    fn rnn_hafiza_gorevi() {
        hafiza_ogrenir(HucreTuru::Basit);
    }

    #[test]
    fn lstm_hafiza_gorevi() {
        hafiza_ogrenir(HucreTuru::Lstm);
    }

    #[test]
    fn gru_hafiza_gorevi() {
        hafiza_ogrenir(HucreTuru::Gru);
    }
}

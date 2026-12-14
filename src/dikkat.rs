//! Öz-dikkat (self-attention) katmanı — ölçekli nokta çarpımı dikkati.
//!
//! Girdi düzeni RNN ve gömme katmanlarıyla aynıdır: `(batch, sekans * giris)`.
//! Her zaman adımı diğer tüm adımlara bakar:
//!
//! ```text
//! Q = X Wq + bq,  K = X Wk + bk,  V = X Wv + bv
//! A = softmax(Q Kᵀ / √boyut)          (sekans × sekans dikkat ağırlıkları)
//! Y = A V
//! ```
//!
//! Çıkış:
//! - `dizi_dondur = false` (varsayılan): `Y`'nin zaman ortalaması, `(batch, boyut)` —
//!   doğrudan `yogun` katmanına bağlanabilir.
//! - `dizi_dondur = true`: `(batch, sekans * boyut)` — üst üste dikkat ya da RNN için.
//!
//! Ağırlıklar tek matriste tutulur: `(giris, 3 * boyut)` = `[Wq | Wk | Wv]`.
//! Varsayılan olarak girdiye sinüs/kosinüs konum kodlaması eklenir (`konum=hayır`
//! ile kapatılır); böylece sözcük sırası çıktıyı etkiler.
//! Tek başlıklıdır ve dolgu maskesi uygulamaz; dolgu belirteçleri de dikkate
//! katılır (gömme katmanı onlar için de bir vektör öğrenir).

use crate::aktivasyon::Activation;
use crate::dtype::Float;
use crate::error::{Result, TurkError};
use crate::initializers::{GlorotUniform, Initializer};
use crate::layer::Layer;
use ndarray::{s, Array2, ArrayView2, Axis};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
struct Onbellek {
    /// `(batch * sekans, giris)`
    x: Array2<Float>,
    /// `(batch * sekans, 3 * boyut)` = `[Q | K | V]`
    qkv: Array2<Float>,
    /// Her örnek için `(sekans, sekans)` dikkat ağırlıkları
    agirliklar: Vec<Array2<Float>>,
}

/// Tek başlıklı öz-dikkat katmanı.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OzDikkat {
    pub giris: usize,
    pub boyut: usize,
    pub sekans: usize,
    pub dizi_dondur: bool,
    /// Girdiye sinüs/kosinüs konum kodlaması eklenir mi (varsayılan: evet).
    /// Kapalıyken ortalama alınan çıktı belirteç sırasından bağımsızdır.
    #[serde(default = "varsayilan_konum")]
    pub konum: bool,
    /// `(giris, 3 * boyut)`
    pub weights: Array2<Float>,
    /// `(1, 3 * boyut)`
    pub biases: Array2<Float>,
    pub trainable: bool,
    #[serde(skip)]
    onbellek: Option<Onbellek>,
}

impl OzDikkat {
    pub fn new(giris: usize, boyut: usize, sekans: usize, dizi_dondur: bool) -> Result<Self> {
        if giris == 0 || boyut == 0 || sekans == 0 {
            return Err(TurkError::LayerError(
                "dikkat: giris, boyut ve sekans sıfır olamaz".into(),
            ));
        }
        Ok(Self {
            giris,
            boyut,
            sekans,
            dizi_dondur,
            konum: true,
            weights: GlorotUniform::new().initialize((giris, 3 * boyut))?,
            biases: Array2::zeros((1, 3 * boyut)),
            trainable: true,
            onbellek: None,
        })
    }

    fn cikti_boyutu(&self) -> usize {
        if self.dizi_dondur {
            self.sekans * self.boyut
        } else {
            self.boyut
        }
    }

    fn olcek(&self) -> Float {
        1.0 / (self.boyut as Float).sqrt()
    }

    /// Son ileri geçişteki dikkat ağırlıkları (örnek başına `sekans × sekans`).
    /// Modelin hangi belirtece baktığını görselleştirmek için.
    pub fn son_dikkat_agirliklari(&self) -> Option<&[Array2<Float>]> {
        self.onbellek.as_ref().map(|o| o.agirliklar.as_slice())
    }
}

fn varsayilan_konum() -> bool {
    true
}

/// Vaswani vd. (2017) sinüs/kosinüs konum kodlaması, `(sekans, boyut)`.
pub fn konum_kodlamasi(sekans: usize, boyut: usize) -> Array2<Float> {
    Array2::from_shape_fn((sekans, boyut), |(t, i)| {
        let cift = (i / 2 * 2) as Float;
        let aci = t as Float / (10000.0 as Float).powf(cift / boyut as Float);
        if i % 2 == 0 {
            aci.sin()
        } else {
            aci.cos()
        }
    })
}

fn satir_softmax(mut m: Array2<Float>) -> Array2<Float> {
    for mut satir in m.rows_mut() {
        let en_buyuk = satir.iter().copied().fold(Float::NEG_INFINITY, Float::max);
        satir.mapv_inplace(|v| (v - en_buyuk).exp());
        let toplam = satir.sum();
        satir.mapv_inplace(|v| v / toplam);
    }
    m
}

impl Layer for OzDikkat {
    fn forward(&mut self, input: &ArrayView2<Float>) -> Result<Array2<Float>> {
        let beklenen = self.sekans * self.giris;
        if input.ncols() != beklenen {
            return Err(TurkError::ShapeMismatch(format!(
                "Dikkat: beklenen {beklenen} özellik (sekans {} × giris {}), gelen {}",
                self.sekans,
                self.giris,
                input.ncols()
            )));
        }
        let (batch, t, h) = (input.nrows(), self.sekans, self.boyut);
        let mut x = input
            .to_owned()
            .into_shape((batch * t, self.giris))
            .map_err(|e| TurkError::ShapeMismatch(format!("Dikkat: {e}")))?;
        if self.konum {
            let pe = konum_kodlamasi(t, self.giris);
            for b in 0..batch {
                let mut blok = x.slice_mut(s![b * t..(b + 1) * t, ..]);
                blok += &pe;
            }
        }
        let qkv = crate::hesap::carp(&x.view(), &self.weights.view())? + &self.biases;
        let olcek = self.olcek();

        let mut cikti = Array2::zeros((batch, self.cikti_boyutu()));
        let mut agirliklar = Vec::with_capacity(batch);
        for b in 0..batch {
            let blok = qkv.slice(s![b * t..(b + 1) * t, ..]);
            let q = blok.slice(s![.., ..h]);
            let k = blok.slice(s![.., h..2 * h]);
            let v = blok.slice(s![.., 2 * h..]);
            let a = satir_softmax(q.dot(&k.t()) * olcek);
            let y = a.dot(&v);
            if self.dizi_dondur {
                for ti in 0..t {
                    cikti
                        .slice_mut(s![b, ti * h..(ti + 1) * h])
                        .assign(&y.row(ti));
                }
            } else {
                cikti
                    .row_mut(b)
                    .assign(&y.mean_axis(Axis(0)).expect("sekans > 0"));
            }
            agirliklar.push(a);
        }
        self.onbellek = Some(Onbellek { x, qkv, agirliklar });
        Ok(cikti)
    }

    fn backward(
        &self,
        input: &ArrayView2<Float>,
        grad_output: &ArrayView2<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>, Array2<Float>)> {
        let ob = self.onbellek.as_ref().ok_or_else(|| {
            TurkError::LayerError("Dikkat: forward çağrılmadan backward yapılamaz".into())
        })?;
        if grad_output.ncols() != self.cikti_boyutu() {
            return Err(TurkError::ShapeMismatch(format!(
                "Dikkat backward: beklenen {} gradyan sütunu, gelen {}",
                self.cikti_boyutu(),
                grad_output.ncols()
            )));
        }
        let (batch, t, h) = (input.nrows(), self.sekans, self.boyut);
        let olcek = self.olcek();
        let mut d_qkv = Array2::<Float>::zeros((batch * t, 3 * h));

        for b in 0..batch {
            let blok = ob.qkv.slice(s![b * t..(b + 1) * t, ..]);
            let q = blok.slice(s![.., ..h]);
            let k = blok.slice(s![.., h..2 * h]);
            let v = blok.slice(s![.., 2 * h..]);
            let a = &ob.agirliklar[b];

            // dY: (t, h)
            let dy = if self.dizi_dondur {
                grad_output
                    .row(b)
                    .to_owned()
                    .into_shape((t, h))
                    .map_err(|e| TurkError::ShapeMismatch(format!("Dikkat: {e}")))?
            } else {
                let g = grad_output.row(b).mapv(|v| v / t as Float);
                g.broadcast((t, h)).expect("yayın").to_owned()
            };

            let dv = a.t().dot(&dy);
            let da = dy.dot(&v.t());
            // softmax geri yayılımı: dS = A ⊙ (dA − Σ_j dA⊙A)
            let satir_toplam = (&da * a).sum_axis(Axis(1)).insert_axis(Axis(1));
            let ds = a * &(&da - &satir_toplam) * olcek;
            let dq = ds.dot(&k);
            let dk = ds.t().dot(&q);

            let mut hedef = d_qkv.slice_mut(s![b * t..(b + 1) * t, ..]);
            hedef.slice_mut(s![.., ..h]).assign(&dq);
            hedef.slice_mut(s![.., h..2 * h]).assign(&dk);
            hedef.slice_mut(s![.., 2 * h..]).assign(&dv);
        }

        let dw = crate::hesap::carp(&ob.x.t(), &d_qkv.view())?;
        let db = d_qkv.sum_axis(Axis(0)).insert_axis(Axis(0));
        let dx = crate::hesap::carp(&d_qkv.view(), &self.weights.t())?
            .into_shape((batch, t * self.giris))
            .map_err(|e| TurkError::ShapeMismatch(format!("Dikkat: {e}")))?;
        Ok((dx, dw, db))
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
                "Dikkat: ağırlık boyutu {:?} bekleniyordu, {:?} geldi",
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
                "Dikkat: bias boyutu {:?} bekleniyordu, {:?} geldi",
                self.biases.dim(),
                b.dim()
            )));
        }
        self.biases = b.to_owned();
        Ok(())
    }
    fn activation_type(&self) -> Activation {
        Activation::Linear
    }
    fn layer_type(&self) -> &'static str {
        "SelfAttention"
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
        self.onbellek = None;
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
        m.insert("giris".into(), self.giris as Float);
        m.insert("boyut".into(), self.boyut as Float);
        m.insert("sekans".into(), self.sekans as Float);
        m.insert(
            "dizi_dondur".into(),
            if self.dizi_dondur { 1.0 } else { 0.0 },
        );
        m.insert("konum".into(), if self.konum { 1.0 } else { 0.0 });
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn rastgele(satir: usize, sutun: usize, tohum: u64) -> Array2<Float> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(tohum);
        Array2::from_shape_fn((satir, sutun), |_| rng.gen_range(-1.0..1.0))
    }

    #[cfg(not(feature = "f32"))]
    fn gradyan_kontrolu(dizi_dondur: bool) {
        let (giris, boyut, sekans, batch) = (3, 4, 5, 2);
        let mut katman = OzDikkat::new(giris, boyut, sekans, dizi_dondur).unwrap();
        katman.biases = rastgele(1, 3 * boyut, 2) * 0.1;
        let x = rastgele(batch, sekans * giris, 3);
        let r = rastgele(batch, katman.output_size(), 4);
        let kayip =
            |k: &mut OzDikkat, x: &Array2<Float>| (k.forward(&x.view()).unwrap() * &r).sum();

        katman.forward(&x.view()).unwrap();
        let (gx, gw, gb) = katman.backward(&x.view(), &r.view()).unwrap();
        let eps = 1e-5;
        let kontrol = |a: Float, n: Float, ne: String| {
            let olcek = a.abs().max(n.abs()).max(1.0);
            assert!(
                (a - n).abs() / olcek < 1e-4,
                "{ne}: analitik {a} ≠ sayısal {n}"
            );
        };
        for i in 0..giris {
            for j in 0..3 * boyut {
                let mut k = katman.clone();
                k.weights[[i, j]] += eps;
                let arti = kayip(&mut k, &x);
                k.weights[[i, j]] -= 2.0 * eps;
                let eksi = kayip(&mut k, &x);
                kontrol(
                    gw[[i, j]],
                    (arti - eksi) / (2.0 * eps),
                    format!("dW[{i},{j}]"),
                );
            }
        }
        for j in 0..3 * boyut {
            let mut k = katman.clone();
            k.biases[[0, j]] += eps;
            let arti = kayip(&mut k, &x);
            k.biases[[0, j]] -= 2.0 * eps;
            let eksi = kayip(&mut k, &x);
            kontrol(gb[[0, j]], (arti - eksi) / (2.0 * eps), format!("db[{j}]"));
        }
        for idx in [(0, 0), (1, 7), (0, sekans * giris - 1)] {
            let mut xp = x.clone();
            xp[idx] += eps;
            let arti = kayip(&mut katman.clone(), &xp);
            xp[idx] -= 2.0 * eps;
            let eksi = kayip(&mut katman.clone(), &xp);
            kontrol(gx[idx], (arti - eksi) / (2.0 * eps), format!("dx{idx:?}"));
        }
    }

    #[test]
    #[cfg(not(feature = "f32"))]
    fn dikkat_gradyan_ortalama() {
        gradyan_kontrolu(false);
    }

    #[test]
    #[cfg(not(feature = "f32"))]
    fn dikkat_gradyan_dizi() {
        gradyan_kontrolu(true);
    }

    #[test]
    fn konum_kodlamasi_sirayi_ayirt_eder() {
        let x = rastgele(1, 4 * 3, 9);
        // 0. ve 1. adımları yer değiştir
        let mut ters = x.clone();
        for j in 0..3 {
            ters.swap([0, j], [0, 3 + j]);
        }
        let mut k = OzDikkat::new(3, 4, 4, false).unwrap();
        let fark = |k: &mut OzDikkat| {
            let a = k.forward(&x.view()).unwrap();
            let b = k.forward(&ters.view()).unwrap();
            (a - b).mapv(Float::abs).sum()
        };
        let konumlu = fark(&mut k);
        k.konum = false;
        let konumsuz = fark(&mut k);
        // f32 derlemesinde toplama sırası farkı ~1e-7 düzeyinde yuvarlama bırakır
        let tolerans: Float = if std::mem::size_of::<Float>() == 4 {
            1e-4
        } else {
            1e-9
        };
        assert!(
            konumlu > 1e-6,
            "konum kodlamasıyla sıra önemli olmalı: {konumlu}"
        );
        assert!(
            konumsuz < tolerans,
            "konumsuz ortalama sıradan bağımsız: {konumsuz}"
        );
    }

    #[test]
    fn agirliklar_olasilik_dagilimi() {
        let mut k = OzDikkat::new(2, 3, 4, false).unwrap();
        let y = k.forward(&rastgele(3, 8, 1).view()).unwrap();
        assert_eq!(y.dim(), (3, 3));
        let a = k.son_dikkat_agirliklari().unwrap();
        assert_eq!(a.len(), 3);
        for m in a {
            assert_eq!(m.dim(), (4, 4));
            for satir in m.rows() {
                assert!((satir.sum() - 1.0).abs() < 1e-6);
                assert!(satir.iter().all(|&v| v >= 0.0));
            }
        }
    }

    #[test]
    fn dsl_ve_kaydet_yukle() {
        use crate::katman_kayit::KatmanKayit;
        use crate::model::Sequential;
        let kayit = KatmanKayit::varsayilan();
        let mut model = Sequential::new();
        model
            .add_boxed(
                kayit
                    .dsl_olustur_tamam("gommeli(kelime=10, boyut=4, sekans=6)")
                    .unwrap(),
            )
            .add_boxed(
                kayit
                    .dsl_olustur_tamam("dikkat(giris=4, boyut=8, sekans=6)")
                    .unwrap(),
            )
            .add_boxed(kayit.dsl_olustur_tamam("yogun(8, 1, \"sigmoid\")").unwrap())
            .compile(crate::optimizer::Adam::new(0.01, 0.9, 0.999, 1e-8));
        let x = Array2::from_shape_fn((3, 6), |(i, j)| ((i + j) % 10) as Float);
        let once = model.predict(&x.view()).unwrap();
        let mut yeni = Sequential::new();
        yeni.load_from_json_str(&model.to_json_string().unwrap())
            .unwrap();
        let sonra = yeni.predict(&x.view()).unwrap();
        for (a, b) in once.iter().zip(sonra.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}

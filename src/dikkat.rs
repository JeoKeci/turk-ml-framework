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
//!
//! **Çok başlıklı dikkat** (`baslik=H`): `boyut` H eşit parçaya bölünür; her
//! başlık kendi `Q, K, V` dilimiyle `√(boyut/H)` ölçeğinde ayrı dikkat hesaplar,
//! çıktılar yan yana birleştirilir. Ağırlık düzeni başlık sayısından bağımsızdır
//! (`baslik=1` önceki tek başlıklı katmanla aynıdır). Ayrı bir çıkış projeksiyonu
//! (`Wo`) yoktur; sonraki `yogun` katmanı başlıkları karıştırır.
//!
//! **Dolgu maskesi** (`maske=evet`): girdisi tamamen sıfır olan zaman adımları
//! dolgu sayılır; hiçbir adım onlara dikkat etmez ve ortalama çıkışta yalnız
//! gerçek adımlar ortalanır. Sıfır vektörü `gommeli(..., dolgu=evet)` üretir
//! (kimlik 0, `<dolgu>`), bu yüzden maske `gommeli`den hemen sonra kullanılır.
//! `dizi_dondur=evet` ile dolgu adımlarının çıktısı sıfır kalır; böylece üst
//! üste konan maskeli dikkat katmanları da dolguyu tanır. Bütün adımları dolgu
//! olan bir örnekte maske uygulanmaz.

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
    /// Her örnek ve başlık için `(sekans, sekans)` dikkat ağırlıkları
    /// (sıra: örnek 0 başlık 0, örnek 0 başlık 1, …)
    agirliklar: Vec<Array2<Float>>,
    /// Her örnek için gerçek (dolgu olmayan) adımlar; maske kapalıysa hepsi.
    gecerli: Vec<Vec<bool>>,
}

/// Öz-dikkat katmanı (tek ya da çok başlıklı, isteğe bağlı dolgu maskesi).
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
    /// Başlık sayısı (`boyut`u tam bölmeli). Eski kayıtlarda yoktur → 1.
    #[serde(default = "varsayilan_baslik")]
    pub baslik: usize,
    /// Tamamen sıfır girdi adımlarını dolgu sayıp maskeler.
    #[serde(default)]
    pub maske: bool,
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
            baslik: 1,
            maske: false,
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

    /// Başlık sayısını ayarlar; `boyut` başlık sayısına tam bölünmelidir.
    pub fn baslik_ile(mut self, baslik: usize) -> Result<Self> {
        if baslik == 0 || !self.boyut.is_multiple_of(baslik) {
            return Err(TurkError::LayerError(format!(
                "dikkat: boyut ({}) başlık sayısına ({baslik}) tam bölünmeli",
                self.boyut
            )));
        }
        self.baslik = baslik;
        Ok(self)
    }

    /// Başlık başına boyut.
    fn bas_boyut(&self) -> usize {
        self.boyut / self.baslik.max(1)
    }

    fn olcek(&self) -> Float {
        1.0 / (self.bas_boyut() as Float).sqrt()
    }

    /// Son ileri geçişteki dikkat ağırlıkları, `sekans × sekans`. Sıra: her
    /// örnek için başlıklar art arda (`örnek * baslik + başlık`). Modelin hangi
    /// belirtece baktığını görselleştirmek için.
    pub fn son_dikkat_agirliklari(&self) -> Option<&[Array2<Float>]> {
        self.onbellek.as_ref().map(|o| o.agirliklar.as_slice())
    }
}

fn varsayilan_konum() -> bool {
    true
}

fn varsayilan_baslik() -> usize {
    1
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
        let (nb, dh) = (self.baslik.max(1), self.bas_boyut());
        let mut x = input
            .to_owned()
            .into_shape((batch * t, self.giris))
            .map_err(|e| TurkError::ShapeMismatch(format!("Dikkat: {e}")))?;
        // Dolgu adımları konum kodlaması eklenmeden önce belirlenir.
        let gecerli: Vec<Vec<bool>> = (0..batch)
            .map(|b| {
                let adimlar: Vec<bool> = (0..t)
                    .map(|ti| !self.maske || x.row(b * t + ti).iter().any(|&v| v != 0.0))
                    .collect();
                if adimlar.iter().any(|&g| g) {
                    adimlar
                } else {
                    vec![true; t]
                }
            })
            .collect();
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
        let mut agirliklar = Vec::with_capacity(batch * nb);
        for (b, gecerli_b) in gecerli.iter().enumerate() {
            let blok = qkv.slice(s![b * t..(b + 1) * t, ..]);
            let mut y = Array2::<Float>::zeros((t, h));
            for bas in 0..nb {
                let (o, son) = (bas * dh, (bas + 1) * dh);
                let q = blok.slice(s![.., o..son]);
                let k = blok.slice(s![.., h + o..h + son]);
                let v = blok.slice(s![.., 2 * h + o..2 * h + son]);
                let mut puan = q.dot(&k.t()) * olcek;
                for (j, &g) in gecerli_b.iter().enumerate() {
                    if !g {
                        puan.column_mut(j).fill(Float::NEG_INFINITY);
                    }
                }
                let a = satir_softmax(puan);
                y.slice_mut(s![.., o..son]).assign(&a.dot(&v));
                agirliklar.push(a);
            }
            if self.dizi_dondur {
                // Dolgu adımlarının çıktısı sıfır kalır: üstteki maskeli
                // dikkat katmanı da onları dolgu olarak tanır.
                for ti in (0..t).filter(|&ti| gecerli_b[ti]) {
                    cikti
                        .slice_mut(s![b, ti * h..(ti + 1) * h])
                        .assign(&y.row(ti));
                }
            } else {
                let n = gecerli_b.iter().filter(|&&g| g).count() as Float;
                let mut satir = cikti.row_mut(b);
                for (ti, _) in gecerli_b.iter().enumerate().filter(|(_, &g)| g) {
                    satir.scaled_add(1.0 / n, &y.row(ti));
                }
            }
        }
        self.onbellek = Some(Onbellek {
            x,
            qkv,
            agirliklar,
            gecerli,
        });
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
        let (nb, dh) = (self.baslik.max(1), self.bas_boyut());
        let olcek = self.olcek();
        let mut d_qkv = Array2::<Float>::zeros((batch * t, 3 * h));

        for b in 0..batch {
            let blok = ob.qkv.slice(s![b * t..(b + 1) * t, ..]);
            let gecerli = &ob.gecerli[b];

            // dY: (t, h)
            let dy = if self.dizi_dondur {
                let mut dy = grad_output
                    .row(b)
                    .to_owned()
                    .into_shape((t, h))
                    .map_err(|e| TurkError::ShapeMismatch(format!("Dikkat: {e}")))?;
                for ti in (0..t).filter(|&ti| !gecerli[ti]) {
                    dy.row_mut(ti).fill(0.0);
                }
                dy
            } else {
                let n = gecerli.iter().filter(|&&g| g).count() as Float;
                let g = grad_output.row(b).mapv(|v| v / n);
                let mut dy = Array2::zeros((t, h));
                for (ti, _) in gecerli.iter().enumerate().filter(|(_, &g)| g) {
                    dy.row_mut(ti).assign(&g);
                }
                dy
            };

            let mut hedef = d_qkv.slice_mut(s![b * t..(b + 1) * t, ..]);
            for bas in 0..nb {
                let (o, son) = (bas * dh, (bas + 1) * dh);
                let q = blok.slice(s![.., o..son]);
                let k = blok.slice(s![.., h + o..h + son]);
                let v = blok.slice(s![.., 2 * h + o..2 * h + son]);
                let a = &ob.agirliklar[b * nb + bas];
                let dy_bas = dy.slice(s![.., o..son]);

                let dv = a.t().dot(&dy_bas);
                let da = dy_bas.dot(&v.t());
                // softmax geri yayılımı: dS = A ⊙ (dA − Σ_j dA⊙A); maskeli
                // sütunlarda A = 0 olduğundan gradyan da sıfırdır.
                let satir_toplam = (&da * a).sum_axis(Axis(1)).insert_axis(Axis(1));
                let ds = a * &(&da - &satir_toplam) * olcek;
                hedef.slice_mut(s![.., o..son]).assign(&ds.dot(&k));
                hedef
                    .slice_mut(s![.., h + o..h + son])
                    .assign(&ds.t().dot(&q));
                hedef.slice_mut(s![.., 2 * h + o..2 * h + son]).assign(&dv);
            }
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
        m.insert("baslik".into(), self.baslik as Float);
        m.insert("maske".into(), if self.maske { 1.0 } else { 0.0 });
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
    fn gradyan_kontrolu(dizi_dondur: bool, baslik: usize, maske: bool) {
        let (giris, boyut, sekans, batch) = (3, 4, 5, 2);
        let mut katman = OzDikkat::new(giris, boyut, sekans, dizi_dondur)
            .unwrap()
            .baslik_ile(baslik)
            .unwrap();
        katman.maske = maske;
        katman.biases = rastgele(1, 3 * boyut, 2) * 0.1;
        let mut x = rastgele(batch, sekans * giris, 3);
        if maske {
            // 0. örnekte ilk iki adım, 1. örnekte ilk adım dolgu
            x.slice_mut(s![0, ..2 * giris]).fill(0.0);
            x.slice_mut(s![1, ..giris]).fill(0.0);
        }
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
        // Dolgu adımlarında girdi değişirse maske de değişir; gerçek adımlar denenir.
        for idx in [(0, 2 * giris), (1, 7), (0, sekans * giris - 1)] {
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
        gradyan_kontrolu(false, 1, false);
    }

    #[test]
    #[cfg(not(feature = "f32"))]
    fn dikkat_gradyan_cok_baslik_ve_maske() {
        for dizi in [false, true] {
            gradyan_kontrolu(dizi, 2, false);
            gradyan_kontrolu(dizi, 1, true);
            gradyan_kontrolu(dizi, 4, true);
        }
    }

    #[test]
    #[cfg(not(feature = "f32"))]
    fn dikkat_gradyan_dizi() {
        gradyan_kontrolu(true, 1, false);
    }

    #[test]
    fn cok_baslik_ayri_tek_basliklarin_birlesimi() {
        // baslik=2, boyut=4 → her başlık kendi 2 sütunluk Q/K/V dilimiyle tek
        // başlıklı (boyut=2) bir katman gibi çalışır.
        let (giris, sekans) = (3, 4);
        let mut cok = OzDikkat::new(giris, 4, sekans, true)
            .unwrap()
            .baslik_ile(2)
            .unwrap();
        cok.weights = rastgele(giris, 12, 5);
        cok.biases = rastgele(1, 12, 6);
        let x = rastgele(2, sekans * giris, 7);
        let y = cok.forward(&x.view()).unwrap();
        for bas in 0..2 {
            let mut tek = OzDikkat::new(giris, 2, sekans, true).unwrap();
            for parca in 0..3 {
                let kaynak = s![.., parca * 4 + bas * 2..parca * 4 + bas * 2 + 2];
                let hedef = s![.., parca * 2..parca * 2 + 2];
                tek.weights
                    .slice_mut(hedef)
                    .assign(&cok.weights.slice(kaynak));
                tek.biases
                    .slice_mut(hedef)
                    .assign(&cok.biases.slice(kaynak));
            }
            let yt = tek.forward(&x.view()).unwrap();
            for b in 0..2 {
                for ti in 0..sekans {
                    for d in 0..2 {
                        let a = y[[b, ti * 4 + bas * 2 + d]];
                        let e = yt[[b, ti * 2 + d]];
                        assert!((a - e).abs() < 1e-5, "başlık {bas}: {a} ≠ {e}");
                    }
                }
            }
        }
        assert_eq!(cok.son_dikkat_agirliklari().unwrap().len(), 2 * 2);
        assert!(OzDikkat::new(3, 4, 2, false)
            .unwrap()
            .baslik_ile(3)
            .is_err());
    }

    #[test]
    fn maske_dolguyu_yok_sayar() {
        // Konumsuz, maskeli katman: [dolgu, dolgu, a, b, c] çıktısı, aynı
        // ağırlıklarla dolgusuz [a, b, c] çıktısına eşit olmalı.
        let giris = 3;
        let mut uzun = OzDikkat::new(giris, 4, 5, false)
            .unwrap()
            .baslik_ile(2)
            .unwrap();
        uzun.konum = false;
        uzun.maske = true;
        uzun.biases = rastgele(1, 12, 8);
        let mut kisa = uzun.clone();
        kisa.sekans = 3;
        let gercek = rastgele(1, 3 * giris, 9);
        let mut dolgulu = Array2::zeros((1, 5 * giris));
        dolgulu.slice_mut(s![.., 2 * giris..]).assign(&gercek);
        let a = uzun.forward(&dolgulu.view()).unwrap();
        let b = kisa.forward(&gercek.view()).unwrap();
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1e-6, "{x} ≠ {y}");
        }
        // Dolgu sütunlarına dikkat ağırlığı sıfır
        for m in uzun.son_dikkat_agirliklari().unwrap() {
            assert!(m
                .column(0)
                .iter()
                .chain(m.column(1).iter())
                .all(|&v| v == 0.0));
        }
        // Maskesiz katman dolguyu dikkate alır → farklı sonuç
        uzun.maske = false;
        let c = uzun.forward(&dolgulu.view()).unwrap();
        assert!(a.iter().zip(c.iter()).any(|(x, y)| (x - y).abs() > 1e-6));
        // Dizi çıkışında dolgu adımları sıfır kalır (üst katman maskesi için)
        let mut dizi = uzun.clone();
        dizi.maske = true;
        dizi.dizi_dondur = true;
        let d = dizi.forward(&dolgulu.view()).unwrap();
        assert!(d.slice(s![0, ..8]).iter().all(|&v| v == 0.0));
        assert!(d.slice(s![0, 8..]).iter().any(|&v| v != 0.0));
        // Tamamen dolgu örnek NaN üretmez
        uzun.maske = true;
        let bos = uzun.forward(&Array2::zeros((1, 5 * giris)).view()).unwrap();
        assert!(bos.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn gomme_dolgu_sifir_ve_ogrenilmez() {
        use crate::layer::Embedding;
        let mut g = Embedding::new(5, 3, 4).unwrap();
        g.dolgu = true;
        let x = Array2::from_shape_vec((1, 4), vec![0.0, 0.0, 2.0, 3.0]).unwrap();
        let y = g.forward(&x.view()).unwrap();
        assert!(y.slice(s![0, ..6]).iter().all(|&v| v == 0.0));
        assert!(y.slice(s![0, 6..]).iter().any(|&v| v != 0.0));
        let (_, gw, _) = g
            .backward(&x.view(), &Array2::ones((1, 12)).view())
            .unwrap();
        assert!(gw.row(0).iter().all(|&v| v == 0.0));
        assert!(gw.row(2).iter().all(|&v| v == 1.0));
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
                    .dsl_olustur_tamam("gommeli(kelime=10, boyut=4, sekans=6, dolgu=evet)")
                    .unwrap(),
            )
            .add_boxed(
                kayit
                    .dsl_olustur_tamam("dikkat(giris=4, boyut=8, sekans=6, baslik=4, maske=evet)")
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
        let ozet = yeni.layers[1].layer_metadata();
        assert_eq!((ozet["baslik"], ozet["maske"]), (4.0, 1.0));
        assert_eq!(yeni.layers[0].layer_metadata()["dolgu"], 1.0);
        // Aynı model ikili biçimle de aynı tahmini verir
        let mut ikili = Sequential::new();
        ikili
            .load_from_ikili_bytes(&model.to_ikili_bytes().unwrap())
            .unwrap();
        let ikili_tahmin = ikili.predict(&x.view()).unwrap();
        for (a, b) in once.iter().zip(ikili_tahmin.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}

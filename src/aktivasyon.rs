//! Aktivasyon fonksiyonları modülü
//!
//! Bu modül, sinir ağı katmanlarında kullanılan aktivasyon fonksiyonlarını içerir.
//! Her aktivasyon fonksiyonu için ileri yayılım (forward) ve geri yayılım (backward)
//! hesaplamaları burada tanımlanmıştır.

use crate::error::{Result, TurkError};
use ndarray::{Array2, ArrayView2, Axis};
use serde::{Deserialize, Serialize};
use std::fmt;

use crate::dtype::Float;

/// Aktivasyon fonksiyonları
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Activation {
    Relu,
    LeakyRelu(Float), // alpha değeri
    Sigmoid,
    Tanh,
    Softmax,
    Linear,
    Elu(Float), // alpha değeri
    Selu,
    Swish,
    /// GELU, tam tanım: `x·Φ(x)` (Hendrycks & Gimpel 2016; PyTorch varsayılanı,
    /// tanh yaklaşımı değil)
    Gelu,
    /// Mish: `x·tanh(softplus(x))` (Misra 2019)
    Mish,
}

/// Sayısal olarak kararlı softplus: `ln(1 + eˣ)`.
fn softplus(x: Float) -> Float {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn erf(x: Float) -> Float {
    crate::dtype::from_f64(libm::erf(crate::dtype::to_f64(x)))
}

const TERS_KOK_IKI: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// 1/√(2π)
const TERS_KOK_IKI_PI: f64 = 0.398_942_280_401_432_7;

impl Activation {
    /// Metinden aktivasyon oluşturur
    pub fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "relu" => Ok(Self::Relu),
            "leakyrelu" => Ok(Self::LeakyRelu(0.01)),
            "sigmoid" => Ok(Self::Sigmoid),
            "tanh" => Ok(Self::Tanh),
            "softmax" => Ok(Self::Softmax),
            "linear" => Ok(Self::Linear),
            "elu" => Ok(Self::Elu(1.0)),
            "selu" => Ok(Self::Selu),
            "swish" | "silu" => Ok(Self::Swish),
            "gelu" => Ok(Self::Gelu),
            "mish" => Ok(Self::Mish),
            _ => Err(TurkError::LayerError(format!(
                "Bilinmeyen aktivasyon: {}",
                s
            ))),
        }
    }

    /// İleri hesaplama
    pub fn forward(&self, x: &Array2<Float>) -> Array2<Float> {
        match self {
            Self::Relu => x.mapv(|v| if v > 0.0 { v } else { 0.0 }),
            Self::LeakyRelu(alpha) => x.mapv(|v| if v > 0.0 { v } else { v * alpha }),
            Self::Sigmoid => x.mapv(|v| 1.0 / (1.0 + (-v).exp())),
            Self::Tanh => x.mapv(|v| v.tanh()),
            Self::Softmax => {
                let mut result = Array2::zeros(x.dim());
                for (i, mut row) in result.axis_iter_mut(Axis(0)).enumerate() {
                    let x_row = x.row(i);
                    let max = x_row.fold(Float::NEG_INFINITY, |max, &v| max.max(v));
                    let exp_x = x_row.mapv(|v| (v - max).exp());
                    let sum_exp = exp_x.sum();
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = exp_x[j] / sum_exp;
                    }
                }
                result
            }
            Self::Linear => x.to_owned(),
            Self::Elu(alpha) => x.mapv(|v| if v > 0.0 { v } else { alpha * (v.exp() - 1.0) }),
            Self::Selu => x.mapv(|v| {
                let alpha = crate::dtype::from_f64(1.673_263_242_354_377_2);
                let scale = crate::dtype::from_f64(1.050_700_987_355_480_4);
                if v > 0.0 {
                    scale * v
                } else {
                    scale * alpha * (v.exp() - 1.0)
                }
            }),
            // swish(x) = x · σ(x) (önceden burada türevi hesaplanıyordu)
            Self::Swish => x.mapv(|v| v / (1.0 + (-v).exp())),
            Self::Gelu => {
                let k = crate::dtype::from_f64(TERS_KOK_IKI);
                x.mapv(|v| 0.5 * v * (1.0 + erf(v * k)))
            }
            Self::Mish => x.mapv(|v| v * softplus(v).tanh()),
        }
    }

    /// Geri yayılım: `z` aktivasyon girdisi, `grad` çıkışa göre gradyan;
    /// girdiye göre gradyanı döndürür. Softmax için tam Jacobian–vektör
    /// çarpımı yapılır: `s ⊙ (g − Σ g·s)` (eleman bazlı türevle ifade edilemez).
    pub fn geri_yay(&self, z: &Array2<Float>, grad: &ArrayView2<Float>) -> Array2<Float> {
        if let Self::Softmax = self {
            let s = self.forward(z);
            let mut sonuc = Array2::zeros(z.dim());
            for ((mut satir, s_satir), g_satir) in sonuc
                .axis_iter_mut(Axis(0))
                .zip(s.axis_iter(Axis(0)))
                .zip(grad.axis_iter(Axis(0)))
            {
                let nokta: Float = s_satir.iter().zip(g_satir.iter()).map(|(a, b)| a * b).sum();
                for ((o, &si), &gi) in satir.iter_mut().zip(s_satir.iter()).zip(g_satir.iter()) {
                    *o = si * (gi - nokta);
                }
            }
            return sonuc;
        }
        self.backward(z) * grad
    }

    /// Eleman bazlı türev. Softmax için tanımlı değildir (Jacobian köşegen
    /// değil); geri yayılımda [`Activation::geri_yay`] kullanın.
    pub fn backward(&self, x: &Array2<Float>) -> Array2<Float> {
        match self {
            Self::Relu => x.mapv(|v| if v > 0.0 { 1.0 } else { 0.0 }),
            Self::LeakyRelu(alpha) => x.mapv(|v| if v > 0.0 { 1.0 } else { *alpha }),
            Self::Sigmoid => {
                let sigmoid = self.forward(x);
                sigmoid.mapv(|v| v * (1.0 - v))
            }
            Self::Tanh => {
                let tanh = x.mapv(|v| v.tanh());
                tanh.mapv(|v| 1.0 - v * v)
            }
            Self::Softmax => {
                // Softmax türevi karmaşıktır, genellikle cross-entropy ile birlikte kullanılır
                // Bu durumda türev daha basittir (y_pred - y_true)
                Array2::ones(x.dim())
            }
            Self::Linear => Array2::ones(x.dim()),
            Self::Elu(alpha) => x.mapv(|v| if v > 0.0 { 1.0 } else { alpha * v.exp() }),
            Self::Selu => x.mapv(|v| {
                let alpha = crate::dtype::from_f64(1.673_263_242_354_377_2);
                let scale = crate::dtype::from_f64(1.050_700_987_355_480_4);
                if v > 0.0 {
                    scale
                } else {
                    scale * alpha * v.exp()
                }
            }),
            Self::Swish => {
                let sigmoid = x.mapv(|v| 1.0 / (1.0 + (-v).exp()));
                sigmoid.clone() + x * &sigmoid.mapv(|v| v * (1.0 - v))
            }
            // Φ(x) + x·φ(x)
            Self::Gelu => {
                let k = crate::dtype::from_f64(TERS_KOK_IKI);
                let c = crate::dtype::from_f64(TERS_KOK_IKI_PI);
                x.mapv(|v| 0.5 * (1.0 + erf(v * k)) + v * c * (-0.5 * v * v).exp())
            }
            // tanh(sp) + x·sech²(sp)·σ(x)
            Self::Mish => x.mapv(|v| {
                let t = softplus(v).tanh();
                let sigma = 1.0 / (1.0 + (-v).exp());
                t + v * (1.0 - t * t) * sigma
            }),
        }
    }
}

impl fmt::Display for Activation {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Relu => write!(f, "relu"),
            Self::LeakyRelu(alpha) => write!(f, "leaky_relu(alpha={})", alpha),
            Self::Sigmoid => write!(f, "sigmoid"),
            Self::Tanh => write!(f, "tanh"),
            Self::Softmax => write!(f, "softmax"),
            Self::Linear => write!(f, "linear"),
            Self::Elu(alpha) => write!(f, "elu(alpha={})", alpha),
            Self::Selu => write!(f, "selu"),
            Self::Swish => write!(f, "swish"),
            Self::Gelu => write!(f, "gelu"),
            Self::Mish => write!(f, "mish"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn test_activation_functions() {
        let input = arr2(&[[1.0, -1.0], [0.5, -0.5]]);

        // ReLU testi
        let relu_output = Activation::Relu.forward(&input);
        assert_eq!(relu_output[[0, 0]], 1.0);
        assert_eq!(relu_output[[0, 1]], 0.0);

        // Sigmoid testi
        let sigmoid_output = Activation::Sigmoid.forward(&input);
        assert!(sigmoid_output[[0, 0]] > 0.5);
        assert!(sigmoid_output[[0, 1]] < 0.5);

        // Tanh testi
        let tanh_output = Activation::Tanh.forward(&input);
        assert!(tanh_output[[0, 0]] > 0.0);
        assert!(tanh_output[[0, 1]] < 0.0);
    }

    fn yakin(ad: &str, a: Float, b: Float) {
        // f32 derlemesinde de geçecek göreli tolerans
        let tol = if std::mem::size_of::<Float>() == 4 {
            1e-5
        } else {
            1e-12
        };
        assert!(
            (a - b).abs() <= tol * b.abs().max(1.0),
            "{ad}: {a} ≠ referans {b}"
        );
    }

    // Python: 0.5·x·(1 + math.erf(x/√2)) ve x·tanh(log1p(exp(x)))
    const GELU_1: f64 = 0.8413447460685429;
    const GELU_EKSI_YARIM: f64 = -0.15426876936299344;
    const MISH_1: f64 = 0.8650983882673103;
    const MISH_EKSI_2: f64 = -0.2525014826957089;

    /// İleri değerler, Python `math` ile hesaplanmış referanslarla karşılaştırılır.
    #[test]
    fn referans_degerler() {
        let tek = |a: Activation, x: f64| a.forward(&arr2(&[[x as Float]]))[[0, 0]];
        let r = |v: f64| v as Float;
        yakin("relu(-2)", tek(Activation::Relu, -2.0), 0.0);
        yakin("relu(3)", tek(Activation::Relu, 3.0), 3.0);
        yakin("leaky(-2)", tek(Activation::LeakyRelu(0.1), -2.0), r(-0.2));
        yakin(
            "sigmoid(1)",
            tek(Activation::Sigmoid, 1.0),
            r(0.7310585786300049),
        );
        yakin(
            "tanh(0.5)",
            tek(Activation::Tanh, 0.5),
            r(0.46211715726000974),
        );
        yakin(
            "swish(1)",
            tek(Activation::Swish, 1.0),
            r(0.7310585786300049),
        );
        yakin(
            "swish(-2)",
            tek(Activation::Swish, -2.0),
            r(-0.2384058440442351),
        );
        yakin(
            "elu(-1)",
            tek(Activation::Elu(1.0), -1.0),
            r(-0.6321205588285577),
        );
        yakin(
            "selu(-1)",
            tek(Activation::Selu, -1.0),
            r(-1.1113307378125625),
        );
        yakin("selu(1)", tek(Activation::Selu, 1.0), r(1.0507009873554805));
        yakin("linear(-7)", tek(Activation::Linear, -7.0), -7.0);
        yakin("gelu(1)", tek(Activation::Gelu, 1.0), r(GELU_1));
        yakin(
            "gelu(-0.5)",
            tek(Activation::Gelu, -0.5),
            r(GELU_EKSI_YARIM),
        );
        yakin("mish(1)", tek(Activation::Mish, 1.0), r(MISH_1));
        yakin("mish(-2)", tek(Activation::Mish, -2.0), r(MISH_EKSI_2));
        let s = Activation::Softmax.forward(&arr2(&[[1.0, 2.0, 3.0]]));
        for (j, beklenen) in [0.09003057317038045, 0.24472847105479764, 0.6652409557748219]
            .into_iter()
            .enumerate()
        {
            yakin(&format!("softmax[{j}]"), s[[0, j]], r(beklenen));
        }
    }

    fn hepsi() -> Vec<Activation> {
        vec![
            Activation::Relu,
            Activation::LeakyRelu(0.1),
            Activation::Sigmoid,
            Activation::Tanh,
            Activation::Softmax,
            Activation::Linear,
            Activation::Elu(1.0),
            Activation::Selu,
            Activation::Swish,
            Activation::Gelu,
            Activation::Mish,
        ]
    }

    /// Çok büyük/küçük girdilerde taşma NaN ya da sonsuz üretmez; softmax
    /// satırları 1'e toplanır.
    #[test]
    fn asiri_girdilerde_sonlu() {
        let x = arr2(&[[-1000.0, -50.0, 0.0, 50.0, 700.0]]);
        let g = Array2::ones(x.dim());
        for a in hepsi() {
            let y = a.forward(&x);
            let d = a.geri_yay(&x, &g.view());
            assert!(
                y.iter().chain(d.iter()).all(|v| v.is_finite()),
                "{a}: ileri {y:?}, geri {d:?}"
            );
        }
        let s = Activation::Softmax.forward(&x);
        yakin("softmax toplamı", s.sum(), 1.0);
    }

    /// `geri_yay`, merkezi farkla hesaplanan türevle karşılaştırılır
    /// (kırılma noktası 0 dışındaki noktalarda).
    #[cfg(not(feature = "f32"))]
    #[test]
    fn turevler_sayisal_turevle_uyusur() {
        let x = arr2(&[[-2.3, -0.7, 0.4, 1.9]]);
        let r = arr2(&[[0.3, -1.1, 0.8, 0.5]]);
        let eps = 1e-6;
        for a in hepsi() {
            let analitik = a.geri_yay(&x, &r.view());
            for j in 0..x.ncols() {
                let mut xp = x.clone();
                xp[[0, j]] += eps;
                let ust = (a.forward(&xp) * &r).sum();
                xp[[0, j]] -= 2.0 * eps;
                let alt = (a.forward(&xp) * &r).sum();
                let sayisal = (ust - alt) / (2.0 * eps);
                assert!(
                    (analitik[[0, j]] - sayisal).abs() < 1e-6,
                    "{a}[{j}]: analitik {} ≠ sayısal {sayisal}",
                    analitik[[0, j]]
                );
            }
        }
    }
}

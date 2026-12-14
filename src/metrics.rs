use crate::error::{Result, TurkError};
use ndarray::ArrayView2;
use ndarray_stats::QuantileExt;
use serde::{Deserialize, Serialize};

/// Metrik trait'i - object safety için trait bound'lar kaldırıldı
use crate::dtype::Float;
pub trait Metric: Send + Sync {
    /// Metrik hesapla
    fn compute(&self, y_true: &ArrayView2<Float>, y_pred: &ArrayView2<Float>) -> Float;

    /// Metriğin adını döndürür
    fn name(&self) -> &'static str;

    /// Metriği klonlayarak yeni bir Box olarak döndürür
    fn box_clone(&self) -> Box<dyn Metric>;
}

/// Metric nesneleri için Clone uygulaması
impl Clone for Box<dyn Metric> {
    fn clone(&self) -> Self {
        self.box_clone()
    }
}

/// Accuracy
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Accuracy;

impl Accuracy {
    pub fn new() -> Self {
        Self
    }
}

impl Metric for Accuracy {
    fn compute(&self, y_true: &ArrayView2<Float>, y_pred: &ArrayView2<Float>) -> Float {
        let n = y_true.nrows();
        if n == 0 {
            return 0.0;
        }

        let mut correct = 0;
        // Tek çıkışlı (XOR / binary MSE+sigmoid): argmax her zaman 0 döner —
        // 0.5 eşiği ile sınıf karşılaştır.
        if y_pred.ncols() == 1 {
            for i in 0..n {
                let t = y_true[[i, 0]] >= 0.5;
                let p = y_pred[[i, 0]] >= 0.5;
                if t == p {
                    correct += 1;
                }
            }
        } else {
            for i in 0..n {
                let true_class = if y_true.ncols() == 1 {
                    y_true[[i, 0]] as usize
                } else {
                    y_true.row(i).argmax().unwrap_or(0)
                };
                let pred_class = y_pred.row(i).argmax().unwrap_or(0);
                if true_class == pred_class {
                    correct += 1;
                }
            }
        }
        correct as Float / n as Float
    }

    fn name(&self) -> &'static str {
        "accuracy"
    }

    fn box_clone(&self) -> Box<dyn Metric> {
        Box::new(self.clone())
    }
}

/// Her örnek için (gerçek sınıf, tahmin sınıfı) çiftleri ve sınıf sayısı.
/// Tek çıkışlı modelde 0.5 eşiği (sınıf 1 = pozitif), çok çıkışlıda argmax;
/// gerçek etiket tek sütunsa sınıf kimliği olarak okunur.
fn sinif_ciftleri(
    y_true: &ArrayView2<Float>,
    y_pred: &ArrayView2<Float>,
) -> (Vec<(usize, usize)>, usize) {
    let n = y_true.nrows().min(y_pred.nrows());
    if y_pred.ncols() == 1 {
        let ciftler = (0..n)
            .map(|i| {
                (
                    usize::from(y_true[[i, 0]] >= 0.5),
                    usize::from(y_pred[[i, 0]] >= 0.5),
                )
            })
            .collect();
        return (ciftler, 2);
    }
    let ciftler = (0..n)
        .map(|i| {
            let t = if y_true.ncols() == 1 {
                y_true[[i, 0]].max(0.0) as usize
            } else {
                y_true.row(i).argmax().unwrap_or(0)
            };
            (t, y_pred.row(i).argmax().unwrap_or(0))
        })
        .collect();
    (ciftler, y_pred.ncols())
}

/// Sınıf başına (doğru pozitif, yanlış pozitif, yanlış negatif).
fn karisiklik(ciftler: &[(usize, usize)], k: usize) -> Vec<(usize, usize, usize)> {
    let mut sayim = vec![(0, 0, 0); k];
    for &(t, p) in ciftler {
        if t == p {
            if let Some(s) = sayim.get_mut(t) {
                s.0 += 1;
            }
        } else {
            if let Some(s) = sayim.get_mut(p) {
                s.1 += 1;
            }
            if let Some(s) = sayim.get_mut(t) {
                s.2 += 1;
            }
        }
    }
    sayim
}

/// İkili sınıflandırmada pozitif sınıfın (1), çok sınıflıda sınıfların
/// makro ortalaması alınır. Hiç örneği olmayan (dp+yp+yn = 0) sınıflar
/// ortalamaya katılmaz.
fn ortalama_skor(
    y_true: &ArrayView2<Float>,
    y_pred: &ArrayView2<Float>,
    skor: impl Fn(usize, usize, usize) -> Float,
) -> Float {
    let (ciftler, k) = sinif_ciftleri(y_true, y_pred);
    let sayim = karisiklik(&ciftler, k);
    if y_pred.ncols() == 1 {
        let (dp, yp, yn) = sayim[1];
        return skor(dp, yp, yn);
    }
    let gecerli: Vec<Float> = sayim
        .iter()
        .filter(|(dp, yp, yn)| dp + yp + yn > 0)
        .map(|&(dp, yp, yn)| skor(dp, yp, yn))
        .collect();
    if gecerli.is_empty() {
        0.0
    } else {
        gecerli.iter().sum::<Float>() / gecerli.len() as Float
    }
}

fn kesinlik(dp: usize, yp: usize, _yn: usize) -> Float {
    if dp + yp == 0 {
        0.0
    } else {
        dp as Float / (dp + yp) as Float
    }
}

fn duyarlilik(dp: usize, _yp: usize, yn: usize) -> Float {
    if dp + yn == 0 {
        0.0
    } else {
        dp as Float / (dp + yn) as Float
    }
}

/// Precision (kesinlik): dp / (dp + yp). İkili modelde pozitif sınıf için,
/// çok sınıflıda makro ortalama.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Precision;

impl Precision {
    pub fn new() -> Self {
        Self
    }
}

impl Metric for Precision {
    fn compute(&self, y_true: &ArrayView2<Float>, y_pred: &ArrayView2<Float>) -> Float {
        ortalama_skor(y_true, y_pred, kesinlik)
    }

    fn name(&self) -> &'static str {
        "precision"
    }

    fn box_clone(&self) -> Box<dyn Metric> {
        Box::new(self.clone())
    }
}

/// Recall (duyarlılık): dp / (dp + yn). İkili modelde pozitif sınıf için,
/// çok sınıflıda makro ortalama.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Recall;

impl Recall {
    pub fn new() -> Self {
        Self
    }
}

impl Metric for Recall {
    fn compute(&self, y_true: &ArrayView2<Float>, y_pred: &ArrayView2<Float>) -> Float {
        ortalama_skor(y_true, y_pred, duyarlilik)
    }

    fn name(&self) -> &'static str {
        "recall"
    }

    fn box_clone(&self) -> Box<dyn Metric> {
        Box::new(self.clone())
    }
}

/// F1: kesinlik ve duyarlılığın harmonik ortalaması (sınıf başına hesaplanıp
/// makro ortalaması alınır).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct F1;

impl F1 {
    pub fn new() -> Self {
        Self
    }
}

impl Metric for F1 {
    fn compute(&self, y_true: &ArrayView2<Float>, y_pred: &ArrayView2<Float>) -> Float {
        ortalama_skor(y_true, y_pred, |dp, yp, yn| {
            let (p, r) = (kesinlik(dp, yp, yn), duyarlilik(dp, yp, yn));
            if p + r == 0.0 {
                0.0
            } else {
                2.0 * p * r / (p + r)
            }
        })
    }

    fn name(&self) -> &'static str {
        "f1"
    }

    fn box_clone(&self) -> Box<dyn Metric> {
        Box::new(self.clone())
    }
}

/// MAE
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MAE;

impl MAE {
    pub fn new() -> Self {
        Self
    }
}

impl Metric for MAE {
    fn compute(&self, y_true: &ArrayView2<Float>, y_pred: &ArrayView2<Float>) -> Float {
        let diff = y_true - y_pred;
        diff.mapv(|v| v.abs()).mean().unwrap_or(0.0)
    }

    fn name(&self) -> &'static str {
        "mae"
    }

    fn box_clone(&self) -> Box<dyn Metric> {
        Box::new(self.clone())
    }
}

/// MSE
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MSE;

impl MSE {
    pub fn new() -> Self {
        Self
    }
}

impl Metric for MSE {
    fn compute(&self, y_true: &ArrayView2<Float>, y_pred: &ArrayView2<Float>) -> Float {
        let diff = y_true - y_pred;
        let squared = &diff * &diff;
        squared.mean().unwrap_or(0.0)
    }

    fn name(&self) -> &'static str {
        "mse"
    }

    fn box_clone(&self) -> Box<dyn Metric> {
        Box::new(self.clone())
    }
}

/// RMSE
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RMSE;

impl RMSE {
    pub fn new() -> Self {
        Self
    }
}

impl Metric for RMSE {
    fn compute(&self, y_true: &ArrayView2<Float>, y_pred: &ArrayView2<Float>) -> Float {
        let mse = MSE.compute(y_true, y_pred);
        mse.sqrt()
    }

    fn name(&self) -> &'static str {
        "rmse"
    }

    fn box_clone(&self) -> Box<dyn Metric> {
        Box::new(self.clone())
    }
}

/// R2
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct R2;

impl R2 {
    pub fn new() -> Self {
        Self
    }
}

impl Metric for R2 {
    fn compute(&self, y_true: &ArrayView2<Float>, y_pred: &ArrayView2<Float>) -> Float {
        let diff = y_true - y_pred;
        let ss_res = (&diff * &diff).sum();
        let y_mean = y_true.mean().unwrap_or(0.0);
        let diff_mean = y_true.mapv(|v| v - y_mean);
        let ss_tot = (&diff_mean * &diff_mean).sum();
        if ss_tot == 0.0 {
            return 0.0;
        }
        1.0 - ss_res / ss_tot
    }

    fn name(&self) -> &'static str {
        "r2"
    }

    fn box_clone(&self) -> Box<dyn Metric> {
        Box::new(self.clone())
    }
}

/// Metrik oluştur
pub fn create_metric(metric: &str) -> Result<Box<dyn Metric>> {
    match metric {
        "accuracy" => Ok(Box::new(Accuracy::new())),
        "precision" => Ok(Box::new(Precision::new())),
        "recall" => Ok(Box::new(Recall::new())),
        "f1" => Ok(Box::new(F1::new())),
        "mae" => Ok(Box::new(MAE::new())),
        "mse" => Ok(Box::new(MSE::new())),
        "rmse" => Ok(Box::new(RMSE::new())),
        "r2" => Ok(Box::new(R2::new())),
        _ => Err(TurkError::model_error(&format!(
            "Geçersiz metrik: {}",
            metric
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn kesinlik_duyarlilik_f1() {
        // İkili: 3 gerçek pozitif; tahmin 2 doğru pozitif, 1 yanlış pozitif, 1 kaçırılan
        let y = array![[1.0], [1.0], [1.0], [0.0], [0.0]];
        let p = array![[0.9], [0.8], [0.2], [0.7], [0.1]];
        let pr = Precision::new().compute(&y.view(), &p.view());
        let rc = Recall::new().compute(&y.view(), &p.view());
        let f1 = F1::new().compute(&y.view(), &p.view());
        assert!((pr - 2.0 / 3.0).abs() < 1e-9, "{pr}");
        assert!((rc - 2.0 / 3.0).abs() < 1e-9, "{rc}");
        assert!((f1 - 2.0 / 3.0).abs() < 1e-9, "{f1}");

        // Çok sınıflı (makro): sınıf 0 hep doğru, sınıf 1 hep 2 sanılıyor
        let y = array![[0.0], [0.0], [1.0], [2.0]];
        let p = array![
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.1, 0.2, 0.7],
            [0.1, 0.1, 0.8]
        ];
        let pr = Precision::new().compute(&y.view(), &p.view());
        let rc = Recall::new().compute(&y.view(), &p.view());
        // kesinlik: s0=1, s1=0, s2=1/2 → 0.5 ; duyarlılık: s0=1, s1=0, s2=1 → 2/3
        assert!((pr - 0.5).abs() < 1e-9, "{pr}");
        assert!((rc - 2.0 / 3.0).abs() < 1e-9, "{rc}");
    }

    #[test]
    fn test_binary_accuracy_threshold() {
        // XOR benzeri tek çıkış: argmax her zaman 0 olurdu; 0.5 eşiği gerekir.
        let y_true = array![[0.0], [1.0], [1.0], [0.0]];
        let y_pred = array![[0.01], [0.99], [0.97], [0.02]];
        let acc = Accuracy::new().compute(&y_true.view(), &y_pred.view());
        assert!((acc - 1.0).abs() < 1e-6, "beklenen 100%, gelen {acc}");
    }
}

//! Metin üreten dil modeli: eğitim örneklerinin kurulması ve sonraki birimin seçilmesi.
//!
//! Dil modeli bir metnin önceki birimlerine bakıp sıradakini tahmin eder. Eğitim örnekleri
//! metnin kendisinden çıkar: `kara` için `∅ → k`, `k → a`, `ka → r`, `kar → a`,
//! `kara → bitti`. Üretirken tahmin edilen birim metne eklenir ve işlem yinelenir.
//!
//! ```
//! use turk::dil_modeli::{ornekler, sonraki_birim, BITTI};
//! let (x, y) = ornekler(&[vec![5, 7]], 3);
//! assert_eq!(x.row(2).to_vec(), vec![0.0, 5.0, 7.0]); // iki birimden sonra...
//! assert_eq!(y[[2, 0]], BITTI as turk::Float); // ...metin biter
//! assert_eq!(sonraki_birim(&[0.1, 0.7, 0.2], 0.0, 0.5), Some(1)); // sıcaklık 0: en olası
//! ```

use crate::dtype::Float;
use ndarray::{Array2, ArrayViewMut1};

/// "Metin bitti" hedefi. Dolgu belirteciyle aynı kimliktir: dolgu yalnız metnin
/// solunda bulunduğu için hedef olarak başka bir anlama gelmez.
pub const BITTI: usize = 0;

/// `kimlikler`in son `satir.len()` tanesini satıra yazar; kısaysa sol taraf `0` kalır.
pub fn baglam_yaz(kimlikler: &[usize], mut satir: ArrayViewMut1<Float>) {
    let uzunluk = satir.len();
    let son = &kimlikler[kimlikler.len().saturating_sub(uzunluk)..];
    satir.fill(0.0);
    for (hucre, &k) in satir.iter_mut().skip(uzunluk - son.len()).zip(son) {
        *hucre = k as Float;
    }
}

/// Metinlerden çıkan örnek sayısı: her birim ve her metnin sonu birer hedeftir.
pub fn ornek_sayisi(metinler: &[Vec<usize>]) -> usize {
    metinler.iter().map(|m| m.len() + 1).sum()
}

/// Kodlanmış metinlerden `(önceki uzunluk birim, sonraki birim)` örnekleri kurar.
/// Hedef tek sütunlu birim kimliğidir (`seyrek_capraz_entropi`).
pub fn ornekler(metinler: &[Vec<usize>], uzunluk: usize) -> (Array2<Float>, Array2<Float>) {
    let n = ornek_sayisi(metinler);
    let mut x = Array2::zeros((n, uzunluk));
    let mut y = Array2::zeros((n, 1));
    let mut i = 0;
    for metin in metinler {
        for t in 0..=metin.len() {
            baglam_yaz(&metin[..t], x.row_mut(i));
            y[[i, 0]] = metin.get(t).copied().unwrap_or(BITTI) as Float;
            i += 1;
        }
    }
    (x, y)
}

/// Olasılıklardan sonraki birimi seçer; olasılığı 0 olan birim seçilmez.
///
/// `sicaklik` 1 ise birimler modelin verdiği olasılıkla seçilir; küçüldükçe seçim en
/// olası birimlerde toplanır, 0'da hep en olası birim gelir. `r`, 0 ile 1 arasında (1 hariç)
/// rastgele bir sayıdır. Hiçbir olasılık pozitif değilse `None` döner.
pub fn sonraki_birim(olasiliklar: &[f64], sicaklik: f64, r: f64) -> Option<usize> {
    let en_buyuk = olasiliklar.iter().copied().fold(0.0, f64::max);
    if en_buyuk <= 0.0 {
        return None;
    }
    if sicaklik == 0.0 {
        return olasiliklar.iter().position(|&p| p == en_buyuk);
    }
    // p^(1/T); en büyüğe bölmek küçük T'de bütün ağırlıkların 0'a yuvarlanmasını önler
    let agirliklar: Vec<f64> = olasiliklar
        .iter()
        .map(|&p| {
            if p > 0.0 {
                ((p / en_buyuk).ln() / sicaklik).exp()
            } else {
                0.0
            }
        })
        .collect();
    let mut kalan = r * agirliklar.iter().sum::<f64>();
    let mut secilen = None;
    for (i, &a) in agirliklar.iter().enumerate() {
        if a > 0.0 {
            secilen = Some(i);
            if kalan < a {
                break;
            }
            kalan -= a;
        }
    }
    secilen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ornekler_her_birimi_ve_sonu_hedefler() {
        let (x, y) = ornekler(&[vec![5, 6, 7, 8], vec![9]], 3);
        let satirlar: Vec<Vec<Float>> = x.rows().into_iter().map(|s| s.to_vec()).collect();
        assert_eq!(
            satirlar,
            vec![
                vec![0.0, 0.0, 0.0],
                vec![0.0, 0.0, 5.0],
                vec![0.0, 5.0, 6.0],
                vec![5.0, 6.0, 7.0],
                vec![6.0, 7.0, 8.0], // pencere kayar, en eski birim düşer
                vec![0.0, 0.0, 0.0],
                vec![0.0, 0.0, 9.0],
            ]
        );
        assert_eq!(
            y.column(0).to_vec(),
            vec![5.0, 6.0, 7.0, 8.0, 0.0, 9.0, 0.0]
        );
    }

    #[test]
    fn sicaklik_secimi_daraltir_ya_da_genisletir() {
        let p = [0.0, 0.6, 0.3, 0.1];
        // Seçilme sayısı, eşit aralıklı 1000 r değerinde
        let sec = |sicaklik: f64| {
            let mut sayi = [0usize; 4];
            for i in 0..1000 {
                sayi[sonraki_birim(&p, sicaklik, i as f64 / 1000.0).unwrap()] += 1;
            }
            sayi
        };
        let bir = sec(1.0);
        assert_eq!(bir[0], 0, "olasılığı 0 olan birim seçildi");
        assert!(bir[1].abs_diff(600) <= 1 && bir[2].abs_diff(300) <= 1);
        // T = 0,5: p² ile orantılı → 0,36 / 0,46
        assert!(sec(0.5)[1].abs_diff(783) <= 1, "{:?}", sec(0.5));
        assert!(sec(2.0)[1] < bir[1]);
        assert_eq!(sec(0.0), [0, 1000, 0, 0]);
        // Çok küçük sıcaklık da sayısal olarak bozulmaz
        assert_eq!(sec(1e-4), [0, 1000, 0, 0]);
    }

    #[test]
    fn gecersiz_olasilikta_secim_yok() {
        assert_eq!(sonraki_birim(&[0.0, 0.0], 1.0, 0.5), None);
        assert_eq!(sonraki_birim(&[f64::NAN, f64::NAN], 1.0, 0.5), None);
        assert_eq!(sonraki_birim(&[], 0.0, 0.5), None);
        // r üst sınıra dayansa da son geçerli birim döner
        assert_eq!(sonraki_birim(&[0.5, 0.5, 0.0], 1.0, 1.0), Some(1));
    }
}

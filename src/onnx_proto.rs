//! Gerçek ONNX (protobuf `.onnx`) dışa ve içe aktarma.
//!
//! Üretilen dosya standart ONNX'tir (IR 8, opset 13): ONNX Runtime gibi
//! araçlarda doğrudan çalışır. Desteklenen katmanlar standart işlemlerle
//! yazılır:
//!
//! | TÜRK katmanı          | ONNX                                   |
//! |-----------------------|----------------------------------------|
//! | `Dense`               | `Gemm` + aktivasyon                    |
//! | `BatchNormalization`  | `BatchNormalization` (çıkarım)         |
//! | `PReLU`               | `PRelu`                                |
//! | `Dropout`, `Flatten`  | yazılmaz (çıkarımda özdeşlik)          |
//!
//! Standart karşılığı olmayan aktivasyonlar (Swish, Mish, GELU) opset 13
//! işlemlerinden kurulur. Diğer katmanlar (Conv, LSTM, dikkat …) için açık bir
//! hata verilir; bunlar `.onnx.json` biçimiyle aktarılabilir.
//!
//! Ağırlıklar ONNX'te `float32` olarak saklanır. TÜRK'ün geri okuyabilmesi
//! için katman listesi (tür, aktivasyon, boyutlar, ek ayarlar) ayrıca
//! `metadata_props` içinde `turk.katmanlar` anahtarıyla JSON olarak yazılır;
//! ONNX araçları bu alanı yok sayar.
//!
//! Protobuf kodlayıcı ve çözücü elle yazılmıştır (bağımlılık yok); yalnızca
//! burada kullanılan ONNX alanlarını bilir.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::aktivasyon::Activation;
use crate::dtype::{self, Float};
use crate::error::{Result, TurkError};
use crate::katman_kayit::{KatmanKayit, KatmanYukleVerisi};
use crate::model::Sequential;

/// Yazılan ONNX IR sürümü.
const IR_SURUMU: u64 = 8;
/// Yazılan varsayılan alan opset sürümü.
const OPSET: u64 = 13;
/// Katman listesinin saklandığı `metadata_props` anahtarı.
const KATMAN_ANAHTARI: &str = "turk.katmanlar";

/// Girdi ve çıktı tensörlerinin adları.
pub const GIRDI_ADI: &str = "girdi";
pub const CIKTI_ADI: &str = "cikti";

/// `turk.katmanlar` içindeki bir katmanın tanımı (ağırlıklar hariç).
#[derive(Debug, Serialize, Deserialize)]
struct KatmanTanimi {
    tur: String,
    aktivasyon: Activation,
    girdi: usize,
    cikti: usize,
    #[serde(default)]
    dropout: Option<Float>,
    #[serde(default)]
    ek: HashMap<String, Float>,
    /// Ağırlık ve bias initializer adları (yoksa boş).
    #[serde(default)]
    agirlik: Option<String>,
    #[serde(default)]
    bias: Option<String>,
}

// ------------------------------------------------------------ dışa aktarma

#[derive(Default)]
struct Grafik {
    dugumler: Vec<Vec<u8>>,
    baslangiclar: Vec<Vec<u8>>,
    sayac: usize,
}

impl Grafik {
    fn yeni_ad(&mut self, kok: &str) -> String {
        self.sayac += 1;
        format!("{kok}_{}", self.sayac)
    }

    fn tensor(&mut self, ad: &str, boyutlar: &[usize], veri: &[f32]) {
        let mut t = Pb::default();
        for &b in boyutlar {
            t.varint_alan(1, b as u64);
        }
        t.varint_alan(2, 1); // FLOAT
        t.metin_alan(8, ad);
        let mut ham = Vec::with_capacity(veri.len() * 4);
        for v in veri {
            ham.extend_from_slice(&v.to_le_bytes());
        }
        t.bayt_alan(9, &ham);
        self.baslangiclar.push(t.0);
    }

    fn sabit(&mut self, kok: &str, deger: f32) -> String {
        let ad = self.yeni_ad(kok);
        self.tensor(&ad, &[], &[deger]);
        ad
    }

    fn dugum(&mut self, op: &str, girdiler: &[&str], nitelikler: &[Nitelik]) -> String {
        let cikti = self.yeni_ad(&op.to_lowercase());
        self.dugum_adli(op, girdiler, &cikti, nitelikler);
        cikti
    }

    fn dugum_adli(&mut self, op: &str, girdiler: &[&str], cikti: &str, nitelikler: &[Nitelik]) {
        let mut d = Pb::default();
        for g in girdiler {
            d.metin_alan(1, g);
        }
        d.metin_alan(2, cikti);
        d.metin_alan(3, cikti);
        d.metin_alan(4, op);
        for n in nitelikler {
            let mut a = Pb::default();
            match *n {
                Nitelik::Kesir(ad, v) => {
                    a.metin_alan(1, ad);
                    a.anahtar(2, 5);
                    a.0.extend_from_slice(&v.to_le_bytes());
                    a.varint_alan(20, 1); // FLOAT
                }
                Nitelik::Tam(ad, v) => {
                    a.metin_alan(1, ad);
                    a.varint_alan(3, v as u64);
                    a.varint_alan(20, 2); // INT
                }
            }
            d.bayt_alan(5, &a.0);
        }
        self.dugumler.push(d.0);
    }

    /// Aktivasyonu standart düğümlerle ekler; çıktının adını döndürür.
    fn aktivasyon(&mut self, x: &str, akt: Activation) -> String {
        let f = |v: Float| dtype::to_f64(v) as f32;
        match akt {
            Activation::Linear => x.to_string(),
            Activation::Relu => self.dugum("Relu", &[x], &[]),
            Activation::Sigmoid => self.dugum("Sigmoid", &[x], &[]),
            Activation::Tanh => self.dugum("Tanh", &[x], &[]),
            Activation::Softmax => self.dugum("Softmax", &[x], &[Nitelik::Tam("axis", 1)]),
            Activation::LeakyRelu(a) => {
                self.dugum("LeakyRelu", &[x], &[Nitelik::Kesir("alpha", f(a))])
            }
            Activation::Elu(a) => self.dugum("Elu", &[x], &[Nitelik::Kesir("alpha", f(a))]),
            // ONNX Selu varsayılanları TÜRK'ün sabitleriyle aynıdır.
            Activation::Selu => self.dugum("Selu", &[x], &[]),
            Activation::Swish => {
                let s = self.dugum("Sigmoid", &[x], &[]);
                self.dugum("Mul", &[x, &s], &[])
            }
            Activation::Mish => {
                let sp = self.dugum("Softplus", &[x], &[]);
                let t = self.dugum("Tanh", &[&sp], &[]);
                self.dugum("Mul", &[x, &t], &[])
            }
            Activation::Gelu => {
                // x · 0.5 · (1 + erf(x / √2))
                let kok2 = self.sabit("kok_iki", std::f32::consts::SQRT_2);
                let bir = self.sabit("bir", 1.0);
                let yarim = self.sabit("yarim", 0.5);
                let d = self.dugum("Div", &[x, &kok2], &[]);
                let e = self.dugum("Erf", &[&d], &[]);
                let p = self.dugum("Add", &[&e, &bir], &[]);
                let m = self.dugum("Mul", &[x, &p], &[]);
                self.dugum("Mul", &[&m, &yarim], &[])
            }
        }
    }
}

enum Nitelik {
    Kesir(&'static str, f32),
    Tam(&'static str, i64),
}

fn f32_vektor(v: &[Float]) -> Vec<f32> {
    v.iter().map(|&x| dtype::to_f64(x) as f32).collect()
}

/// Modeli standart ONNX protobuf baytlarına çevirir.
pub fn disa_aktar(model: &Sequential) -> Result<Vec<u8>> {
    if model.layers.is_empty() {
        return Err(TurkError::onnx_error("Boş model dışa aktarılamaz"));
    }
    // Dropout gibi özdeş katmanlar ilk forward'a kadar boyut bilmez (0 döner);
    // uçtaki boyutlar bilinen ilk / son katmandan alınır.
    let girdi_boyutu = model
        .layers
        .iter()
        .map(|l| l.input_size())
        .find(|&n| n > 0)
        .unwrap_or(1);
    let cikti_boyutu = model
        .layers
        .iter()
        .rev()
        .map(|l| l.output_size())
        .find(|&n| n > 0)
        .unwrap_or(1);

    let mut g = Grafik::default();
    let mut tanimlar = Vec::new();
    let mut onceki = GIRDI_ADI.to_string();

    for (i, katman) in model.layers.iter().enumerate() {
        let tur = katman.layer_type();
        let w = katman.weights_as_vec();
        let b = katman.biases_as_vec();
        let (w_ad, b_ad) = (format!("k{i}_W"), format!("k{i}_B"));
        let mut tanim = KatmanTanimi {
            tur: tur.to_string(),
            aktivasyon: katman.activation_type(),
            girdi: katman.input_size(),
            cikti: katman.output_size(),
            dropout: katman.dropout_rate(),
            ek: katman.layer_metadata(),
            agirlik: None,
            bias: None,
        };
        match tur {
            "Dense" => {
                let (gi, ci) = (katman.input_size(), katman.output_size());
                g.tensor(&w_ad, &[gi, ci], &f32_vektor(&w));
                g.tensor(&b_ad, &[ci], &f32_vektor(&b));
                onceki = g.dugum("Gemm", &[&onceki, &w_ad, &b_ad], &[]);
                tanim.agirlik = Some(w_ad);
                tanim.bias = Some(b_ad);
            }
            "BatchNormalization" => {
                let n = katman.output_size();
                let ek = &tanim.ek;
                let istatistik = |kok: &str, varsayilan: f32| -> Vec<f32> {
                    (0..n)
                        .map(|j| {
                            ek.get(&format!("{kok}_{j}"))
                                .map(|&v| dtype::to_f64(v) as f32)
                                .unwrap_or(varsayilan)
                        })
                        .collect()
                };
                let (ort, var) = (istatistik("bn_ort", 0.0), istatistik("bn_var", 1.0));
                let eps = ek
                    .get("bn_epsilon")
                    .map(|&v| dtype::to_f64(v) as f32)
                    .unwrap_or(1e-5);
                let (o_ad, v_ad) = (format!("k{i}_ort"), format!("k{i}_var"));
                g.tensor(&w_ad, &[n], &f32_vektor(&w));
                g.tensor(&b_ad, &[n], &f32_vektor(&b));
                g.tensor(&o_ad, &[n], &ort);
                g.tensor(&v_ad, &[n], &var);
                onceki = g.dugum(
                    "BatchNormalization",
                    &[&onceki, &w_ad, &b_ad, &o_ad, &v_ad],
                    &[Nitelik::Kesir("epsilon", eps)],
                );
                tanim.agirlik = Some(w_ad);
                tanim.bias = Some(b_ad);
            }
            "PReLU" => {
                g.tensor(&w_ad, &[w.len()], &f32_vektor(&w));
                onceki = g.dugum("PRelu", &[&onceki, &w_ad], &[]);
                tanim.agirlik = Some(w_ad);
            }
            "Dropout" | "Flatten" if katman.input_size() == katman.output_size() => {}
            _ => {
                return Err(TurkError::onnx_error(format!(
                    "'{tur}' katmanının standart ONNX karşılığı henüz yazılmıyor. \
                     Bu model için onnx_disa_aktar(\"model.onnx.json\") kullanın \
                     (TÜRK'e özgü JSON biçimi, bütün katmanlar)"
                )));
            }
        }
        onceki = g.aktivasyon(&onceki, katman.activation_type());
        tanimlar.push(tanim);
    }
    g.dugum_adli("Identity", &[&onceki], CIKTI_ADI, &[]);

    let katmanlar_json = serde_json::to_string(&tanimlar)
        .map_err(|e| TurkError::onnx_error(format!("katman listesi yazılamadı: {e}")))?;

    let mut grafik = Pb::default();
    for d in &g.dugumler {
        grafik.bayt_alan(1, d);
    }
    grafik.metin_alan(2, "turk_model");
    for t in &g.baslangiclar {
        grafik.bayt_alan(5, t);
    }
    grafik.bayt_alan(11, &deger_bilgisi(GIRDI_ADI, girdi_boyutu));
    grafik.bayt_alan(12, &deger_bilgisi(CIKTI_ADI, cikti_boyutu));

    let mut m = Pb::default();
    m.varint_alan(1, IR_SURUMU);
    m.metin_alan(2, "TURK");
    m.metin_alan(3, crate::VERSION);
    m.metin_alan(4, "ai.turklang");
    m.varint_alan(5, 1);
    m.metin_alan(6, "TÜRK dili tarafından oluşturulmuş model");
    m.bayt_alan(7, &grafik.0);
    let mut opset = Pb::default();
    opset.metin_alan(1, "");
    opset.varint_alan(2, OPSET);
    m.bayt_alan(8, &opset.0);
    for (k, v) in [
        (KATMAN_ANAHTARI, katmanlar_json.as_str()),
        ("turk.surum", crate::VERSION),
    ] {
        let mut e = Pb::default();
        e.metin_alan(1, k);
        e.metin_alan(2, v);
        m.bayt_alan(14, &e.0);
    }
    Ok(m.0)
}

/// `[N, boyut]` biçimli float32 tensör tanımı (N: dinamik batch).
fn deger_bilgisi(ad: &str, boyut: usize) -> Vec<u8> {
    let mut sekil = Pb::default();
    let mut d0 = Pb::default();
    d0.metin_alan(2, "N");
    sekil.bayt_alan(1, &d0.0);
    let mut d1 = Pb::default();
    d1.varint_alan(1, boyut as u64);
    sekil.bayt_alan(1, &d1.0);

    let mut tensor_tipi = Pb::default();
    tensor_tipi.varint_alan(1, 1); // FLOAT
    tensor_tipi.bayt_alan(2, &sekil.0);
    let mut tip = Pb::default();
    tip.bayt_alan(1, &tensor_tipi.0);

    let mut vi = Pb::default();
    vi.metin_alan(1, ad);
    vi.bayt_alan(2, &tip.0);
    vi.0
}

// ------------------------------------------------------------ içe aktarma

/// TÜRK'ün yazdığı bir `.onnx` dosyasından modeli geri kurar.
// f32 derlemesinde Float = f32 olduğundan Float::from orada etkisizdir
#[allow(clippy::useless_conversion)]
pub fn ice_aktar(baytlar: &[u8]) -> Result<Sequential> {
    let bozuk = |m: &str| TurkError::onnx_error(format!("ONNX dosyası okunamadı: {m}"));
    let mut katmanlar_json = None;
    let mut tensorler: HashMap<String, Vec<f32>> = HashMap::new();

    for alan in Alanlar::yeni(baytlar) {
        match alan.map_err(|e| bozuk(&e))? {
            (7, Deger::Bayt(grafik)) => {
                for a in Alanlar::yeni(grafik) {
                    if let (5, Deger::Bayt(t)) = a.map_err(|e| bozuk(&e))? {
                        let (ad, veri) = tensor_coz(t).map_err(|e| bozuk(&e))?;
                        tensorler.insert(ad, veri);
                    }
                }
            }
            (14, Deger::Bayt(giris)) => {
                let (mut k, mut v) = (String::new(), String::new());
                for a in Alanlar::yeni(giris) {
                    match a.map_err(|e| bozuk(&e))? {
                        (1, Deger::Bayt(x)) => k = String::from_utf8_lossy(x).into_owned(),
                        (2, Deger::Bayt(x)) => v = String::from_utf8_lossy(x).into_owned(),
                        _ => {}
                    }
                }
                if k == KATMAN_ANAHTARI {
                    katmanlar_json = Some(v);
                }
            }
            _ => {}
        }
    }

    let json = katmanlar_json.ok_or_else(|| {
        TurkError::onnx_error(
            "Bu .onnx dosyasında TÜRK katman bilgisi yok; yalnızca TÜRK'ün \
             dışa aktardığı ONNX dosyaları içe aktarılabilir",
        )
    })?;
    let tanimlar: Vec<KatmanTanimi> = serde_json::from_str(&json)
        .map_err(|e| bozuk(&format!("turk.katmanlar çözülemedi: {e}")))?;

    let al = |ad: &Option<String>| -> Result<Vec<Float>> {
        match ad {
            None => Ok(Vec::new()),
            Some(ad) => tensorler
                .get(ad)
                .map(|v| v.iter().map(|&x| Float::from(x)).collect())
                .ok_or_else(|| bozuk(&format!("'{ad}' tensörü eksik"))),
        }
    };

    let kayit = KatmanKayit::varsayilan();
    let mut model = Sequential::new();
    for t in &tanimlar {
        let veri = KatmanYukleVerisi {
            agirliklar: al(&t.agirlik)?,
            biaslar: al(&t.bias)?,
            aktivasyon: t.aktivasyon,
            girdi_boyutu: t.girdi,
            cikti_boyutu: t.cikti,
            dropout_orani: t.dropout,
            ek_veriler: t.ek.clone(),
        };
        model.add_boxed(kayit.json_yukle(&t.tur, &veri)?);
    }
    Ok(model)
}

fn tensor_coz(baytlar: &[u8]) -> std::result::Result<(String, Vec<f32>), String> {
    let mut ad = String::new();
    let mut veri = Vec::new();
    let mut ham: Option<&[u8]> = None;
    for a in Alanlar::yeni(baytlar) {
        match a? {
            (2, Deger::Varint(t)) if t != 1 => {
                return Err(format!("yalnız float32 tensörler okunur (tip {t})"))
            }
            (4, Deger::Bayt(p)) => veri.extend(f32_le_oku(p)),
            (4, Deger::Sabit32(v)) => veri.push(f32::from_bits(v)),
            (8, Deger::Bayt(x)) => ad = String::from_utf8_lossy(x).into_owned(),
            (9, Deger::Bayt(x)) => ham = Some(x),
            _ => {}
        }
    }
    if let Some(h) = ham {
        if h.len() % 4 != 0 {
            return Err(format!("'{ad}' ham verisi 4'ün katı değil"));
        }
        veri = f32_le_oku(h).collect();
    }
    Ok((ad, veri))
}

/// Baytları 4'erli little-endian f32 olarak okur (artan baytlar atlanır).
fn f32_le_oku(b: &[u8]) -> impl Iterator<Item = f32> + '_ {
    (0..b.len() / 4).map(move |i| {
        let j = 4 * i;
        f32::from_le_bytes([b[j], b[j + 1], b[j + 2], b[j + 3]])
    })
}

// ------------------------------------------------------------ protobuf

#[derive(Default)]
struct Pb(Vec<u8>);

impl Pb {
    fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push((v as u8) | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
    fn anahtar(&mut self, alan: u32, tur: u8) {
        self.varint(((alan as u64) << 3) | tur as u64);
    }
    fn varint_alan(&mut self, alan: u32, v: u64) {
        self.anahtar(alan, 0);
        self.varint(v);
    }
    fn bayt_alan(&mut self, alan: u32, v: &[u8]) {
        self.anahtar(alan, 2);
        self.varint(v.len() as u64);
        self.0.extend_from_slice(v);
    }
    fn metin_alan(&mut self, alan: u32, v: &str) {
        self.bayt_alan(alan, v.as_bytes());
    }
}

enum Deger<'a> {
    Varint(u64),
    Sabit64,
    Bayt(&'a [u8]),
    Sabit32(u32),
}

struct Alanlar<'a> {
    girdi: &'a [u8],
    bitti: bool,
}

impl<'a> Alanlar<'a> {
    fn yeni(girdi: &'a [u8]) -> Self {
        Self {
            girdi,
            bitti: false,
        }
    }

    fn varint(&mut self) -> std::result::Result<u64, String> {
        let mut v = 0u64;
        for kaydir in (0..64).step_by(7) {
            let (&b, kalan) = self.girdi.split_first().ok_or("kesik varint")?;
            self.girdi = kalan;
            v |= ((b & 0x7F) as u64) << kaydir;
            if b < 0x80 {
                return Ok(v);
            }
        }
        Err("varint çok uzun".into())
    }

    fn al(&mut self, n: usize) -> std::result::Result<&'a [u8], String> {
        if self.girdi.len() < n {
            return Err("kesik alan".into());
        }
        let (bas, kalan) = self.girdi.split_at(n);
        self.girdi = kalan;
        Ok(bas)
    }

    fn sonraki(&mut self) -> std::result::Result<(u32, Deger<'a>), String> {
        let anahtar = self.varint()?;
        let alan = (anahtar >> 3) as u32;
        let deger = match anahtar & 7 {
            0 => Deger::Varint(self.varint()?),
            1 => {
                self.al(8)?;
                Deger::Sabit64
            }
            2 => {
                let n = usize::try_from(self.varint()?).map_err(|_| "uzunluk çok büyük")?;
                Deger::Bayt(self.al(n)?)
            }
            5 => {
                let b = self.al(4)?;
                Deger::Sabit32(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            t => return Err(format!("desteklenmeyen protobuf tel tipi {t}")),
        };
        Ok((alan, deger))
    }
}

impl<'a> Iterator for Alanlar<'a> {
    type Item = std::result::Result<(u32, Deger<'a>), String>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.bitti || self.girdi.is_empty() {
            return None;
        }
        let r = self.sonraki();
        if r.is_err() {
            self.bitti = true;
        }
        Some(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_gidis_donus() {
        for v in [0u64, 1, 127, 128, 300, u32::MAX as u64, u64::MAX] {
            let mut p = Pb::default();
            p.varint_alan(3, v);
            let alanlar: Vec<_> = Alanlar::yeni(&p.0).collect();
            assert!(matches!(alanlar[..], [Ok((3, Deger::Varint(x)))] if x == v));
        }
    }

    #[test]
    fn kesik_veri_hata_verir() {
        let mut p = Pb::default();
        p.metin_alan(1, "merhaba");
        for n in 1..p.0.len() {
            assert!(Alanlar::yeni(&p.0[..n]).any(|a| a.is_err()), "kesik {n}");
        }
    }
}

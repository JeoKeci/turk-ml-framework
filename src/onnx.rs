//! ONNX dönüşüm modülü (JSON tabanlı ONNX IR ara formatı).
//!
//! TURK modellerini ONNX uyumlu JSON grafiğe dönüştürür. Dense katmanları standart
//! `Gemm` + aktivasyon düğümleri olarak yazılır. Diğer bütün katmanlar (Conv1D/2D,
//! MaxPool, BatchNorm, Embedding, RNN/LSTM/GRU, öz-dikkat, Dropout, Flatten)
//! `TurkCustom` düğümü olarak yazılır: ağırlık ve bias'ları initializer olarak,
//! boyut/aktivasyon/ek ayarları düğüm özniteliği olarak taşınır. Böylece
//! dışa aktarma → içe aktarma, eğitilmiş ağırlıklarıyla birebir aynı modeli verir.
//!
//! Not: Bu biçim ONNX IR'nin JSON gösterimidir; `TurkCustom` düğümleri ONNX
//! Runtime gibi araçlarda çalışmaz. Dosya adı `.onnx` ile bitiyorsa (`.onnx.json`
//! değilse) [`export_onnx`] bunun yerine standart protobuf ONNX yazar
//! ([`crate::onnx_proto`]).

use std::collections::HashMap;
use std::fs;

use crate::aktivasyon::Activation;
use crate::dtype::{self, Float};
use crate::error::{Result, TurkError};
use crate::katman_kayit::KatmanKayit;
use crate::model::Sequential;
use serde::{Deserialize, Serialize};

/// Dosya adı standart protobuf ONNX mı istiyor? (`.onnx`, ama `.onnx.json` değil)
fn protobuf_yolu_mu(path: &str) -> bool {
    path.to_lowercase().ends_with(".onnx")
}

/// TURK Sequential modelini ONNX'e aktarır.
///
/// - `*.onnx`: standart protobuf ONNX (ONNX Runtime'da çalışır; desteklenen
///   katmanlar için bkz. [`crate::onnx_proto`]).
/// - Diğer adlar (ör. `*.onnx.json`): TÜRK'e özgü JSON ONNX IR, bütün katmanlar.
pub fn export_onnx(model: &Sequential, path: &str) -> Result<()> {
    if model.layers.is_empty() {
        return Err(TurkError::onnx_error("Boş model dışa aktarılamaz"));
    }
    if protobuf_yolu_mu(path) {
        let baytlar = crate::onnx_proto::disa_aktar(model)?;
        fs::write(path, baytlar).map_err(TurkError::from)?;
        return Ok(());
    }
    let onnx_model = OnnxModel::from_sequential(model)?;
    let serialized = serde_json::to_string_pretty(&onnx_model)
        .map_err(|e| TurkError::SerializationError(format!("ONNX serileştirme hatası: {e}")))?;
    fs::write(path, serialized).map_err(TurkError::from)?;
    Ok(())
}

/// TÜRK'ün yazdığı ONNX dosyasını (protobuf ya da JSON) Sequential modele yükler.
/// Biçim dosya içeriğinden anlaşılır, uzantıdan değil.
pub fn import_onnx(path: &str) -> Result<Sequential> {
    let baytlar = fs::read(path).map_err(TurkError::from)?;
    let ilk = baytlar.iter().find(|b| !b.is_ascii_whitespace());
    if ilk != Some(&b'{') {
        return crate::onnx_proto::ice_aktar(&baytlar);
    }
    let content = String::from_utf8(baytlar)
        .map_err(|e| TurkError::DeserializationError(format!("ONNX okuma hatası: {e}")))?;
    let onnx_model: OnnxModel = serde_json::from_str(&content)
        .map_err(|e| TurkError::DeserializationError(format!("ONNX okuma hatası: {e}")))?;
    onnx_model.to_sequential()
}

#[derive(Debug, Serialize, Deserialize)]
struct OnnxModel {
    ir_version: u32,
    producer_name: String,
    producer_version: String,
    domain: String,
    model_version: u64,
    doc_string: String,
    graph: OnnxGraph,
}

#[derive(Debug, Serialize, Deserialize)]
struct OnnxGraph {
    node: Vec<OnnxNode>,
    name: String,
    initializer: Vec<OnnxTensor>,
    input: Vec<OnnxValueInfo>,
    output: Vec<OnnxValueInfo>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OnnxNode {
    input: Vec<String>,
    output: Vec<String>,
    name: String,
    op_type: String,
    #[serde(default)]
    attribute: Vec<OnnxAttribute>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OnnxAttribute {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    f: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    i: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    s: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OnnxTensor {
    dims: Vec<usize>,
    data_type: String,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    float_data: Option<Vec<f32>>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OnnxValueInfo {
    name: String,
    doc_string: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    type_proto: Option<OnnxTypeProto>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OnnxTypeProto {
    tensor_type: OnnxTensorTypeProto,
}

#[derive(Debug, Serialize, Deserialize)]
struct OnnxTensorTypeProto {
    elem_type: i32,
    shape: OnnxTensorShapeProto,
}

#[derive(Debug, Serialize, Deserialize)]
struct OnnxTensorShapeProto {
    dim: Vec<OnnxTensorShapeDimension>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OnnxTensorShapeDimension {
    dim_value: usize,
}

impl OnnxModel {
    fn from_sequential(model: &Sequential) -> Result<Self> {
        let input_size = model.layers.first().map(|l| l.input_size()).unwrap_or(1);
        let output_size = model.layers.last().map(|l| l.output_size()).unwrap_or(1);

        let mut nodes = Vec::new();
        let mut initializers = Vec::new();
        let mut idx = 0usize;
        let mut prev = "input".to_string();

        for layer in &model.layers {
            let lt = layer.layer_type();
            match lt {
                "Dense" => {
                    let w_name = format!("dense_{idx}_W");
                    let b_name = format!("dense_{idx}_B");
                    let gemm_out = format!("dense_{idx}_gemm");

                    let in_sz = layer.input_size();
                    let out_sz = layer.output_size();
                    let w: Vec<f32> = layer
                        .weights_as_vec()
                        .iter()
                        .map(|&v| dtype::to_f64(v) as f32)
                        .collect();
                    let b: Vec<f32> = layer
                        .biases_as_vec()
                        .iter()
                        .map(|&v| dtype::to_f64(v) as f32)
                        .collect();

                    initializers.push(f32_tensor(&w_name, vec![in_sz, out_sz], w));
                    initializers.push(f32_tensor(&b_name, vec![out_sz], b));

                    nodes.push(OnnxNode {
                        input: vec![prev.clone(), w_name, b_name],
                        output: vec![gemm_out.clone()],
                        name: gemm_out.clone(),
                        op_type: "Gemm".to_string(),
                        attribute: vec![attr_i("transB", 0)],
                    });

                    prev = aktivasyon_dugumu_ekle(
                        &mut nodes,
                        &mut idx,
                        &gemm_out,
                        layer.activation_type(),
                    );
                    idx += 1;
                }
                _ if !KatmanKayit::varsayilan().json_kayitli(lt) => {
                    // İçe aktarma varsayılan kayıttan yüklediği için, kayıtsız bir
                    // kullanıcı katmanı yazılsa dosya geri okunamazdı.
                    return Err(TurkError::onnx_error(format!(
                        "'{lt}' katmanı için yükleyici kayıtlı değil; dışa aktarılamaz"
                    )));
                }
                _ => {
                    let out = format!("turk_{lt}_{idx}");
                    let mut girdiler = vec![prev.clone()];
                    let w: Vec<f32> = layer
                        .weights_as_vec()
                        .iter()
                        .map(|&v| dtype::to_f64(v) as f32)
                        .collect();
                    let b: Vec<f32> = layer
                        .biases_as_vec()
                        .iter()
                        .map(|&v| dtype::to_f64(v) as f32)
                        .collect();
                    if !w.is_empty() {
                        let ad = format!("{out}_W");
                        initializers.push(f32_tensor(&ad, vec![w.len()], w));
                        girdiler.push(ad);
                    }
                    if !b.is_empty() {
                        let ad = format!("{out}_B");
                        initializers.push(f32_tensor(&ad, vec![b.len()], b));
                        girdiler.push(ad);
                    }
                    let mut dugum = turk_custom_node(lt, &prev, &out, layer.layer_metadata());
                    dugum.input = girdiler;
                    dugum
                        .attribute
                        .push(attr_i("input_size", layer.input_size() as i64));
                    dugum
                        .attribute
                        .push(attr_i("output_size", layer.output_size() as i64));
                    let akt = serde_json::to_string(&layer.activation_type())
                        .map_err(|e| TurkError::onnx_error(format!("aktivasyon: {e}")))?;
                    dugum.attribute.push(attr_s("activation_json", &akt));
                    if let Some(oran) = layer.dropout_rate() {
                        dugum.attribute.push(OnnxAttribute {
                            name: "dropout_rate".into(),
                            f: Some(dtype::to_f64(oran) as f32),
                            i: None,
                            s: None,
                        });
                    }
                    nodes.push(dugum);
                    prev = out;
                    idx += 1;
                }
            }
        }

        Ok(Self {
            ir_version: 7,
            producer_name: "TURK".to_string(),
            producer_version: crate::VERSION.to_string(),
            domain: "ai.turklang".to_string(),
            model_version: 1,
            doc_string: "TURK dili tarafından oluşturulmuş model (JSON ONNX IR)".to_string(),
            graph: OnnxGraph {
                name: "turk_model".to_string(),
                input: vec![value_info("input", input_size)],
                output: vec![value_info(&prev, output_size)],
                initializer: initializers,
                node: nodes,
            },
        })
    }

    // f32 derlemesinde Float = f32 olduğundan Float::from orada etkisizdir
    #[allow(clippy::useless_conversion)]
    fn to_sequential(&self) -> Result<Sequential> {
        let mut model = Sequential::new();
        let kayit = KatmanKayit::varsayilan();

        for node in &self.graph.node {
            match node.op_type.as_str() {
                "Gemm" => {
                    let w_name = node
                        .input
                        .get(1)
                        .ok_or_else(|| TurkError::onnx_error("Gemm düğümünde ağırlık eksik"))?;
                    let b_name = node
                        .input
                        .get(2)
                        .ok_or_else(|| TurkError::onnx_error("Gemm düğümünde bias eksik"))?;
                    let w_tensor = self.find_initializer(w_name)?;
                    let b_tensor = self.find_initializer(b_name)?;
                    let in_sz = w_tensor.dims.first().copied().unwrap_or(1);
                    let out_sz = w_tensor.dims.get(1).copied().unwrap_or(1);
                    let activation = self.activation_after(&node.output[0]);

                    let veri = crate::katman_kayit::KatmanYukleVerisi {
                        girdi_boyutu: in_sz,
                        cikti_boyutu: out_sz,
                        aktivasyon: activation,
                        agirliklar: w_tensor
                            .float_data
                            .clone()
                            .unwrap_or_default()
                            .iter()
                            .map(|&v| Float::from(v))
                            .collect(),
                        biaslar: b_tensor
                            .float_data
                            .clone()
                            .unwrap_or_default()
                            .iter()
                            .map(|&v| Float::from(v))
                            .collect(),
                        dropout_orani: None,
                        ek_veriler: HashMap::new(),
                    };
                    model.add_boxed(kayit.json_yukle("Dense", &veri)?);
                }
                "TurkCustom" => {
                    let lt = attr_string(node, "layer_type").unwrap_or_default();
                    let mut ek = HashMap::new();
                    if let Some(json) = attr_string(node, "metadata_json") {
                        if let Ok(map) = serde_json::from_str::<HashMap<String, Float>>(&json) {
                            ek = map;
                        }
                    }
                    // Ağırlık/bias initializer'ları (eski dosyalarda yoktur)
                    let mut agirliklar = Vec::new();
                    let mut biaslar = Vec::new();
                    for ad in node.input.iter().skip(1) {
                        let veri: Vec<Float> = self
                            .find_initializer(ad)?
                            .float_data
                            .clone()
                            .unwrap_or_default()
                            .iter()
                            .map(|&v| Float::from(v))
                            .collect();
                        if ad.ends_with("_W") {
                            agirliklar = veri;
                        } else if ad.ends_with("_B") {
                            biaslar = veri;
                        }
                    }
                    let kayitli_girdi = attr_int(node, "input_size")
                        .map(|v| v as usize)
                        .filter(|v| *v > 0);
                    let girdi = kayitli_girdi
                        .or_else(|| {
                            ek.get("in_size")
                                .copied()
                                .map(|v| v as usize)
                                .filter(|v| *v > 0)
                        })
                        .unwrap_or_else(|| spatial_girdi(&lt, &ek));
                    let girdi = if girdi == 0 {
                        model.layers.last().map(|l| l.output_size()).unwrap_or(0)
                    } else {
                        girdi
                    };
                    let cikti = attr_int(node, "output_size")
                        .map(|v| v as usize)
                        .filter(|v| *v > 0)
                        .unwrap_or(girdi);
                    let aktivasyon = attr_string(node, "activation_json")
                        .and_then(|j| serde_json::from_str::<Activation>(&j).ok())
                        .unwrap_or(Activation::Linear);
                    let dropout_orani = node
                        .attribute
                        .iter()
                        .find(|a| a.name == "dropout_rate")
                        .and_then(|a| a.f)
                        .map(Float::from)
                        .or_else(|| ek.get("rate").copied());
                    // Sequential::load ile aynı ek alanlar (BatchNorm vb.)
                    ek.entry("num_features".into()).or_insert(girdi as Float);
                    ek.entry("bn_epsilon".into()).or_insert(1e-5);
                    ek.entry("bn_momentum".into()).or_insert(0.1);
                    let veri = crate::katman_kayit::KatmanYukleVerisi {
                        girdi_boyutu: girdi,
                        cikti_boyutu: cikti,
                        aktivasyon,
                        agirliklar,
                        biaslar,
                        dropout_orani,
                        ek_veriler: ek,
                    };
                    model.add_boxed(kayit.json_yukle(&lt, &veri)?);
                }
                "Relu" | "Sigmoid" | "Tanh" | "Softmax" | "LeakyRelu" | "Elu" | "Selu" | "Gelu"
                | "Mish" | "TurkSwish" => {}
                _ => {
                    return Err(TurkError::onnx_error(format!(
                        "Desteklenmeyen ONNX düğüm tipi: {}",
                        node.op_type
                    )));
                }
            }
        }

        if model.layers.is_empty() {
            return Err(TurkError::onnx_error("Grafikten katman oluşturulamadı"));
        }
        Ok(model)
    }

    fn find_initializer(&self, name: &str) -> Result<&OnnxTensor> {
        self.graph
            .initializer
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| TurkError::onnx_error(format!("Initializer bulunamadı: {name}")))
    }

    // f32 derlemesinde Float = f32 olduğundan Float::from orada etkisizdir
    #[allow(clippy::useless_conversion)]
    fn activation_after(&self, tensor: &str) -> Activation {
        for node in &self.graph.node {
            if node.input.first().map(String::as_str) == Some(tensor) {
                if let Some(akt) = attr_string(node, "activation_json")
                    .and_then(|j| serde_json::from_str::<Activation>(&j).ok())
                {
                    return akt;
                }
                let alfa = |varsayilan: Float| {
                    node.attribute
                        .iter()
                        .find(|a| a.name == "alpha")
                        .and_then(|a| a.f)
                        .map(Float::from)
                        .unwrap_or(varsayilan)
                };
                return match node.op_type.as_str() {
                    "Relu" => Activation::Relu,
                    "Sigmoid" => Activation::Sigmoid,
                    "Tanh" => Activation::Tanh,
                    "Softmax" => Activation::Softmax,
                    "LeakyRelu" => Activation::LeakyRelu(alfa(0.01)),
                    "Elu" => Activation::Elu(alfa(1.0)),
                    "Selu" => Activation::Selu,
                    "Gelu" => Activation::Gelu,
                    "Mish" => Activation::Mish,
                    "TurkSwish" => Activation::Swish,
                    _ => continue,
                };
            }
        }
        Activation::Linear
    }
}

fn spatial_girdi(lt: &str, ek: &HashMap<String, Float>) -> usize {
    match lt {
        "Conv2D" => {
            (ek.get("in_h").copied().unwrap_or(0.0)
                * ek.get("in_w").copied().unwrap_or(0.0)
                * ek.get("in_c").copied().unwrap_or(1.0)) as usize
        }
        "MaxPool2D" => {
            (ek.get("in_h").copied().unwrap_or(0.0)
                * ek.get("in_w").copied().unwrap_or(0.0)
                * ek.get("channels").copied().unwrap_or(1.0)) as usize
        }
        _ => 0,
    }
}

fn value_info(name: &str, feature_size: usize) -> OnnxValueInfo {
    OnnxValueInfo {
        name: name.to_string(),
        doc_string: String::new(),
        type_proto: Some(OnnxTypeProto {
            tensor_type: OnnxTensorTypeProto {
                elem_type: 1,
                shape: OnnxTensorShapeProto {
                    dim: vec![
                        OnnxTensorShapeDimension { dim_value: 0 },
                        OnnxTensorShapeDimension {
                            dim_value: feature_size,
                        },
                    ],
                },
            },
        }),
    }
}

fn f32_tensor(name: &str, dims: Vec<usize>, data: Vec<f32>) -> OnnxTensor {
    OnnxTensor {
        dims,
        data_type: "FLOAT".into(),
        name: name.to_string(),
        float_data: Some(data),
    }
}

fn attr_i(name: &str, v: i64) -> OnnxAttribute {
    OnnxAttribute {
        name: name.to_string(),
        f: None,
        i: Some(v),
        s: None,
    }
}

fn attr_s(name: &str, v: &str) -> OnnxAttribute {
    OnnxAttribute {
        name: name.to_string(),
        f: None,
        i: None,
        s: Some(v.to_string()),
    }
}

fn attr_int(node: &OnnxNode, name: &str) -> Option<i64> {
    node.attribute
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.i)
}

fn attr_string(node: &OnnxNode, name: &str) -> Option<String> {
    node.attribute
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.s.clone())
}

fn turk_custom_node(
    layer_type: &str,
    input: &str,
    output: &str,
    meta: HashMap<String, Float>,
) -> OnnxNode {
    let meta_json = serde_json::to_string(&meta).unwrap_or_else(|_| "{}".into());
    OnnxNode {
        input: vec![input.to_string()],
        output: vec![output.to_string()],
        name: output.to_string(),
        op_type: "TurkCustom".to_string(),
        attribute: vec![
            attr_s("layer_type", layer_type),
            attr_s("metadata_json", &meta_json),
        ],
    }
}

fn attr_f(name: &str, v: Float) -> OnnxAttribute {
    OnnxAttribute {
        name: name.to_string(),
        f: Some(dtype::to_f64(v) as f32),
        i: None,
        s: None,
    }
}

/// Dense aktivasyonunu bir düğüm olarak ekler. Standart ONNX işlemi varsa o
/// kullanılır (LeakyRelu, Elu, Selu: opset 6; Mish: 18; Gelu: 20); Swish için
/// standart işlem olmadığından `TurkSwish` yazılır. Her düğüm ayrıca tam
/// aktivasyonu `activation_json` niteliğinde taşır, böylece içe aktarma
/// parametreleri (alfa) kaybetmez. (Önceden LeakyRelu/ELU/SELU/Swish hiç
/// yazılmıyor, geri okunan model doğrusal aktivasyonla farklı tahmin veriyordu.)
fn aktivasyon_dugumu_ekle(
    nodes: &mut Vec<OnnxNode>,
    idx: &mut usize,
    input: &str,
    activation: Activation,
) -> String {
    let mut nitelikler = Vec::new();
    let op = match activation {
        Activation::Linear => return input.to_string(),
        Activation::Relu => "Relu",
        Activation::Sigmoid => "Sigmoid",
        Activation::Tanh => "Tanh",
        Activation::Softmax => "Softmax",
        Activation::LeakyRelu(a) => {
            nitelikler.push(attr_f("alpha", a));
            "LeakyRelu"
        }
        Activation::Elu(a) => {
            nitelikler.push(attr_f("alpha", a));
            "Elu"
        }
        Activation::Selu => "Selu",
        Activation::Gelu => "Gelu",
        Activation::Mish => "Mish",
        Activation::Swish => "TurkSwish",
    };
    if let Ok(json) = serde_json::to_string(&activation) {
        nitelikler.push(attr_s("activation_json", &json));
    }
    let out = format!("act_{idx}_{}", op.to_lowercase());
    nodes.push(OnnxNode {
        input: vec![input.to_string()],
        output: vec![out.clone()],
        name: out.clone(),
        op_type: op.to_string(),
        attribute: nitelikler,
    });
    *idx += 1;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::initializers::{GlorotUniform, Zeros};
    use crate::layer::Dense;
    use crate::optimizer::SGD;
    use std::path::Path;
    use tempfile::NamedTempFile;

    fn dense_layer(i: usize, o: usize, act: Activation) -> Dense {
        Dense::new(
            i,
            o,
            act,
            Box::new(GlorotUniform::new()),
            Box::new(Zeros::new()),
            true,
        )
        .unwrap()
    }

    #[test]
    fn test_export_onnx_dense() {
        let mut model = Sequential::new();
        model.add(dense_layer(4, 2, Activation::Relu));
        model.add(dense_layer(2, 1, Activation::Sigmoid));
        model.compile(SGD::new(0.01, None, false));

        let file = NamedTempFile::new().unwrap();
        let path = file.path().to_str().unwrap();
        export_onnx(&model, path).unwrap();

        let content = fs::read_to_string(path).unwrap();
        assert!(content.contains("Gemm"));
        assert!(content.contains("dense_0_W"));
        assert!(Path::new(path).exists());
    }

    /// Her aktivasyon dışa/içe aktarmada korunur; tahminler aynı kalır.
    #[test]
    fn butun_aktivasyonlar_onnx_ile_korunur() {
        for akt in [
            Activation::Relu,
            Activation::LeakyRelu(0.2),
            Activation::Sigmoid,
            Activation::Tanh,
            Activation::Softmax,
            Activation::Linear,
            Activation::Elu(0.5),
            Activation::Selu,
            Activation::Swish,
            Activation::Gelu,
            Activation::Mish,
        ] {
            let mut m = Sequential::new();
            m.add(dense_layer(3, 4, akt));
            m.add(dense_layer(4, 2, Activation::Linear));
            m.compile(SGD::new(0.01, None, false));
            let file = NamedTempFile::new().unwrap();
            let yol = file.path().to_str().unwrap();
            export_onnx(&m, yol).unwrap();
            let mut geri = import_onnx(yol).unwrap();
            assert_eq!(geri.layers[0].activation_type(), akt, "{akt}");
            geri.compile(SGD::new(0.01, None, false));
            let x = ndarray::arr2(&[[-1.5, 0.3, 2.0], [0.7, -0.2, -3.0]]);
            let a = m.predict(&x.view()).unwrap();
            let b = geri.predict(&x.view()).unwrap();
            assert!(
                (a - b).iter().all(|d| d.abs() < 1e-5),
                "{akt}: tahminler farklı"
            );
        }
    }

    #[test]
    fn test_export_import_roundtrip_dense() {
        let mut original = Sequential::new();
        original.add(dense_layer(3, 2, Activation::Relu));
        original.compile(SGD::new(0.01, None, false));

        let file = NamedTempFile::new().unwrap();
        let path = file.path().to_str().unwrap();
        export_onnx(&original, path).unwrap();

        let loaded = import_onnx(path).unwrap();
        assert_eq!(loaded.layers.len(), 1);
        assert_eq!(loaded.layers[0].input_size(), 3);
        assert_eq!(loaded.layers[0].output_size(), 2);
    }

    /// DSL katman dizisinden model kurar, dışa/içe aktarır ve aynı girdide
    /// çıktıların (f32 yuvarlaması dışında) aynı olduğunu doğrular.
    fn gidis_donus(katmanlar: &[&str], girdi: ndarray::Array2<Float>) {
        let kayit = KatmanKayit::varsayilan();
        let mut model = Sequential::new();
        for k in katmanlar {
            model.add_boxed(kayit.dsl_olustur_tamam(k).unwrap());
        }
        model.compile(SGD::new(0.05, None, false));
        // Kısa bir eğitim: ağırlıklar ve BatchNorm istatistikleri başlangıç
        // değerlerinden uzaklaşsın, gidiş-dönüş bunları da taşımalı.
        let hedef = model.predict(&girdi.view()).unwrap().mapv(|v| v * 0.5);
        model.fit(&girdi.view(), &hedef.view(), 3, 2, None).unwrap();
        model.set_training_mode(false);
        let beklenen = model.predict(&girdi.view()).unwrap();

        let file = NamedTempFile::new().unwrap();
        let path = file.path().to_str().unwrap();
        export_onnx(&model, path).unwrap();
        let mut yuklenen = import_onnx(path).unwrap();
        assert_eq!(yuklenen.layers.len(), model.layers.len(), "{katmanlar:?}");
        for (a, b) in model.layers.iter().zip(yuklenen.layers.iter()) {
            assert_eq!(a.layer_type(), b.layer_type());
            assert_eq!(a.input_size(), b.input_size(), "{}", a.layer_type());
            assert_eq!(a.output_size(), b.output_size(), "{}", a.layer_type());
        }
        yuklenen.compile(SGD::new(0.01, None, false));
        yuklenen.set_training_mode(false);
        let gelen = yuklenen.predict(&girdi.view()).unwrap();
        assert_eq!(beklenen.dim(), gelen.dim());
        let fark = (&beklenen - &gelen)
            .mapv(Float::abs)
            .fold(0.0, |m: Float, &v| m.max(v));
        assert!(fark < 1e-4, "{katmanlar:?}: en büyük fark {fark}");
    }

    fn rastgele(n: usize, d: usize) -> ndarray::Array2<Float> {
        ndarray::Array2::from_shape_fn((n, d), |(i, j)| ((i * 7 + j * 3) % 11) as Float / 11.0)
    }

    fn kimlikler(n: usize, d: usize, sozluk: usize) -> ndarray::Array2<Float> {
        ndarray::Array2::from_shape_fn((n, d), |(i, j)| ((i * 5 + j * 3) % sozluk) as Float)
    }

    /// 3 örnek, batch 2 → son batch tek örnekli: BatchNorm önceki batch'in
    /// önbelleğiyle backward yapıp MaxPool'da panikliyordu.
    #[test]
    fn batchnorm_tek_ornekli_son_batch() {
        gidis_donus(
            &[
                "maxpool(6, 6, 1, 2)",
                "batch_norm(9)",
                "yogun(9, 3, \"softmax\")",
            ],
            rastgele(3, 36),
        );
    }

    #[test]
    fn gidis_donus_cnn() {
        gidis_donus(
            &[
                "conv2d(6, 6, 1, 2, 3, relu)",
                "maxpool(4, 4, 2, 2)",
                "flatten(8)",
                "batch_norm(8)",
                "dropout(0.2)",
                "yogun(8, 3, \"softmax\")",
            ],
            rastgele(3, 36),
        );
    }

    #[test]
    fn gidis_donus_metin_katmanlari() {
        for tekrarlayan in ["lstm", "gru", "rnn"] {
            gidis_donus(
                &[
                    "gommeli(kelime=20, boyut=4, sekans=5)",
                    &format!("{tekrarlayan}(giris=4, gizli=3, sekans=5)"),
                    "yogun(3, 1, \"sigmoid\")",
                ],
                kimlikler(4, 5, 20),
            );
        }
        gidis_donus(
            &[
                "gommeli(kelime=20, boyut=4, sekans=5)",
                "dikkat(giris=4, boyut=4, sekans=5)",
                "yogun(4, 2, \"softmax\")",
            ],
            kimlikler(4, 5, 20),
        );
        gidis_donus(
            &[
                "gommeli(kelime=20, boyut=4, sekans=6)",
                "evrisim1d(giris=4, cikis=3, cekirdek=3, uzunluk=6)",
                "yogun(12, 1, \"sigmoid\")",
            ],
            kimlikler(4, 6, 20),
        );
    }
}

// TÜRK GPU aktivasyonları ve türevleri (f32). Çekirdek dosyalarının önüne
// eklenir. Kodlar: 0 doğrusal, 1 relu, 2 leaky relu, 3 sigmoid, 4 tanh, 5 elu,
// 6 selu, 7 swish, 8 gelu, 9 mish. `alfa`: leaky relu ve elu parametresi.

// Taşmaya dayanıklı tanh, yerleşik tanh yerine: DX12'nin yazılımsal
// sürücüsü (WARP) büyük girdilerde yerleşik tanh'ta 0.5'e varan hata verdi.
// e^(-2|v|) hiçbir zaman taşmaz.
fn guvenli_tanh(v: f32) -> f32 {
    let e = exp(-2.0 * abs(v));
    return sign(v) * (1.0 - e) / (1.0 + e);
}

fn sigmoid(v: f32) -> f32 {
    return 1.0 / (1.0 + exp(-clamp(v, -80.0, 80.0)));
}

// erf: Abramowitz & Stegun 7.1.26 (mutlak hata < 1.5e-7).
fn erf_yaklasik(v: f32) -> f32 {
    let s = sign(v);
    let a = abs(v);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
        - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return s * y;
}

fn softplus(v: f32) -> f32 {
    return max(v, 0.0) + log(1.0 + exp(-abs(v)));
}

const SELU_OLCEK: f32 = 1.0507009873554805;
const SELU_ALFA: f32 = 1.6732632423543772;

fn aktivasyon(v: f32, kod: u32, alfa: f32) -> f32 {
    switch kod {
        case 1u: { return max(v, 0.0); }
        case 2u: { return select(v * alfa, v, v > 0.0); }
        case 3u: { return sigmoid(v); }
        case 4u: { return guvenli_tanh(v); }
        case 5u: { return select(alfa * (exp(min(v, 0.0)) - 1.0), v, v > 0.0); }
        case 6u: {
            return select(SELU_OLCEK * SELU_ALFA * (exp(min(v, 0.0)) - 1.0), SELU_OLCEK * v, v > 0.0);
        }
        case 7u: { return v * sigmoid(v); }
        case 8u: { return 0.5 * v * (1.0 + erf_yaklasik(v * 0.7071067811865476)); }
        case 9u: { return v * guvenli_tanh(softplus(v)); }
        default: { return v; }
    }
}

// Aktivasyon türevi, aktivasyon öncesi değer `z` üzerinden (CPU'daki
// Activation::backward ile aynı tanımlar).
fn aktivasyon_turevi(z: f32, kod: u32, alfa: f32) -> f32 {
    switch kod {
        case 1u: { return select(0.0, 1.0, z > 0.0); }
        case 2u: { return select(alfa, 1.0, z > 0.0); }
        case 3u: {
            let s = sigmoid(z);
            return s * (1.0 - s);
        }
        case 4u: {
            let t = guvenli_tanh(z);
            return 1.0 - t * t;
        }
        case 5u: { return select(alfa * exp(min(z, 0.0)), 1.0, z > 0.0); }
        case 6u: { return select(SELU_OLCEK * SELU_ALFA * exp(min(z, 0.0)), SELU_OLCEK, z > 0.0); }
        case 7u: {
            let s = sigmoid(z);
            return s + z * s * (1.0 - s);
        }
        case 8u: {
            // Φ(z) + z·φ(z)
            return 0.5 * (1.0 + erf_yaklasik(z * 0.7071067811865476))
                + z * 0.3989422804014327 * exp(-0.5 * z * z);
        }
        case 9u: {
            let t = guvenli_tanh(softplus(z));
            return t + z * (1.0 - t * t) * sigmoid(z);
        }
        default: { return 1.0; }
    }
}

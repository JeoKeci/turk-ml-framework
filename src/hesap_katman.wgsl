// TÜRK GPU Dense katmanı: Y (m×n) = aktivasyon(X (m×k) · W (k×n) + b), f32.
//
// Matris çarpımı hesap_matmul.wgsl ile aynı karo düzenini kullanır (64×64
// karo, 16×16 iş parçacığı, her biri 4×4 çıktı). Bias ve aktivasyon çıktı
// yazılırken uygulanır: ara sonuç belleğe hiç yazılmaz.
//
// `softmax_satir` ayrı bir giriş noktasıdır: her iş grubu Y'nin bir satırını
// yerinde softmax'e çevirir (sayısal kararlılık için satır maksimumu çıkarılır).

struct Ayar {
    m: u32,
    n: u32,
    k: u32,
    // 0 doğrusal, 1 relu, 2 leaky relu, 3 sigmoid, 4 tanh, 5 elu, 6 selu,
    // 7 swish, 8 gelu, 9 mish
    akt: u32,
    alfa: f32,
    _b0: u32,
    _b1: u32,
    _b2: u32,
};

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> ayar: Ayar;
@group(0) @binding(4) var<storage, read> Bias: array<f32>;

var<workgroup> As: array<vec4<f32>, 256>;
var<workgroup> Bs: array<vec4<f32>, 256>;

fn x_oku(r: u32, c: u32) -> f32 {
    if (r < ayar.m && c < ayar.k) {
        return X[r * ayar.k + c];
    }
    return 0.0;
}

fn w_oku(r: u32, c: u32) -> f32 {
    if (r < ayar.k && c < ayar.n) {
        return W[r * ayar.n + c];
    }
    return 0.0;
}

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

fn aktive(v: f32) -> f32 {
    switch ayar.akt {
        case 1u: { return max(v, 0.0); }
        case 2u: { return select(v * ayar.alfa, v, v > 0.0); }
        case 3u: { return sigmoid(v); }
        case 4u: { return guvenli_tanh(v); }
        case 5u: { return select(ayar.alfa * (exp(min(v, 0.0)) - 1.0), v, v > 0.0); }
        case 6u: {
            let olcek = 1.0507009873554805;
            let alfa = 1.6732632423543772;
            return select(olcek * alfa * (exp(min(v, 0.0)) - 1.0), olcek * v, v > 0.0);
        }
        case 7u: { return v * sigmoid(v); }
        case 8u: { return 0.5 * v * (1.0 + erf_yaklasik(v * 0.7071067811865476)); }
        case 9u: { return v * guvenli_tanh(softplus(v)); }
        default: { return v; }
    }
}

@compute @workgroup_size(16, 16, 1)
fn yogun(
    @builtin(workgroup_id) grup: vec3<u32>,
    @builtin(local_invocation_id) yerel: vec3<u32>,
) {
    let tx = yerel.x;
    let ty = yerel.y;
    let sira = ty * 16u + tx;
    let satir0 = grup.y * 64u;
    let sutun0 = grup.x * 64u;
    let yuk_grup = sira / 16u;
    let yuk_kk = sira % 16u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    let dilim_sayisi = (ayar.k + 15u) / 16u;
    for (var d = 0u; d < dilim_sayisi; d = d + 1u) {
        let k0 = d * 16u;

        let ar = satir0 + yuk_grup * 4u;
        let ac = k0 + yuk_kk;
        As[yuk_kk * 16u + yuk_grup] = vec4<f32>(
            x_oku(ar, ac),
            x_oku(ar + 1u, ac),
            x_oku(ar + 2u, ac),
            x_oku(ar + 3u, ac),
        );

        let br = k0 + yuk_grup;
        let bc = sutun0 + yuk_kk * 4u;
        Bs[yuk_grup * 16u + yuk_kk] = vec4<f32>(
            w_oku(br, bc),
            w_oku(br, bc + 1u),
            w_oku(br, bc + 2u),
            w_oku(br, bc + 3u),
        );
        workgroupBarrier();

        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let a = As[kk * 16u + ty];
            let b = Bs[kk * 16u + tx];
            c0 = c0 + a.x * b;
            c1 = c1 + a.y * b;
            c2 = c2 + a.z * b;
            c3 = c3 + a.w * b;
        }
        workgroupBarrier();
    }

    let r = satir0 + ty * 4u;
    let c = sutun0 + tx * 4u;
    yaz(r, c, c0);
    yaz(r + 1u, c, c1);
    yaz(r + 2u, c, c2);
    yaz(r + 3u, c, c3);
}

fn yaz(r: u32, c: u32, v: vec4<f32>) {
    if (r >= ayar.m) {
        return;
    }
    let taban = r * ayar.n;
    if (c < ayar.n) { Y[taban + c] = aktive(v.x + Bias[c]); }
    if (c + 1u < ayar.n) { Y[taban + c + 1u] = aktive(v.y + Bias[c + 1u]); }
    if (c + 2u < ayar.n) { Y[taban + c + 2u] = aktive(v.z + Bias[c + 2u]); }
    if (c + 3u < ayar.n) { Y[taban + c + 3u] = aktive(v.w + Bias[c + 3u]); }
}

var<workgroup> indirgeme: array<f32, 256>;

// Her iş grubu bir satır: maksimum, üstel toplam, bölme. n herhangi olabilir.
@compute @workgroup_size(256, 1, 1)
fn softmax_satir(
    @builtin(workgroup_id) grup: vec3<u32>,
    @builtin(local_invocation_id) yerel: vec3<u32>,
) {
    let satir = grup.x + grup.y * 65535u;
    if (satir >= ayar.m) {
        return;
    }
    let i = yerel.x;
    let taban = satir * ayar.n;

    var en_buyuk = -3.4e38;
    for (var j = i; j < ayar.n; j = j + 256u) {
        en_buyuk = max(en_buyuk, Y[taban + j]);
    }
    indirgeme[i] = en_buyuk;
    workgroupBarrier();
    for (var adim = 128u; adim > 0u; adim = adim / 2u) {
        if (i < adim) {
            indirgeme[i] = max(indirgeme[i], indirgeme[i + adim]);
        }
        workgroupBarrier();
    }
    let satir_max = indirgeme[0];
    workgroupBarrier();

    var toplam = 0.0;
    for (var j = i; j < ayar.n; j = j + 256u) {
        let e = exp(Y[taban + j] - satir_max);
        Y[taban + j] = e;
        toplam = toplam + e;
    }
    indirgeme[i] = toplam;
    workgroupBarrier();
    for (var adim = 128u; adim > 0u; adim = adim / 2u) {
        if (i < adim) {
            indirgeme[i] = indirgeme[i] + indirgeme[i + adim];
        }
        workgroupBarrier();
    }
    let satir_toplam = indirgeme[0];

    for (var j = i; j < ayar.n; j = j + 256u) {
        Y[taban + j] = Y[taban + j] / satir_toplam;
    }
}

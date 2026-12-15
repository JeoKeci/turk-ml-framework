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
    // 1: aktivasyon öncesi değer (x·W + b) Z'ye de yazılır (eğitim, geri
    // yayılım için)
    z_yaz: u32,
    _b1: u32,
    _b2: u32,
};

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> ayar: Ayar;
@group(0) @binding(4) var<storage, read> Bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> Z: array<f32>;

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

// Aktivasyonlar hesap_aktivasyon.wgsl'de (bu dosyanın önüne eklenir).
fn aktive(v: f32) -> f32 {
    return aktivasyon(v, ayar.akt, ayar.alfa);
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

fn yaz1(i: u32, z: f32) {
    if (ayar.z_yaz == 1u) {
        Z[i] = z;
    }
    Y[i] = aktive(z);
}

fn yaz(r: u32, c: u32, v: vec4<f32>) {
    if (r >= ayar.m) {
        return;
    }
    let taban = r * ayar.n;
    if (c < ayar.n) { yaz1(taban + c, v.x + Bias[c]); }
    if (c + 1u < ayar.n) { yaz1(taban + c + 1u, v.y + Bias[c + 1u]); }
    if (c + 2u < ayar.n) { yaz1(taban + c + 2u, v.z + Bias[c + 2u]); }
    if (c + 3u < ayar.n) { yaz1(taban + c + 3u, v.w + Bias[c + 3u]); }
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

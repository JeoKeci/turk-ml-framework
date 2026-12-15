// TÜRK GPU genel matris çarpımı: C (m×n) = A' (m×k) · B' (k×n), f32.
//
// A' ve B' adımlarla (stride) okunur: A'[r, c] = A[r·a_sr + c·a_sc]. Böylece
// geri yayılımdaki devrik çarpımlar (dW = Xᵀ·dZ, dX = dZ·Wᵀ) kopyasız yapılır.
// Karo düzeni hesap_matmul.wgsl ile aynıdır (64×64, 16×16 iş parçacığı).
//
// k_parca > 0 ise toplama ekseni parçalara bölünür (split-K): z. iş grubu
// katmanı [z·k_parca, (z+1)·k_parca) aralığını toplar ve sonucunu
// C[z·m·n ..]'a yazar; parçalar ayrıca toplanır. Uzun toplama eksenli
// çarpımlarda (evrişim ağırlık gradyanı: k = örnek · konum) tek iş grubunun
// bütün ekseni sırayla dolaşmasını önler.

struct Boyut {
    m: u32,
    n: u32,
    k: u32,
    k_parca: u32,
    a_sr: u32,
    a_sc: u32,
    b_sr: u32,
    b_sc: u32,
};

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> boyut: Boyut;

var<workgroup> As: array<vec4<f32>, 256>;
var<workgroup> Bs: array<vec4<f32>, 256>;

fn a_oku(r: u32, c: u32, k_son: u32) -> f32 {
    if (r < boyut.m && c < k_son) {
        return A[r * boyut.a_sr + c * boyut.a_sc];
    }
    return 0.0;
}

fn b_oku(r: u32, c: u32, k_son: u32) -> f32 {
    if (r < k_son && c < boyut.n) {
        return B[r * boyut.b_sr + c * boyut.b_sc];
    }
    return 0.0;
}

fn yaz(r: u32, c: u32, v: vec4<f32>, z: u32) {
    if (r >= boyut.m) {
        return;
    }
    let taban = z * boyut.m * boyut.n + r * boyut.n;
    if (c < boyut.n) { C[taban + c] = v.x; }
    if (c + 1u < boyut.n) { C[taban + c + 1u] = v.y; }
    if (c + 2u < boyut.n) { C[taban + c + 2u] = v.z; }
    if (c + 3u < boyut.n) { C[taban + c + 3u] = v.w; }
}

@compute @workgroup_size(16, 16, 1)
fn carp(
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

    var k_bas = 0u;
    var k_son = boyut.k;
    if (boyut.k_parca > 0u) {
        k_bas = grup.z * boyut.k_parca;
        k_son = min(k_bas + boyut.k_parca, boyut.k);
    }
    let dilim_sayisi = (k_son - min(k_bas, k_son) + 15u) / 16u;
    for (var d = 0u; d < dilim_sayisi; d = d + 1u) {
        let k0 = k_bas + d * 16u;
        let ar = satir0 + yuk_grup * 4u;
        let ac = k0 + yuk_kk;
        As[yuk_kk * 16u + yuk_grup] = vec4<f32>(
            a_oku(ar, ac, k_son),
            a_oku(ar + 1u, ac, k_son),
            a_oku(ar + 2u, ac, k_son),
            a_oku(ar + 3u, ac, k_son),
        );
        let br = k0 + yuk_grup;
        let bc = sutun0 + yuk_kk * 4u;
        Bs[yuk_grup * 16u + yuk_kk] = vec4<f32>(
            b_oku(br, bc, k_son),
            b_oku(br, bc + 1u, k_son),
            b_oku(br, bc + 2u, k_son),
            b_oku(br, bc + 3u, k_son),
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
    yaz(r, c, c0, grup.z);
    yaz(r + 1u, c, c1, grup.z);
    yaz(r + 2u, c, c2, grup.z);
    yaz(r + 3u, c, c3, grup.z);
}

// TÜRK GPU genel matris çarpımı: C (m×n) = A' (m×k) · B' (k×n), f32.
//
// A' ve B' adımlarla (stride) okunur: A'[r, c] = A[r·a_sr + c·a_sc]. Böylece
// geri yayılımdaki devrik çarpımlar (dW = Xᵀ·dZ, dX = dZ·Wᵀ) kopyasız yapılır.
// Karo düzeni hesap_matmul.wgsl ile aynıdır (64×64, 16×16 iş parçacığı).

struct Boyut {
    m: u32,
    n: u32,
    k: u32,
    _b: u32,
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

fn a_oku(r: u32, c: u32) -> f32 {
    if (r < boyut.m && c < boyut.k) {
        return A[r * boyut.a_sr + c * boyut.a_sc];
    }
    return 0.0;
}

fn b_oku(r: u32, c: u32) -> f32 {
    if (r < boyut.k && c < boyut.n) {
        return B[r * boyut.b_sr + c * boyut.b_sc];
    }
    return 0.0;
}

fn yaz(r: u32, c: u32, v: vec4<f32>) {
    if (r >= boyut.m) {
        return;
    }
    let taban = r * boyut.n;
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

    let dilim_sayisi = (boyut.k + 15u) / 16u;
    for (var d = 0u; d < dilim_sayisi; d = d + 1u) {
        let k0 = d * 16u;
        let ar = satir0 + yuk_grup * 4u;
        let ac = k0 + yuk_kk;
        As[yuk_kk * 16u + yuk_grup] = vec4<f32>(
            a_oku(ar, ac),
            a_oku(ar + 1u, ac),
            a_oku(ar + 2u, ac),
            a_oku(ar + 3u, ac),
        );
        let br = k0 + yuk_grup;
        let bc = sutun0 + yuk_kk * 4u;
        Bs[yuk_grup * 16u + yuk_kk] = vec4<f32>(
            b_oku(br, bc),
            b_oku(br, bc + 1u),
            b_oku(br, bc + 2u),
            b_oku(br, bc + 3u),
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

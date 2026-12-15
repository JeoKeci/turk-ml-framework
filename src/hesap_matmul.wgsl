// TÜRK GPU matris çarpımı: C (m×n) = A (m×k) · B (k×n), satır öncelikli f32.
//
// Her iş grubu C'nin 64×64'lük bir karosunu hesaplar. 16×16 iş parçacığının
// her biri 4×4 çıktı tutar. A ve B, k boyunca 16'lık dilimlerle paylaşımlı
// belleğe alınır. Her çıktı elemanı k sırasıyla tek bir toplamda birikir.

struct Boyut {
    m: u32,
    n: u32,
    k: u32,
    _bos: u32,
};

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> boyut: Boyut;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
const TM: u32 = 4u;
const TN: u32 = 4u;

var<workgroup> As: array<f32, 1024>; // BM × BK, [satir * BK + kk]
var<workgroup> Bs: array<f32, 1024>; // BK × BN, [kk * BN + sutun]

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) grup: vec3<u32>,
    @builtin(local_invocation_id) yerel: vec3<u32>,
) {
    let tx = yerel.x;
    let ty = yerel.y;
    let sira = ty * 16u + tx;
    let satir0 = grup.y * BM;
    let sutun0 = grup.x * BN;

    var toplam: array<f32, 16>;
    for (var i = 0u; i < 16u; i = i + 1u) {
        toplam[i] = 0.0;
    }

    let dilim_sayisi = (boyut.k + BK - 1u) / BK;
    for (var d = 0u; d < dilim_sayisi; d = d + 1u) {
        let k0 = d * BK;
        // 256 iş parçacığı, her karodan 4'er eleman yükler
        for (var l = 0u; l < 4u; l = l + 1u) {
            let idx = sira + l * 256u;

            let ar = satir0 + idx / BK;
            let ac = k0 + idx % BK;
            var av = 0.0;
            if (ar < boyut.m && ac < boyut.k) {
                av = A[ar * boyut.k + ac];
            }
            As[idx] = av;

            let br = k0 + idx / BN;
            let bc = sutun0 + idx % BN;
            var bv = 0.0;
            if (br < boyut.k && bc < boyut.n) {
                bv = B[br * boyut.n + bc];
            }
            Bs[idx] = bv;
        }
        workgroupBarrier();

        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            var a: array<f32, 4>;
            var b: array<f32, 4>;
            for (var i = 0u; i < TM; i = i + 1u) {
                a[i] = As[(ty * TM + i) * BK + kk];
            }
            for (var j = 0u; j < TN; j = j + 1u) {
                b[j] = Bs[kk * BN + tx * TN + j];
            }
            for (var i = 0u; i < TM; i = i + 1u) {
                for (var j = 0u; j < TN; j = j + 1u) {
                    toplam[i * TN + j] = toplam[i * TN + j] + a[i] * b[j];
                }
            }
        }
        workgroupBarrier();
    }

    for (var i = 0u; i < TM; i = i + 1u) {
        let r = satir0 + ty * TM + i;
        if (r < boyut.m) {
            for (var j = 0u; j < TN; j = j + 1u) {
                let c = sutun0 + tx * TN + j;
                if (c < boyut.n) {
                    C[r * boyut.n + c] = toplam[i * TN + j];
                }
            }
        }
    }
}

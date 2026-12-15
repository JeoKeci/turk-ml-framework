// TÜRK GPU eğitim çekirdekleri (f32): veri toplama, kayıp ve gradyanı,
// aktivasyon geri yayılımı, softmax geri yayılımı, eleman çarpımı (dropout),
// bias gradyanı, toplam / kare toplam indirgemesi ve optimizer adımları.
//
// Bütün giriş noktaları aynı bağlama düzenini paylaşır; kullanılmayan
// bağlamalara boş yer tutucu tamponlar verilir. Tek boyutlu işlerde eleman
// sırası i = (iş grubu y · x sayısı + iş grubu x) · 256 + yerel x'tir; böylece
// 65535'ten fazla iş grubu gereken işler iki boyuta yayılır.
// hesap_aktivasyon.wgsl bu dosyanın önüne eklenir.

struct P {
    // eleman sayısı (ya da satır başına sütun)
    n: u32,
    // satır sayısı (satır işlemlerinde)
    m: u32,
    // işleme göre: kayıp türü, aktivasyon kodu, optimizer türü
    kod: u32,
    // kaydırma: sıra dizisinde başlangıç, ölçüm dizisinde yuva
    ofs: u32,
    f0: f32,
    f1: f32,
    f2: f32,
    f3: f32,
    f4: f32,
    f5: f32,
    f6: f32,
    f7: f32,
};

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<storage, read_write> D: array<f32>;
@group(0) @binding(5) var<storage, read> Sira: array<u32>;
@group(0) @binding(6) var<storage, read_write> E: array<f32>;

fn sira_no(w: vec3<u32>, sayi: vec3<u32>, l: vec3<u32>) -> u32 {
    return (w.y * sayi.x + w.x) * 256u + l.x;
}

// Satır toplama: C[r, c] = A[Sira[ofs + r], c]; n = satır başına sütun,
// m = toplanacak satır.
@compute @workgroup_size(256)
fn topla_satir(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let i = sira_no(w, sayi, l);
    if (i >= p.m * p.n) {
        return;
    }
    let r = i / p.n;
    let c = i % p.n;
    C[i] = A[Sira[p.ofs + r] * p.n + c];
}

// Kayıp ve gradyanı. A tahmin, B hedef; C ← dKayıp/dTahmin, D ← eleman
// kaybı (toplamı ayrıca alınır). f0 = 1 / eleman sayısı.
// kod 0: MSE, 1: ikili çapraz entropi, 2: kategorik çapraz entropi.
@compute @workgroup_size(256)
fn kayip(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let i = sira_no(w, sayi, l);
    if (i >= p.n) {
        return;
    }
    let y = A[i];
    let t = B[i];
    let eps = 1e-7;
    switch p.kod {
        case 1u: {
            let pc = clamp(y, eps, 1.0 - eps);
            D[i] = -(t * log(pc) + (1.0 - t) * log(1.0 - pc));
            C[i] = (pc - t) / (pc * (1.0 - pc)) * p.f0;
        }
        case 2u: {
            let pc = clamp(y, eps, 1.0 - eps);
            D[i] = -t * log(pc);
            C[i] = -t / pc * p.f0;
        }
        default: {
            let f = y - t;
            D[i] = f * f;
            C[i] = 2.0 * f * p.f0;
        }
    }
}

// Aktivasyon geri yayılımı: C = B · f'(A); A aktivasyon öncesi değer,
// B çıktı gradyanı, kod / f0 aktivasyon kodu ve alfa.
@compute @workgroup_size(256)
fn aktivasyon_geri(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let i = sira_no(w, sayi, l);
    if (i >= p.n) {
        return;
    }
    C[i] = B[i] * aktivasyon_turevi(A[i], p.kod, p.f0);
}

// Eleman çarpımı: C = A · B (dropout maskesi ileri ve geri).
@compute @workgroup_size(256)
fn eleman_carp(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let i = sira_no(w, sayi, l);
    if (i >= p.n) {
        return;
    }
    C[i] = A[i] * B[i];
}

// Bias gradyanı: C[j] = Σ_r A[r, j]; n sütun, m satır.
@compute @workgroup_size(256)
fn sutun_topla(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let j = sira_no(w, sayi, l);
    if (j >= p.n) {
        return;
    }
    var t = 0.0;
    for (var r = 0u; r < p.m; r = r + 1u) {
        t = t + A[r * p.n + j];
    }
    C[j] = t;
}

var<workgroup> ortak: array<f32, 256>;

fn grup_topla(i: u32, v: f32) -> f32 {
    ortak[i] = v;
    workgroupBarrier();
    for (var adim = 128u; adim > 0u; adim = adim / 2u) {
        if (i < adim) {
            ortak[i] = ortak[i] + ortak[i + adim];
        }
        workgroupBarrier();
    }
    let s = ortak[0];
    workgroupBarrier();
    return s;
}

// Kısmi indirgeme: her iş grubu A'nın 2048 elemanlık bir parçasını toplar
// (kod 1: karelerini) ve C[ofs + grup]'a yazar. n eleman sayısı.
@compute @workgroup_size(256)
fn kismi_topla(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let grup = w.y * sayi.x + w.x;
    let bas = grup * 2048u;
    var t = 0.0;
    for (var j = 0u; j < 8u; j = j + 1u) {
        let i = bas + j * 256u + l.x;
        if (i < p.n) {
            let v = A[i];
            t = t + select(v, v * v, p.kod == 1u);
        }
    }
    let s = grup_topla(l.x, t);
    if (l.x == 0u) {
        C[p.ofs + grup] = s;
    }
}

// Son indirgeme (tek iş grubu): D[ofs] = f0 · Σ A[0..n].
@compute @workgroup_size(256)
fn son_topla(@builtin(local_invocation_id) l: vec3<u32>) {
    var t = 0.0;
    for (var i = l.x; i < p.n; i = i + 256u) {
        t = t + A[i];
    }
    let s = grup_topla(l.x, t);
    if (l.x == 0u) {
        D[p.ofs] = s * p.f0;
    }
}

// Softmax geri yayılımı (satır başına bir iş grubu):
// C[r, i] = S[r, i] · (G[r, i] - Σ_j G[r, j] · S[r, j]); A = S, B = G.
@compute @workgroup_size(256)
fn softmax_geri(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let r = w.x + w.y * 65535u;
    if (r >= p.m) {
        return;
    }
    let taban = r * p.n;
    var t = 0.0;
    for (var j = l.x; j < p.n; j = j + 256u) {
        t = t + A[taban + j] * B[taban + j];
    }
    let nokta = grup_topla(l.x, t);
    for (var j = l.x; j < p.n; j = j + 256u) {
        C[taban + j] = A[taban + j] * (B[taban + j] - nokta);
    }
}

// Optimizer adımı, yerinde. C parametre, A gradyan, D birinci durum
// (SGD hızı / Adam m), E ikinci durum (Adam v), B ölçümler: B[ofs] gradyan
// normunun karesi. f0 öğrenme oranı, f1 beta1 ya da momentum, f2 beta2,
// f3 epsilon, f4 ağırlık bozunumu, f5 = 1 - beta1^t, f6 = 1 - beta2^t,
// f7 gradyan kırpma eşiği (0: yok).
// kod 0: SGD, 1: momentumlu SGD, 2: Nesterov, 3: Adam / AdamW.
@compute @workgroup_size(256)
fn optimizer_adimi(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let i = sira_no(w, sayi, l);
    if (i >= p.n) {
        return;
    }
    var g = A[i];
    if (p.f7 > 0.0) {
        let norm = sqrt(B[p.ofs]);
        if (norm > p.f7) {
            g = g * (p.f7 / norm);
        }
    }
    let lr = p.f0;
    switch p.kod {
        case 1u: {
            let v = p.f1 * D[i] - lr * g;
            D[i] = v;
            C[i] = C[i] + v;
        }
        case 2u: {
            let v = p.f1 * D[i] - lr * g;
            D[i] = v;
            C[i] = C[i] + p.f1 * v - lr * g;
        }
        case 3u: {
            let m = p.f1 * D[i] + (1.0 - p.f1) * g;
            let v = p.f2 * E[i] + (1.0 - p.f2) * g * g;
            D[i] = m;
            E[i] = v;
            C[i] = C[i] - lr * ((m / p.f5) / (sqrt(v / p.f6) + p.f3) + p.f4 * C[i]);
        }
        default: {
            C[i] = C[i] - lr * g;
        }
    }
}

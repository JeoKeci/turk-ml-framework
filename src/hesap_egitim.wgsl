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

// Birleşik türevler: son katmanın aktivasyonu ile kayıp birbirini götürür ve
// aktivasyon girdisine göre gradyan p − y olur (CPU'daki Loss::logit_gradyani).
// Kayıp gradyanı ile aktivasyon türevini ayrı ayrı çarpmak, doğru sınıfın
// olasılığı kırpma eşiğinin (1e-7) altına inince gradyanı sıfıra götürür.
// A tahmin, B hedef, f0 = 1 / eleman sayısı.

// Sigmoid + ikili çapraz entropi: C = (A − B) · f0.
@compute @workgroup_size(256)
fn sigmoid_ikili_geri(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let i = sira_no(w, sayi, l);
    if (i >= p.n) {
        return;
    }
    C[i] = (A[i] - B[i]) * p.f0;
}

// Softmax + kategorik çapraz entropi (satır başına bir iş grubu):
// C[r, i] = (A[r, i] · Σ_j B[r, j] − B[r, i]) · f0.
@compute @workgroup_size(256)
fn softmax_kategorik_geri(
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
        t = t + B[taban + j];
    }
    let hedef = grup_topla(l.x, t);
    for (var j = l.x; j < p.n; j = j + 256u) {
        C[taban + j] = (A[taban + j] * hedef - B[taban + j]) * p.f0;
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

// --- Evrişim ve havuzlama ---------------------------------------------------

// im2col: C[i] = A[(i / m) · ofs + Sira[i % m]]. n toplam eleman (örnek ·
// konum · yama), m örnek başına yama elemanı (p·k), ofs girdi genişliği.
// Sira[0..p·k] her yama elemanının girdi satırındaki kaynağıdır.
@compute @workgroup_size(256)
fn im2col(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let i = sira_no(w, sayi, l);
    if (i >= p.n) {
        return;
    }
    C[i] = A[(i / p.m) * p.ofs + Sira[i % p.m]];
}

// col2im (yama gradyanlarını kaynaklarına toplar, yarışsız): her girdi
// elemanı kendisine düşen yama elemanlarını okur. n toplam (örnek · girdi
// genişliği), m girdi genişliği, ofs örnek başına yama elemanı (p·k),
// kod Sira'da ters tablonun başı: Sira[kod + j .. kod + j + 1] j'nin
// listedeki aralığı, liste Sira[kod + m + 1 ..]'dan başlar (artan sırada,
// CPU'daki toplama sırasıyla aynı).
@compute @workgroup_size(256)
fn col2im(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let i = sira_no(w, sayi, l);
    if (i >= p.n) {
        return;
    }
    let r = i / p.m;
    let j = i % p.m;
    let bas = Sira[p.kod + j];
    let son = Sira[p.kod + j + 1u];
    let liste = p.kod + p.m + 1u;
    var t = 0.0;
    for (var q = bas; q < son; q = q + 1u) {
        t = t + A[r * p.ofs + Sira[liste + q]];
    }
    C[i] = t;
}

// Havuz penceresindeki en büyük elemanın örnek içi indeksi (CPU ile aynı:
// ilk en büyük, kesin büyüktür karşılaştırması, başlangıç indeksi 0).
fn havuz_en_buyuk(taban: u32, oh: u32, ow: u32, c: u32) -> vec2<f32> {
    let iw_n = bitcast<u32>(p.f0);
    let ch = bitcast<u32>(p.f1);
    let ps = bitcast<u32>(p.f3);
    var en = bitcast<f32>(0xff800000u);
    var arg = 0u;
    for (var ph = 0u; ph < ps; ph = ph + 1u) {
        for (var pw = 0u; pw < ps; pw = pw + 1u) {
            let idx = ((oh * ps + ph) * iw_n + ow * ps + pw) * ch + c;
            let v = A[taban + idx];
            if (v > en) {
                en = v;
                arg = idx;
            }
        }
    }
    return vec2<f32>(en, bitcast<f32>(arg));
}

// 2B en büyük havuzlama, ileri. n toplam (örnek · çıkış genişliği),
// m çıkış genişliği, ofs girdi genişliği; f0..f3 (u32 bitleri): girdi
// genişliği (piksel), kanal, çıkış genişliği (piksel), havuz boyu.
@compute @workgroup_size(256)
fn havuz_ileri(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let i = sira_no(w, sayi, l);
    if (i >= p.n) {
        return;
    }
    let ch = bitcast<u32>(p.f1);
    let ow_n = bitcast<u32>(p.f2);
    let r = i / p.m;
    let o = i % p.m;
    let c = o % ch;
    let ow = (o / ch) % ow_n;
    let oh = o / (ch * ow_n);
    C[i] = havuz_en_buyuk(r * p.ofs, oh, ow, c).x;
}

// 2B en büyük havuzlama, geri: C girdi gradyanı, A ileri girdisi, B çıkış
// gradyanı. n toplam (örnek · girdi genişliği), m girdi genişliği, ofs çıkış
// genişliği; f0..f3 havuz_ileri ile aynı. Pencereler örtüşmez: her girdi
// elemanı en çok bir pencereye düşer ve o pencerenin en büyüğüyse onun
// gradyanını alır.
@compute @workgroup_size(256)
fn havuz_geri(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let i = sira_no(w, sayi, l);
    if (i >= p.n) {
        return;
    }
    let iw_n = bitcast<u32>(p.f0);
    let ch = bitcast<u32>(p.f1);
    let ow_n = bitcast<u32>(p.f2);
    let ps = bitcast<u32>(p.f3);
    let r = i / p.m;
    let j = i % p.m;
    let c = j % ch;
    let iw = (j / ch) % iw_n;
    let ih = j / (ch * iw_n);
    let oh = ih / ps;
    let ow = iw / ps;
    let oh_n = p.ofs / (ch * ow_n);
    var g = 0.0;
    if (oh < oh_n && ow < ow_n) {
        let arg = bitcast<u32>(havuz_en_buyuk(r * p.m, oh, ow, c).y);
        if (arg == j) {
            g = B[r * p.ofs + (oh * ow_n + ow) * ch + c];
        }
    }
    C[i] = g;
}

// Sütun toplamının ilk aşaması: satırlar ofs'luk parçalara bölünür,
// C[parça · n + j] = Σ_{parçadaki r} A[r, j]; n sütun, m satır.
@compute @workgroup_size(256)
fn sutun_parca(
    @builtin(workgroup_id) w: vec3<u32>,
    @builtin(num_workgroups) sayi: vec3<u32>,
    @builtin(local_invocation_id) l: vec3<u32>,
) {
    let i = sira_no(w, sayi, l);
    let j = i % p.n;
    let r0 = (i / p.n) * p.ofs;
    if (r0 >= p.m) {
        return;
    }
    let r1 = min(r0 + p.ofs, p.m);
    var t = 0.0;
    for (var r = r0; r < r1; r = r + 1u) {
        t = t + A[r * p.n + j];
    }
    C[i] = t;
}

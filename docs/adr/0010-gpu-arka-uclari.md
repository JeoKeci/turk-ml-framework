# ADR-0010: GPU arka uçları: wgpu ve ayrı CUDA özelliği

- **Durum:** Accepted (geriye dönük)
- **Tarih:** 2026-12-15
- **Sahip/onay:** Proje sahibi (AetherS)
- **Bağlam:** Proje sahibinin gerçek donanımı AMD Radeon RX 6600 (Vulkan, Windows). CUDA yalnızca NVIDIA kartlarda çalışır. CI ortamında gerçek GPU yok.
- **Karar:**
  - `gpu` özelliği: taşınabilir wgpu arka ucu (Vulkan / DX12 / Metal; AMD, NVIDIA, Intel, Apple), kendi WGSL çekirdekleri. GPU f32 hesaplar; f64 derlemede veri çevrilir ve bir kez uyarılır.
  - `cuda` özelliği: ayrı, yalnızca NVIDIA (cuBLAS, `cudarc` dinamik yükleme).
  - `dxc`: Windows DX12'de WGSL'i DXC ile derler (`gpu`'yu içerir).
  - Yazılımsal sürücüler (lavapipe / WARP) gerçek GPU sayılmaz; `TURK_YAZILIM_GPU=1` yalnızca test içindir.
  - CI, wgpu yolunu yazılımsal sürücüyle CPU eşdeğerliği için çalıştırır; gerçek GPU doğrulaması sahibin RX 6600'ünde `cargo test --features gpu --test cihaz_esdegerligi -- --include-ignored` ile yapılır.
- **Alternatifler:**
  - Yalnızca CUDA (AMD kartta çalışmaz).
- **Gerekçe:** Sahibin donanımında çalışan, taşınabilir tek bir yol; CUDA NVIDIA kullanıcıları için ayrı kalır.
- **Sonuçlar:**
  - Olumlu: AMD dahil çoğu kartta GPU hızlandırma.
  - Olumsuz: GPU yolu f32; CUDA yolu gerçek NVIDIA donanımında doğrulanmadı (kaynaklarda NVIDIA ölçümü yok).
- **Güvenlik etkisi:** Kaynakta yok.
- **Performans etkisi:** RX 6600 ölçümleri (CHANGELOG): bütünüyle GPU'da bir eğitim epoch'u 82 ms (paralel CPU 859 ms); kalıcı tensörlü çıkarım 20.7 ms (CPU 367.3 ms).
- **Uyumluluk/API etkisi:** Özellikler isteğe bağlıdır; varsayılan derleme (`csv`, `parallel`, `indir`) GPU içermez.
- **Test/doğrulama:** CI'da lavapipe/WARP ile eşdeğerlik testleri (`tests/gpu_egitim.rs` vb., CPU ile göreli 1e-4); RX 6600'de çarpım ve eğitim eşdeğerlik testleri geçti (CHANGELOG).
- **İlgili kararlar ve dosyalar:**
  - `Cargo.toml` özellik yorumları
  - `src/hesap_wgpu.rs`, `src/hesap_gpu.rs`, `src/hesap_gpu_egitim.rs`, `src/*.wgsl`
  - [QA_AND_RELEASE_POLICY §4.1, §4.2](../muhendislik/QA_AND_RELEASE_POLICY.md)

## Kaynaklar
- PR #23 (CUDA cuBLAS ve paralel CPU, 2026-12-15).
- PR #24 (taşınabilir wgpu arka ucu, AMD dahil; birleşme 2026-12-15).
- PR #25–#35 (GPU iyileştirmeleri, çıkarım, eğitim; RX 6600 ölçümleri).
- `CHANGELOG.md` `[Unreleased]` GPU girdileri.

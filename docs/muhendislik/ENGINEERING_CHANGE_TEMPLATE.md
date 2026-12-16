# TÜRK ML — Engineering Change Proposal

**Durum:** Taslak — proje sahibi onayına tabidir.

> Bu şablon büyük işler için doldurulur: yeni özellik, mimari değişiklik, refaktör, güvenlik veya performans işi.
>
> - **1–8. bölümler** tasarım önerisidir; uygulamadan önce proje sahibinin onayına sunulur.
> - **9. bölüm** (uygulama sonrası rapor) PR açıklaması olarak kullanılır; `.github/PULL_REQUEST_TEMPLATE.md` bu bölümün alanlarını taşır: gerçekleşen değişiklik ("Ne değişti?"), değişen dosyalar, çalıştırılan komutlar ve test sonuçları, ölçüm sonuçları ("Nasıl denendi?"), açık riskler ve geri alma ("Bilinen sınırlamalar ve geri alma").
> - **XS işler** (tek bir davranışı düzelten, API'yi ve mimariyi değiştirmeyen, onaylı bir işin kapsamında kalan değişiklik) için `KUCUK_DEGISIKLIK_SABLONU.md` kullanılır.

## 1. Kimlik
- **Başlık:**
- **Tür:** Bug / Feature / Refactor / Security / Performance / Maintenance
- **Öncelik:** Critical / High / Medium / Low
- **Durum:** Proposed / Approved / In Progress / Review / Done / Rejected
- **Talep sahibi:**
- **İlgili issue/ADR:**

## 2. Problem ve hedef
- Mevcut problem:
- Beklenen davranış:
- İşin amacı:
- Başarı ölçütü:

## 3. Kapsam
### Kapsam içinde
-

### Kapsam dışında
-

## 4. Mevcut mimari incelemesi
- İlgili dosyalar/modüller:
- Çağrı zinciri:
- Bağımlılıklar:
- Mevcut testler:
- Mevcut davranış ve uyumluluk:

## 5. Önerilen çözüm
- Yaklaşım:
- Değişecek dosyalar:
- Alternatifler:
- Neden bu çözüm:
- Yeni bağımlılık (varsa) ve gerekçesi:

## 6. Etki ve risk
- API/uyumluluk:
- CPU/GPU:
- WASM/Python/CLI/GUI:
- Bellek ve performans:
- Güvenlik/izin:
- Veri kaybı veya geri alma:
- Teknik borç:

## 7. Test planı
- Unit:
- Integration:
- Regression:
- CPU/GPU parity:
- Platform:
- Performance:
- Manuel doğrulama:

## 8. Kabul kriterleri
- [ ] Beklenen davranış doğrulandı.
- [ ] İlgili testler geçti.
- [ ] Regresyon riski incelendi.
- [ ] Dokümantasyon güncellendi.
- [ ] Diff gözden geçirildi.
- [ ] Bilinen sınırlamalar raporlandı.

## 9. Uygulama sonrası rapor
- Gerçekleşen değişiklik:
- Değişen dosyalar:
- Çalıştırılan komutlar:
- Test sonuçları:
- Ölçüm sonuçları:
- Açık riskler:
- Geri alma adımları:

## 10. Onay
- **Proje sahibi kararı:** Approved / Rejected / Needs revision
- **Notlar:**

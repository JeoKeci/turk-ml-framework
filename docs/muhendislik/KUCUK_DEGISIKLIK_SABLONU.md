# Küçük Değişiklik Şablonu (XS)

**Durum:** Taslak — proje sahibi onayına tabidir.

Bu şablon yalnızca XS düzeyindeki işler içindir. Daha büyük işler için
[ENGINEERING_CHANGE_TEMPLATE.md](ENGINEERING_CHANGE_TEMPLATE.md) kullanılır.

## XS tanımı
Bir değişiklik aşağıdakilerin **hepsini** sağlıyorsa XS sayılır:
- Yeni özellik, kapsam genişletme ya da mimari değişiklik içermez.
- Genel API'yi, dosya biçimlerini, DSL sözdizimini veya bağımlılıkları değiştirmez.
- Veri kaybı riski taşımaz; güvenlik sınırlarına dokunmaz.
- Tek bir sorunu çözer ve kolayca geri alınabilir (tek PR, tek geri alma).

Örnekler: yazım hatası, hata mesajının düzeltilmesi, açık bir hatanın küçük ve yerel
düzeltmesi, eksik testin eklenmesi, belge düzeltmesi.

Şüphe varsa iş XS sayılmaz ve tam şablon kullanılır.

## Şablon (PR gövdesine yazılır)

```markdown
### Başlık ve tür
[Kısa başlık] — Hata düzeltme / Belge / Test / Bakım

### Problem
Ne yanlış? Nasıl görüldü? (issue, hata çıktısı ya da adımlar)

### Değişiklik
Ne değişti, hangi dosyalarda? Neden en küçük güvenli değişiklik bu?

### Test
Hangi komutlar çalıştırıldı, sonuç ne? Yeni ya da güncellenen test.

### Risk ve geri alma
Neyi bozabilir? Geri alma: PR'ı geri al (revert).
```

PR gövdesi depodaki [PR şablonunun](../../.github/PULL_REQUEST_TEMPLATE.md) başlıklarını da
taşır; bu beş bölüm onun "Ne değişti?" kısmına yazılabilir.

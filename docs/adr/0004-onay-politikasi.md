# ADR-0004: Onay politikası ve kalıcı değişiklik tanımı

- **Durum:** Accepted
- **Tarih:** 2026-12-16
- **Sahip/onay:** Proje sahibi (AetherS)
- **Bağlam:** Daha önce verilmiş toplu çalışma yetkisi ("hiç sormadan devam edebilirsin") ile yeni belgelerdeki onay kapıları çelişiyordu; "kalıcı ürün değişikliği" tanımsızdı.
- **Karar:**
  - Belgeler proje sahibi onayladığı andan itibaren yürürlüğe girer; o zamana kadar taslaktır.
  - Önceden verilmiş toplu yetki, açıkça tanımlanmış mevcut işlerin kendi kapsamı için geçerli kalır.
  - Ayrıca onay gerektirenler: yeni özellik, kapsam genişletme, mimari değişiklik, veri kaybı riski taşıyan işlem, ana dala birleştirme.
  - Onaylanmış işin kapsamındaki rutin uygulama ve testlerde tekrar izin istenmez.
  - Açık bir PR'ın kapsamındaki rutin inceleme düzeltmeleri önceden onaylıdır; kapsam genişlemesi ayrıca onaylanır.
  - Kalıcı ürün değişikliği = ana dala birleştirme.
- **Alternatifler:**
  - Her adım için onay (iş akışını durdurur).
  - Toplu yetkinin sınırsız sürmesi (kapsam kayması riski).
- **Gerekçe:** Geri alınamayan ya da yön değiştiren adımlar sahibin kararıdır; rutin işler beklememelidir.
- **Sonuçlar:** Olumlu: onay kapıları belli. Olumsuz: "kapsam içi" yoruma açıktır; şüphede onay istenir.
- **Güvenlik etkisi:** Veri kaybı riski taşıyan işlemler onaya bağlanır.
- **Performans etkisi:** Yok.
- **Uyumluluk/API etkisi:** Yok.
- **Test/doğrulama:** Kaynakta yok (süreç kararı).
- **İlgili kararlar ve dosyalar:**
  - [AI_ENGINEERING_CONSTITUTION §2.1, §2.2](../muhendislik/AI_ENGINEERING_CONSTITUTION.md)
  - [SOFTWARE_LIFECYCLE §6](../muhendislik/SOFTWARE_LIFECYCLE.md)

## Kaynaklar
- Proje sahibinin 2026-12-16 tarihli belge uyum kontrolü kararları, madde 1 ve 6.
- Belge uyum kontrolü raporu, çelişki C1 ve belirsizlikler.

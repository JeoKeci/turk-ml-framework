# ADR-0002: Tek çalışma dalı kısıtı

- **Durum:** Accepted
- **Tarih:** 2026-12-16
- **Sahip/onay:** Proje sahibi (AetherS)
- **Bağlam:** Yaşam döngüsü belgesi her iş için ayrı dal öneriyordu. AI ajanının çalıştığı ortam ise yalnızca tek bir dala (`claude/...`) push yapabiliyor.
- **Karar:**
  - Tek dal kullanımı bugünkü çalışma ortamının bir kısıtı olarak belgelenir.
  - Her iş için ayrı dal önerisi zorunlu kural değildir; ortam izin verdiğinde kullanılabilir.
  - Tek dalda işler sırayla yürür: bir PR birleşince dal `main`'den yeniden başlatılır.
- **Alternatifler:**
  - Her iş için ayrı dalı zorunlu tutmak (ortamda uygulanamaz).
- **Gerekçe:** Uygulanamayan bir kural belgeyle gerçek arasında sürekli çelişki yaratır.
- **Sonuçlar:** Olumlu: belge gerçeği anlatır. Olumsuz: aynı anda yalnızca bir açık PR yürütülebilir; birleşmeden önce gelen düzeltmeler sonraki PR'a taşınabilir (PR 42→43→44'te olduğu gibi).
- **Güvenlik etkisi:** Yok.
- **Performans etkisi:** Yok.
- **Uyumluluk/API etkisi:** Yok.
- **Test/doğrulama:** Kaynakta yok (süreç kararı).
- **İlgili kararlar ve dosyalar:**
  - [SOFTWARE_LIFECYCLE §7](../muhendislik/SOFTWARE_LIFECYCLE.md)

## Kaynaklar
- Proje sahibinin 2026-12-16 tarihli belge uyum kontrolü kararları, madde 5.
- Belge uyum kontrolü raporu, çelişki C5.

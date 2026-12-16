# ADR-0003: Backlog ve belge yerleşimi

- **Durum:** Accepted
- **Tarih:** 2026-12-16
- **Sahip/onay:** Proje sahibi (AetherS)
- **Bağlam:** Mühendislik belgelerinin, ADR'lerin ve backlog'un nerede tutulacağı tanımlı değildi; `TODO.md` hem yol haritası hem iş listesi gibi kullanılıyordu.
- **Karar:**
  - Resmî backlog GitHub Issues'tır.
  - `TODO.md` yol haritası / faz listesi olarak kalır.
  - Mühendislik belgeleri `docs/muhendislik/`, ADR kayıtları `docs/adr/` altında tutulur.
  - Geçmiş kararlar kaynaklarla doğrulanarak geriye dönük ADR olarak yazılır; kaynakta olmayan bilgi "kaynakta yok" diye bırakılır.
- **Alternatifler:**
  - Backlog'u `TODO.md`'de tutmak.
  - Belgeleri depo kökünde tutmak.
- **Gerekçe:** Issues bağlantı, durum ve PR ilişkisi verir; ayrı klasörler belgelerin kodla birlikte gözden geçirilmesini sağlar.
- **Sonuçlar:** Olumlu: tek bir backlog kaynağı. Olumsuz: `TODO.md`'deki açık maddelerin zamanla Issues'a taşınması gerekir (bu ADR taşımayı yapmaz).
- **Güvenlik etkisi:** Yok.
- **Performans etkisi:** Yok.
- **Uyumluluk/API etkisi:** Yok.
- **Test/doğrulama:** Belge bağlantıları PR'da elle denetlendi.
- **İlgili kararlar ve dosyalar:**
  - [docs/muhendislik/README.md](../muhendislik/README.md)
  - [SOFTWARE_LIFECYCLE §10](../muhendislik/SOFTWARE_LIFECYCLE.md)
  - `TODO.md`

## Kaynaklar
- Proje sahibinin 2026-12-16 tarihli belge uyum kontrolü kararları, madde 7.
- Belge uyum kontrolü raporu, eksikler E1–E3.

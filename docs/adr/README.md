# Mimari karar kayıtları (ADR)

**Durum:** Taslak — proje sahibi onayına tabidir.

Her karar ayrı bir dosyadır: `NNNN-kisa-ad.md`. Şablon: [ARCHITECTURE_AND_DECISION_LOG §2](../muhendislik/ARCHITECTURE_AND_DECISION_LOG.md). Geriye dönük ADR'ler kaynaklarını belirtir; kaynakta olmayan bilgi "kaynakta yok" diye yazılır.

Yeni bir ADR eklerken bir sonraki numarayı alın, bu dizine ve karar kaydı belgesinin §5 tablosuna ekleyin. Bir karar değişirse eski ADR silinmez; durumu "Superseded" yapılır ve yenisine bağlantı verilir.

| ADR | Başlık | Durum |
|---|---|---|
| [0001](0001-yol-haritasi-ve-crate-surumleri.md) | Yol haritası sürümleri ile crate sürümleri | Accepted |
| [0002](0002-tek-calisma-dali.md) | Tek çalışma dalı kısıtı | Accepted |
| [0003](0003-backlog-ve-belge-yerlesimi.md) | Backlog ve belge yerleşimi | Accepted |
| [0004](0004-onay-politikasi.md) | Onay politikası ve kalıcı değişiklik tanımı | Accepted |
| [0005](0005-dil-mimarisi.md) | Dil mimarisi: lexer, parser, AST üzerinde yorumlayıcı | Accepted (geriye dönük) |
| [0006](0006-model-sozdizimi-ve-eski-bicimler.md) | Model sözdizimi ve eski biçimlerin takvimi | Accepted (geriye dönük) |
| [0007](0007-dosya-uzantisi.md) | Dosya uzantısı: `.turk` birincil, `.türk` kabul | Accepted (geriye dönük) |
| [0008](0008-kademeli-tipleme.md) | Kademeli tipleme ve büyük harfli tip adları | Accepted (geriye dönük) |
| [0009](0009-bilerek-ertelenenler.md) | 0.7.x'te bilerek ertelenenler | Accepted (geriye dönük) |
| [0010](0010-gpu-arka-uclari.md) | GPU arka uçları: wgpu ve ayrı CUDA özelliği | Accepted (geriye dönük) |
| [0011](0011-otomasyon-onay-siniri.md) | Otomasyon araçlarında derleyiciyle zorlanan onay sınırı | Accepted; kısmen [0012](0012-isleme-bagli-onay.md) ile değiştirildi |
| [0012](0012-isleme-bagli-onay.md) | İstemciden bağımsız, işleme bağlı onay | Accepted |

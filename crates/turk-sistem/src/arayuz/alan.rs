//! Çalışma alanları: sol gezinme çubuğundaki ekranlar.

use serde::{Deserialize, Serialize};

/// Kokpit'in çalışma alanları. Her biri tek bir işe odaklanır.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Alan {
    #[default]
    AnaSayfa,
    Egitim,
    Asistan,
    Sistem,
    Notlar,
    Rehber,
    Ayarlar,
}

impl Alan {
    /// Gezinme çubuğundaki sıra. `Ctrl+1` … `Ctrl+7` bu sırayı izler.
    pub const TUMU: [Alan; 7] = [
        Alan::AnaSayfa,
        Alan::Egitim,
        Alan::Asistan,
        Alan::Sistem,
        Alan::Notlar,
        Alan::Rehber,
        Alan::Ayarlar,
    ];

    pub fn baslik(self) -> &'static str {
        match self {
            Alan::AnaSayfa => "Ana sayfa",
            Alan::Egitim => "Eğitim Stüdyosu",
            Alan::Asistan => "Asistan",
            Alan::Sistem => "Sistem",
            Alan::Notlar => "Notlar ve hafıza",
            Alan::Rehber => "Rehber",
            Alan::Ayarlar => "Ayarlar",
        }
    }

    /// Gezinme çubuğundaki simge (Windows'un Segoe UI ve egui'nin yerleşik
    /// yazı tiplerinde bulunan karakterler).
    pub fn simge(self) -> &'static str {
        match self {
            Alan::AnaSayfa => "⌂",
            Alan::Egitim => "📈",
            Alan::Asistan => "💬",
            Alan::Sistem => "🖥",
            Alan::Notlar => "📝",
            Alan::Rehber => "❓",
            Alan::Ayarlar => "⚙",
        }
    }

    /// Sayfa başlığının altındaki tek cümlelik açıklama.
    pub fn aciklama(self) -> &'static str {
        match self {
            Alan::AnaSayfa => "Sistemin özeti, son etkinlik ve hızlı eylemler.",
            Alan::Egitim => "TÜRK betiğini yaz ya da aç, denetle, eğit; modeli kaydet ve tahmin dene.",
            Alan::Asistan => {
                "TÜRK'le Türkçe konuş; dosya yazan ya da komut çalıştıran her işlem önce onayını ister."
            }
            Alan::Sistem => "İşlemci, bellek, disk, Vekil ve sistem günlüğü.",
            Alan::Notlar => "Aldığın notlar ve asistanın hatırladığı bağlam.",
            Alan::Rehber => "TÜRK'ün tüm yetenekleri, örnek komutlar ve tanıtım turu.",
            Alan::Ayarlar => "Görünüm, ölçek ve uygulamanın kullandığı klasörler.",
        }
    }

    /// Gezinme çubuğundaki sıra numarası (1'den başlar); kısayol `Ctrl+<n>`.
    pub fn sira(self) -> usize {
        Self::TUMU.iter().position(|a| *a == self).unwrap_or(0) + 1
    }

    /// `Ctrl+<n>` kısayolunun gittiği alan.
    pub fn siradan(n: usize) -> Option<Alan> {
        n.checked_sub(1).and_then(|i| Self::TUMU.get(i).copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn sira_ve_kisayol_tutarli() {
        for (i, a) in Alan::TUMU.iter().enumerate() {
            assert_eq!(a.sira(), i + 1);
            assert_eq!(Alan::siradan(i + 1), Some(*a));
        }
        assert_eq!(Alan::siradan(0), None);
        assert_eq!(Alan::siradan(Alan::TUMU.len() + 1), None);
    }

    #[test]
    fn basliklar_benzersiz_ve_dolu() {
        let basliklar: HashSet<&str> = Alan::TUMU.iter().map(|a| a.baslik()).collect();
        assert_eq!(basliklar.len(), Alan::TUMU.len());
        for a in Alan::TUMU {
            assert!(!a.aciklama().is_empty());
            assert!(!a.simge().is_empty());
        }
    }
}

'use strict';
// `turk denetle --json` çıktısını VS Code'dan bağımsız olarak çözer.
// Bu dosya `vscode` modülünü kullanmaz; böylece `node --test` ile denenebilir.

/**
 * Çıktının son boş olmayan satırındaki JSON'u okur. Model komutları denetim
 * sırasında stdout'a başka satır yazsa bile bulgular hep son satırdadır.
 * Biçim tanınmazsa `null` döner.
 * @param {string} stdout
 * @returns {null | Array<{tur: 'hata'|'uyari', satir: number|null, sutun: number|null, dosya: string|null, mesaj: string}>}
 */
function ciktiyiCoz(stdout) {
  const satirlar = String(stdout).split(/\r?\n/).filter((s) => s.trim() !== '');
  if (satirlar.length === 0) return null;
  let veri;
  try {
    veri = JSON.parse(satirlar[satirlar.length - 1]);
  } catch {
    return null;
  }
  if (!veri || !Array.isArray(veri.bulgular)) return null;
  const sayi = (n) => (Number.isInteger(n) && n >= 1 ? n : null);
  return veri.bulgular
    .filter((b) => b && typeof b.mesaj === 'string')
    .map((b) => ({
      tur: b.tur === 'uyari' ? 'uyari' : 'hata',
      satir: sayi(b.satir),
      sutun: sayi(b.sutun),
      dosya: typeof b.dosya === 'string' ? b.dosya : null,
      mesaj: b.mesaj,
    }));
}

/**
 * Karakter olarak sayılan 1 tabanlı sütunu, VS Code'un kullandığı 0 tabanlı
 * UTF-16 konumuna çevirir (ör. emoji iki UTF-16 birimidir).
 * @param {string} satirMetni
 * @param {number} sutun
 */
function utf16Konum(satirMetni, sutun) {
  let konum = 0;
  let karakter = 1;
  for (const c of satirMetni) {
    if (karakter >= sutun) break;
    konum += c.length;
    karakter += 1;
  }
  return konum;
}

/**
 * Bulgunun gösterileceği aralık (0 tabanlı). Sütun biliniyorsa oradaki sözcük,
 * bilinmiyorsa satırın girintisiz tamamı. Başka dosyadaki (`kullan` ile alınan)
 * ya da satırı bilinmeyen bulgu ilk satırda gösterilir.
 * @param {{satir: number|null, sutun: number|null, dosya: string|null}} bulgu
 * @param {(satir: number) => string | undefined} satirMetni 0 tabanlı satırın metni
 * @returns {{satir: number, bas: number, son: number}}
 */
function aralik(bulgu, satirMetni) {
  const satir = bulgu.dosya === null && bulgu.satir !== null ? bulgu.satir - 1 : 0;
  const metin = satirMetni(satir);
  if (metin === undefined) return { satir: 0, bas: 0, son: 0 };
  if (bulgu.sutun !== null && bulgu.dosya === null) {
    const bas = Math.min(utf16Konum(metin, bulgu.sutun), metin.length);
    const sozcuk = /^[\p{L}\p{N}_]+/u.exec(metin.slice(bas));
    return { satir, bas, son: bas + (sozcuk ? sozcuk[0].length : Math.min(1, metin.length - bas)) };
  }
  const bas = metin.length - metin.trimStart().length;
  return { satir, bas, son: metin.trimEnd().length };
}

/** Gösterilecek mesaj: başka dosyadaki bulgu için dosya ve satır eklenir. */
function mesaj(bulgu) {
  if (bulgu.dosya === null) return bulgu.mesaj;
  const yer = bulgu.satir !== null ? `, satır ${bulgu.satir}` : '';
  return `[${bulgu.dosya}${yer}] ${bulgu.mesaj}`;
}

module.exports = { ciktiyiCoz, utf16Konum, aralik, mesaj };

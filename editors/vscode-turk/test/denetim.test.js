'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { ciktiyiCoz, utf16Konum, aralik, mesaj } = require('../denetim');

test('son satırdaki JSON okunur, önceki satırlar yok sayılır', () => {
  const cikti =
    'model hazırlanıyor\n' +
    '{"bulgular":[{"tur":"uyari","satir":2,"sutun":null,"dosya":null,"mesaj":"u"},' +
    '{"tur":"hata","satir":1,"sutun":5,"dosya":null,"mesaj":"h"}]}\n';
  assert.deepEqual(ciktiyiCoz(cikti), [
    { tur: 'uyari', satir: 2, sutun: null, dosya: null, mesaj: 'u' },
    { tur: 'hata', satir: 1, sutun: 5, dosya: null, mesaj: 'h' },
  ]);
  assert.deepEqual(ciktiyiCoz('{"bulgular":[]}\r\n'), []);
});

test('tanınmayan çıktı null, bozuk alanlar güvenli değerlere iner', () => {
  assert.equal(ciktiyiCoz(''), null);
  assert.equal(ciktiyiCoz('Hata: bilinmeyen komut'), null);
  assert.equal(ciktiyiCoz('{"baska":1}'), null);
  assert.deepEqual(
    ciktiyiCoz('{"bulgular":[{"tur":"x","satir":-3,"sutun":1.5,"dosya":7,"mesaj":"m"},{"mesaj":3},null]}'),
    [{ tur: 'hata', satir: null, sutun: null, dosya: null, mesaj: 'm' }]
  );
});

test('sütun UTF-16 konumuna çevrilir', () => {
  assert.equal(utf16Konum('yazdir(ğ)', 8), 7);
  assert.equal(utf16Konum('x = "😀" + y', 11), 11); // emoji iki birim
  assert.equal(utf16Konum('ab', 99), 2);
});

test('aralık: sütunda sözcük, sütunsuz satırın girintisiz tamamı', () => {
  const satirlar = ['eğer x {', '    yazdır(değer)  ', '}'];
  const oku = (i) => satirlar[i];
  assert.deepEqual(aralik({ satir: 2, sutun: 12, dosya: null }, oku), { satir: 1, bas: 11, son: 16 });
  assert.deepEqual(aralik({ satir: 2, sutun: null, dosya: null }, oku), { satir: 1, bas: 4, son: 17 });
  assert.deepEqual(aralik({ satir: 1, sutun: 8, dosya: null }, oku), { satir: 0, bas: 7, son: 8 });
  // Başka dosyadaki ya da satırsız bulgu ilk satırda; olmayan satır taşmaz
  assert.deepEqual(aralik({ satir: 3, sutun: 2, dosya: 'a.turk' }, oku), { satir: 0, bas: 0, son: 8 });
  assert.deepEqual(aralik({ satir: null, sutun: null, dosya: null }, oku), { satir: 0, bas: 0, son: 8 });
  assert.deepEqual(aralik({ satir: 40, sutun: null, dosya: null }, oku), { satir: 0, bas: 0, son: 0 });
});

test('başka dosyadaki bulgunun mesajında dosya ve satır yazar', () => {
  assert.equal(mesaj({ dosya: null, satir: 1, mesaj: 'm' }), 'm');
  assert.equal(mesaj({ dosya: 'ayarlar.turk', satir: 4, mesaj: 'm' }), '[ayarlar.turk, satır 4] m');
});

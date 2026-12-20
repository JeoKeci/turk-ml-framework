'use strict';
// Eklentinin VS Code ile bağlantısı, sahte bir `vscode` modülü ve sahte bir `turk`
// programıyla denenir: tetikleyiciler, Workspace Trust, tanıların içeriği.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const Module = require('module');

function sahteVscode({ guvenilir = true, ayarlar = {} } = {}) {
  // `ayarlar` sonradan değiştirilebilir (ayar değişikliği denemesi için)
  const dinleyiciler = {};
  const kayit = (ad) => (f) => {
    dinleyiciler[ad] = f;
    return { dispose() {} };
  };
  const tanilar = new Map();
  const uyarilar = [];
  return {
    dinleyiciler,
    tanilar,
    uyarilar,
    modul: {
      Range: class {
        constructor(a, b, c, d) {
          Object.assign(this, { satir: a, bas: b, sonSatir: c, son: d });
        }
      },
      Diagnostic: class {
        constructor(aralik, mesaj, onem) {
          Object.assign(this, { aralik, mesaj, onem });
        }
      },
      DiagnosticSeverity: { Error: 0, Warning: 1 },
      languages: {
        createDiagnosticCollection: () => ({
          set: (uri, t) => tanilar.set(uri.fsPath, t),
          delete: (uri) => tanilar.delete(uri.fsPath),
          dispose() {},
        }),
      },
      window: { showWarningMessage: (m) => uyarilar.push(m) },
      workspace: {
        isTrusted: guvenilir,
        textDocuments: [],
        getConfiguration: () => ({ get: (a, v) => (a in ayarlar ? ayarlar[a] : v) }),
        onDidOpenTextDocument: kayit('ac'),
        onDidSaveTextDocument: kayit('kaydet'),
        onDidCloseTextDocument: kayit('kapat'),
        onDidGrantWorkspaceTrust: kayit('guven'),
        onDidChangeConfiguration: kayit('ayar'),
      },
    },
  };
}

function eklentiyiYukle(sahte) {
  const eski = Module._load;
  Module._load = function (istek, ...geri) {
    if (istek === 'vscode') return sahte.modul;
    return eski.call(this, istek, ...geri);
  };
  try {
    delete require.cache[require.resolve('../extension')];
    const eklenti = require('../extension');
    eklenti.activate({ subscriptions: [] });
  } finally {
    Module._load = eski;
  }
}

function belge(dosya, satirlar) {
  return {
    languageId: 'turk',
    uri: { scheme: 'file', fsPath: dosya, toString: () => 'file://' + dosya },
    lineCount: satirlar.length,
    lineAt: (i) => ({ text: satirlar[i] }),
  };
}

/** Argümanlarını bir dosyaya yazan ve verilen JSON'u basan sahte turk programı. */
function sahteTurk(dizin, cikti, gecikmeMs = 0) {
  const yol = path.join(dizin, 'turk-sahte');
  fs.writeFileSync(
    yol,
    `#!${process.execPath}\n` +
      `require('fs').writeFileSync(${JSON.stringify(path.join(dizin, 'args.json'))}, JSON.stringify(process.argv.slice(2)));\n` +
      `console.log('denetim sırasında başka bir satır');\n` +
      `const t = Date.now(); while (Date.now() - t < ${gecikmeMs}) {}\n` +
      `console.log(${JSON.stringify(cikti)});\n` +
      `process.exit(1);\n`
  );
  fs.chmodSync(yol, 0o755);
  return yol;
}

const bekle = async (kosul) => {
  for (let i = 0; i < 200 && !kosul(); i++) await new Promise((r) => setTimeout(r, 10));
};

test('kaydedince denetler, bulguları tanıya çevirir', { skip: process.platform === 'win32' }, async () => {
  const dizin = fs.mkdtempSync(path.join(os.tmpdir(), 'turk-eklenti-'));
  const program = sahteTurk(
    dizin,
    '{"bulgular":[{"tur":"hata","satir":2,"sutun":5,"dosya":null,"mesaj":"Tanımsız değişken \'y\'"},' +
      '{"tur":"uyari","satir":1,"sutun":null,"dosya":null,"mesaj":"u"}]}'
  );
  const sahte = sahteVscode({ ayarlar: { yol: program } });
  eklentiyiYukle(sahte);
  const dosya = path.join(dizin, 'a b; $(x).turk');
  sahte.dinleyiciler.kaydet(belge(dosya, ['x = 1', 'yaz(y)']));
  await bekle(() => sahte.tanilar.has(dosya));

  // Dosya yolu kabuksuz, tek argüman olarak gider
  assert.deepEqual(JSON.parse(fs.readFileSync(path.join(dizin, 'args.json'), 'utf8')), [
    'denetle',
    '--json',
    dosya,
  ]);
  const [hata, uyari] = sahte.tanilar.get(dosya);
  assert.equal(hata.mesaj, "Tanımsız değişken 'y'");
  assert.equal(hata.onem, 0);
  assert.deepEqual([hata.aralik.satir, hata.aralik.bas, hata.aralik.son], [1, 4, 5]);
  assert.equal(hata.source, 'turk denetle');
  assert.equal(uyari.onem, 1);
  assert.deepEqual([uyari.aralik.satir, uyari.aralik.bas, uyari.aralik.son], [0, 0, 5]);

  // Kapatınca tanılar silinir
  sahte.dinleyiciler.kapat(belge(dosya, []));
  assert.equal(sahte.tanilar.has(dosya), false);
});

test('güvenilmeyen çalışma alanında turk çalıştırılmaz', async () => {
  const dizin = fs.mkdtempSync(path.join(os.tmpdir(), 'turk-eklenti-'));
  const program = sahteTurk(dizin, '{"bulgular":[]}');
  const sahte = sahteVscode({ guvenilir: false, ayarlar: { yol: program } });
  eklentiyiYukle(sahte);
  sahte.dinleyiciler.kaydet(belge(path.join(dizin, 'a.turk'), ['x = 1']));
  await new Promise((r) => setTimeout(r, 300));
  assert.equal(fs.existsSync(path.join(dizin, 'args.json')), false);
  assert.equal(sahte.tanilar.size, 0);
});

test('turk ya da başka dil dosyası: denetim yok', async () => {
  const sahte = sahteVscode({ ayarlar: { yol: '/olmayan/turk' } });
  eklentiyiYukle(sahte);
  const b = belge('/tmp/a.py', ['x']);
  b.languageId = 'python';
  sahte.dinleyiciler.kaydet(b);
  const kapali = sahteVscode({ ayarlar: { yol: '/olmayan/turk', 'denetim.etkin': false } });
  eklentiyiYukle(kapali);
  kapali.dinleyiciler.kaydet(belge('/tmp/a.turk', ['x']));
  await new Promise((r) => setTimeout(r, 200));
  assert.deepEqual(sahte.uyarilar, []);
  assert.deepEqual(kapali.uyarilar, []);
});

test('program bulunamazsa bir kez uyarır', async () => {
  const sahte = sahteVscode({ ayarlar: { yol: '/olmayan/dizin/turk' } });
  eklentiyiYukle(sahte);
  sahte.dinleyiciler.kaydet(belge('/tmp/a.turk', ['x']));
  sahte.dinleyiciler.kaydet(belge('/tmp/b.turk', ['x']));
  await bekle(() => sahte.uyarilar.length > 0);
  await new Promise((r) => setTimeout(r, 200));
  assert.equal(sahte.uyarilar.length, 1);
  assert.match(sahte.uyarilar[0], /turk\.yol/);
});

// Gerçek turk ile uçtan uca: TURK_BIN=target/debug/turk node --test
test('gerçek turk denetle --json ile', { skip: !process.env.TURK_BIN }, async () => {
  const dizin = fs.mkdtempSync(path.join(os.tmpdir(), 'turk-eklenti-'));
  const dosya = path.join(dizin, 'a.turk');
  const satirlar = ['islev f(a, b) {', '    dondur a', '}', 'yazdir(f(1, 2), tanimsiz)'];
  fs.writeFileSync(dosya, satirlar.join('\n') + '\n');
  const sahte = sahteVscode({ ayarlar: { yol: path.resolve(process.env.TURK_BIN) } });
  eklentiyiYukle(sahte);
  sahte.dinleyiciler.ac(belge(dosya, satirlar));
  await bekle(() => sahte.tanilar.has(dosya));
  const t = sahte.tanilar.get(dosya);
  assert.deepEqual(
    t.map((d) => [d.onem, d.aralik.satir]),
    [
      [1, 0],
      [0, 3],
    ]
  );
  assert.match(t[0].mesaj, /'b' parametresi/);
  assert.match(t[1].mesaj, /Tanımsız değişken 'tanimsiz'/);
});

test('denetim kapatılınca süren denetimin sonucu yazılmaz', { skip: process.platform === 'win32' }, async () => {
  const dizin = fs.mkdtempSync(path.join(os.tmpdir(), 'turk-eklenti-'));
  const program = sahteTurk(
    dizin,
    '{"bulgular":[{"tur":"hata","satir":1,"sutun":null,"dosya":null,"mesaj":"h"}]}',
    400
  );
  const ayarlar = { yol: program };
  const sahte = sahteVscode({ ayarlar });
  eklentiyiYukle(sahte);
  const dosya = path.join(dizin, 'a.turk');
  const b = belge(dosya, ['x']);
  sahte.modul.workspace.textDocuments.push(b);
  sahte.dinleyiciler.kaydet(b);
  await bekle(() => fs.existsSync(path.join(dizin, 'args.json')));
  // Denetim sürerken ayar kapatılır
  ayarlar['denetim.etkin'] = false;
  sahte.dinleyiciler.ayar({ affectsConfiguration: () => true });
  await new Promise((r) => setTimeout(r, 800));
  assert.equal(sahte.tanilar.has(dosya), false);
});

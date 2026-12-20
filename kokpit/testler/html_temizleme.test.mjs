// Kokpit'teki htmlToPlainText yardımcısının testleri.
// Çalıştırma: node --test kokpit/testler/*.test.mjs
//
// İşlev kokpit/index.html içinden okunur; böylece test, sayfadaki
// gerçek kodu sınar, bir kopyasını değil.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const sayfa = readFileSync(fileURLToPath(new URL("../index.html", import.meta.url)), "utf8");

function islevKaynagi(ad) {
  const bas = sayfa.indexOf(`function ${ad}(`);
  assert.ok(bas >= 0, `${ad} index.html içinde bulunamadı`);
  // Süslü parantezleri sayarak işlevin sonunu bul.
  let derinlik = 0;
  for (let i = sayfa.indexOf("{", bas); i < sayfa.length; i++) {
    if (sayfa[i] === "{") derinlik++;
    else if (sayfa[i] === "}" && --derinlik === 0) return sayfa.slice(bas, i + 1);
  }
  throw new Error(`${ad} işlevinin sonu bulunamadı`);
}

const htmlToPlainText = new Function(`${islevKaynagi("htmlToPlainText")}; return htmlToPlainText;`)();

test("Wikipedia arama özetindeki vurgu etiketleri silinir", () => {
  assert.equal(
    htmlToPlainText('<span class="searchmatch">Yapay</span> sinir ağı'),
    "Yapay sinir ağı",
  );
});

test("iç içe etiket tek geçişten sonra yeniden oluşmaz", () => {
  // Eski tek geçişli /<[^>]+>/ silme bunu "<script>alert(1)" yapıyordu.
  assert.equal(htmlToPlainText("<scr<script>ipt>alert(1)"), "alert(1)");
  assert.equal(htmlToPlainText("<<b>img src=x onerror=alert(1)>"), "");
  assert.equal(htmlToPlainText("<<<i>>b>>metin"), "metin");
});

test("eşi olmayan < ve > çıktıda kalmaz", () => {
  for (const girdi of [
    "a < b",
    "x > y",
    "<img src=x onerror=alert(1)",
    "<<<<",
    "<scr<script>ipt",
    "sonda <",
    "<\n<b>\n>",
  ]) {
    const cikti = htmlToPlainText(girdi);
    assert.ok(!/[<>]/.test(cikti), `${JSON.stringify(girdi)} → ${JSON.stringify(cikti)}`);
  }
});

test("rastgele girdilerde çıktı hiçbir zaman < ya da > içermez", () => {
  const harfler = ["<", ">", "a", "s", "/", " ", "=", '"', "\n"];
  let tohum = 12345;
  const rastgele = () => (tohum = (tohum * 1103515245 + 12345) % 2147483648) / 2147483648;
  for (let n = 0; n < 5000; n++) {
    let s = "";
    const uzunluk = 1 + Math.floor(rastgele() * 24);
    for (let i = 0; i < uzunluk; i++) s += harfler[Math.floor(rastgele() * harfler.length)];
    assert.ok(!/[<>]/.test(htmlToPlainText(s)), JSON.stringify(s));
  }
});

test("boş ve metin olmayan girdiler", () => {
  assert.equal(htmlToPlainText(undefined), "");
  assert.equal(htmlToPlainText(null), "");
  assert.equal(htmlToPlainText(""), "");
  assert.equal(htmlToPlainText(42), "42");
});

test("etiketsiz Türkçe metin olduğu gibi kalır", () => {
  const metin = "Çağrışımlı öğrenme, ışık & gölge: %95 \"doğruluk\"";
  assert.equal(htmlToPlainText(metin), metin);
});

test("index.html'de tek geçişli etiket silme kalmadı", () => {
  assert.ok(
    !sayfa.includes(".replace(/<[^>]+>/g"),
    "tek geçişli /<[^>]+>/g silme yerine htmlToPlainText kullanın",
  );
});

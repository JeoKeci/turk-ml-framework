// Kokpit'in ad ve birim ayrıştırıcılarının testleri.
// Çalıştırma: node --test kokpit/testler/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { ARTICLES, lookupArticle } from "../alper_beyin.js";

const sayfa = readFileSync(fileURLToPath(new URL("../index.html", import.meta.url)), "utf8");
/** `bas` metninden, ondan sonraki ilk `son` metnine kadar sayfadaki gerçek kod. */
function kesit(bas, son) {
  const i = sayfa.indexOf(bas);
  const j = sayfa.indexOf(son, i);
  assert.ok(i >= 0 && j > i, `${bas} index.html içinde bulunamadı`);
  return sayfa.slice(i, j);
}
const { convertUnit, extractUserName } = new Function(`
  ${kesit("function normalizeTr(", "function stemTr(")}
  ${kesit("function requestedUnit(", "function looksLikeQuestionOrTopic(")}
  ${kesit("function extractUserName(", "function extractRole(")}
  return { convertUnit, extractUserName };
`)();

test("«benim adım ne» ad olarak kaydedilmez", () => {
  for (const soru of ["benim adım ne", "Benim adım ne?", "adım neydi", "ben geldim", "ben bir öğrenciyim"]) {
    assert.equal(extractUserName(soru), null, soru);
  }
});

test("ad söylenince alınır", () => {
  assert.equal(extractUserName("benim adım Ayşe"), "Ayşe");
  assert.equal(extractUserName("ismim deniz"), "deniz");
  assert.equal(extractUserName("ben Çağrı"), "Çağrı");
});

test("birim dönüşümü istenen hedefi verir", () => {
  const vakalar = [
    ["5 km kaç metre", 5000, "m"],
    ["5 km kaç m", 5000, "m"],
    ["1500 m kaç km", 1.5, "km"],
    ["100 km kaç mil", 62.1371, "mil"],
    ["16 gb kaç mb", 16384, "MB"],
    ["2 inç kaç cm", 5.08, "cm"],
    ["36.5 derece kaç fahrenheit", 97.7, "°F"],
  ];
  for (const [metin, deger, birim] of vakalar) {
    const r = convertUnit(metin);
    assert.ok(r, metin);
    assert.equal(r.to, birim, metin);
    assert.ok(Math.abs(r.output - deger) < 1e-3, `${metin} → ${r.output}`);
  }
});

test("bilinmeyen hedefe başka birimle yanıt verilmez", () => {
  // Eskiden «5 gb kaç tb» 5120 MB diyordu
  assert.equal(convertUnit("5 gb kaç tb"), null);
  assert.equal(convertUnit("10 kg kaç metre"), null);
});

const { aracaUygun } = new Function(`
  ${kesit("function normalizeTr(", "function stemTr(")}
  ${kesit("function aracaUygun(", "/** Beynin tanımadığı cümle")}
  return { aracaUygun: (niyet, metin) => aracaUygun(niyet, normalizeTr(metin)) };
`)();

// Gerçek bilgi bankası ve sayfadaki gerçek benzerlik koduyla
const banka = JSON.parse(readFileSync(fileURLToPath(new URL("../bilgi_bankasi.json", import.meta.url)), "utf8"));
const { searchKnowledgeBank, sanitizeWebQuery } = new Function("kbArticles", `
  ${kesit("const STOP = new Set(", "function oneHot(")}
  ${kesit("function cosineSim(", "async function loadKnowledgeBank(")}
  ${kesit("function escapeRegExp(", "function extractResearchQuery(")}
  const kbReady = true, kbVocab = buildVocabulary(kbArticles.map(kbDocText));
  const kbVectors = kbArticles.map((a) => vectorize(kbDocText(a), kbVocab).vector);
  ${kesit("/** \`terim\` metinde ayrı", "function formatKbArticle(")}
  return { searchKnowledgeBank, sanitizeWebQuery };
`)(banka.articles);

test("cümlede karşılığı olmayan araç niyeti kabul edilmez", () => {
  for (const niyet of ["not_al", "sayac_baslat", "birim_cevir", "saat_tarih", "hesaplama", "sistem_durumu"]) {
    assert.equal(aracaUygun(niyet, "bana bir şiir yaz"), false, niyet);
  }
  assert.equal(aracaUygun("saat_tarih", "bugün günlerden ne acaba"), true);
  assert.equal(aracaUygun("hesaplama", "12 ile 7'yi çarp"), true);
  assert.equal(aracaUygun("model_egit_xor", "xor modelini eğit"), true);
});

test("her kart kendi başlığıyla bulunur", () => {
  for (const { title } of banka.articles) {
    assert.equal(searchKnowledgeBank(title)?.article.title, title);
  }
});

test("ilgisiz soruya kart gösterilmez", () => {
  for (const soru of ["türkiyenin başkenti neresi", "bugün çok mutsuzum", "en iyi pizza nerede yenir",
    "istanbul hakkında bilgi ver", "istanbul", "yemek tarifi ver"]) {
    assert.equal(searchKnowledgeBank(soru), null, soru);
  }
  assert.ok(searchKnowledgeBank("ner'i anlat"));
  assert.equal(sanitizeWebQuery("istanbul hakkında bilgi ver"), "istanbul");
});

test("yerleşik makale adı başka sözcüğün içinde aranmaz", () => {
  assert.equal(lookupArticle("gece nedir"), null);
  assert.equal(lookupArticle("relu'yu anlat")?.key, "relu");
  assert.equal(lookupArticle("öğrenme oranını açıkla")?.key, "learning_rate");
  for (const key of Object.keys(ARTICLES)) assert.ok(lookupArticle(key.replace(/_/g, " ")), key);
});

const { safeEvalArithmetic, parseCountdownSeconds } = new Function(`
  ${kesit("function normalizeTr(", "function stemTr(")}
  ${kesit("function parseCountdownSeconds(", "function formatCd(")}
  ${kesit("function safeEvalArithmetic(", "function extractUserName(")}
  return { safeEvalArithmetic, parseCountdownSeconds };
`)();

test("Türkçe yazılmış aritmetik", () => {
  const vakalar = [
    ["karekök 16", 4], ["hesapla karekök 36", 6], ["karekök(9)+1", 4], ["12 çarpı 7", 84],
    ["50 eksi 8", 42], ["100 bölü 4", 25], ["5 artı 5", 10], ["çarp 12 12", 144], ["böl 81 9", 9],
    ["2 üzeri 8", 256], ["200'ün yüzde 15'i", 30], ["yüzde 20 si 50 nin kaç eder", 10],
    ["hesapla 7+8*2", 23], ["(3+5)/2", 4], ["-3 * -2", 6], ["3,5*2", 7], ["0.1+0.2", 0.3], ["2^3^2", 512],
    ["relu(-3)", 0], ["sigmoid(0)", 0.5], ["10-4-3", 3], ["kaç eder 9+10", 19],
  ];
  for (const [metin, deger] of vakalar) assert.equal(safeEvalArithmetic(metin)?.value, deger, metin);
});

test("hesap olmayan cümle hesap sanılmaz", () => {
  for (const metin of ["100 dolar kaç eder", "5 GB kaç eder", "3 elma 5 armut", "tahmin et 1 0", "1 1", "8/0",
    "hesapla", "3 +", "constructor(1)", "alert(1)+1", "saat 5"]) {
    assert.equal(safeEvalArithmetic(metin), null, metin);
  }
});

test("sayaç süresi", () => {
  const vakalar = [
    ["bir saatlik sayaç başlat", 3600], ["yarım saat sayaç", 1800], ["bir buçuk saat sayaç", 5400],
    ["1 saat 30 dakika sayaç", 5400], ["yirmi beş dakika timer", 1500], ["10 saniye sayaç başlat", 10],
    ["geri sayım başlat 10s", 10], ["timer başlat 1m", 60], ["30 sn geri say", 30], ["sayaç 45", 45],
    ["pomodoro", 1500], ["2,5 dakika sayaç", 150], ["sayaç başlat", null],
  ];
  for (const [metin, sn] of vakalar) assert.equal(parseCountdownSeconds(metin), sn, metin);
});

test("sıcaklıkta yön ve eksi işareti", () => {
  const vakalar = [
    ["72 fahrenheit kaç derece", 22.2222, "°C"], ["72 f kaç c", 22.2222, "°C"],
    ["-5 derece kaç fahrenheit", 23, "°F"], ["eksi 5 derece kaç fahrenheit", 23, "°F"],
    ["-40 fahrenheit kaç santigrat", -40, "°C"], ["25 santigrat derece kaç fahrenheit", 77, "°F"],
    ["36 santigrat kaç derece fahrenheit", 96.8, "°F"], ["72 derece fahrenheit kaç santigrat", 22.2222, "°C"],
    ["36,5°C kaç °F", 97.7, "°F"],
  ];
  for (const [metin, deger, birim] of vakalar) {
    const r = convertUnit(metin);
    assert.equal(r?.to, birim, metin);
    assert.ok(Math.abs(r.output - deger) < 1e-3, `${metin} → ${r.output}`);
  }
  assert.equal(convertUnit("5 cm"), null);
  assert.equal(convertUnit("5 derece kaç metre"), null);
});

test("tanınmayan cümle kendiliğinden web'e gönderilmez", () => {
  const komut = kesit("async function handleCommand(", "HINTS.forEach(");
  assert.ok(!/intent: "web_arastirma" \};\s*\n\s*webFallback|shouldWebFallback/.test(sayfa));
  assert.equal(komut.match(/intent: "web_arastirma"/g).length, 1, "yalnız «araştır»/GitHub isteği web'e gider");
});

test("«kaç eder» hedef birim sayılmaz", () => {
  for (const soru of ["5 GB kaç eder", "5 gb kaç olur?", "5 gb kaç yapar"]) {
    assert.equal(convertUnit(soru)?.output, 5120, soru);
  }
  assert.equal(convertUnit("5 gb kaç tb"), null);
});

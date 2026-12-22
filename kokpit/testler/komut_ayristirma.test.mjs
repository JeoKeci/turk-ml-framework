// Kokpit'in ad ve birim ayrıştırıcılarının testleri.
// Çalıştırma: node --test kokpit/testler/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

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

const { aracaUygun, searchKnowledgeBank } = new Function(`
  ${kesit("function normalizeTr(", "function stemTr(")}
  ${kesit("function aracaUygun(", "function shouldWebFallback(")}
  const kbReady = true, kbVocab = null, kbVectors = [0.2, 0.9];
  const kbArticles = [{ title: "Kuantum Bilgisayar" }, { title: "Dolanıklık" }];
  const vectorize = () => ({ vector: null });
  const cosineSim = (_, puan) => puan;
  ${kesit("function searchKnowledgeBank(", "function formatKbArticle(")}
  return {
    aracaUygun: (niyet, metin) => aracaUygun(niyet, normalizeTr(metin)),
    searchKnowledgeBank,
  };
`)();

test("cümlede karşılığı olmayan araç niyeti kabul edilmez", () => {
  for (const niyet of ["not_al", "sayac_baslat", "birim_cevir", "saat_tarih", "hesaplama", "sistem_durumu"]) {
    assert.equal(aracaUygun(niyet, "bana bir şiir yaz"), false, niyet);
  }
  assert.equal(aracaUygun("saat_tarih", "bugün günlerden ne acaba"), true);
  assert.equal(aracaUygun("hesaplama", "12 ile 7'yi çarp"), true);
  assert.equal(aracaUygun("model_egit_xor", "xor modelini eğit"), true);
});

test("başlığı birebir sorulan kart daha yüksek puanlı komşusuna yenilmez", () => {
  assert.equal(searchKnowledgeBank("kuantum bilgisayar").article.title, "Kuantum Bilgisayar");
  assert.equal(searchKnowledgeBank("parçacıklar").article.title, "Dolanıklık");
});

test("«kaç eder» hedef birim sayılmaz", () => {
  for (const soru of ["5 GB kaç eder", "5 gb kaç olur?", "5 gb kaç yapar"]) {
    assert.equal(convertUnit(soru)?.output, 5120, soru);
  }
  assert.equal(convertUnit("5 gb kaç tb"), null);
});

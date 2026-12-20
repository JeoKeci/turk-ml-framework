'use strict';
// TÜRK dili eklentisi: `.turk` dosyası açılınca ve kaydedilince `turk denetle --json`
// çalıştırılır; hatalar ve uyarılar Sorunlar paneline ve satırların altına yazılır.
//
// Güvenlik: `turk denetle` betiğin model komutlarını eğitimsiz işletir ve `turk.yol`
// bir program yoludur; bu yüzden denetim yalnızca güvenilen çalışma alanında çalışır
// (Workspace Trust). Program kabuk olmadan `execFile` ile, dosya yolu tek argüman
// olarak verilir.

const vscode = require('vscode');
const { execFile } = require('child_process');
const path = require('path');
const { ciktiyiCoz, aralik, mesaj } = require('./denetim');

/** Bir denetimin en uzun süresi; aşılırsa süreç durdurulur. */
const ZAMAN_ASIMI_MS = 30000;

function activate(context) {
  const tanilar = vscode.languages.createDiagnosticCollection('turk');
  /** Belge başına süren denetim süreci (yenisi başlarken eskisi durdurulur). */
  const surenler = new Map();
  let programUyarisiGosterildi = false;

  function denetle(belge) {
    if (belge.languageId !== 'turk' || belge.uri.scheme !== 'file') return;
    const ayar = vscode.workspace.getConfiguration('turk', belge.uri);
    const anahtar = belge.uri.toString();
    // Süren denetim durdurulur ve geçersizleşir: sonucu artık tanı yazamaz
    const onceki = surenler.get(anahtar);
    if (onceki) onceki.kill();
    surenler.delete(anahtar);
    if (!vscode.workspace.isTrusted || !ayar.get('denetim.etkin', true)) {
      tanilar.delete(belge.uri);
      return;
    }

    const dosya = belge.uri.fsPath;
    const program = ayar.get('yol', 'turk') || 'turk';
    const surec = execFile(
      program,
      ['denetle', '--json', dosya],
      {
        cwd: path.dirname(dosya),
        timeout: ZAMAN_ASIMI_MS,
        maxBuffer: 8 * 1024 * 1024,
        windowsHide: true,
      },
      (hata, stdout) => {
        if (surenler.get(anahtar) !== surec) return; // daha yeni bir denetim başladı
        surenler.delete(anahtar);
        if (hata && hata.code === 'ENOENT') {
          tanilar.delete(belge.uri);
          if (!programUyarisiGosterildi) {
            programUyarisiGosterildi = true;
            vscode.window.showWarningMessage(
              `TÜRK: '${program}' bulunamadı. turk'ü kurun ya da "turk.yol" ayarına tam yolunu yazın.`
            );
          }
          return;
        }
        const bulgular = ciktiyiCoz(stdout);
        if (bulgular === null) {
          // Süre aşımı, eski bir turk sürümü ya da beklenmeyen çıktı: eski tanıları bırakma
          tanilar.delete(belge.uri);
          return;
        }
        tanilar.set(
          belge.uri,
          bulgular.map((b) => {
            const a = aralik(b, (i) => (i < belge.lineCount ? belge.lineAt(i).text : undefined));
            const t = new vscode.Diagnostic(
              new vscode.Range(a.satir, a.bas, a.satir, a.son),
              mesaj(b),
              b.tur === 'uyari'
                ? vscode.DiagnosticSeverity.Warning
                : vscode.DiagnosticSeverity.Error
            );
            t.source = 'turk denetle';
            return t;
          })
        );
      }
    );
    surenler.set(anahtar, surec);
  }

  context.subscriptions.push(
    tanilar,
    vscode.workspace.onDidOpenTextDocument(denetle),
    vscode.workspace.onDidSaveTextDocument(denetle),
    vscode.workspace.onDidCloseTextDocument((belge) => {
      const surec = surenler.get(belge.uri.toString());
      if (surec) surec.kill();
      surenler.delete(belge.uri.toString());
      tanilar.delete(belge.uri);
    }),
    vscode.workspace.onDidGrantWorkspaceTrust(() => vscode.workspace.textDocuments.forEach(denetle)),
    vscode.workspace.onDidChangeConfiguration((d) => {
      if (d.affectsConfiguration('turk')) vscode.workspace.textDocuments.forEach(denetle);
    }),
    { dispose: () => surenler.forEach((s) => s.kill()) }
  );
  vscode.workspace.textDocuments.forEach(denetle);
}

function deactivate() {}

module.exports = { activate, deactivate };

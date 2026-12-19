/**
 * Mark 2.0 — Files & Documents + AI Models Screens
 */
(() => {
  'use strict';

  const { get, post, esc, toast, formatBytes } = window.MarkAPI;
  const { icon, hydrateIcons } = window.MarkIcons;

  let activeFolder = 'all';
  let fileSearchQ = '';

  async function renderFiles() {
    const root = document.getElementById('view-files');
    if (!root) return;
    root.innerHTML = `<div class="card muted">Scanning Files &amp; Documents…</div>`;

    try {
      const data = await get(`/api/files/list?folder=${encodeURIComponent(activeFolder)}&q=${encodeURIComponent(fileSearchQ)}`);
      const files = data.files || [];
      const reports = data.reports || [];
      const genPdfs = data.generated_pdfs || [];

      const displayList = activeFolder === 'reports'
        ? reports
        : (activeFolder === 'generated' ? genPdfs : files);

      root.innerHTML = `
        <div class="stack">
          <div class="card">
            <div class="row-wrap" style="justify-content:space-between;margin-bottom:12px">
              <div class="row-wrap">
                <input type="search" id="fileSearchInp" class="input" placeholder="Search files by name…" value="${esc(fileSearchQ)}">
                <button type="button" class="btn btn-sm" id="fileSearchGoBtn">${icon('search', 14)} Search</button>
              </div>
              <div class="row-wrap">
                <input type="file" id="filesUploadInp" hidden>
                <button type="button" class="btn btn-sm" id="filesUploadBtn">${icon('plus', 14)} Upload to Chat</button>
                <button type="button" class="btn btn-sm btn-secondary" id="filesOrgDownloadsBtn">Organize Downloads</button>
                <button type="button" class="btn btn-sm" id="filesDupScanBtn">Find Duplicates</button>
                <button type="button" class="btn btn-sm btn-primary" id="filesGenPdfBtn">${icon('file-text', 14)} Generate PDF</button>
                <button type="button" class="btn btn-sm" id="filesGenDocxBtn">DOCX</button>
                <button type="button" class="btn btn-sm" id="filesGenXlsxBtn">Excel</button>
              </div>
            </div>

            <div class="tabs-bar" style="margin-bottom:0;border-bottom:0;padding-bottom:0">
              ${[
                ['all', 'Recent Files'],
                ['downloads', 'Downloads'],
                ['documents', 'Documents'],
                ['reports', 'Reports (PDF/DOCX/XLSX)'],
                ['generated', 'Generated PDFs'],
              ].map(([k, lbl]) => `
                <button type="button" class="tab-pill ${activeFolder === k ? 'active' : ''}" data-ffolder="${k}">${lbl}</button>
              `).join('')}
            </div>
          </div>

          <div class="grid-2">
            <div class="card" style="padding:0;overflow:auto;max-height:540px">
              <table class="data-table">
                <thead>
                  <tr><th>Name</th><th>Size</th><th>Modified</th><th>Actions</th></tr>
                </thead>
                <tbody>
                  ${activeFolder === 'generated'
                    ? (genPdfs.map(a => `
                      <tr>
                        <td><strong>${esc(a.display_name || a.artifact_id)}</strong><div class="muted" style="font-size:11px">${esc(a.status)}</div></td>
                        <td style="font:400 12px var(--mono)">${formatBytes(a.size_bytes)}</td>
                        <td style="font:400 12px var(--mono)">${esc(a.created_at || '')}</td>
                        <td>
                          <a class="btn btn-sm btn-secondary" href="/api/artifacts/${encodeURIComponent(a.artifact_id)}?download=1">${icon('download', 13)}</a>
                        </td>
                      </tr>
                    `).join('') || '<tr><td colspan="4" class="muted">No generated PDF artifacts yet.</td></tr>')
                    : (displayList.map(f => `
                      <tr>
                        <td>
                          <strong>${esc(f.name)}</strong>
                          <div class="muted" style="font:400 11px var(--mono);word-break:break-all">${esc(f.path)}</div>
                        </td>
                        <td style="font:400 12px var(--mono)">${formatBytes(f.size_bytes)}</td>
                        <td style="font:400 12px var(--mono)">${esc(f.modified || '')}</td>
                        <td>
                          <div class="row-wrap" style="gap:6px">
                            <button type="button" class="btn btn-sm" data-fpreview="${esc(f.path)}">Preview</button>
                            <a class="btn btn-sm btn-secondary" href="/api/files/download?path=${encodeURIComponent(f.path)}">${icon('download', 13)}</a>
                          </div>
                        </td>
                      </tr>
                    `).join('') || '<tr><td colspan="4" class="muted">No files found in this view.</td></tr>')
                  }
                </tbody>
              </table>
            </div>

            <div class="card">
              <div class="card-head"><h3>File Preview &amp; Metadata</h3></div>
              <div id="filePreviewArea" class="preview-box">Select any file and click Preview to inspect its contents and metadata.</div>
            </div>
          </div>
        </div>
      `;

      hydrateIcons(root);

      root.querySelectorAll('[data-ffolder]').forEach(b => b.addEventListener('click', () => {
        activeFolder = b.dataset.ffolder;
        renderFiles();
      }));
      document.getElementById('fileSearchGoBtn')?.addEventListener('click', () => {
        fileSearchQ = document.getElementById('fileSearchInp').value.trim();
        renderFiles();
      });
      document.getElementById('fileSearchInp')?.addEventListener('keydown', e => {
        if (e.key === 'Enter') {
          fileSearchQ = e.target.value.trim();
          renderFiles();
        }
      });

      document.getElementById('filesUploadBtn')?.addEventListener('click', () => document.getElementById('filesUploadInp')?.click());
      document.getElementById('filesUploadInp')?.addEventListener('change', async e => {
        const f = e.target.files?.[0];
        if (!f) return;
        const up = await window.MarkVoice.uploadFile(f);
        toast(`Uploaded ${up.filename || f.name} for AI Chat.`, 'success');
      });

      document.getElementById('filesOrgDownloadsBtn')?.addEventListener('click', async () => {
        const r = await post('/api/files/organize', { folder: 'downloads' });
        toast(r.summary || 'Organized Downloads.', 'success');
        renderFiles();
      });
      document.getElementById('filesDupScanBtn')?.addEventListener('click', async () => {
        const r = await post('/api/files/duplicates', { folder: 'downloads' });
        const box = document.getElementById('filePreviewArea');
        box.textContent = JSON.stringify(r, null, 2);
        toast(r.summary || 'Duplicate scan complete.', 'info');
      });

      async function genReport(fmt) {
        toast(`Generating ${fmt.toUpperCase()} report…`, 'info');
        const r = await post('/api/files/generate-report', { format: fmt });
        toast(r.summary || `${fmt.toUpperCase()} generated.`, 'success');
        activeFolder = 'reports';
        renderFiles();
      }
      document.getElementById('filesGenPdfBtn')?.addEventListener('click', () => genReport('pdf'));
      document.getElementById('filesGenDocxBtn')?.addEventListener('click', () => genReport('docx'));
      document.getElementById('filesGenXlsxBtn')?.addEventListener('click', () => genReport('xlsx'));

      root.querySelectorAll('[data-fpreview]').forEach(b => b.addEventListener('click', async () => {
        const box = document.getElementById('filePreviewArea');
        box.textContent = 'Reading file…';
        try {
          const r = await get(`/api/files/preview?path=${encodeURIComponent(b.dataset.fpreview)}`);
          box.textContent = `Metadata: ${JSON.stringify(r.meta, null, 2)}\n\n${r.content || '(Empty)'}`;
        } catch (err) {
          box.textContent = `Preview unavailable: ${err.message}`;
        }
      }));
    } catch (err) {
      root.innerHTML = `<div class="card">Failed loading files: ${esc(err.message)}</div>`;
    }
  }

  async function renderModels() {
    const root = document.getElementById('view-models');
    if (!root) return;
    root.innerHTML = `<div class="card muted">Probing AI Models &amp; Providers…</div>`;

    try {
      const [data, memDiag] = await Promise.all([
        get('/api/models/status'),
        get('/api/system/memory').catch(() => null),
      ]);
      const ol = data.ollama || {};
      const provs = data.providers || {};
      const g = memDiag?.gpu || {};
      const olMem = memDiag?.ollama || {};
      const ram = memDiag?.ram || {};

      root.innerHTML = `
        <div class="stack">
          <div class="card">
            <div class="card-head">
              <h3>Local Ollama Runtime</h3>
              <span class="badge ${ol.connected ? 'badge-green' : 'badge-red'}">${ol.connected ? 'CONNECTED' : 'OFFLINE'}</span>
            </div>
            <div class="row-wrap" style="justify-content:space-between">
              <div>
                <div>URL: <code>${esc(ol.url || '')}</code></div>
                <div class="muted" style="font-size:12.5px;margin-top:4px">Active Local Model: <strong>${esc(ol.active_model)}</strong> · Mode: <strong>${esc(ol.performance_mode)}</strong></div>
              </div>
              <div class="row-wrap">
                <select id="modLocalSel" class="select">
                  ${(ol.models || [ol.active_model]).map(m => `<option value="${esc(m)}" ${m === ol.active_model ? 'selected' : ''}>${esc(m)}</option>`).join('')}
                </select>
                <select id="modModeSel" class="select">
                  ${['FAST', 'BALANCED', 'QUALITY', 'EXPERIMENTAL'].map(md => `<option value="${md}" ${md === ol.performance_mode ? 'selected' : ''}>${md}</option>`).join('')}
                </select>
                <button type="button" class="btn btn-primary" id="modSaveLocalBtn">Apply</button>
                <button type="button" class="btn" id="modUnloadBtn">Unload Model</button>
                <button type="button" class="btn" data-test-prov="ollama">Test Ollama</button>
              </div>
            </div>
            ${memDiag ? `
              <div class="muted" style="font:400 12px var(--mono);margin-top:10px;padding-top:8px;border-top:1px solid var(--border)">
                Status: <strong>${esc(olMem.model_loading_status || 'unknown')}</strong> ·
                Ollama RAM: <strong>${esc(String(olMem.process_ram_mb || 0))} MB</strong> ·
                GPU VRAM: <strong>${g.vram_used_mb != null ? `${esc(String(g.vram_used_mb))}/${esc(String(g.vram_total_mb))} MB` : 'N/A'}</strong> ·
                System RAM Free: <strong>${esc(String(ram.available_mb || 0))} MB</strong> (${esc(String(ram.percent || 0))}% used)
              </div>
            ` : ''}
          </div>

          <div class="grid-3">
            ${Object.entries(provs).map(([key, p]) => `
              <div class="card">
                <div class="card-head">
                  <h3>${esc(key.toUpperCase())}</h3>
                  <span class="badge ${p.configured ? 'badge-blue' : 'badge-amber'}">${esc(p.status)}</span>
                </div>
                <div class="muted" style="font:400 12px var(--mono);margin-bottom:12px">Model: ${esc(p.model)}</div>
                <div class="muted" style="font-size:12px;margin-bottom:12px">
                  ${p.configured ? 'API key present in environment (.env). Click Test to verify live connectivity.' : 'API key not configured in .env. Never assumes consumer subscriptions grant API access.'}
                </div>
                <button type="button" class="btn btn-sm btn-secondary" data-test-prov="${esc(key)}">Test Connection</button>
              </div>
            `).join('')}
          </div>

          <div class="card" id="modTestResultCard" hidden>
            <div class="card-head"><h3>Live Verification Result</h3></div>
            <pre id="modTestResultBox" class="preview-box"></pre>
          </div>
        </div>
      `;

      document.getElementById('modSaveLocalBtn')?.addEventListener('click', async () => {
        const local_model = document.getElementById('modLocalSel').value;
        const performance_mode = document.getElementById('modModeSel').value;
        await post('/api/models/select', { local_model, performance_mode });
        toast(`Active model updated to ${local_model} (${performance_mode}).`, 'success');
        await window.MarkShell.refreshGlobalStatus();
        renderModels();
      });

      document.getElementById('modUnloadBtn')?.addEventListener('click', async () => {
        const res = await post('/api/system/memory/free', { aggressive: true, unload_ollama: true });
        toast(`Freed ${res.freed_ram_mb} MB RAM & unloaded idle models.`, 'success');
        renderModels();
      });

      root.querySelectorAll('[data-test-prov]').forEach(b => b.addEventListener('click', async () => {
        const prov = b.dataset.testProv;
        const card = document.getElementById('modTestResultCard');
        const box = document.getElementById('modTestResultBox');
        card.hidden = false;
        box.textContent = `Testing ${prov}…`;
        const res = await post('/api/models/test', { provider: prov });
        box.textContent = JSON.stringify(res, null, 2);
        toast(res.success ? `${prov} verified (${res.latency_sec}s)` : `${prov}: ${res.error}`, res.success ? 'success' : 'error');
      }));
    } catch (err) {
      root.innerHTML = `<div class="card">Failed loading models: ${esc(err.message)}</div>`;
    }
  }

  window.MarkShell.registerPage('files', renderFiles);
  window.MarkShell.registerPage('models', renderModels);
})();

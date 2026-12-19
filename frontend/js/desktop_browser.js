/**
 * Mark 2.0 — Desktop Control & Browser Operator Screens
 */
(() => {
  'use strict';

  const { get, post, esc, toast } = window.MarkAPI;
  const { icon, hydrateIcons } = window.MarkIcons;

  async function renderDesktop() {
    const root = document.getElementById('view-desktop');
    if (!root) return;
    root.innerHTML = `<div class="card muted">Checking Windows Desktop Agent…</div>`;

    try {
      const st = await get('/api/desktop/status');
      const shortcuts = st.shortcuts || [];
      const wins = st.open_windows || [];
      const hist = st.recent_history || [];

      root.innerHTML = `
        <div class="stack">
          <div class="card">
            <div class="row-wrap" style="justify-content:space-between">
              <div class="row-wrap">
                <span class="badge ${st.connected ? 'badge-green' : 'badge-red'}">${st.connected ? 'DESKTOP AGENT CONNECTED' : 'DESKTOP SESSION LOCKED / UNAVAILABLE'}</span>
                <span class="muted" style="font-size:12.5px">Active Window: <strong>${esc(st.foreground_window || 'None')}</strong></span>
              </div>
              <div class="row-wrap">
                <button type="button" class="btn btn-sm" id="dtShotBtn">${icon('camera', 14)} Capture Screenshot</button>
                <button type="button" class="btn btn-sm" id="dtRefreshBtn">${icon('refresh', 14)} Refresh</button>
                <button type="button" class="btn btn-sm btn-danger" id="dtStopBtn">${icon('square', 14)} Stop Automation</button>
              </div>
            </div>
            <div class="muted" style="font:400 11.5px var(--mono);margin-top:6px">${esc(st.session_message || '')}</div>
          </div>

          <div class="grid-2">
            <div class="card">
              <div class="card-head"><h3>Application Shortcuts</h3></div>
              <div class="quick-actions-grid" style="grid-template-columns:repeat(2,minmax(0,1fr))">
                ${shortcuts.map(s => `
                  <button type="button" class="quick-btn" data-launch-app="${esc(s.app_name)}" ${s.available ? '' : 'disabled'}>
                    <span class="q-ico">${icon('external-link', 16)}</span>
                    <div>
                      <div>${esc(s.label)}</div>
                      <small class="muted">${s.available ? 'Available' : 'Not Installed'}</small>
                    </div>
                  </button>
                `).join('')}
              </div>
            </div>

            <div class="card">
              <div class="card-head"><h3>Screenshot Preview</h3></div>
              ${st.latest_screenshot
                ? `<img id="dtScreenshotImg" class="screenshot-frame" src="${esc(st.latest_screenshot)}?t=${Date.now()}" alt="Desktop Screenshot">`
                : `<div class="empty-state">Click Capture Screenshot to verify current screen state.</div>`}
            </div>
          </div>

          <div class="grid-2">
            <div class="card">
              <div class="card-head"><h3>Open Windows (${wins.length})</h3></div>
              <div class="stack" style="max-height:300px;overflow:auto;gap:8px">
                ${wins.map(w => `
                  <div class="card card-elevated" style="padding:10px">
                    <div class="row-wrap" style="justify-content:space-between">
                      <div style="min-width:0;flex:1">
                        <strong style="display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(w.title)}</strong>
                        <small class="muted" style="font-family:var(--mono)">${esc(w.process_name)} (PID ${esc(w.pid)})</small>
                      </div>
                      <button type="button" class="btn btn-sm" data-focus-win="${esc(w.title)}">Focus</button>
                    </div>
                  </div>
                `).join('') || '<div class="empty-state">No visible windows detected.</div>'}
              </div>
            </div>

            <div class="card">
              <div class="card-head"><h3>Desktop Execution History</h3></div>
              <div class="stack" style="max-height:300px;overflow:auto;gap:8px">
                ${hist.map(h => `
                  <div class="card card-elevated" style="padding:10px">
                    <div class="row-wrap" style="justify-content:space-between">
                      <strong>${esc(h.tool_name)}</strong>
                      <span class="badge ${h.status === 'completed' ? 'badge-green' : 'badge-red'}">${esc(h.status)}</span>
                    </div>
                    <div class="muted" style="font-size:12px;margin-top:4px">${esc(h.result_summary || h.error || '')}</div>
                  </div>
                `).join('') || '<div class="empty-state">No desktop actions recorded yet.</div>'}
              </div>
            </div>
          </div>
        </div>
      `;

      hydrateIcons(root);

      document.getElementById('dtRefreshBtn')?.addEventListener('click', renderDesktop);
      document.getElementById('dtStopBtn')?.addEventListener('click', async () => {
        await post('/api/operator/emergency-stop', { reason: 'Stopped from Desktop Control' });
        await window.MarkShell.refreshGlobalStatus();
        toast('Desktop automation stopped.', 'error');
      });
      document.getElementById('dtShotBtn')?.addEventListener('click', async () => {
        toast('Capturing live desktop screenshot…', 'info');
        const res = await post('/api/desktop/screenshot', {});
        if (res.success) renderDesktop();
        else toast(res.error || 'Screenshot failed', 'error');
      });
      root.querySelectorAll('[data-launch-app]').forEach(b => b.addEventListener('click', async () => {
        const app = b.dataset.launchApp;
        toast(`Launching ${app}…`, 'info');
        try {
          const r = await post('/api/operator/run', { tool_name: 'desktop.open_app', args: { app_name: app } });
          toast(r.summary || `Launched ${app}`, r.success ? 'success' : 'error');
          renderDesktop();
        } catch (err) {
          toast(`Launch failed: ${err.message}`, 'error');
        }
      }));
      root.querySelectorAll('[data-focus-win]').forEach(b => b.addEventListener('click', async () => {
        try {
          const r = await post('/api/operator/run', { tool_name: 'desktop.focus_window', args: { title_query: b.dataset.focusWin } });
          toast(r.summary || 'Window focused', 'success');
          renderDesktop();
        } catch (err) {
          toast(err.message, 'error');
        }
      }));
    } catch (err) {
      root.innerHTML = `<div class="card">Failed loading desktop status: ${esc(err.message)}</div>`;
    }
  }

  async function renderBrowser() {
    const root = document.getElementById('view-browser');
    if (!root) return;
    root.innerHTML = `<div class="card muted">Inspecting Browser Operator…</div>`;

    try {
      const st = await get('/api/browser/status');
      const tabs = st.tabs || [];
      const hist = st.history || [];

      root.innerHTML = `
        <div class="stack">
          <div class="card">
            <div class="row-wrap" style="justify-content:space-between">
              <div class="row-wrap">
                <span class="badge ${st.connected ? 'badge-green' : (st.playwright_installed ? 'badge-blue' : 'badge-red')}">${esc(st.status_label)}</span>
                <span class="muted" style="font:400 12px var(--mono)">Current URL: ${esc(st.current_url || 'None')}</span>
              </div>
              <div class="row-wrap">
                <button type="button" class="btn btn-sm" id="brRefreshBtn">${icon('refresh', 14)} Refresh</button>
                ${st.connected ? `<button type="button" class="btn btn-sm btn-danger" id="brCloseBtn">${icon('square', 14)} Close Session</button>` : ''}
              </div>
            </div>
            <div class="muted" style="font:400 11.5px var(--mono);margin-top:6px">Persistent Profile: ${esc(st.profile_dir || '')}</div>
          </div>

          <div class="card">
            <div class="card-head"><h3>Navigate or Extract URL</h3></div>
            <form id="brNavForm" class="row-wrap">
              <input type="url" id="brUrlInp" class="input" style="flex:1;min-width:240px" placeholder="https://example.com" required>
              <label class="chk-row" style="font-size:12.5px"><input type="checkbox" id="brHeadlessChk"> Headless</label>
              <button type="submit" class="btn btn-primary">${icon('globe', 15)} Navigate</button>
              <button type="button" class="btn btn-secondary" id="brExtractBtn">Extract Page Text</button>
            </form>
            <div id="brExtractOutput" class="preview-box" style="margin-top:12px" hidden></div>
          </div>

          <div class="grid-2">
            <div class="card">
              <div class="card-head"><h3>Open Tabs (${tabs.length})</h3></div>
              <div class="stack" style="gap:8px">
                ${tabs.map(t => `
                  <div class="card card-elevated" style="padding:10px">
                    <div class="row-wrap" style="justify-content:space-between">
                      <strong>${esc(t.title || '(Untitled)')}</strong>
                      ${t.active ? '<span class="badge badge-green">Active</span>' : ''}
                    </div>
                    <div class="muted" style="font:400 11.5px var(--mono);overflow:hidden;text-overflow:ellipsis">${esc(t.url)}</div>
                  </div>
                `).join('') || '<div class="empty-state">No active Playwright browser tabs open. Navigate to a URL above to launch a session.</div>'}
              </div>
            </div>

            <div class="card">
              <div class="card-head"><h3>Browser Execution Logs</h3></div>
              <div class="stack" style="max-height:320px;overflow:auto;gap:8px">
                ${hist.map(h => `
                  <div class="card card-elevated" style="padding:10px">
                    <div class="row-wrap" style="justify-content:space-between">
                      <strong>${esc(h.tool_name)}</strong>
                      <span class="badge ${h.status === 'completed' ? 'badge-green' : 'badge-red'}">${esc(h.status)}</span>
                    </div>
                    <div class="muted" style="font-size:12px;margin-top:4px">${esc(h.result_summary || h.error || '')}</div>
                  </div>
                `).join('') || '<div class="empty-state">No browser automation logs recorded yet.</div>'}
              </div>
            </div>
          </div>
        </div>
      `;

      hydrateIcons(root);

      document.getElementById('brRefreshBtn')?.addEventListener('click', renderBrowser);
      document.getElementById('brCloseBtn')?.addEventListener('click', async () => {
        await post('/api/browser/close', {});
        toast('Browser session closed.', 'info');
        renderBrowser();
      });
      document.getElementById('brNavForm')?.addEventListener('submit', async e => {
        e.preventDefault();
        const url = document.getElementById('brUrlInp').value.trim();
        const headless = document.getElementById('brHeadlessChk').checked;
        toast(`Navigating to ${url}…`, 'info');
        try {
          const r = await post('/api/operator/run', { tool_name: 'browser.navigate', args: { url, headless } });
          toast(r.summary || 'Navigated', r.success ? 'success' : 'error');
          renderBrowser();
        } catch (err) {
          toast(`Navigation failed: ${err.message}`, 'error');
        }
      });
      document.getElementById('brExtractBtn')?.addEventListener('click', async () => {
        const url = document.getElementById('brUrlInp').value.trim() || null;
        const headless = document.getElementById('brHeadlessChk').checked;
        const box = document.getElementById('brExtractOutput');
        box.hidden = false;
        box.textContent = 'Extracting page content…';
        try {
          const r = await post('/api/operator/run', { tool_name: 'browser.extract', args: { url, headless } });
          box.textContent = r.data?.text || r.error || r.summary;
        } catch (err) {
          box.textContent = `Extract failed: ${err.message}`;
        }
      });
    } catch (err) {
      root.innerHTML = `<div class="card">Failed loading browser status: ${esc(err.message)}</div>`;
    }
  }

  window.MarkShell.registerPage('desktop', renderDesktop);
  window.MarkShell.registerPage('browser', renderBrowser);
})();

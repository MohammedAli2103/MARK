/**
 * Mark 2.0 — Activity History & Settings Screens
 */
(() => {
  'use strict';

  const { get, post, del, esc, toast } = window.MarkAPI;
  const { icon, hydrateIcons } = window.MarkIcons;

  let histType = '';
  let histStatus = '';
  let histDate = '';
  let histQ = '';

  async function renderHistory() {
    const root = document.getElementById('view-history');
    if (!root) return;
    root.innerHTML = `<div class="card muted">Loading Activity History…</div>`;

    try {
      const qs = new URLSearchParams({ type: histType, status: histStatus, date: histDate, q: histQ, limit: '120' });
      const data = await get(`/api/activity?${qs.toString()}`);
      const events = data.events || [];

      root.innerHTML = `
        <div class="stack">
          <div class="card">
            <div class="row-wrap">
              <input type="search" id="histQInp" class="input" placeholder="Search instructions, tools, errors…" value="${esc(histQ)}">
              <input type="date" id="histDateInp" class="input" value="${esc(histDate)}">
              <select id="histTypeSel" class="select">
                <option value="" ${histType === '' ? 'selected' : ''}>All Types</option>
                <option value="workflow" ${histType === 'workflow' ? 'selected' : ''}>Workflows</option>
                <option value="tool" ${histType === 'tool' ? 'selected' : ''}>Tool Executions</option>
                <option value="scheduled" ${histType === 'scheduled' ? 'selected' : ''}>Scheduled Tasks</option>
              </select>
              <select id="histStatusSel" class="select">
                <option value="" ${histStatus === '' ? 'selected' : ''}>All Statuses</option>
                <option value="completed" ${histStatus === 'completed' ? 'selected' : ''}>Completed</option>
                <option value="failed" ${histStatus === 'failed' ? 'selected' : ''}>Failed</option>
                <option value="running" ${histStatus === 'running' ? 'selected' : ''}>Running</option>
                <option value="blocked" ${histStatus === 'blocked' ? 'selected' : ''}>Blocked</option>
              </select>
              <button type="button" class="btn btn-primary" id="histApplyBtn">Filter</button>
            </div>
          </div>

          <div class="card" style="padding:0;overflow:auto">
            <table class="data-table">
              <thead><tr><th>Timestamp</th><th>Type</th><th>Operation</th><th>Details</th><th>Status</th></tr></thead>
              <tbody>
                ${events.map(ev => `
                  <tr>
                    <td style="font:400 11.5px var(--mono);white-space:nowrap">${esc(ev.date_str)}</td>
                    <td><span class="badge">${esc(ev.category)}</span></td>
                    <td><strong>${esc(ev.title)}</strong></td>
                    <td class="muted" style="max-width:420px;word-break:break-word">${esc(ev.detail || '')}</td>
                    <td><span class="badge ${ev.status === 'completed' ? 'badge-green' : (ev.status === 'failed' || ev.status === 'blocked' ? 'badge-red' : 'badge-blue')}">${esc(ev.status)}</span></td>
                  </tr>
                `).join('') || '<tr><td colspan="5" class="muted">No activity matching these filters.</td></tr>'}
              </tbody>
            </table>
          </div>
        </div>
      `;

      const apply = () => {
        histQ = document.getElementById('histQInp').value.trim();
        histDate = document.getElementById('histDateInp').value;
        histType = document.getElementById('histTypeSel').value;
        histStatus = document.getElementById('histStatusSel').value;
        renderHistory();
      };
      document.getElementById('histApplyBtn')?.addEventListener('click', apply);
      document.getElementById('histQInp')?.addEventListener('keydown', e => { if (e.key === 'Enter') apply(); });
    } catch (err) {
      root.innerHTML = `<div class="card">Failed loading activity: ${esc(err.message)}</div>`;
    }
  }

  async function renderSettings() {
    const root = document.getElementById('view-settings');
    if (!root) return;
    root.innerHTML = `<div class="card muted">Loading Settings…</div>`;

    try {
      const [sRes, mRes] = await Promise.all([
        get('/api/settings'),
        get('/api/memory'),
      ]);
      const st = sRes.settings || {};
      const perms = st.permissions || {};
      const integ = st.integrations || {};
      const memories = mRes.memories || [];

      root.innerHTML = `
        <div class="stack">
          <div class="grid-2">
            <!-- General & Appearance -->
            <div class="card">
              <div class="card-head"><h3>General &amp; Appearance</h3></div>
              <div class="stack">
                <label class="muted">User Name <input class="input" id="setUserName" value="${esc(st.general?.user_name || 'Mark User')}" style="width:100%;margin-top:4px"></label>
                <label class="chk-row"><input type="checkbox" id="setStartupChk" ${st.general?.startup_enabled ? 'checked' : ''}> Launch Mark 2.0 on Windows Startup</label>
                <label class="chk-row"><input type="checkbox" id="setCompactChk" ${st.appearance?.compact_cards ? 'checked' : ''}> Compact Dashboard Cards</label>
                <button type="button" class="btn btn-primary" id="saveGenBtn">Save General &amp; Appearance</button>
              </div>
            </div>

            <!-- Voice & Speech (Whisper + Kokoro) -->
            <div class="card">
              <div class="card-head"><h3>Voice &amp; Speech (Whisper + Kokoro)</h3></div>
              <div class="stack">
                <div class="muted" style="font:400 12px var(--mono)">STT: Faster-Whisper (${esc(st.voice?.whisper_model || 'small')}) · TTS: Kokoro-82M (${esc(st.voice?.kokoro_voice || 'bm_lewis')})</div>
                <label class="chk-row"><input type="checkbox" id="setHandsFreeChk" ${st.voice?.hands_free !== false ? 'checked' : ''}> Hands-Free Wake Word ("Hey Mark")</label>
                <label class="chk-row"><input type="checkbox" id="setHeadphonesChk" ${st.voice?.headphones_mode ? 'checked' : ''}> Headphones Mode (lighter echo suppression)</label>
                <label class="chk-row"><input type="checkbox" id="setAutoSpeakChk" ${st.voice?.auto_speak_replies !== false ? 'checked' : ''}> Speak Assistant Replies via Kokoro TTS</label>
                <button type="button" class="btn btn-primary" id="saveVoiceBtn">Save Voice Settings</button>
              </div>
            </div>
          </div>

          <div class="grid-2">
            <!-- Notifications, Browser & Desktop -->
            <div class="card">
              <div class="card-head"><h3>Notifications, Browser &amp; Desktop Control</h3></div>
              <div class="stack">
                <label class="chk-row"><input type="checkbox" id="setToastChk" ${st.notifications?.desktop_toasts !== false ? 'checked' : ''}> Windows Desktop Toast Notifications</label>
                <label class="chk-row"><input type="checkbox" id="setDeadlineAlertsChk" ${st.notifications?.deadline_alerts !== false ? 'checked' : ''}> Proactive Deadline Reminders</label>
                <label class="chk-row"><input type="checkbox" id="setHeadlessChk" ${st.browser?.headless ? 'checked' : ''}> Run Browser Operator Headless by Default</label>
                <label class="chk-row"><input type="checkbox" id="setUiaChk" ${st.desktop?.prefer_uia !== false ? 'checked' : ''}> Prefer Windows UI Automation over Coordinates</label>
                <button type="button" class="btn btn-primary" id="saveOpsBtn">Save Operator Settings</button>
              </div>
            </div>

            <!-- Integrations & AI Models -->
            <div class="card">
              <div class="card-head"><h3>Integrations &amp; External AI</h3></div>
              <div class="stack">
                <div class="row-wrap" style="justify-content:space-between"><span>Google Workspace (Gmail &amp; Calendar)</span><span class="badge ${integ.google_workspace_configured ? 'badge-green' : 'badge-amber'}">${integ.google_workspace_configured ? 'Configured' : 'Not Configured'}</span></div>
                <div class="row-wrap" style="justify-content:space-between"><span>OpenAI / ChatGPT API</span><span class="badge ${integ.openai_configured ? 'badge-green' : 'badge-amber'}">${integ.openai_configured ? 'Key Present' : 'Missing Key'}</span></div>
                <div class="row-wrap" style="justify-content:space-between"><span>Google Gemini API</span><span class="badge ${integ.gemini_configured ? 'badge-green' : 'badge-amber'}">${integ.gemini_configured ? 'Key Present' : 'Missing Key'}</span></div>
                <div class="row-wrap" style="justify-content:space-between"><span>Groq API</span><span class="badge ${integ.groq_configured ? 'badge-green' : 'badge-amber'}">${integ.groq_configured ? 'Key Present' : 'Missing Key'}</span></div>
                <button type="button" class="btn btn-secondary" id="goModelsBtn">Manage AI Models</button>
              </div>
            </div>
          </div>

          <!-- Automation Permissions -->
          <div class="card">
            <div class="card-head"><h3>Automation Permissions</h3><span class="muted" style="font-size:12px">Controls autonomous vs confirmation-required scopes</span></div>
            <div class="grid-3">
              ${Object.entries(perms).map(([scope, pol]) => `
                <div class="card card-elevated" style="padding:10px">
                  <div style="font:500 12px var(--mono);margin-bottom:6px">${esc(scope)}</div>
                  <select class="select" data-perm-scope="${esc(scope)}" style="width:100%">
                    ${['autonomous', 'confirm', 'blocked'].map(opt => `<option value="${opt}" ${pol === opt ? 'selected' : ''}>${opt}</option>`).join('')}
                  </select>
                </div>
              `).join('')}
            </div>
            <div style="margin-top:12px"><button type="button" class="btn btn-primary" id="savePermsBtn">Save Permission Policies</button></div>
          </div>

          <!-- Persistent Memory -->
          <div class="card">
            <div class="card-head"><h3>Persistent Memory (${memories.length})</h3></div>
            <form id="addMemForm" class="row-wrap" style="margin-bottom:12px">
              <input id="memContentInp" class="input" style="flex:1" placeholder="Add a fact, preference, or rule for Mark to remember…" required>
              <select id="memCatSel" class="select">
                <option value="fact">Fact</option>
                <option value="preference">Preference</option>
                <option value="rule">Rule</option>
                <option value="commitment">Commitment</option>
              </select>
              <button type="submit" class="btn btn-primary">${icon('plus', 14)} Save Memory</button>
            </form>
            <div class="stack" style="max-height:280px;overflow:auto;gap:8px">
              ${memories.map(m => `
                <div class="card card-elevated" style="padding:10px">
                  <div class="row-wrap" style="justify-content:space-between">
                    <div><span class="badge badge-accent">${esc(m.category)}</span> <span style="margin-left:6px">${esc(m.content)}</span></div>
                    <button type="button" class="btn btn-sm btn-danger" data-del-mem="${esc(m.memory_id)}">${icon('trash', 13)}</button>
                  </div>
                </div>
              `).join('') || '<div class="empty-state">No persistent memories saved yet.</div>'}
            </div>
          </div>
        </div>
      `;

      hydrateIcons(root);

      document.getElementById('saveGenBtn')?.addEventListener('click', async () => {
        const userName = document.getElementById('setUserName').value.trim() || 'Mark User';
        const startup = document.getElementById('setStartupChk').checked;
        await post('/api/settings', { section: 'general', values: { user_name: userName, startup_enabled: startup } });
        await post('/api/settings', { section: 'appearance', values: { compact_cards: document.getElementById('setCompactChk').checked } });
        await post('/api/operator/run', { tool_name: 'scheduler.windows_startup', args: { enable: startup } }).catch(() => {});
        document.getElementById('topProfileName').textContent = userName;
        document.getElementById('topAvatar').textContent = userName.charAt(0).toUpperCase();
        toast('General settings saved.', 'success');
      });

      document.getElementById('saveVoiceBtn')?.addEventListener('click', async () => {
        const hf = document.getElementById('setHandsFreeChk').checked;
        const hp = document.getElementById('setHeadphonesChk').checked;
        const sp = document.getElementById('setAutoSpeakChk').checked;
        window.MarkVoice.VoiceState.speechEnabled = sp;
        await window.MarkVoice.toggleHandsFree(hf);
        await window.MarkVoice.toggleHeadphones(hp);
        await post('/api/settings', { section: 'voice', values: { hands_free: hf, headphones_mode: hp, auto_speak_replies: sp } });
        toast('Voice & Speech settings saved.', 'success');
      });

      document.getElementById('saveOpsBtn')?.addEventListener('click', async () => {
        await post('/api/settings', {
          section: 'notifications',
          values: {
            desktop_toasts: document.getElementById('setToastChk').checked,
            deadline_alerts: document.getElementById('setDeadlineAlertsChk').checked,
          },
        });
        await post('/api/settings', { section: 'browser', values: { headless: document.getElementById('setHeadlessChk').checked } });
        await post('/api/settings', { section: 'desktop', values: { prefer_uia: document.getElementById('setUiaChk').checked } });
        toast('Operator settings saved.', 'success');
      });

      document.getElementById('goModelsBtn')?.addEventListener('click', () => window.MarkShell.navigate('models'));

      document.getElementById('savePermsBtn')?.addEventListener('click', async () => {
        const values = {};
        root.querySelectorAll('[data-perm-scope]').forEach(sel => { values[sel.dataset.permScope] = sel.value; });
        await post('/api/settings', { section: 'permissions', values });
        toast('Permission policies updated.', 'success');
      });

      document.getElementById('addMemForm')?.addEventListener('submit', async e => {
        e.preventDefault();
        await post('/api/memory', {
          content: document.getElementById('memContentInp').value.trim(),
          category: document.getElementById('memCatSel').value,
        });
        toast('Saved to persistent memory.', 'success');
        renderSettings();
      });

      root.querySelectorAll('[data-del-mem]').forEach(b => b.addEventListener('click', async () => {
        await del(`/api/memory/${encodeURIComponent(b.dataset.delMem)}`);
        renderSettings();
      }));
    } catch (err) {
      root.innerHTML = `<div class="card">Failed loading settings: ${esc(err.message)}</div>`;
    }
  }

  window.MarkShell.registerPage('history', renderHistory);
  window.MarkShell.registerPage('settings', renderSettings);
})();

/**
 * Mark 2.0 — Global Command Palette (Ctrl + K)
 * Searches Navigation Pages, Live Tasks, Local Files, App Shortcuts, and Supported Automations.
 */
(() => {
  'use strict';

  const { get, post, esc, toast } = window.MarkAPI;

  const modal = document.getElementById('cmdPaletteModal');
  const input = document.getElementById('cmdPaletteInput');
  const resultsEl = document.getElementById('cmdPaletteResults');

  let cachedItems = [];
  let visibleItems = [];
  let selectedIdx = 0;

  async function buildPaletteIndex() {
    const pages = Object.entries(window.MarkShell.PAGES).map(([id, meta]) => ({
      kind: 'Page',
      title: meta.title,
      sub: meta.subtitle,
      run: () => window.MarkShell.navigate(id),
    }));

    const actions = [
      { kind: 'Action', title: 'Add New Task', sub: 'Create a persistent responsibility with deadline', run: () => window.MarkShell.openTaskModal() },
      { kind: 'Action', title: 'Schedule Automation', sub: 'Create a persistent background job', run: () => window.MarkShell.openScheduleModal() },
      { kind: 'Action', title: 'Organize Downloads Folder', sub: 'Categorize and verify Downloads files', run: async () => { const r = await post('/api/files/organize', { folder: 'downloads' }); toast(r.summary, 'success'); } },
      { kind: 'Action', title: 'Generate Pending Tasks PDF', sub: 'Create PDF report of active tasks & deadlines', run: async () => { const r = await post('/api/files/generate-report', { format: 'pdf' }); toast(r.summary, 'success'); window.MarkShell.navigate('files'); } },
    ];

    const dynamic = [];
    try {
      const [tRes, fRes, dRes] = await Promise.all([
        get('/api/tasks?include_completed=false').catch(() => ({ tasks: [] })),
        get('/api/files/list?folder=all').catch(() => ({ files: [] })),
        get('/api/desktop/status').catch(() => ({ shortcuts: [] })),
      ]);
      (tRes.tasks || []).slice(0, 15).forEach(t => dynamic.push({
        kind: 'Task',
        title: t.title,
        sub: `${t.priority.toUpperCase()} · Due: ${t.deadline_iso || 'None'}`,
        run: () => window.MarkShell.navigate('tasks'),
      }));
      (fRes.files || []).slice(0, 15).forEach(f => dynamic.push({
        kind: 'File',
        title: f.name,
        sub: f.path,
        run: () => window.MarkShell.navigate('files'),
      }));
      (dRes.shortcuts || []).filter(s => s.available).forEach(s => dynamic.push({
        kind: 'App',
        title: `Open ${s.label}`,
        sub: s.path || s.app_name,
        run: async () => { const r = await post('/api/operator/run', { tool_name: 'desktop.open_app', args: { app_name: s.app_name } }); toast(r.summary, 'success'); },
      }));
    } catch {}

    cachedItems = [...pages, ...actions, ...dynamic];
  }

  function renderPalette(q = '') {
    const low = q.trim().toLowerCase();
    visibleItems = low
      ? cachedItems.filter(it => `${it.kind} ${it.title} ${it.sub}`.toLowerCase().includes(low)).slice(0, 16)
      : cachedItems.slice(0, 14);
    selectedIdx = 0;

    if (!visibleItems.length) {
      resultsEl.innerHTML = `<div class="empty-state" style="padding:18px">No matching commands, tasks, or files.</div>`;
      return;
    }
    resultsEl.innerHTML = visibleItems.map((it, idx) => `
      <button type="button" class="cmd-item ${idx === selectedIdx ? 'selected' : ''}" data-cmd-idx="${idx}">
        <div>
          <strong>${esc(it.title)}</strong>
          <div class="muted" style="font-size:11.5px">${esc(it.sub)}</div>
        </div>
        <span class="badge">${esc(it.kind)}</span>
      </button>
    `).join('');

    resultsEl.querySelectorAll('[data-cmd-idx]').forEach(btn => {
      btn.addEventListener('click', () => executeIndex(Number(btn.dataset.cmdIdx)));
    });
  }

  function executeIndex(idx) {
    const item = visibleItems[idx];
    closePalette();
    if (item && typeof item.run === 'function') item.run();
  }

  async function openPalette() {
    modal.hidden = false;
    input.value = '';
    input.focus();
    // Immediately populate pages & quick actions so typing works with zero lag
    cachedItems = [
      ...Object.entries(window.MarkShell.PAGES).map(([id, meta]) => ({
        kind: 'Page',
        title: meta.title,
        sub: meta.subtitle,
        run: () => window.MarkShell.navigate(id),
      })),
    ];
    renderPalette('');
    await buildPaletteIndex();
    renderPalette(input.value);
  }

  function closePalette() {
    modal.hidden = true;
  }

  document.getElementById('globalSearchBtn')?.addEventListener('click', openPalette);
  modal?.addEventListener('click', e => { if (e.target === modal) closePalette(); });
  input?.addEventListener('input', () => renderPalette(input.value));
  input?.addEventListener('keydown', e => {
    if (e.key === 'Escape') { closePalette(); return; }
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      selectedIdx = Math.min(visibleItems.length - 1, selectedIdx + 1);
      resultsEl.querySelectorAll('.cmd-item').forEach((el, i) => el.classList.toggle('selected', i === selectedIdx));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      selectedIdx = Math.max(0, selectedIdx - 1);
      resultsEl.querySelectorAll('.cmd-item').forEach((el, i) => el.classList.toggle('selected', i === selectedIdx));
    } else if (e.key === 'Enter') {
      e.preventDefault();
      executeIndex(selectedIdx);
    }
  });

  document.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (modal.hidden) openPalette();
      else closePalette();
    } else if (e.key === 'Escape' && !modal.hidden) {
      closePalette();
    }
  });
})();

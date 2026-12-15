/**
 * Mark 2.0 Operator HUD Controller
 * Adds Tasks & Deadlines, Daily Briefing, Notifications, Approvals,
 * Scheduler Jobs, Pause/Emergency-Stop, and Audit Log UI without altering
 * core Voice/SSE state machine.
 */
(() => {
  'use strict';

  const $ = (s, r = document) => r.querySelector(s);

  const openBtn = $('#opHubBtn');
  const briefingBtn = $('#opBriefingBtn');
  const estopBtn = $('#opEmergencyStopBtn');
  const badgeEl = $('#opHubBadge');
  const drawer = $('#operatorDrawer');
  const closeBtn = $('#opCloseBtn');
  const tabBtns = [...document.querySelectorAll('.op-tab-btn')];
  const panels = {
    tasks: $('#opPanelTasks'),
    alerts: $('#opPanelAlerts'),
    control: $('#opPanelControl'),
    briefing: $('#opPanelBriefing'),
  };

  if (!drawer || !openBtn) return;

  function esc(s) {
    return String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function showTab(name) {
    tabBtns.forEach(b => b.classList.toggle('active', b.dataset.tab === name));
    Object.entries(panels).forEach(([k, el]) => {
      if (el) el.hidden = (k !== name);
    });
    if (name === 'tasks') loadTasks();
    if (name === 'alerts') loadAlerts();
    if (name === 'control') loadControl();
    if (name === 'briefing') loadBriefing();
  }

  function openDrawer(tab = 'tasks') {
    drawer.hidden = false;
    showTab(tab);
  }

  function closeDrawer() {
    drawer.hidden = true;
  }

  openBtn.addEventListener('click', () => openDrawer('tasks'));
  if (briefingBtn) briefingBtn.addEventListener('click', () => openDrawer('briefing'));
  if (closeBtn) closeBtn.addEventListener('click', closeDrawer);
  tabBtns.forEach(btn => btn.addEventListener('click', () => showTab(btn.dataset.tab)));

  if (estopBtn) {
    estopBtn.addEventListener('click', async () => {
      const active = estopBtn.classList.contains('active');
      const endpoint = active ? '/api/operator/emergency-clear' : '/api/operator/emergency-stop';
      try {
        await fetch(endpoint, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
        await refreshStatusBadge();
        if (!drawer.hidden) loadControl();
      } catch {}
    });
  }

  async function refreshStatusBadge() {
    try {
      const [stRes, notifRes] = await Promise.all([
        fetch('/api/operator/status'),
        fetch('/api/notifications?unread_only=true'),
      ]);
      const st = stRes.ok ? await stRes.json() : {};
      const nf = notifRes.ok ? await notifRes.json() : {};
      const unread = (nf.notifications || []).length;
      const pendingApr = st.pending_approvals || 0;
      const total = unread + pendingApr;
      if (badgeEl) {
        badgeEl.textContent = total > 0 ? String(total) : '';
        badgeEl.hidden = total === 0;
      }
      if (estopBtn) {
        const stopped = Boolean(st.emergency_stop);
        estopBtn.classList.toggle('active', stopped);
        estopBtn.textContent = stopped ? 'CLEAR STOP' : 'E-STOP';
      }
    } catch {}
  }

  async function loadTasks() {
    const listEl = $('#opTasksList');
    const summaryEl = $('#opTasksSummary');
    if (!listEl) return;
    try {
      const res = await fetch('/api/tasks');
      const data = await res.json();
      const tasks = data.tasks || [];
      const an = data.analysis || {};
      if (summaryEl) {
        summaryEl.textContent = `Active: ${an.total_active || 0} · Overdue: ${(an.overdue || []).length} · Upcoming: ${(an.upcoming || []).length} · Conflicts: ${(an.conflicts || []).length}`;
      }
      if (!tasks.length) {
        listEl.innerHTML = '<p class="op-muted">No tasks recorded yet. Tell Mark about a deadline or add one below.</p>';
        return;
      }
      listEl.innerHTML = tasks.map(t => `
        <div class="op-card op-prio-${esc(t.priority)}">
          <div class="op-card-top">
            <strong>${esc(t.title)}</strong>
            <span class="op-pill">${esc(t.priority.toUpperCase())}</span>
            <span class="op-pill">${esc(t.status.toUpperCase())}</span>
          </div>
          <div class="op-meta">Deadline: ${esc(t.deadline_iso || 'None')} · Progress: ${esc(t.progress)}%</div>
          <div class="op-actions">
            ${t.status !== 'completed' ? `<button class="op-btn op-complete-btn" data-id="${esc(t.task_id)}">Complete</button>` : ''}
            <button class="op-btn op-del-btn" data-id="${esc(t.task_id)}">Delete</button>
          </div>
        </div>
      `).join('');
      listEl.querySelectorAll('.op-complete-btn').forEach(b => {
        b.addEventListener('click', async () => {
          await fetch(`/api/tasks/${encodeURIComponent(b.dataset.id)}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ status: 'completed' }),
          });
          loadTasks();
        });
      });
      listEl.querySelectorAll('.op-del-btn').forEach(b => {
        b.addEventListener('click', async () => {
          await fetch(`/api/tasks/${encodeURIComponent(b.dataset.id)}`, { method: 'DELETE' });
          loadTasks();
        });
      });
    } catch (e) {
      listEl.innerHTML = `<p class="op-muted">Failed loading tasks: ${esc(e)}</p>`;
    }
  }

  const addTaskForm = $('#opAddTaskForm');
  if (addTaskForm) {
    addTaskForm.addEventListener('submit', async e => {
      e.preventDefault();
      const title = $('#opTaskTitle').value.trim();
      const deadline = $('#opTaskDeadline').value.trim();
      const priority = $('#opTaskPriority').value;
      if (!title) return;
      await fetch('/api/tasks', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, deadline: deadline || null, priority }),
      });
      $('#opTaskTitle').value = '';
      $('#opTaskDeadline').value = '';
      loadTasks();
    });
  }

  async function loadAlerts() {
    const aprEl = $('#opApprovalsList');
    const notifEl = $('#opNotificationsList');
    try {
      const [aprRes, nfRes] = await Promise.all([
        fetch('/api/operator/approvals?status=pending'),
        fetch('/api/notifications'),
      ]);
      const aprs = (await aprRes.json()).approvals || [];
      const notifs = (await nfRes.json()).notifications || [];

      if (aprEl) {
        aprEl.innerHTML = aprs.length ? aprs.map(a => `
          <div class="op-card">
            <div class="op-card-top"><strong>${esc(a.tool_name)}</strong><span class="op-pill">${esc(a.scope)}</span></div>
            <div class="op-meta">${esc(a.description)}</div>
            <div class="op-actions">
              <button class="op-btn op-apr-yes" data-id="${esc(a.approval_id)}">Approve & Run</button>
              <button class="op-btn op-apr-no" data-id="${esc(a.approval_id)}">Deny</button>
            </div>
          </div>
        `).join('') : '<p class="op-muted">No pending approvals.</p>';
        aprEl.querySelectorAll('.op-apr-yes').forEach(b => b.addEventListener('click', async () => {
          await fetch(`/api/operator/approvals/${encodeURIComponent(b.dataset.id)}`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ approved: true }),
          });
          loadAlerts();
          refreshStatusBadge();
        }));
        aprEl.querySelectorAll('.op-apr-no').forEach(b => b.addEventListener('click', async () => {
          await fetch(`/api/operator/approvals/${encodeURIComponent(b.dataset.id)}`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ approved: false }),
          });
          loadAlerts();
          refreshStatusBadge();
        }));
      }

      if (notifEl) {
        notifEl.innerHTML = notifs.length ? notifs.map(n => `
          <div class="op-card ${n.read ? '' : 'op-unread'}">
            <div class="op-card-top"><strong>${esc(n.title)}</strong><span class="op-pill">${esc(n.category)}</span></div>
            <div class="op-meta">${esc(n.message)}</div>
          </div>
        `).join('') : '<p class="op-muted">No notifications yet.</p>';
      }
      await fetch('/api/notifications/read', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      refreshStatusBadge();
    } catch {}
  }

  async function loadControl() {
    const el = $('#opControlBody');
    if (!el) return;
    try {
      const [stRes, jobsRes, audRes] = await Promise.all([
        fetch('/api/operator/status'),
        fetch('/api/scheduler/jobs'),
        fetch('/api/operator/audit?limit=15'),
      ]);
      const st = await stRes.json();
      const jobs = (await jobsRes.json()).jobs || [];
      const aud = (await audRes.json()).audit || [];
      el.innerHTML = `
        <div class="op-card">
          <div class="op-card-top"><strong>Automation Control</strong><span class="op-pill">${st.emergency_stop ? 'EMERGENCY STOP' : (st.paused ? 'PAUSED' : 'ACTIVE')}</span></div>
          <div class="op-meta">Registered Tools: ${st.registered_tools || 0} · Pending Approvals: ${st.pending_approvals || 0}</div>
          <div class="op-actions">
            <button class="op-btn" id="opPauseToggleBtn">${st.paused ? 'Resume Automation' : 'Pause Automation'}</button>
            <button class="op-btn" id="opEstopToggleBtn">${st.emergency_stop ? 'Clear Emergency Stop' : 'Trigger Emergency Stop'}</button>
          </div>
        </div>
        <h4>Scheduled Background Jobs (${jobs.length})</h4>
        ${jobs.slice(0, 8).map(j => `<div class="op-card"><strong>${esc(j.name)}</strong> <span class="op-pill">${esc(j.status)}</span><div class="op-meta">Next: ${esc(j.next_run_iso || 'N/A')} · Runs: ${j.run_count}</div></div>`).join('') || '<p class="op-muted">No scheduled jobs.</p>'}
        <h4>Recent Tool Audit Log (${aud.length})</h4>
        ${aud.slice(0, 10).map(a => `<div class="op-card"><strong>${esc(a.tool_name)}</strong> <span class="op-pill">${esc(a.status)}</span><div class="op-meta">${esc(a.result_summary || a.error || '')}</div></div>`).join('') || '<p class="op-muted">No audit entries yet.</p>'}
      `;
      const pBtn = $('#opPauseToggleBtn');
      if (pBtn) pBtn.addEventListener('click', async () => {
        await fetch(st.paused ? '/api/operator/resume' : '/api/operator/pause', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
        loadControl();
        refreshStatusBadge();
      });
      const eBtn = $('#opEstopToggleBtn');
      if (eBtn) eBtn.addEventListener('click', async () => {
        await fetch(st.emergency_stop ? '/api/operator/emergency-clear' : '/api/operator/emergency-stop', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
        loadControl();
        refreshStatusBadge();
      });
    } catch {}
  }

  async function loadBriefing() {
    const el = $('#opBriefingBody');
    if (!el) return;
    el.innerHTML = '<p class="op-muted">Generating Daily Briefing…</p>';
    try {
      const res = await fetch('/api/briefing');
      const data = await res.json();
      const md = data.briefing_markdown || data.summary || '';
      if (typeof marked !== 'undefined' && marked.parse) {
        el.innerHTML = marked.parse(md);
      } else {
        el.innerHTML = `<pre>${esc(md)}</pre>`;
      }
    } catch (e) {
      el.innerHTML = `<p class="op-muted">Briefing failed: ${esc(e)}</p>`;
    }
  }

  refreshStatusBadge();
  setInterval(refreshStatusBadge, 15000);
})();

/**
 * Mark 2.0 — Dashboard Screen
 */
(() => {
  'use strict';

  const { get, post, esc, toast } = window.MarkAPI;
  const { icon, hydrateIcons } = window.MarkIcons;

  let clockTimer = null;

  function getGreeting(name) {
    const h = new Date().getHours();
    const part = h < 12 ? 'Good morning' : (h < 17 ? 'Good afternoon' : 'Good evening');
    return `${part}, ${name || 'Operator'}`;
  }

  function prioBadge(p) {
    const map = { critical: 'badge-red', high: 'badge-amber', medium: 'badge-accent', low: 'badge' };
    return `<span class="badge ${map[p] || 'badge'}">${esc(p)}</span>`;
  }

  async function render() {
    const root = document.getElementById('view-dashboard');
    if (!root) return;

    root.innerHTML = `<div class="card muted">Loading Mark 2.0 Dashboard…</div>`;

    try {
      const [tasksRes, opRes, jobsRes, briefingRes, activityRes, settingsRes, notifRes] = await Promise.all([
        get('/api/tasks').catch(() => ({ tasks: [], analysis: {} })),
        get('/api/operator/status').catch(() => ({ recent_runs: [] })),
        get('/api/scheduler/jobs').catch(() => ({ jobs: [] })),
        get('/api/briefing').catch(() => ({ briefing_markdown: '', analysis: {} })),
        get('/api/activity?limit=8').catch(() => ({ events: [] })),
        get('/api/settings').catch(() => ({ settings: {} })),
        get('/api/notifications?unread_only=true').catch(() => ({ notifications: [] })),
      ]);

      const tasks = tasksRes.tasks || [];
      const analysis = tasksRes.analysis || {};
      const activeTasks = tasks.filter(t => t.status !== 'completed' && t.status !== 'cancelled');
      const completedTasks = tasks.filter(t => t.status === 'completed');
      const upcomingCount = (analysis.upcoming || []).length;
      const runs = opRes.recent_runs || [];
      const runningRuns = runs.filter(r => r.status === 'running' || r.status === 'pending').length;
      const enabledJobs = (jobsRes.jobs || []).filter(j => j.enabled).length;
      const userName = settingsRes.settings?.general?.user_name || 'Mark User';
      const events = activityRes.events || [];
      const unreadNotifs = notifRes.notifications || [];

      const now = new Date();
      const dateStr = now.toLocaleDateString(undefined, { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' });
      const timeStr = now.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' });

      const prioritiesHtml = activeTasks.slice(0, 6).map(t => `
        <div class="card card-elevated" style="padding:12px">
          <div class="row-wrap" style="justify-content:space-between">
            <strong>${esc(t.title)}</strong>
            <div class="row-wrap" style="gap:6px">
              ${prioBadge(t.priority)}
              <span class="badge ${t.status === 'overdue' ? 'badge-red' : ''}">${esc(t.status)}</span>
            </div>
          </div>
          <div class="row-wrap" style="justify-content:space-between;margin-top:8px">
            <span class="muted" style="font-size:12px;font-family:var(--mono)">Deadline: ${esc(t.deadline_iso || 'None')}</span>
            <button type="button" class="btn btn-sm btn-secondary" data-dash-complete="${esc(t.task_id)}">${icon('check', 14)} Complete</button>
          </div>
        </div>
      `).join('') || `<div class="empty-state">No pending responsibilities. Tell Mark about upcoming tasks in AI Chat or add one now.</div>`;

      const activityHtml = events.slice(0, 6).map(ev => `
        <div class="row-wrap" style="justify-content:space-between;padding:8px 0;border-bottom:1px solid var(--border)">
          <div style="min-width:0;flex:1">
            <div style="font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(ev.title)}</div>
            <div class="muted" style="font-size:11.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(ev.detail || '')}</div>
          </div>
          <div class="row-wrap" style="gap:8px;flex-shrink:0">
            <span class="badge ${ev.status === 'completed' ? 'badge-green' : (ev.status === 'failed' ? 'badge-red' : 'badge-blue')}">${esc(ev.status)}</span>
            <span class="muted" style="font:400 11px var(--mono)">${esc(ev.date_str.slice(11, 16))}</span>
          </div>
        </div>
      `).join('') || `<div class="empty-state">No verified operator activity recorded yet.</div>`;

      const briefingHtml = (typeof marked !== 'undefined' && marked.parse && briefingRes.briefing_markdown)
        ? marked.parse(briefingRes.briefing_markdown)
        : `<pre class="preview-box">${esc(briefingRes.briefing_markdown || briefingRes.summary || 'No briefing data yet.')}</pre>`;

      root.innerHTML = `
        <div class="stack">
          <!-- Greeting Hero -->
          <div class="hero-banner">
            <div>
              <h2>${esc(getGreeting(userName))}</h2>
              <p>Mark 2.0 is ready to coordinate your tasks, Windows desktop, browser workflows, files, and AI models.</p>
            </div>
            <div class="hero-clock">
              <strong id="dashLiveClock">${esc(timeStr)}</strong>
              <span>${esc(dateStr)}</span>
            </div>
          </div>

          <!-- 4 KPI Stats -->
          <div class="grid-4">
            <div class="stat-card">
              <small>Pending Tasks</small>
              <strong>${activeTasks.length}</strong>
              <span class="stat-foot">${(analysis.overdue || []).length} overdue</span>
            </div>
            <div class="stat-card">
              <small>Upcoming Deadlines</small>
              <strong>${upcomingCount}</strong>
              <span class="stat-foot">Within next 7 days</span>
            </div>
            <div class="stat-card">
              <small>Running / Scheduled</small>
              <strong>${runningRuns} / ${enabledJobs}</strong>
              <span class="stat-foot">Active runs &amp; background jobs</span>
            </div>
            <div class="stat-card">
              <small>Completed Tasks</small>
              <strong>${completedTasks.length}</strong>
              <span class="stat-foot">${unreadNotifs.length} unread alert(s)</span>
            </div>
          </div>

          <!-- Quick Actions -->
          <div class="card">
            <div class="card-head">
              <h3>Quick Actions</h3>
              <span class="muted" style="font-size:12px">Press <kbd>Ctrl+K</kbd> anywhere for Command Palette</span>
            </div>
            <div class="quick-actions-grid">
              <button type="button" class="quick-btn" id="qaAskMark"><span class="q-ico" data-icon="message-square"></span><span>Ask Mark</span></button>
              <button type="button" class="quick-btn" id="qaDesktop"><span class="q-ico" data-icon="monitor"></span><span>Open Desktop Control</span></button>
              <button type="button" class="quick-btn" id="qaFiles"><span class="q-ico" data-icon="folder"></span><span>Find Files</span></button>
              <button type="button" class="quick-btn" id="qaAddTask"><span class="q-ico" data-icon="plus"></span><span>Add Task</span></button>
              <button type="button" class="quick-btn" id="qaStartAuto"><span class="q-ico" data-icon="workflow"></span><span>Start Automation</span></button>
              <button type="button" class="quick-btn" id="qaGenPdf"><span class="q-ico" data-icon="file-text"></span><span>Generate PDF</span></button>
            </div>
          </div>

          <div class="grid-2">
            <!-- Today's Priorities -->
            <div class="card">
              <div class="card-head">
                <h3>Today's Priorities</h3>
                <button type="button" class="btn btn-sm" id="dashViewTasksBtn">View All</button>
              </div>
              <div class="stack">${prioritiesHtml}</div>
            </div>

            <!-- Daily Briefing -->
            <div class="card">
              <div class="card-head">
                <h3>Daily Briefing</h3>
                <button type="button" class="btn btn-sm" id="dashRefreshBriefing">${icon('refresh', 14)} Refresh</button>
              </div>
              <div class="chat-msg-body" style="max-height:360px;overflow:auto">${briefingHtml}</div>
            </div>
          </div>

          <!-- Recent Verified Activity -->
          <div class="card">
            <div class="card-head">
              <h3>Recent Activity</h3>
              <button type="button" class="btn btn-sm" id="dashViewHistoryBtn">Full Timeline</button>
            </div>
            <div>${activityHtml}</div>
          </div>
        </div>
      `;

      hydrateIcons(root);

      if (clockTimer) clearInterval(clockTimer);
      clockTimer = setInterval(() => {
        const cEl = document.getElementById('dashLiveClock');
        if (cEl) cEl.textContent = new Date().toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' });
      }, 1000);

      root.querySelectorAll('[data-dash-complete]').forEach(btn => {
        btn.addEventListener('click', async () => {
          await window.MarkAPI.put(`/api/tasks/${encodeURIComponent(btn.dataset.dashComplete)}`, { status: 'completed' });
          toast('Task marked completed.', 'success');
          await window.MarkShell.refreshGlobalStatus();
          render();
        });
      });

      document.getElementById('qaAskMark')?.addEventListener('click', () => window.MarkShell.navigate('chat'));
      document.getElementById('qaDesktop')?.addEventListener('click', () => window.MarkShell.navigate('desktop'));
      document.getElementById('qaFiles')?.addEventListener('click', () => window.MarkShell.navigate('files'));
      document.getElementById('qaAddTask')?.addEventListener('click', () => window.MarkShell.openTaskModal(null, render));
      document.getElementById('qaStartAuto')?.addEventListener('click', () => window.MarkShell.openScheduleModal(() => window.MarkShell.navigate('automations')));
      document.getElementById('qaGenPdf')?.addEventListener('click', async () => {
        toast('Generating PDF report of pending work…', 'info');
        try {
          const r = await post('/api/files/generate-report', { format: 'pdf' });
          toast(`PDF ready: ${r.output_path}`, 'success');
          window.MarkShell.navigate('files');
        } catch (err) {
          toast(`PDF failed: ${err.message}`, 'error');
        }
      });
      document.getElementById('dashViewTasksBtn')?.addEventListener('click', () => window.MarkShell.navigate('tasks'));
      document.getElementById('dashViewHistoryBtn')?.addEventListener('click', () => window.MarkShell.navigate('history'));
      document.getElementById('dashRefreshBriefing')?.addEventListener('click', render);
    } catch (err) {
      root.innerHTML = `<div class="card">Failed loading dashboard: ${esc(err.message)}</div>`;
    }
  }

  window.MarkShell.registerPage('dashboard', render);
})();

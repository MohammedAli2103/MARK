/**
 * Mark 2.0 — Application Shell, Router, Notifications, Modals & Connection Monitor
 */
(() => {
  'use strict';

  const PAGES = {
    dashboard: { title: 'Dashboard', subtitle: 'Overview, priorities, daily briefing & quick actions' },
    chat: { title: 'AI Chat', subtitle: 'Natural-language operator, voice I/O & live execution' },
    tasks: { title: 'My Tasks', subtitle: 'Persistent responsibilities, deadlines, dependencies & views' },
    calendar: { title: 'Calendar', subtitle: 'Schedule, deadlines, reminders & Google Calendar sync' },
    automations: { title: 'Automations', subtitle: 'Running workflows, scheduled jobs & execution history' },
    desktop: { title: 'Desktop Control', subtitle: 'Windows desktop session, open windows & live screen' },
    browser: { title: 'Browser Operator', subtitle: 'Playwright browser sessions, tabs & web workflows' },
    files: { title: 'Files & Documents', subtitle: 'Local files, PDFs, reports & document workspace' },
    models: { title: 'AI Models', subtitle: 'Ollama local models, ChatGPT, Gemini & Groq connections' },
    history: { title: 'Activity History', subtitle: 'Audited timeline of instructions, tools & schedules' },
    settings: { title: 'Settings', subtitle: 'General, voice, memory, permissions & integrations' },
  };

  const renderers = {};
  let currentPage = 'dashboard';

  const shellEl = document.getElementById('appShell');
  const navBtns = [...document.querySelectorAll('.nav-item[data-page]')];
  const views = [...document.querySelectorAll('.page-view[data-page-view]')];

  function registerPage(name, renderFn) {
    renderers[name] = renderFn;
  }

  function navigate(page, opts = {}) {
    if (!PAGES[page]) page = 'dashboard';
    currentPage = page;
    localStorage.setItem('mark2_active_page', page);
    if (location.hash !== `#${page}`) {
      history.replaceState(null, '', `#${page}`);
    }

    navBtns.forEach(b => b.classList.toggle('active', b.dataset.page === page));
    views.forEach(v => {
      const match = v.dataset.pageView === page;
      v.hidden = !match;
      v.classList.toggle('active', match);
    });

    const meta = PAGES[page];
    const tEl = document.getElementById('topPageTitle');
    const sEl = document.getElementById('topPageSubtitle');
    if (tEl) tEl.textContent = meta.title;
    if (sEl) sEl.textContent = meta.subtitle;

    shellEl.classList.remove('mobile-sidebar-open');

    if (typeof renderers[page] === 'function') {
      renderers[page](opts);
    }
  }

  // Sidebar collapse persistence
  const collapsedSaved = localStorage.getItem('mark2_sidebar_collapsed') === '1';
  if (collapsedSaved) shellEl.classList.add('sidebar-collapsed');

  document.getElementById('sidebarCollapseBtn')?.addEventListener('click', () => {
    shellEl.classList.toggle('sidebar-collapsed');
    localStorage.setItem('mark2_sidebar_collapsed', shellEl.classList.contains('sidebar-collapsed') ? '1' : '0');
  });
  document.getElementById('mobileMenuBtn')?.addEventListener('click', () => {
    shellEl.classList.toggle('mobile-sidebar-open');
  });
  document.getElementById('brandHomeBtn')?.addEventListener('click', () => navigate('dashboard'));
  document.getElementById('topProfileBtn')?.addEventListener('click', () => navigate('settings'));

  navBtns.forEach(btn => {
    btn.addEventListener('click', () => navigate(btn.dataset.page));
  });

  // Top E-STOP toggle
  document.getElementById('topEstopBtn')?.addEventListener('click', async () => {
    try {
      if (window.MarkAPI.state.emergencyStop) {
        await window.MarkAPI.post('/api/operator/emergency-clear', {});
        window.MarkAPI.toast('Emergency stop cleared.', 'success');
      } else {
        await window.MarkAPI.post('/api/operator/emergency-stop', { reason: 'Triggered from Topbar E-STOP' });
        await window.MarkVoice.interruptAll();
        window.MarkAPI.toast('Emergency stop activated.', 'error');
      }
      await refreshGlobalStatus();
      if (typeof renderers[currentPage] === 'function' && currentPage !== 'chat') renderers[currentPage]();
    } catch (e) {
      window.MarkAPI.toast(`E-STOP error: ${e.message}`, 'error');
    }
  });

  // Notifications popover
  const notifBtn = document.getElementById('topNotifBtn');
  const notifPop = document.getElementById('notifPopover');
  notifBtn?.addEventListener('click', async e => {
    e.stopPropagation();
    notifPop.hidden = !notifPop.hidden;
    if (!notifPop.hidden) await loadNotificationsPopover();
  });
  document.addEventListener('click', e => {
    if (notifPop && !notifPop.hidden && !notifPop.contains(e.target) && e.target !== notifBtn) {
      notifPop.hidden = true;
    }
  });
  document.getElementById('markAllReadBtn')?.addEventListener('click', async () => {
    try {
      await window.MarkAPI.post('/api/notifications/read', {});
      await loadNotificationsPopover();
      await refreshGlobalStatus();
    } catch {}
  });

  async function loadNotificationsPopover() {
    const body = document.getElementById('notifPopoverBody');
    if (!body) return;
    body.innerHTML = '<div class="muted">Loading…</div>';
    try {
      const [nf, ap] = await Promise.all([
        window.MarkAPI.get('/api/notifications'),
        window.MarkAPI.get('/api/operator/approvals?status=pending'),
      ]);
      const aprs = ap.approvals || [];
      const notifs = nf.notifications || [];
      const chunks = [];
      aprs.forEach(a => {
        chunks.push(`
          <div class="card card-elevated" style="padding:10px">
            <div class="row-wrap" style="justify-content:space-between">
              <strong>${window.MarkAPI.esc(a.tool_name)}</strong>
              <span class="badge badge-amber">Approval</span>
            </div>
            <div class="muted" style="font-size:12px;margin:4px 0 8px">${window.MarkAPI.esc(a.description)}</div>
            <div class="row-wrap">
              <button type="button" class="btn btn-sm btn-primary" data-apr-yes="${window.MarkAPI.esc(a.approval_id)}">Approve</button>
              <button type="button" class="btn btn-sm btn-danger" data-apr-no="${window.MarkAPI.esc(a.approval_id)}">Deny</button>
            </div>
          </div>
        `);
      });
      notifs.slice(0, 15).forEach(n => {
        chunks.push(`
          <div class="card ${n.read ? '' : 'card-elevated'}" style="padding:10px">
            <div class="row-wrap" style="justify-content:space-between">
              <strong style="font-size:13px">${window.MarkAPI.esc(n.title)}</strong>
              <span class="badge">${window.MarkAPI.esc(n.category)}</span>
            </div>
            <div class="muted" style="font-size:12px;margin-top:4px">${window.MarkAPI.esc(n.message)}</div>
          </div>
        `);
      });
      body.innerHTML = chunks.join('') || '<div class="empty-state">No notifications or pending approvals.</div>';

      body.querySelectorAll('[data-apr-yes]').forEach(b => b.addEventListener('click', async () => {
        await window.MarkAPI.post(`/api/operator/approvals/${encodeURIComponent(b.dataset.aprYes)}`, { approved: true });
        window.MarkAPI.toast('Action approved and executed.', 'success');
        await loadNotificationsPopover();
        await refreshGlobalStatus();
      }));
      body.querySelectorAll('[data-apr-no]').forEach(b => b.addEventListener('click', async () => {
        await window.MarkAPI.post(`/api/operator/approvals/${encodeURIComponent(b.dataset.aprNo)}`, { approved: false });
        window.MarkAPI.toast('Action denied.', 'info');
        await loadNotificationsPopover();
        await refreshGlobalStatus();
      }));
    } catch (e) {
      body.innerHTML = `<div class="muted">Failed: ${window.MarkAPI.esc(e.message)}</div>`;
    }
  }

  async function refreshGlobalStatus() {
    const sDot = document.getElementById('sidebarConnDot');
    const sTxt = document.getElementById('sidebarConnText');
    const sMod = document.getElementById('sidebarModelText');
    const tDot = document.getElementById('topConnDot');
    const tLbl = document.getElementById('topConnLabel');
    try {
      const health = await window.MarkAPI.get('/api/health', 3500);
      window.MarkAPI.state.online = (health.status === 'ok');
      window.MarkAPI.state.model = health.model || 'qwen3.5:4b';
      [sDot, tDot].forEach(d => { if (d) { d.classList.add('online'); d.classList.remove('offline'); } });
      if (sTxt) sTxt.textContent = 'Connected';
      if (tLbl) tLbl.textContent = 'Online';
      if (sMod) sMod.textContent = window.MarkAPI.state.model;

      const [opSt, nf, tasksRes] = await Promise.all([
        window.MarkAPI.get('/api/operator/status').catch(() => ({})),
        window.MarkAPI.get('/api/notifications?unread_only=true').catch(() => ({ notifications: [] })),
        window.MarkAPI.get('/api/tasks?include_completed=false').catch(() => ({ tasks: [] })),
      ]);

      window.MarkAPI.state.emergencyStop = Boolean(opSt.emergency_stop);
      window.MarkAPI.state.paused = Boolean(opSt.paused);
      window.MarkAPI.state.pendingApprovals = opSt.pending_approvals || 0;
      window.MarkAPI.state.unreadAlerts = (nf.notifications || []).length;

      const totalAlerts = window.MarkAPI.state.unreadAlerts + window.MarkAPI.state.pendingApprovals;
      const bellBadge = document.getElementById('topNotifBadge');
      if (bellBadge) {
        bellBadge.textContent = String(totalAlerts);
        bellBadge.hidden = totalAlerts === 0;
      }

      const taskBadge = document.getElementById('navTaskBadge');
      const activeTasks = (tasksRes.tasks || []).length;
      if (taskBadge) {
        taskBadge.textContent = String(activeTasks);
        taskBadge.hidden = activeTasks === 0;
      }

      const estopBtn = document.getElementById('topEstopBtn');
      const estopLbl = document.getElementById('topEstopLabel');
      if (estopBtn && estopLbl) {
        estopBtn.classList.toggle('active', window.MarkAPI.state.emergencyStop);
        estopLbl.textContent = window.MarkAPI.state.emergencyStop ? 'CLEAR STOP' : 'E-STOP';
      }
    } catch {
      window.MarkAPI.state.online = false;
      [sDot, tDot].forEach(d => { if (d) { d.classList.remove('online'); d.classList.add('offline'); } });
      if (sTxt) sTxt.textContent = 'Offline';
      if (tLbl) tLbl.textContent = 'Offline';
    }
  }

  /* ── Shared Task Modal ── */
  const taskModal = document.getElementById('taskModal');
  let onTaskSavedCb = null;
  function openTaskModal(task = null, onSaved = null) {
    onTaskSavedCb = onSaved;
    document.getElementById('taskModalTitle').textContent = task ? 'Edit Task' : 'New Task';
    document.getElementById('tmTaskId').value = task ? task.task_id : '';
    document.getElementById('tmTitle').value = task ? task.title : '';
    document.getElementById('tmDesc').value = task ? (task.description || '') : '';
    document.getElementById('tmPriority').value = task ? task.priority : 'medium';
    document.getElementById('tmStatus').value = task ? task.status : 'pending';
    document.getElementById('tmDeadline').value = task ? (task.deadline_iso || '') : '';
    document.getElementById('tmProgress').value = task ? (task.progress || 0) : 0;
    document.getElementById('tmDeps').value = task && Array.isArray(task.dependencies) ? task.dependencies.join(', ') : '';
    document.getElementById('tmReminderNote').value = task && task.reminders?.[0]?.note ? task.reminders[0].note : '';
    taskModal.hidden = false;
    document.getElementById('tmTitle').focus();
  }
  const closeTaskModal = () => { taskModal.hidden = true; };
  document.getElementById('taskModalClose')?.addEventListener('click', closeTaskModal);
  document.getElementById('taskModalCancel')?.addEventListener('click', closeTaskModal);
  document.getElementById('taskModalForm')?.addEventListener('submit', async e => {
    e.preventDefault();
    const tid = document.getElementById('tmTaskId').value.trim();
    const deps = document.getElementById('tmDeps').value.split(',').map(x => x.trim()).filter(Boolean);
    const remNote = document.getElementById('tmReminderNote').value.trim();
    const payload = {
      title: document.getElementById('tmTitle').value.trim(),
      description: document.getElementById('tmDesc').value.trim(),
      priority: document.getElementById('tmPriority').value,
      status: document.getElementById('tmStatus').value,
      deadline: document.getElementById('tmDeadline').value.trim() || null,
      progress: Number(document.getElementById('tmProgress').value || 0),
      dependencies: deps,
    };
    if (remNote) {
      payload.reminders = [{ note: remNote, remind_at: Date.now() / 1000 + 3600, sent: false }];
    }
    try {
      if (tid) {
        await window.MarkAPI.put(`/api/tasks/${encodeURIComponent(tid)}`, payload);
        window.MarkAPI.toast('Task updated.', 'success');
      } else {
        await window.MarkAPI.post('/api/tasks', payload);
        window.MarkAPI.toast('Task created.', 'success');
      }
      closeTaskModal();
      await refreshGlobalStatus();
      if (typeof onTaskSavedCb === 'function') onTaskSavedCb();
      else if (currentPage === 'tasks' || currentPage === 'dashboard') renderers[currentPage]?.();
    } catch (err) {
      window.MarkAPI.toast(`Failed saving task: ${err.message}`, 'error');
    }
  });

  /* ── Shared Event Modal ── */
  const eventModal = document.getElementById('eventModal');
  let onEventSavedCb = null;
  function openEventModal(ev = null, onSaved = null) {
    onEventSavedCb = onSaved;
    document.getElementById('eventModalTitle').textContent = ev ? 'Edit Calendar Event' : 'New Calendar Event';
    document.getElementById('emEventId').value = ev ? ev.event_id : '';
    document.getElementById('emTitle').value = ev ? ev.title : '';
    document.getElementById('emStart').value = ev ? ev.start_iso : new Date().toISOString().slice(0, 10) + ' 10:00';
    document.getElementById('emEnd').value = ev ? (ev.end_iso || '') : '';
    document.getElementById('emLocation').value = ev ? (ev.location || '') : '';
    document.getElementById('emDesc').value = ev ? (ev.description || '') : '';
    document.getElementById('eventModalDelete').hidden = !ev;
    eventModal.hidden = false;
  }
  const closeEventModal = () => { eventModal.hidden = true; };
  document.getElementById('eventModalClose')?.addEventListener('click', closeEventModal);
  document.getElementById('eventModalCancel')?.addEventListener('click', closeEventModal);
  document.getElementById('eventModalDelete')?.addEventListener('click', async () => {
    const eid = document.getElementById('emEventId').value.trim();
    if (!eid) return;
    await window.MarkAPI.del(`/api/calendar/events/${encodeURIComponent(eid)}`);
    closeEventModal();
    window.MarkAPI.toast('Event deleted.', 'info');
    if (typeof onEventSavedCb === 'function') onEventSavedCb();
  });
  document.getElementById('eventModalForm')?.addEventListener('submit', async e => {
    e.preventDefault();
    const eid = document.getElementById('emEventId').value.trim();
    const payload = {
      title: document.getElementById('emTitle').value.trim(),
      start_iso: document.getElementById('emStart').value.trim(),
      end_iso: document.getElementById('emEnd').value.trim() || document.getElementById('emStart').value.trim(),
      location: document.getElementById('emLocation').value.trim(),
      description: document.getElementById('emDesc').value.trim(),
    };
    if (eid) {
      await window.MarkAPI.put(`/api/calendar/events/${encodeURIComponent(eid)}`, payload);
      window.MarkAPI.toast('Event updated.', 'success');
    } else {
      await window.MarkAPI.post('/api/calendar/events', payload);
      window.MarkAPI.toast('Event created.', 'success');
    }
    closeEventModal();
    if (typeof onEventSavedCb === 'function') onEventSavedCb();
  });

  /* ── Shared Schedule Modal ── */
  const schedModal = document.getElementById('scheduleModal');
  let onSchedSavedCb = null;
  function openScheduleModal(onSaved = null) {
    onSchedSavedCb = onSaved;
    schedModal.hidden = false;
  }
  const closeSchedModal = () => { schedModal.hidden = true; };
  document.getElementById('schedModalClose')?.addEventListener('click', closeSchedModal);
  document.getElementById('schedModalCancel')?.addEventListener('click', closeSchedModal);
  document.getElementById('schedModalForm')?.addEventListener('submit', async e => {
    e.preventDefault();
    const ttype = document.getElementById('smTriggerType').value;
    const whenVal = document.getElementById('smWhen').value.trim();
    const spec = {};
    if (ttype === 'interval') spec.seconds = Math.max(10, Number(whenVal || 3600));
    else if (ttype === 'cron') { spec.hour = 8; spec.minute = 0; }
    else spec.when = whenVal || 'tomorrow';
    await window.MarkAPI.post('/api/scheduler/jobs', {
      name: document.getElementById('smName').value.trim(),
      job_type: document.getElementById('smJobType').value,
      trigger_type: ttype,
      trigger_spec: spec,
      payload: { instruction: document.getElementById('smInstruction').value.trim() || document.getElementById('smName').value.trim() },
      requires_active_session: document.getElementById('smActiveSession').checked,
    });
    closeSchedModal();
    window.MarkAPI.toast('Automation scheduled.', 'success');
    if (typeof onSchedSavedCb === 'function') onSchedSavedCb();
  });

  // Boot sequence
  window.addEventListener('DOMContentLoaded', async () => {
    window.MarkIcons.hydrateIcons(document);
    window.MarkVoice.initVoiceEvents();
    await refreshGlobalStatus();
    // Apply saved user profile name
    try {
      const s = await window.MarkAPI.get('/api/settings');
      const uname = s.settings?.general?.user_name || 'Mark User';
      document.getElementById('topProfileName').textContent = uname;
      document.getElementById('topAvatar').textContent = uname.charAt(0).toUpperCase();
    } catch {}

    const hashPage = location.hash ? location.hash.slice(1) : '';
    const savedPage = localStorage.getItem('mark2_active_page') || 'dashboard';
    navigate(PAGES[hashPage] ? hashPage : savedPage);

    setInterval(refreshGlobalStatus, 12000);
  });

  window.MarkShell = {
    PAGES,
    registerPage,
    navigate,
    refreshGlobalStatus,
    openTaskModal,
    openEventModal,
    openScheduleModal,
    getCurrentPage: () => currentPage,
  };
})();

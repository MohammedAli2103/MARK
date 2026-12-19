/**
 * Mark 2.0 — My Tasks Screen
 * Views: All, Today, Upcoming, Overdue, Completed; List & Calendar sub-views.
 */
(() => {
  'use strict';

  const { get, put, del, esc, toast } = window.MarkAPI;
  const { icon, hydrateIcons } = window.MarkIcons;

  let activeFilter = 'all';
  let viewMode = 'list'; // list | calendar
  let searchQ = '';
  let prioFilter = 'all';

  function matchesFilter(task) {
    const now = Date.now() / 1000;
    const todayStr = new Date().toISOString().slice(0, 10);
    if (activeFilter === 'completed') return task.status === 'completed';
    if (activeFilter === 'overdue') return task.status === 'overdue';
    if (activeFilter === 'today') {
      return task.status !== 'completed' && (task.deadline_iso || '').startsWith(todayStr);
    }
    if (activeFilter === 'upcoming') {
      return task.status !== 'completed' && task.status !== 'overdue' && task.deadline_ts && task.deadline_ts >= now;
    }
    return true;
  }

  async function render() {
    const root = document.getElementById('view-tasks');
    if (!root) return;
    root.innerHTML = `<div class="card muted">Loading persistent tasks…</div>`;

    try {
      const data = await get('/api/tasks');
      const allTasks = data.tasks || [];
      const analysis = data.analysis || {};

      const filtered = allTasks.filter(t => {
        if (!matchesFilter(t)) return false;
        if (prioFilter !== 'all' && t.priority !== prioFilter) return false;
        if (searchQ) {
          const hay = `${t.title} ${t.description} ${t.deadline_iso}`.toLowerCase();
          if (!hay.includes(searchQ.toLowerCase())) return false;
        }
        return true;
      });

      const bodyHtml = viewMode === 'calendar'
        ? renderDeadlineCalendar(filtered)
        : renderTaskList(filtered);

      const conflictsHtml = (analysis.conflicts || []).length
        ? `<div class="card" style="border-color:rgba(245,185,66,0.4);background:var(--amber-soft)">
             <strong>Scheduling Conflicts Detected (${analysis.conflicts.length}):</strong>
             ${analysis.conflicts.map(c => `<div style="font-size:12.5px;margin-top:4px">${esc(c.task_a)} vs ${esc(c.task_b)} around <code>${esc(c.window)}</code></div>`).join('')}
           </div>`
        : '';

      root.innerHTML = `
        <div class="stack">
          <div class="card">
            <div class="row-wrap" style="justify-content:space-between;margin-bottom:12px">
              <div class="row-wrap">
                <input type="search" id="taskSearchInp" class="input" placeholder="Search tasks…" value="${esc(searchQ)}">
                <select id="taskPrioSel" class="select">
                  <option value="all" ${prioFilter === 'all' ? 'selected' : ''}>All Priorities</option>
                  <option value="critical" ${prioFilter === 'critical' ? 'selected' : ''}>Critical</option>
                  <option value="high" ${prioFilter === 'high' ? 'selected' : ''}>High</option>
                  <option value="medium" ${prioFilter === 'medium' ? 'selected' : ''}>Medium</option>
                  <option value="low" ${prioFilter === 'low' ? 'selected' : ''}>Low</option>
                </select>
              </div>
              <div class="row-wrap">
                <button type="button" class="btn btn-sm ${viewMode === 'list' ? 'btn-secondary' : ''}" id="tvListBtn">List View</button>
                <button type="button" class="btn btn-sm ${viewMode === 'calendar' ? 'btn-secondary' : ''}" id="tvCalBtn">Calendar View</button>
                <button type="button" class="btn btn-primary" id="tasksAddBtn">${icon('plus', 15)} New Task</button>
              </div>
            </div>

            <div class="tabs-bar" style="margin-bottom:0;border-bottom:0;padding-bottom:0">
              ${['all', 'today', 'upcoming', 'overdue', 'completed'].map(f => `
                <button type="button" class="tab-pill ${activeFilter === f ? 'active' : ''}" data-tfilter="${f}">${f.charAt(0).toUpperCase() + f.slice(1)}</button>
              `).join('')}
            </div>
          </div>

          ${conflictsHtml}
          ${bodyHtml}
        </div>
      `;

      hydrateIcons(root);

      document.getElementById('taskSearchInp')?.addEventListener('input', e => { searchQ = e.target.value; render(); });
      document.getElementById('taskPrioSel')?.addEventListener('change', e => { prioFilter = e.target.value; render(); });
      document.getElementById('tvListBtn')?.addEventListener('click', () => { viewMode = 'list'; render(); });
      document.getElementById('tvCalBtn')?.addEventListener('click', () => { viewMode = 'calendar'; render(); });
      document.getElementById('tasksAddBtn')?.addEventListener('click', () => window.MarkShell.openTaskModal(null, render));

      root.querySelectorAll('[data-tfilter]').forEach(b => b.addEventListener('click', () => {
        activeFilter = b.dataset.tfilter;
        render();
      }));

      root.querySelectorAll('[data-t-complete]').forEach(b => b.addEventListener('click', async () => {
        await put(`/api/tasks/${encodeURIComponent(b.dataset.tComplete)}`, { status: 'completed' });
        toast('Task completed.', 'success');
        await window.MarkShell.refreshGlobalStatus();
        render();
      }));

      root.querySelectorAll('[data-t-edit]').forEach(b => b.addEventListener('click', () => {
        const found = allTasks.find(x => x.task_id === b.dataset.tEdit);
        if (found) window.MarkShell.openTaskModal(found, render);
      }));

      root.querySelectorAll('[data-t-del]').forEach(b => b.addEventListener('click', async () => {
        await del(`/api/tasks/${encodeURIComponent(b.dataset.tDel)}`);
        toast('Task deleted.', 'info');
        await window.MarkShell.refreshGlobalStatus();
        render();
      }));
    } catch (err) {
      root.innerHTML = `<div class="card">Failed loading tasks: ${esc(err.message)}</div>`;
    }
  }

  function renderTaskList(tasks) {
    if (!tasks.length) {
      return `<div class="empty-state">No tasks match the current filter.</div>`;
    }
    return `
      <div class="card" style="padding:0;overflow:auto">
        <table class="data-table">
          <thead>
            <tr>
              <th>Task</th>
              <th>Priority</th>
              <th>Status</th>
              <th>Deadline</th>
              <th>Progress</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            ${tasks.map(t => `
              <tr>
                <td>
                  <strong>${esc(t.title)}</strong>
                  ${t.description ? `<div class="muted" style="font-size:12px">${esc(t.description.slice(0, 90))}</div>` : ''}
                  ${(t.dependencies || []).length ? `<div class="muted" style="font:400 11px var(--mono)">Depends on: ${esc(t.dependencies.join(', '))}</div>` : ''}
                </td>
                <td><span class="badge ${t.priority === 'critical' ? 'badge-red' : (t.priority === 'high' ? 'badge-amber' : 'badge-accent')}">${esc(t.priority)}</span></td>
                <td><span class="badge ${t.status === 'completed' ? 'badge-green' : (t.status === 'overdue' ? 'badge-red' : '')}">${esc(t.status)}</span></td>
                <td style="font:400 12px var(--mono)">${esc(t.deadline_iso || 'None')}</td>
                <td style="font:400 12px var(--mono)">${esc(t.progress)}%</td>
                <td>
                  <div class="row-wrap" style="gap:6px">
                    ${t.status !== 'completed' ? `<button type="button" class="btn btn-sm btn-secondary" data-t-complete="${esc(t.task_id)}" title="Complete">${icon('check', 13)}</button>` : ''}
                    <button type="button" class="btn btn-sm" data-t-edit="${esc(t.task_id)}" title="Edit">${icon('edit', 13)}</button>
                    <button type="button" class="btn btn-sm btn-danger" data-t-del="${esc(t.task_id)}" title="Delete">${icon('trash', 13)}</button>
                  </div>
                </td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    `;
  }

  function renderDeadlineCalendar(tasks) {
    const dated = tasks.filter(t => t.deadline_iso);
    if (!dated.length) return `<div class="empty-state">No tasks with deadlines to display on the deadline calendar.</div>`;
    const byDate = {};
    dated.forEach(t => {
      const d = t.deadline_iso.slice(0, 10);
      if (!byDate[d]) byDate[d] = [];
      byDate[d].push(t);
    });
    return `
      <div class="grid-3">
        ${Object.keys(byDate).sort().map(d => `
          <div class="card">
            <div class="card-head"><h3>${esc(d)}</h3><span class="badge">${byDate[d].length}</span></div>
            <div class="stack" style="gap:8px">
              ${byDate[d].map(t => `
                <div class="card card-elevated" style="padding:10px">
                  <strong>${esc(t.title)}</strong>
                  <div class="row-wrap" style="margin-top:6px">
                    <span class="badge badge-accent">${esc(t.priority)}</span>
                    <span class="badge">${esc(t.status)}</span>
                  </div>
                </div>
              `).join('')}
            </div>
          </div>
        `).join('')}
      </div>
    `;
  }

  window.MarkShell.registerPage('tasks', render);
})();

/**
 * Mark 2.0 — Automation Center Screen
 */
(() => {
  'use strict';

  const { get, post, del, esc, toast } = window.MarkAPI;
  const { icon, hydrateIcons } = window.MarkIcons;

  let activeCat = 'all'; // all | running | scheduled | completed | failed

  async function render() {
    const root = document.getElementById('view-automations');
    if (!root) return;
    root.innerHTML = `<div class="card muted">Loading Automation Center…</div>`;

    try {
      const [statusRes, runsRes, jobsRes] = await Promise.all([
        get('/api/operator/status'),
        get('/api/operator/runs'),
        get('/api/scheduler/jobs'),
      ]);
      const runs = runsRes.runs || [];
      const jobs = jobsRes.jobs || [];

      const items = [
        ...runs.map(r => ({
          kind: 'run',
          id: r.run_id,
          name: r.user_request,
          desc: r.intent || `${(r.steps || []).length} step(s)`,
          status: r.status,
          start: new Date(r.created_at * 1000).toLocaleString(),
          next: 'Immediate',
          last: new Date(r.updated_at * 1000).toLocaleString(),
          error: r.error || '',
        })),
        ...jobs.map(j => ({
          kind: 'job',
          id: j.job_id,
          name: j.name,
          desc: `${j.job_type} (${j.trigger_type})`,
          status: j.enabled ? 'scheduled' : j.status,
          start: new Date(j.created_at * 1000).toLocaleString(),
          next: j.next_run_iso || 'N/A',
          last: j.last_run_at ? new Date(j.last_run_at * 1000).toLocaleString() : 'Never',
          error: j.last_error || '',
        })),
      ];

      const filtered = items.filter(it => {
        if (activeCat === 'all') return true;
        if (activeCat === 'running') return it.status === 'running' || it.status === 'pending';
        if (activeCat === 'scheduled') return it.status === 'scheduled';
        if (activeCat === 'completed') return it.status === 'completed';
        if (activeCat === 'failed') return it.status === 'failed' || it.status === 'error' || it.status === 'cancelled';
        return true;
      });

      root.innerHTML = `
        <div class="stack">
          <div class="card">
            <div class="row-wrap" style="justify-content:space-between;margin-bottom:12px">
              <div class="row-wrap">
                <span class="badge ${statusRes.emergency_stop ? 'badge-red' : (statusRes.paused ? 'badge-amber' : 'badge-green')}">
                  ${statusRes.emergency_stop ? 'EMERGENCY STOP ACTIVE' : (statusRes.paused ? 'AUTOMATION PAUSED' : 'OPERATOR ACTIVE')}
                </span>
                <button type="button" class="btn btn-sm" id="autoPauseBtn">${statusRes.paused ? `${icon('play', 13)} Resume` : `${icon('pause', 13)} Pause`}</button>
                <button type="button" class="btn btn-sm btn-danger" id="autoStopBtn">${statusRes.emergency_stop ? 'Clear Stop' : `${icon('square', 13)} Stop All`}</button>
              </div>
              <button type="button" class="btn btn-primary" id="autoNewSchedBtn">${icon('plus', 15)} Schedule Automation</button>
            </div>
            <div class="tabs-bar" style="margin-bottom:0;border-bottom:0;padding-bottom:0">
              ${['all', 'running', 'scheduled', 'completed', 'failed'].map(c => `
                <button type="button" class="tab-pill ${activeCat === c ? 'active' : ''}" data-acat="${c}">${c.toUpperCase()}</button>
              `).join('')}
            </div>
          </div>

          ${filtered.length ? filtered.map(it => `
            <div class="card">
              <div class="row-wrap" style="justify-content:space-between">
                <div>
                  <strong>${esc(it.name)}</strong>
                  <div class="muted" style="font-size:12.5px">${esc(it.desc)}</div>
                </div>
                <span class="badge ${it.status === 'completed' ? 'badge-green' : (it.status === 'failed' || it.status === 'error' ? 'badge-red' : 'badge-blue')}">${esc(it.status)}</span>
              </div>
              <div class="row-wrap" style="margin-top:10px;font:400 11.5px var(--mono);color:var(--muted);gap:16px">
                <span>Created: ${esc(it.start)}</span>
                <span>Next: ${esc(it.next)}</span>
                <span>Last: ${esc(it.last)}</span>
              </div>
              ${it.error ? `<div style="color:var(--red);font-size:12px;margin-top:6px">${esc(it.error)}</div>` : ''}
              <div class="row-wrap" style="margin-top:10px">
                ${it.kind === 'run' ? `<button type="button" class="btn btn-sm" data-retry-run="${esc(it.id)}">${icon('refresh', 13)} Retry</button>` : ''}
                ${it.kind === 'job' ? `<button type="button" class="btn btn-sm btn-secondary" data-run-job="${esc(it.id)}">${icon('play', 13)} Run Now</button>` : ''}
                ${it.kind === 'job' ? `<button type="button" class="btn btn-sm btn-danger" data-del-job="${esc(it.id)}">${icon('trash', 13)} Cancel</button>` : ''}
              </div>
            </div>
          `).join('') : '<div class="empty-state">No automations in this category.</div>'}
        </div>
      `;

      hydrateIcons(root);

      root.querySelectorAll('[data-acat]').forEach(b => b.addEventListener('click', () => { activeCat = b.dataset.acat; render(); }));
      document.getElementById('autoNewSchedBtn')?.addEventListener('click', () => window.MarkShell.openScheduleModal(render));
      document.getElementById('autoPauseBtn')?.addEventListener('click', async () => {
        await post(statusRes.paused ? '/api/operator/resume' : '/api/operator/pause', {});
        render();
      });
      document.getElementById('autoStopBtn')?.addEventListener('click', async () => {
        await post(statusRes.emergency_stop ? '/api/operator/emergency-clear' : '/api/operator/emergency-stop', {});
        await window.MarkShell.refreshGlobalStatus();
        render();
      });
      root.querySelectorAll('[data-retry-run]').forEach(b => b.addEventListener('click', async () => {
        toast('Retrying workflow…', 'info');
        await post(`/api/operator/runs/${encodeURIComponent(b.dataset.retryRun)}/retry`, {});
        render();
      }));
      root.querySelectorAll('[data-run-job]').forEach(b => b.addEventListener('click', async () => {
        toast('Executing scheduled job…', 'info');
        await post(`/api/scheduler/jobs/${encodeURIComponent(b.dataset.runJob)}/run`, {});
        render();
      }));
      root.querySelectorAll('[data-del-job]').forEach(b => b.addEventListener('click', async () => {
        await del(`/api/scheduler/jobs/${encodeURIComponent(b.dataset.delJob)}`);
        toast('Scheduled job cancelled.', 'info');
        render();
      }));
    } catch (err) {
      root.innerHTML = `<div class="card">Failed loading automations: ${esc(err.message)}</div>`;
    }
  }

  window.MarkShell.registerPage('automations', render);
})();

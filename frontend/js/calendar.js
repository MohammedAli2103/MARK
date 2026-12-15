/**
 * Mark 2.0 — Calendar Screen (Month / Week / Day views + Local Events + Task Deadlines + Google Calendar)
 */
(() => {
  'use strict';

  const { get, esc } = window.MarkAPI;
  const { icon, hydrateIcons } = window.MarkIcons;

  let calView = 'month'; // month | week | day
  let cursorDate = new Date();

  function ymd(d) {
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
  }

  async function render() {
    const root = document.getElementById('view-calendar');
    if (!root) return;
    root.innerHTML = `<div class="card muted">Loading Calendar…</div>`;

    try {
      const data = await get('/api/calendar/events?days_ahead=60');
      const localEvents = data.local_events || [];
      const taskDeadlines = data.task_deadlines || [];
      const googleEvents = data.google_events || [];
      const allItems = [...localEvents, ...taskDeadlines, ...googleEvents];

      const gBadge = data.google_configured
        ? `<span class="badge badge-green">Google Calendar Connected</span>`
        : `<span class="badge badge-amber" title="${esc(data.google_error || '')}">Google Calendar Not Connected (Local Mode)</span>`;

      let gridHtml = '';
      if (calView === 'month') gridHtml = renderMonth(allItems);
      else if (calView === 'week') gridHtml = renderWeek(allItems);
      else gridHtml = renderDay(allItems);

      const upcoming = allItems
        .filter(x => x.start_iso)
        .sort((a, b) => String(a.start_iso).localeCompare(String(b.start_iso)))
        .slice(0, 10);

      root.innerHTML = `
        <div class="stack">
          <div class="card">
            <div class="row-wrap" style="justify-content:space-between">
              <div class="row-wrap">
                <button type="button" class="btn btn-sm" id="calPrevBtn">${icon('chevron-left', 15)}</button>
                <strong style="min-width:160px;text-align:center">${esc(cursorDate.toLocaleDateString(undefined, { month: 'long', year: 'numeric' }))}</strong>
                <button type="button" class="btn btn-sm" id="calNextBtn">${icon('chevron-right', 15)}</button>
                <button type="button" class="btn btn-sm" id="calTodayBtn">Today</button>
              </div>
              <div class="row-wrap">
                ${gBadge}
                <button type="button" class="btn btn-sm ${calView === 'month' ? 'btn-secondary' : ''}" data-cview="month">Month</button>
                <button type="button" class="btn btn-sm ${calView === 'week' ? 'btn-secondary' : ''}" data-cview="week">Week</button>
                <button type="button" class="btn btn-sm ${calView === 'day' ? 'btn-secondary' : ''}" data-cview="day">Day</button>
                <button type="button" class="btn btn-primary" id="calAddEventBtn">${icon('plus', 15)} New Event</button>
              </div>
            </div>
            <div class="row-wrap" style="margin-top:10px;font-size:12px">
              <span class="badge badge-accent">Local Event</span>
              <span class="badge badge-amber">Task Deadline</span>
              <span class="badge badge-blue">Google Calendar</span>
            </div>
          </div>

          <div class="card">${gridHtml}</div>

          <div class="card">
            <div class="card-head"><h3>Upcoming Schedule &amp; Deadlines</h3></div>
            ${upcoming.length ? upcoming.map(it => `
              <div class="row-wrap" style="justify-content:space-between;padding:8px 0;border-bottom:1px solid var(--border)">
                <div>
                  <strong>${esc(it.title)}</strong>
                  <div class="muted" style="font:400 11.5px var(--mono)">${esc(it.start_iso)}</div>
                </div>
                <span class="badge ${it.source === 'google_calendar' ? 'badge-blue' : (it.source === 'task_deadline' ? 'badge-amber' : 'badge-accent')}">${esc(it.source)}</span>
              </div>
            `).join('') : '<div class="empty-state">No upcoming events or deadlines.</div>'}
          </div>
        </div>
      `;

      hydrateIcons(root);

      document.getElementById('calPrevBtn')?.addEventListener('click', () => {
        if (calView === 'month') cursorDate.setMonth(cursorDate.getMonth() - 1);
        else if (calView === 'week') cursorDate.setDate(cursorDate.getDate() - 7);
        else cursorDate.setDate(cursorDate.getDate() - 1);
        render();
      });
      document.getElementById('calNextBtn')?.addEventListener('click', () => {
        if (calView === 'month') cursorDate.setMonth(cursorDate.getMonth() + 1);
        else if (calView === 'week') cursorDate.setDate(cursorDate.getDate() + 7);
        else cursorDate.setDate(cursorDate.getDate() + 1);
        render();
      });
      document.getElementById('calTodayBtn')?.addEventListener('click', () => { cursorDate = new Date(); render(); });
      document.getElementById('calAddEventBtn')?.addEventListener('click', () => window.MarkShell.openEventModal(null, render));
      root.querySelectorAll('[data-cview]').forEach(b => b.addEventListener('click', () => { calView = b.dataset.cview; render(); }));

      root.querySelectorAll('[data-local-eid]').forEach(chip => chip.addEventListener('click', () => {
        const found = localEvents.find(x => x.event_id === chip.dataset.localEid);
        if (found) window.MarkShell.openEventModal(found, render);
      }));
    } catch (err) {
      root.innerHTML = `<div class="card">Failed loading calendar: ${esc(err.message)}</div>`;
    }
  }

  function chipHtml(it) {
    const cls = it.source === 'google_calendar' ? 'google' : (it.source === 'task_deadline' ? 'task' : 'local');
    const attr = it.source === 'local' ? `data-local-eid="${esc(it.event_id)}"` : '';
    return `<div class="cal-chip ${cls}" ${attr} title="${esc(it.title)} (${esc(it.source)})">${esc(it.title)}</div>`;
  }

  function renderMonth(items) {
    const y = cursorDate.getFullYear();
    const m = cursorDate.getMonth();
    const first = new Date(y, m, 1);
    const startOffset = first.getDay();
    const startDate = new Date(y, m, 1 - startOffset);
    const todayStr = ymd(new Date());
    const headers = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'].map(d => `<div class="cal-day-hdr">${d}</div>`).join('');
    const cells = [];
    for (let i = 0; i < 42; i++) {
      const d = new Date(startDate);
      d.setDate(startDate.getDate() + i);
      const dStr = ymd(d);
      const dayItems = items.filter(it => String(it.start_iso || '').slice(0, 10) === dStr);
      cells.push(`
        <div class="cal-cell ${dStr === todayStr ? 'today' : ''} ${d.getMonth() !== m ? 'outside' : ''}">
          <span class="cal-cell-num">${d.getDate()}</span>
          ${dayItems.slice(0, 3).map(chipHtml).join('')}
        </div>
      `);
    }
    return `<div class="cal-grid">${headers}${cells.join('')}</div>`;
  }

  function renderWeek(items) {
    const start = new Date(cursorDate);
    start.setDate(cursorDate.getDate() - cursorDate.getDay());
    const days = [];
    for (let i = 0; i < 7; i++) {
      const d = new Date(start);
      d.setDate(start.getDate() + i);
      const dStr = ymd(d);
      const dayItems = items.filter(it => String(it.start_iso || '').slice(0, 10) === dStr);
      days.push(`
        <div class="cal-cell" style="min-height:220px">
          <strong style="font-size:12px">${esc(d.toLocaleDateString(undefined, { weekday: 'short', month: 'short', day: 'numeric' }))}</strong>
          ${dayItems.map(chipHtml).join('') || '<span class="muted" style="font-size:11px">Free</span>'}
        </div>
      `);
    }
    return `<div class="cal-grid">${days.join('')}</div>`;
  }

  function renderDay(items) {
    const dStr = ymd(cursorDate);
    const dayItems = items.filter(it => String(it.start_iso || '').slice(0, 10) === dStr);
    return `
      <div class="stack">
        <h3 style="margin:0">${esc(cursorDate.toDateString())}</h3>
        ${dayItems.length ? dayItems.map(it => `
          <div class="card card-elevated">
            <div class="row-wrap" style="justify-content:space-between">
              <strong>${esc(it.title)}</strong>
              <span class="badge">${esc(it.source)}</span>
            </div>
            <div class="muted" style="font:400 12px var(--mono);margin-top:4px">${esc(it.start_iso)}</div>
          </div>
        `).join('') : '<div class="empty-state">No events or deadlines for this day.</div>'}
      </div>
    `;
  }

  window.MarkShell.registerPage('calendar', render);
})();

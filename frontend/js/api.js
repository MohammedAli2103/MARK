/**
 * Mark 2.0 — Centralized Backend API Client
 */
(() => {
  'use strict';

  const state = {
    online: false,
    model: 'qwen3.5:4b',
    emergencyStop: false,
    paused: false,
    unreadAlerts: 0,
    pendingApprovals: 0,
  };

  async function req(url, opts = {}) {
    const controller = new AbortController();
    const timeoutMs = opts.timeoutMs || 25000;
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(url, {
        cache: 'no-store',
        ...opts,
        signal: opts.signal || controller.signal,
        headers: {
          ...(opts.body && typeof opts.body === 'string' ? { 'Content-Type': 'application/json' } : {}),
          ...(opts.headers || {}),
        },
      });
      const text = await res.text();
      let data = {};
      try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
      if (!res.ok) {
        const err = new Error(data.error || `HTTP ${res.status}`);
        err.status = res.status;
        err.data = data;
        throw err;
      }
      return data;
    } finally {
      clearTimeout(timer);
    }
  }

  const get = (url, timeoutMs) => req(url, { method: 'GET', timeoutMs });
  const post = (url, body = {}, timeoutMs) => req(url, { method: 'POST', body: JSON.stringify(body), timeoutMs });
  const put = (url, body = {}, timeoutMs) => req(url, { method: 'PUT', body: JSON.stringify(body), timeoutMs });
  const del = (url, timeoutMs) => req(url, { method: 'DELETE', timeoutMs });

  function esc(s) {
    return String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function toast(message, kind = 'info') {
    let wrap = document.getElementById('toastContainer');
    if (!wrap) {
      wrap = document.createElement('div');
      wrap.id = 'toastContainer';
      wrap.className = 'toast-container';
      document.body.appendChild(wrap);
    }
    const item = document.createElement('div');
    item.className = `toast toast-${kind}`;
    item.textContent = message;
    wrap.appendChild(item);
    setTimeout(() => {
      item.classList.add('fade-out');
      setTimeout(() => item.remove(), 250);
    }, 3600);
  }

  function formatBytes(bytes) {
    const b = Number(bytes || 0);
    if (b < 1024) return `${b} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    return `${(b / (1024 * 1024)).toFixed(1)} MB`;
  }

  window.MarkAPI = {
    state,
    req,
    get,
    post,
    put,
    del,
    esc,
    toast,
    formatBytes,
  };
})();

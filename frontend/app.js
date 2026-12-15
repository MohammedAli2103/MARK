/**
 * MARK — Holo Table V3 Production HUD Controller
 * Autonomous neural interface connecting real backend services:
 * - Ollama (Qwen 3.5 4B)
 * - Faster-Whisper (speech transcription)
 * - Kokoro-82M (neural voice synthesis)
 * - Continuous Hands-Free Session Manager
 */

(() => {
  'use strict';

  /* ════════════════════════════════════════════════════════════
     1. SELECTORS & DOM REFS
     ════════════════════════════════════════════════════════════ */
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const NS = 'http://www.w3.org/2000/svg';

  const els = {
    live: $('#live'),
    connPill: $('#conn'),
    connTxt: $('#connTxt'),
    hfBtn: $('#hf'),
    headphonesBtn: $('#headphonesBtn'),
    alwaysSearchBtn: $('#alwaysSearchBtn'),
    clearBtn: $('#clear'),

    // User Column
    youTag: $('#youTag'),
    youCount: $('#youCount'),
    youStream: $('#youStream'),
    liveCaptureCard: $('#liveCaptureCard'),
    captureTitle: $('#captureTitle'),
    liveTranscript: $('#liveTranscript'),
    liveTent: $('#liveTent'),
    stopListen: $('#stopListen'),
    cancelListen: $('#cancelListen'),

    // Stage SVG Elements
    holo: $('#holo'),
    floor: $('#floor'),
    padrings: $('#padrings'),
    parts: $('#parts'),
    bars: $('#bars'),
    lat: $('#lat'),
    meridians: $('#meridians'),
    mesh: $('#mesh'),
    spikes: $('#spikes'),
    think: $('#think'),
    prog: $('#prog'),
    nodes: $('#nodes'),
    label: $('#label'),
    sub: $('#sub'),
    pipeStt: $('#pipeStt'),
    pipeWeb: $('#pipeWeb'),
    pipeLlm: $('#pipeLlm'),
    pipeTts: $('#pipeTts'),
    pipeSttText: $('#pipeSttText'),
    pipeWebText: $('#pipeWebText'),
    pipeLlmText: $('#pipeLlmText'),
    pipeTtsText: $('#pipeTtsText'),

    // Mark Column
    markTag: $('#markTag'),
    markMeta: $('#markMeta'),
    markStream: $('#markStream'),
    liveSearchCard: $('#liveSearchCard'),
    searchCardTitle: $('#searchCardTitle'),
    searchCardDesc: $('#searchCardDesc'),
    liveThinkingCard: $('#liveThinkingCard'),
    liveSpeakingCard: $('#liveSpeakingCard'),
    speakingStatusText: $('#speakingStatusText'),
    liveOfflineCard: $('#liveOfflineCard'),
    offlineStatusDot: $('#offlineStatusDot'),
    offlineTitle: $('#offlineTitle'),
    offlineDesc: $('#offlineDesc'),
    recoveryProgress: $('#recoveryProgress'),
    offlineDiagnostics: $('#offlineDiagnostics'),
    diagnosticCategory: $('#diagnosticCategory'),
    diagnosticSummary: $('#diagnosticSummary'),
    diagnosticRemediation: $('#diagnosticRemediation'),
    diagnosticLogs: $('#diagnosticLogs'),
    copyDiagBtn: $('#copyDiagBtn'),
    toggleDiagBtn: $('#toggleDiagBtn'),
    reconnect: $('#reconnect'),
    interrupt: $('#interrupt'),
    stopThink: $('#stopThink'),
    task: $('#task'),
    perm: $('#perm'),
    permInfo: $('#permInfo'),
    permAllowOnce: $('#permAllowOnce'),
    permAllowTask: $('#permAllowTask'),
    permDeny: $('#permDeny'),

    // Footer Composer
    form: $('#form'),
    msg: $('#msg'),
    sendBtn: $('#sendBtn'),
    mic: $('#mic'),

    // Multimodal Upload Elements
    dropOverlay: $('#dropOverlay'),
    uploadProgressBar: $('#uploadProgressBar'),
    uploadProgressFill: $('#uploadProgressFill'),
    attachedFiles: $('#attachedFiles'),
    fileInput: $('#fileInput'),
    attachBtn: $('#attachBtn'),
  };

  const mk = (n, a = {}, p) => {
    const e = document.createElementNS(NS, n);
    for (const k in a) e.setAttribute(k, a[k]);
    if (p) p.appendChild(e);
    return e;
  };

  const reduced = matchMedia('(prefers-reduced-motion: reduce)');

  function formatTime() {
    const now = new Date();
    return now.toTimeString().slice(0, 5);
  }

  /* ════════════════════════════════════════════════════════════
     1B. CONNECTION STATE MACHINE & PROCESS SUPERVISION
     ════════════════════════════════════════════════════════════ */
  const ConnectionState = {
    CONNECTING: 'CONNECTING',
    CONNECTED: 'CONNECTED',
    CONNECTION_LOST: 'CONNECTION_LOST',
    RESTARTING_BACKEND: 'RESTARTING_BACKEND',
    INITIALIZING_BACKEND: 'INITIALIZING_BACKEND',
    RECONNECTING: 'RECONNECTING',
    RECOVERY_FAILED: 'RECOVERY_FAILED',
    DISCONNECTED: 'DISCONNECTED',
    ERROR: 'ERROR',
  };
  let currentConnState = ConnectionState.CONNECTING;

  function setConnectionState(state, details = '') {
    currentConnState = state;
    if (!els.connPill || !els.connTxt) return;

    els.connPill.classList.remove(
      'connecting', 'connected', 'disconnected', 'error', 'offline',
      'lost', 'restarting', 'initializing', 'reconnecting', 'failed'
    );

    if (els.liveOfflineCard) {
      els.liveOfflineCard.classList.remove('recovering', 'initializing', 'failed');
    }

    switch (state) {
      case ConnectionState.CONNECTING:
        els.connPill.classList.add('connecting');
        els.connTxt.textContent = details ? `CONNECTING · ${details.toUpperCase()}` : 'CONNECTING';
        if (els.liveOfflineCard) els.liveOfflineCard.hidden = true;
        break;

      case ConnectionState.CONNECTED:
        els.connPill.classList.add('connected');
        els.connTxt.textContent = details ? `CONNECTED // ${details.toUpperCase()}` : `CONNECTED // ${Backend.model.toUpperCase()}`;
        if (els.liveOfflineCard) els.liveOfflineCard.hidden = true;
        if (els.recoveryProgress) els.recoveryProgress.hidden = true;
        if (els.offlineDiagnostics) els.offlineDiagnostics.hidden = true;
        if (els.toggleDiagBtn) els.toggleDiagBtn.hidden = true;
        if (els.reconnect) {
          els.reconnect.disabled = false;
          els.reconnect.textContent = 'Reconnect';
        }
        break;

      case ConnectionState.CONNECTION_LOST:
      case ConnectionState.DISCONNECTED:
        els.connPill.classList.add(state === ConnectionState.CONNECTION_LOST ? 'lost' : 'disconnected', 'offline');
        els.connTxt.textContent = state === ConnectionState.CONNECTION_LOST ? 'CONNECTION LOST' : 'DISCONNECTED';
        if (els.liveOfflineCard) {
          els.liveOfflineCard.hidden = false;
          if (els.offlineStatusDot) {
            els.offlineStatusDot.className = 'status-dot red';
          }
          if (els.offlineTitle) {
            els.offlineTitle.textContent = state === ConnectionState.CONNECTION_LOST ? 'CONNECTION LOST' : 'BACKEND DISCONNECTED';
          }
          if (els.offlineDesc) {
            els.offlineDesc.textContent = details || 'Unable to connect to the Mark backend service on 127.0.0.1:8765.';
          }
        }
        if (els.recoveryProgress) els.recoveryProgress.hidden = true;
        if (els.reconnect) {
          els.reconnect.disabled = false;
          els.reconnect.textContent = 'Reconnect';
        }
        break;

      case ConnectionState.RESTARTING_BACKEND:
        els.connPill.classList.add('restarting');
        els.connTxt.textContent = 'RESTARTING BACKEND';
        if (els.liveOfflineCard) {
          els.liveOfflineCard.hidden = false;
          els.liveOfflineCard.classList.add('recovering');
          if (els.offlineStatusDot) {
            els.offlineStatusDot.className = 'status-dot gold pulsing';
          }
          if (els.offlineTitle) {
            els.offlineTitle.textContent = 'RESTARTING BACKEND';
          }
          if (els.offlineDesc) {
            els.offlineDesc.textContent = details || 'Initiating backend process recovery via local process supervisor...';
          }
        }
        if (els.recoveryProgress) els.recoveryProgress.hidden = false;
        if (els.reconnect) {
          els.reconnect.disabled = true;
          els.reconnect.textContent = 'Restarting...';
        }
        break;

      case ConnectionState.INITIALIZING_BACKEND:
        els.connPill.classList.add('initializing');
        els.connTxt.textContent = 'INITIALIZING BACKEND';
        if (els.liveOfflineCard) {
          els.liveOfflineCard.hidden = false;
          els.liveOfflineCard.classList.add('initializing');
          if (els.offlineStatusDot) {
            els.offlineStatusDot.className = 'status-dot cyan pulsing';
          }
          if (els.offlineTitle) {
            els.offlineTitle.textContent = 'INITIALIZING BACKEND';
          }
          if (els.offlineDesc) {
            els.offlineDesc.textContent = details || 'Mark backend is initializing local neural models and engines...';
          }
        }
        if (els.recoveryProgress) els.recoveryProgress.hidden = false;
        if (els.reconnect) {
          els.reconnect.disabled = true;
          els.reconnect.textContent = 'Initializing...';
        }
        break;

      case ConnectionState.RECONNECTING:
        els.connPill.classList.add('reconnecting');
        els.connTxt.textContent = 'RECONNECTING';
        if (els.liveOfflineCard) {
          els.liveOfflineCard.hidden = false;
          els.liveOfflineCard.classList.add('initializing');
          if (els.offlineStatusDot) {
            els.offlineStatusDot.className = 'status-dot cyan pulsing';
          }
          if (els.offlineTitle) {
            els.offlineTitle.textContent = 'RECONNECTING';
          }
          if (els.offlineDesc) {
            els.offlineDesc.textContent = details || 'Verifying health check and re-establishing HUD telemetry...';
          }
        }
        if (els.recoveryProgress) els.recoveryProgress.hidden = false;
        if (els.reconnect) {
          els.reconnect.disabled = true;
          els.reconnect.textContent = 'Reconnecting...';
        }
        break;

      case ConnectionState.RECOVERY_FAILED:
        els.connPill.classList.add('failed');
        els.connTxt.textContent = 'RECOVERY FAILED';
        if (els.liveOfflineCard) {
          els.liveOfflineCard.hidden = false;
          els.liveOfflineCard.classList.add('failed');
          if (els.offlineStatusDot) {
            els.offlineStatusDot.className = 'status-dot red';
          }
          if (els.offlineTitle) {
            els.offlineTitle.textContent = 'RECOVERY FAILED';
          }
          if (els.offlineDesc) {
            els.offlineDesc.textContent = details || 'Automatic self-recovery could not initialize the backend process.';
          }
        }
        if (els.recoveryProgress) els.recoveryProgress.hidden = true;
        if (els.reconnect) {
          els.reconnect.disabled = false;
          els.reconnect.textContent = 'Retry Recovery';
        }
        break;

      case ConnectionState.ERROR:
        els.connPill.classList.add('error', 'offline');
        els.connTxt.textContent = details ? `ERROR // ${details.toUpperCase()}` : 'ERROR';
        if (els.liveOfflineCard) {
          els.liveOfflineCard.hidden = false;
          if (els.offlineStatusDot) {
            els.offlineStatusDot.className = 'status-dot red pulsing';
          }
          if (els.offlineTitle) {
            els.offlineTitle.textContent = 'BACKEND ERROR';
          }
          if (els.offlineDesc) {
            els.offlineDesc.textContent = details || 'Backend encountered an unexpected error.';
          }
        }
        if (els.recoveryProgress) els.recoveryProgress.hidden = true;
        if (els.reconnect) {
          els.reconnect.disabled = false;
          els.reconnect.textContent = 'Reconnect';
        }
        break;
    }

    // Synchronize input availability
    const isOffline = (
      currentConnState === ConnectionState.DISCONNECTED ||
      currentConnState === ConnectionState.CONNECTION_LOST ||
      currentConnState === ConnectionState.ERROR ||
      currentConnState === ConnectionState.RECOVERY_FAILED ||
      currentConnState === ConnectionState.RESTARTING_BACKEND ||
      currentConnState === ConnectionState.INITIALIZING_BACKEND ||
      currentConnState === ConnectionState.RECONNECTING
    );
    if (els.msg) {
      els.msg.disabled = isOffline;
      if (isOffline) {
        els.msg.placeholder = (currentConnState === ConnectionState.RESTARTING_BACKEND || currentConnState === ConnectionState.INITIALIZING_BACKEND || currentConnState === ConnectionState.RECONNECTING)
          ? 'Backend recovering: please wait…'
          : 'Backend disconnected: reconnect to send';
      } else {
        els.msg.placeholder = 'Say “Hey Mark”, ask about an attached file, or type here…';
      }
    }
    if (els.sendBtn) {
      els.sendBtn.disabled = isOffline;
    }
  }

  /* ════════════════════════════════════════════════════════════
     1C. BACKEND SELF-RECOVERY & DIAGNOSTICS HANDLER
     ════════════════════════════════════════════════════════════ */
  let isRecoveryInProgress = false;
  let autoRecoveryCount = 0;
  const MAX_AUTO_RECOVERIES = 3;

  function renderDiagnostics(diagnostic, logs) {
    if (!els.offlineDiagnostics) return;
    els.offlineDiagnostics.hidden = false;
    if (els.toggleDiagBtn) {
      els.toggleDiagBtn.hidden = false;
      els.toggleDiagBtn.textContent = 'Hide Diagnostics';
    }
    if (diagnostic) {
      if (els.diagnosticCategory) els.diagnosticCategory.textContent = diagnostic.category || 'SYSTEM DIAGNOSTICS';
      if (els.diagnosticSummary) els.diagnosticSummary.textContent = diagnostic.summary || 'Backend process failed to start.';
      if (els.diagnosticRemediation) {
        els.diagnosticRemediation.textContent = diagnostic.remediation ? `Remediation: ${diagnostic.remediation}` : '';
      }
    }
    if (logs && els.diagnosticLogs) {
      const logLines = Array.isArray(logs) ? logs.join('\n') : String(logs);
      els.diagnosticLogs.textContent = logLines || 'No recent logs available.';
    }
  }

  async function fetchSupervisorDiagnostics() {
    try {
      const res = await fetch('http://127.0.0.1:8766/api/supervisor/logs', {
        headers: { 'Content-Type': 'application/json' },
        signal: (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) ? AbortSignal.timeout(3000) : null
      });
      if (res.ok) {
        const data = await res.json();
        renderDiagnostics(data.diagnostics, data.logs);
      }
    } catch {}
  }

  async function attemptBackendRecovery(isManual = false) {
    if (isRecoveryInProgress) return false;
    isRecoveryInProgress = true;

    if (isManual) {
      autoRecoveryCount = 0;
    }

    try {
      // Step 1: Probe backend directly first (it might already be healthy)
      setConnectionState(ConnectionState.RECONNECTING, 'Probing backend health...');
      const alreadyHealthy = await Backend.checkHealth();
      if (alreadyHealthy) {
        setConnectionState(ConnectionState.CONNECTED, Backend.model);
        setState('idle', 'Backend connected');
        isRecoveryInProgress = false;
        return true;
      }

      // Step 2: Only restart if user explicitly clicked Reconnect (never auto-kill/restart running backend)
      if (!isManual) {
        isRecoveryInProgress = false;
        return false;
      }

      // Check if supervisor is reachable on 127.0.0.1:8766
      setConnectionState(ConnectionState.RESTARTING_BACKEND, 'Connecting to Process Supervisor...');
      let supervisorReady = false;
      try {
        const sig = (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) ? AbortSignal.timeout(2000) : null;
        const sRes = await fetch('http://127.0.0.1:8766/api/supervisor/health', { signal: sig });
        supervisorReady = sRes.ok;
      } catch {
        supervisorReady = false;
      }

      if (!supervisorReady) {
        setConnectionState(ConnectionState.RECOVERY_FAILED, 'Process Supervisor is offline on 127.0.0.1:8766.');
        if (els.offlineDesc) {
          els.offlineDesc.textContent = 'Process Supervisor is not running. Please start Mark from the terminal: python launcher.py';
        }
        isRecoveryInProgress = false;
        return false;
      }

      // Step 3: Trigger user-authorized backend restart via supervisor
      setConnectionState(ConnectionState.RESTARTING_BACKEND, 'Restarting backend process on 127.0.0.1:8765...');
      let restartData = {};
      try {
        const restartSig = (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) ? AbortSignal.timeout(35000) : null;
        const rRes = await fetch('http://127.0.0.1:8766/api/supervisor/restart', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ explicit_user_action: true, reason: 'manual_ui_reconnect' }),
          signal: restartSig,
        });
        restartData = await rRes.json().catch(() => ({}));
      } catch (e) {
        restartData = { status: 'error', error: e.message || 'Network timeout during restart command' };
      }

      if (restartData.status === 'rate_limited') {
        const cooldown = restartData.cooldown_remaining || 15;
        setConnectionState(ConnectionState.RECOVERY_FAILED, `Restart rate-limited. Cooling down for ${cooldown}s to prevent restart loops.`);
        fetchSupervisorDiagnostics();
        isRecoveryInProgress = false;
        return false;
      }

      if (restartData.status === 'failed' || restartData.status === 'error') {
        setConnectionState(ConnectionState.RECOVERY_FAILED, restartData.error || 'Supervisor reported backend restart failure.');
        if (restartData.diagnostic || restartData.logs) {
          renderDiagnostics(restartData.diagnostic, restartData.logs);
        } else {
          fetchSupervisorDiagnostics();
        }
        isRecoveryInProgress = false;
        return false;
      }

      // Step 4: Backend process started; wait and poll readiness
      setConnectionState(ConnectionState.INITIALIZING_BACKEND, 'Pre-warming models & engines...');
      const pollStart = Date.now();
      let isUp = false;

      while (Date.now() - pollStart < 30000) {
        setConnectionState(ConnectionState.RECONNECTING, 'Finalizing connection...');
        const ok = await Backend.checkHealth();
        if (ok) {
          isUp = true;
          break;
        }
        await new Promise(r => setTimeout(r, 650));
      }

      if (isUp) {
        setConnectionState(ConnectionState.CONNECTED, Backend.model);
        setState('idle', 'Backend restored');
        autoRecoveryCount = 0;
        isRecoveryInProgress = false;
        return true;
      } else {
        setConnectionState(ConnectionState.RECOVERY_FAILED, 'Backend initialization timed out.');
        fetchSupervisorDiagnostics();
        isRecoveryInProgress = false;
        return false;
      }
    } catch (err) {
      setConnectionState(ConnectionState.RECOVERY_FAILED, err.message || 'Recovery failed.');
      fetchSupervisorDiagnostics();
      isRecoveryInProgress = false;
      return false;
    } finally {
      isRecoveryInProgress = false;
      if (els.reconnect) els.reconnect.disabled = false;
    }
  }

  /* ════════════════════════════════════════════════════════════
     2. BACKEND API ADAPTER
     ════════════════════════════════════════════════════════════ */
  const Backend = {
    isOnline: false,
    model: 'Qwen 3.5 4B',

    async checkHealth(signal) {
      try {
        const timeoutSig = (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) ? AbortSignal.timeout(3000) : null;
        const res = await fetch('/api/health', { signal: signal || timeoutSig, cache: 'no-store' });
        if (!res.ok) {
          this.isOnline = false;
          setConnectionState(ConnectionState.ERROR, `HTTP ${res.status}`);
          return false;
        }
        const data = await res.json();
        if (data && data.status === 'ok') {
          this.isOnline = true;
          if (data.model) this.model = data.model;
          setConnectionState(ConnectionState.CONNECTED, this.model);
          return true;
        } else {
          this.isOnline = false;
          setConnectionState(ConnectionState.ERROR, 'UNHEALTHY');
          return false;
        }
      } catch (err) {
        this.isOnline = false;
        setConnectionState(ConnectionState.DISCONNECTED);
        return false;
      }
    },

    async uploadFile(file, onProgress) {
      const formData = new FormData();
      formData.append('file', file, file.name);

      return new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open('POST', '/api/upload');

        if (xhr.upload && typeof onProgress === 'function') {
          xhr.upload.onprogress = (evt) => {
            if (evt.lengthComputable) {
              const pct = Math.round((evt.loaded / evt.total) * 100);
              onProgress(pct);
            }
          };
        }

        xhr.onload = () => {
          if (xhr.status >= 200 && xhr.status < 300) {
            try {
              const data = JSON.parse(xhr.responseText);
              resolve(data);
            } catch (err) {
              reject(new Error('Invalid JSON response from upload endpoint'));
            }
          } else {
            let msg = `Upload failed with status ${xhr.status}`;
            try {
              const err = JSON.parse(xhr.responseText);
              if (err.error) msg = err.error;
            } catch {}
            reject(new Error(msg));
          }
        };

        xhr.onerror = () => reject(new Error('Network error during file upload'));
        xhr.onabort = () => reject(new Error('Upload aborted'));
        xhr.send(formData);
      });
    },

    async ask(message, history = [], onChunk = null, signal, fileIds = [], alwaysSearch = false) {
      const isStreaming = typeof onChunk === 'function';
      const postPayload = { message, history, stream: isStreaming, always_search: !!alwaysSearch };
      if (Array.isArray(fileIds) && fileIds.length > 0) {
        postPayload.file_ids = fileIds;
      }
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(postPayload),
        signal,
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${res.status}`);
      }

      if (isStreaming && res.body) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let fullReply = '';
        let artifactData = null;
        let docsData = null;
        let sourcesData = null;
        let activeTurnId = null;
        let buf = '';

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split('\n\n');
          buf = lines.pop() || '';

          for (const line of lines) {
            const clean = line.replace(/^data:\s*/, '').trim();
            if (!clean) continue;
            try {
              const parsed = jsonParseSafe(clean);
              if (parsed.turn_id !== undefined && parsed.turn_id !== null) {
                activeTurnId = parsed.turn_id;
                AudioController.setTurnId(parsed.turn_id);
              }
              if (parsed.type === 'lifecycle') {
                if (parsed.stage === 'CONTINUING') {
                  setState('thinking', 'Continuing response generation…');
                } else if (parsed.stage === 'VERIFYING') {
                  setState('thinking', 'Verifying output and checking tests…');
                }
                onChunk('', fullReply, { type: 'lifecycle', stage: parsed.stage, metadata: parsed.metadata, turn_id: parsed.turn_id, response_id: parsed.response_id });
              } else if (parsed.type === 'search_start') {
                onChunk('', fullReply, { type: 'search_start', query: parsed.query, message: parsed.message, turn_id: parsed.turn_id });
              } else if (parsed.type === 'search_done') {
                if (parsed.sources) sourcesData = parsed.sources;
                onChunk('', fullReply, { type: 'search_done', query: parsed.query, count: parsed.count, sources: parsed.sources, message: parsed.message, turn_id: parsed.turn_id });
              } else if (parsed.type === 'search_error') {
                onChunk('', fullReply, { type: 'search_error', error: parsed.error, message: parsed.message, turn_id: parsed.turn_id });
              } else if (parsed.type === 'task_progress') {
                onChunk('', fullReply, { type: 'task_progress', message: parsed.message, stage: parsed.stage, turn_id: parsed.turn_id });
              } else if (parsed.type === 'progress') {
                onChunk('', fullReply, { type: 'progress', message: parsed.message, stage: parsed.stage, turn_id: parsed.turn_id });
              } else if (parsed.type === 'artifact') {
                fullReply = parsed.reply || fullReply;
                artifactData = parsed.artifact;
                if (parsed.documents) docsData = parsed.documents;
                onChunk('', fullReply, { type: 'artifact', artifact: parsed.artifact, turn_id: parsed.turn_id });
              } else if (parsed.type === 'error') {
                fullReply = parsed.reply || parsed.error || fullReply;
                onChunk('', fullReply, { type: 'error', error: parsed.error, turn_id: parsed.turn_id });
              } else if (parsed.type === 'sentence' && parsed.sentence) {
                onChunk('', fullReply, { type: 'sentence', sentence: parsed.sentence, emotion_style: parsed.emotion_style, turn_id: parsed.turn_id });
              } else if (parsed.token) {
                fullReply += parsed.token;
                onChunk(parsed.token, fullReply, { turn_id: parsed.turn_id });
              } else if (parsed.done && parsed.reply) {
                fullReply = parsed.reply;
                if (parsed.artifact) artifactData = parsed.artifact;
                if (parsed.documents) docsData = parsed.documents;
                if (parsed.sources) sourcesData = parsed.sources;
              }
            } catch {}
          }
        }
        return { reply: fullReply, artifact: artifactData, documents: docsData, sources: sourcesData, turn_id: activeTurnId };
      } else {
        const data = await res.json();
        if (data.turn_id !== undefined && data.turn_id !== null) {
          AudioController.setTurnId(data.turn_id);
        }
        return { reply: data.reply || '', artifact: data.artifact || null, documents: data.documents || [], sources: data.sources || [], turn_id: data.turn_id };
      }
    },

    async setHeadphonesMode(enabled) {
      try {
        const res = await fetch('/api/voice/headphones', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled: !!enabled }),
        });
        return await res.json();
      } catch (e) {
        return { error: String(e) };
      }
    },

    async getVoiceStatus(signal) {
      const timeoutSig = (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) ? AbortSignal.timeout(3000) : null;
      const res = await fetch('/api/voice/status', { signal: signal || timeoutSig, cache: 'no-store' });
      if (!res.ok) throw new Error(`Voice status returned HTTP ${res.status}`);
      return await res.json();
    },

    async getStatus(signal) {
      const res = await fetch('/api/status', { signal, cache: 'no-store' });
      if (!res.ok) throw new Error(`Status check returned HTTP ${res.status}`);
      return await res.json();
    },

    async cancelGeneration(signal) {
      const res = await fetch('/api/cancel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
        signal,
      });
      if (!res.ok) throw new Error('Cancellation request failed');
      return await res.json();
    },

    async toggleHandsFree(enabled, signal) {
      const res = await fetch('/api/voice/toggle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled }),
        signal,
      });
      if (!res.ok) throw new Error('Toggle failed');
      return await res.json();
    },

    async triggerVoice(signal) {
      try {
        await fetch('/api/voice/trigger', { method: 'POST', signal });
      } catch {}
    },

    async stopVoice(signal) {
      try {
        await fetch('/api/voice/stop', { method: 'POST', signal });
      } catch {}
    },

    async stopSpeaking(signal) {
      try {
        await fetch('/api/voice/stop-speaking', { method: 'POST', signal });
      } catch {}
    },

    async interrupt(signal) {
      try {
        const res = await fetch('/api/interrupt', { method: 'POST', signal });
        const data = await res.json();
        if (data && data.turn_id !== undefined && data.turn_id !== null) {
          AudioController.setTurnId(data.turn_id);
        }
        return data;
      } catch {}
    },

    async clearChat(signal) {
      try {
        await fetch('/api/chat/clear', { method: 'POST', signal });
      } catch {}
    },
  };

  function jsonParseSafe(str) {
    try {
      return JSON.parse(str);
    } catch {
      return {};
    }
  }

  /* ════════════════════════════════════════════════════════════
     3. STATE MACHINE
     ════════════════════════════════════════════════════════════ */
  const STATES = {
    idle: {
      label: 'IDLE',
      sub: 'Waiting for “Hey Mark”',
      stage: null,
      live: 'Mark is on standby',
    },
    listening: {
      label: 'LISTENING',
      sub: 'Listening for your command',
      stage: 'stt',
      live: 'Mark is listening',
    },
    processing: {
      label: 'PROCESSING',
      sub: 'Local neural inference reasoning…',
      stage: 'llm',
      live: 'Mark is processing response',
    },
    speaking: {
      label: 'SPEAKING',
      sub: 'Kokoro neural audio playback · Space to interrupt',
      stage: 'tts',
      live: 'Mark is speaking',
    },
    // Logical sub-state aliases to preserve compatibility
    transcribing: {
      label: 'PROCESSING',
      sub: 'Decoding acoustic speech stream…',
      stage: 'stt',
      live: 'Mark is transcribing speech',
    },
    thinking: {
      label: 'PROCESSING',
      sub: 'Local neural inference processing…',
      stage: 'llm',
      live: 'Mark is processing response',
    },
    searching: {
      label: 'SEARCHING THE WEB',
      sub: 'Searching the web and extracting live intelligence…',
      stage: 'web',
      live: 'Mark is searching the web',
    },
    permission: {
      label: 'AWAITING PERMISSION',
      sub: 'Mark is waiting for authorization',
      stage: null,
      live: 'Authorization required',
    },
    offline: {
      label: 'OFFLINE',
      sub: 'Backend disconnected: 127.0.0.1:8765 unreachable',
      stage: null,
      live: 'Backend service offline',
    },
    error: {
      label: 'ERROR',
      sub: 'Hardware or service error',
      stage: null,
      live: 'Mark encountered an error',
    },
  };

  let currentState = 'idle';
  let lastInterruptTimestamp = 0;

  function setState(s, customSub) {
    if (!STATES[s]) s = 'idle';
    currentState = s;
    if (s === 'speaking') {
      VoiceManager.speakingStartTime = Date.now();
    }
    const cfg = STATES[s];

    // Canonical visual phases: IDLE, LISTENING, PROCESSING (or SEARCHING), SPEAKING
    const isSearching = (s === 'searching');
    const visualPhase = (s === 'thinking' || s === 'transcribing' || s === 'searching') ? 'processing' : s;
    document.body.dataset.state = isSearching ? 'searching' : visualPhase;


    if (els.label) els.label.textContent = cfg.label;
    if (els.sub) els.sub.textContent = customSub || cfg.sub;
    if (els.live) els.live.textContent = cfg.live;

    // Pipeline active badges
    $$('.pipe li').forEach(li => {
      li.classList.toggle('on', li.dataset.stage === cfg.stage);
    });

    // Mic button active indicator
    if (els.mic) {
      els.mic.setAttribute('aria-label', visualPhase === 'listening' ? 'Stop listening' : 'Start listening');
    }

    // Input state
    const isOff = (currentConnState !== ConnectionState.CONNECTED || visualPhase === 'offline');
    if (els.msg) {
      els.msg.disabled = isOff;
      if (isOff) {
        els.msg.placeholder = (currentConnState === ConnectionState.RESTARTING_BACKEND || currentConnState === ConnectionState.INITIALIZING_BACKEND || currentConnState === ConnectionState.RECONNECTING)
          ? 'Backend recovering: please wait…'
          : 'Backend disconnected: reconnect to send';
      } else {
        els.msg.placeholder = 'Say “Hey Mark”, ask about an attached file, or type here…';
      }
    }
    if (els.sendBtn) {
      els.sendBtn.disabled = isOff;
    }

    // Strict Live operational card visibility for the states
    const isListening = (visualPhase === 'listening');
    const isProcessing = (visualPhase === 'processing');
    const isSpeaking = (visualPhase === 'speaking');
    const isOffline = (visualPhase === 'offline' || currentConnState !== ConnectionState.CONNECTED);

    if (els.liveCaptureCard) els.liveCaptureCard.hidden = !isListening;
    if (els.liveSearchCard) els.liveSearchCard.hidden = !isSearching;
    if (els.liveThinkingCard) els.liveThinkingCard.hidden = (isSearching || !isProcessing);
    if (els.liveSpeakingCard) els.liveSpeakingCard.hidden = !isSpeaking;
    if (els.liveOfflineCard) els.liveOfflineCard.hidden = !isOffline;


    syncVisualizer();
    draw(performance.now());
  }

  /* ════════════════════════════════════════════════════════════
     3B. AUDIO PLAYBACK & LIFECYCLE CONTROLLER
     ════════════════════════════════════════════════════════════ */
  const AudioController = {
    audioCtx: null,
    activeSources: [],
    fetchAbort: null,
    queue: [],
    isPlaying: false,
    nextPlayTime: 0,
    activeTurnId: 0,
    activePlaybackId: 0,
    seenSentences: new Set(),
    checkTimer: null,

    ensureContext() {
      if (!this.audioCtx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        this.audioCtx = new AudioCtx();
      }
      if (this.audioCtx.state === 'suspended') {
        this.audioCtx.resume().catch(() => {});
      }
      return this.audioCtx;
    },

    setTurnId(tid) {
      if (tid !== undefined && tid !== null && tid !== this.activeTurnId) {
        this.stop();
        this.activeTurnId = tid;
        this.seenSentences.clear();
      }
    },

    enqueueSentence(sentenceText, emotionStyle = null, turnId = null) {
      if (!sentenceText || !sentenceText.trim()) return;
      if (turnId !== null && turnId !== undefined && turnId < this.activeTurnId) {
        console.log(`[AudioController] Stale chunk dropped: chunk turn ${turnId} < active turn ${this.activeTurnId}`);
        return;
      }
      if (turnId !== null && turnId !== undefined && turnId > this.activeTurnId) {
        this.activeTurnId = turnId;
        this.seenSentences.clear();
      }
      const normKey = `${this.activeTurnId}:${sentenceText.trim()}`;
      if (this.seenSentences.has(normKey)) {
        return;
      }
      this.seenSentences.add(normKey);

      this.ensureContext();
      const currentTid = this.activeTurnId;
      const currentPid = this.activePlaybackId;
      const item = {
        text: sentenceText.trim(),
        style: emotionStyle,
        turnId: currentTid,
        playbackId: currentPid,
        status: 'queued',
        buffer: null,
      };
      this.queue.push(item);
      this.processPipeline();
    },

    async processPipeline() {
      if (!this.fetchAbort) {
        this.fetchAbort = new AbortController();
      }

      for (const item of this.queue) {
        if (item.status === 'queued') {
          item.status = 'fetching';
          this.fetchAndDecode(item);
        }
      }
    },

    async fetchAndDecode(item) {
      const tid = item.turnId;
      const pid = item.playbackId;
      try {
        let url = `/api/tts?text=${encodeURIComponent(item.text)}&turn_id=${encodeURIComponent(tid)}&playback_id=${encodeURIComponent(pid)}`;
        if (item.style) {
          url += `&style=${encodeURIComponent(item.style)}`;
        }
        const res = await fetch(url, {
          signal: this.fetchAbort ? this.fetchAbort.signal : undefined
        });

        if (res.status === 204 || !res.ok) {
          item.status = 'failed';
          this.schedulePlayback();
          return;
        }

        if (tid !== this.activeTurnId || pid !== this.activePlaybackId) {
          item.status = 'stale';
          return;
        }

        const arrayBuf = await res.arrayBuffer();
        if (tid !== this.activeTurnId || pid !== this.activePlaybackId) {
          item.status = 'stale';
          return;
        }

        const audioBuf = await this.audioCtx.decodeAudioData(arrayBuf);
        if (tid !== this.activeTurnId || pid !== this.activePlaybackId) {
          item.status = 'stale';
          return;
        }

        item.buffer = audioBuf;
        item.status = 'ready';
        this.schedulePlayback();
      } catch (err) {
        if (err.name !== 'AbortError') {
          console.warn('[AudioController] TTS fetch/decode notice:', err);
        }
        item.status = 'failed';
        this.schedulePlayback();
      }
    },

    schedulePlayback() {
      if (!this.audioCtx) return;
      const now = this.audioCtx.currentTime;

      while (this.queue.length > 0) {
        const nextItem = this.queue[0];
        if (nextItem.turnId !== this.activeTurnId || nextItem.status === 'failed' || nextItem.status === 'stale') {
          this.queue.shift();
          continue;
        }

        if (nextItem.status !== 'ready') {
          break;
        }

        this.queue.shift();
        nextItem.status = 'scheduled';

        const startTime = Math.max(now, this.nextPlayTime);
        const source = this.audioCtx.createBufferSource();
        source.buffer = nextItem.buffer;
        source.connect(this.audioCtx.destination);
        source.start(startTime);
        this.activeSources.push(source);

        source.onended = () => {
          const idx = this.activeSources.indexOf(source);
          if (idx !== -1) this.activeSources.splice(idx, 1);
          if (this.activeSources.length === 0 && this.queue.length === 0) {
            this.handlePlaybackComplete();
          }
        };

        this.isPlaying = true;
        this.nextPlayTime = startTime + nextItem.buffer.duration;
        setState('speaking', 'Voice playback active · Space to interrupt');

        if (this.checkTimer) clearTimeout(this.checkTimer);
        const remainingMs = Math.max(0, (this.nextPlayTime - now) * 1000 + 80);
        this.checkTimer = setTimeout(() => {
          if (this.activeSources.length === 0 && this.queue.length === 0) {
            this.handlePlaybackComplete();
          }
        }, remainingMs);
      }
    },

    handlePlaybackComplete() {
      this.isPlaying = false;
      this.nextPlayTime = 0;
      // Part 1 #5, Part 2D & Part 3: Completed speech playback ALWAYS returns cleanly to IDLE.
      // Never auto-enter LISTENING after typed or spoken responses finish.
      if (currentState !== 'offline' && currentState !== 'error') {
        setState('idle', 'Waiting for “Hey Mark”');
      }
    },

    stop() {
      this.activePlaybackId++;
      if (this.fetchAbort) {
        this.fetchAbort.abort();
        this.fetchAbort = null;
      }
      if (this.checkTimer) {
        clearTimeout(this.checkTimer);
        this.checkTimer = null;
      }
      for (const s of this.activeSources) {
        try {
          s.stop(0);
          s.disconnect();
        } catch {}
      }
      this.activeSources = [];
      this.queue = [];
      this.isPlaying = false;
      this.nextPlayTime = 0;
      this.activeTurnId++;
      this.seenSentences.clear();
    }
  };

  /* ════════════════════════════════════════════════════════════
     3B.1 AUDIO FEEDBACK & UTTERANCE GATING HELPERS
     ════════════════════════════════════════════════════════════ */
  function playAudioPing() {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = VoiceManager.audioContext || new AudioCtx();
      if (ctx.state === 'suspended') {
        ctx.resume().catch(() => {});
      }
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(880, ctx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(1760, ctx.currentTime + 0.08);
      gain.gain.setValueAtTime(0.12, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.15);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.15);
    } catch (e) {
      console.warn('[AudioPing] Could not play ping:', e);
    }
  }

  function isMeaningfulPrompt(text) {
    if (!text || typeof text !== 'string') return false;
    const clean = text.replace(/[^\w\s]/g, '').trim().toLowerCase();
    if (!clean) return false;

    // Check wake-word only
    const wakePhrases = [
      'hey mark', 'hi mark', 'hello mark', 'ok mark', 'okay mark',
      'hey marc', 'hi marc', 'hello marc', 'ok marc', 'okay marc',
      'mark', 'marc', 'hey amrk', 'amrk', 'jarvis', 'hey jarvis'
    ];
    if (wakePhrases.includes(clean)) {
      return false;
    }

    const words = clean.split(/\s+/).filter(Boolean);
    if (words.length < 2) {
      return false;
    }

    // Filter out wake words to ensure user said at least something beyond wake words
    const nonWake = words.filter(w => !['hey', 'hi', 'hello', 'ok', 'okay', 'mark', 'marc', 'amrk', 'jarvis'].includes(w));
    if (nonWake.length === 0) {
      return false;
    }

    return true;
  }

  function isSleepCommand(text) {
    if (!text || typeof text !== 'string') return false;
    const clean = text.replace(/[^\w\s]/g, '').trim().toLowerCase();
    const sleepPhrases = [
      'goodbye', 'goodbye mark', 'bye', 'bye mark',
      'stop listening', 'go to sleep', 'sleep', 'sleep mark',
      'dismissed', 'close session', 'end session', 'exit', 'quit',
      'thats all', 'thats all mark', 'that is all', 'that is all mark'
    ];
    return sleepPhrases.includes(clean);
  }

  /* ════════════════════════════════════════════════════════════
     3C. FULL-DUPLEX VOICE ACTIVITY DETECTION & BARGE-IN MANAGER
     ════════════════════════════════════════════════════════════ */
  const VoiceManager = {
    audioContext: null,
    analyser: null,
    micStream: null,
    mediaRecorder: null,
    recordedChunks: [],
    isRecording: false,
    vadThreshold: 0.022,
    vadThresholdSpeaking: 0.065,
    silenceTimeoutMs: 500,
    wakeWindowTimeoutMs: 5000,
    continuousTimeoutMs: 15000,
    speakingStartTime: 0,
    speechDetected: false,
    silenceTimer: null,
    wakeWindowTimer: null,
    vadCheckInterval: null,
    bargeInConsecutive: 0,

    async init() {
      if (this.micStream) return true;
      try {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          return false;
        }
        // Requirement 1: Native hardware acoustic echo cancellation & noise suppression
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
            channelCount: 1,
            sampleRate: 16000,
          },
          video: false,
        });
        this.micStream = stream;
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        this.audioContext = new AudioCtx();
        const source = this.audioContext.createMediaStreamSource(stream);
        this.analyser = this.audioContext.createAnalyser();
        this.analyser.fftSize = 512;
        this.analyser.smoothingTimeConstant = 0.3;
        source.connect(this.analyser);

        this.startVadMonitor();
        return true;
      } catch (err) {
        console.warn('[VoiceManager] Microphone access unavailable:', err);
        return false;
      }
    },

    startVadMonitor() {
      if (this.vadCheckInterval) clearInterval(this.vadCheckInterval);
      const dataArray = new Uint8Array(this.analyser.frequencyBinCount);

      this.vadCheckInterval = setInterval(() => {
        if (!this.analyser) return;
        this.analyser.getByteTimeDomainData(dataArray);

        let sum = 0;
        for (let i = 0; i < dataArray.length; i++) {
          const norm = (dataArray[i] - 128) / 128;
          sum += norm * norm;
        }
        const rms = Math.sqrt(sum / dataArray.length);

        // Intelligent Barge-In Protection:
        // Keep 1.5s initial debounce & threshold telemetry check, but NEVER blindly interrupt on raw browser RMS alone.
        // Backend 5-stage VAD + Denoise + Speaker + Language ID pipeline authoritatively validates interruptions.
        if (currentState === 'speaking' || AudioController.isPlaying) {
          const speakingElapsed = Date.now() - this.speakingStartTime;
          const speakingThreshold = this.vadThresholdSpeaking || 0.065;
          if (speakingElapsed < 1500 || rms <= speakingThreshold) {
            this.bargeInConsecutive = 0;
            return;
          }
          this.bargeInConsecutive = 0;
          return;
        }

        // Requirement 3: Hyper-Optimized Latency (Instant Cutoff)
        // Detect end of human speech instantly (500ms) and dispatch directly to Whisper.
        if (currentState === 'listening' && this.isRecording) {
          if (rms > this.vadThreshold) {
            if (!this.speechDetected) {
              console.log('[VoiceManager] User speech started (RMS:', rms.toFixed(4), ')');
              this.speechDetected = true;
              if (this.wakeWindowTimer) {
                clearTimeout(this.wakeWindowTimer);
                this.wakeWindowTimer = null;
              }
            }
            if (this.silenceTimer) {
              clearTimeout(this.silenceTimer);
              this.silenceTimer = null;
            }
          } else if (this.speechDetected) {
            if (!this.silenceTimer) {
              this.silenceTimer = setTimeout(() => {
                console.log('[VoiceManager] Instant human speech cutoff detected. Forcefully finalizing chunk for Whisper.');
                if (this.mediaRecorder && this.mediaRecorder.state === 'recording') {
                  try { this.mediaRecorder.requestData(); } catch {}
                }
                this.finishRecordingAndSubmit();
              }, this.silenceTimeoutMs);
            }
          }
        }
      }, 50);
    },

    handleBargeIn() {
      lastInterruptTimestamp = Date.now();
      AudioController.stop();
      if (activeTextAbort && !isPdfGenerating) {
        activeTextAbort.abort();
        activeTextAbort = null;
      }
      Backend.interrupt().catch(err => {
        console.warn('[VoiceManager] Interrupt signal notice:', err);
      });

      setState('listening', 'Microphone active · Listening to you');
      if (els.captureTitle) els.captureTitle.textContent = 'LISTENING FOR COMMAND';
      if (els.liveTent) els.liveTent.textContent = '';
      this.startListeningWindow(this.wakeWindowTimeoutMs);
    },

    startListeningWindow(timeoutMs = 5000, isContinuous = false) {
      this.speechDetected = false;
      if (this.silenceTimer) {
        clearTimeout(this.silenceTimer);
        this.silenceTimer = null;
      }
      if (this.wakeWindowTimer) {
        clearTimeout(this.wakeWindowTimer);
        this.wakeWindowTimer = null;
      }

      if (!handsFreeActive) {
        this.startMediaRecorder();
      }

      // Requirement 1 & 2: When wake word detected, wait at least 5s; after speech playback wait 15s.
      this.wakeWindowTimer = setTimeout(() => {
        if (!this.speechDetected && currentState === 'listening') {
          console.log(`[VoiceManager] ${timeoutMs}ms listening window timed out without speech.`);
          this.stopMediaRecorder();
          if (handsFreeActive) {
            setState('idle', 'Waiting for “Hey Mark”');
          } else {
            setState('idle');
          }
        }
      }, timeoutMs);
    },

    startContinuousListening(timeoutMs = 15000) {
      this.startListeningWindow(timeoutMs, true);
    },

    startMediaRecorder() {
      if (!this.micStream) return;
      try {
        if (this.mediaRecorder && this.mediaRecorder.state !== 'inactive') {
          this.mediaRecorder.stop();
        }
        this.recordedChunks = [];
        this.mediaRecorder = new MediaRecorder(this.micStream);
        this.mediaRecorder.ondataavailable = (e) => {
          if (e.data.size > 0) this.recordedChunks.push(e.data);
        };
        this.mediaRecorder.start(100);
        this.isRecording = true;
      } catch (e) {
        console.warn('[VoiceManager] MediaRecorder start notice:', e);
      }
    },

    async stopMediaRecorder() {
      this.isRecording = false;
      if (this.mediaRecorder && this.mediaRecorder.state !== 'inactive') {
        return new Promise(resolve => {
          this.mediaRecorder.addEventListener('stop', () => resolve(), { once: true });
          try {
            this.mediaRecorder.stop();
          } catch {
            resolve();
          }
        });
      }
      return Promise.resolve();
    },

    async finishRecordingAndSubmit() {
      await this.stopMediaRecorder();
      if (this.silenceTimer) clearTimeout(this.silenceTimer);
      if (this.wakeWindowTimer) clearTimeout(this.wakeWindowTimer);

      if (handsFreeActive) {
        // Hands-free voice service in backend is processing audio authoritatively.
        // Redundant browser transcription and submission are suppressed to prevent duplicate messages.
        this.recordedChunks = [];
        return;
      }

      if (this.recordedChunks.length === 0) {
        setState('listening', 'Listening for your command');
        this.startListeningWindow(this.wakeWindowTimeoutMs);
        return;
      }

      // Do NOT set state to processing yet! Keep in listening while decoding
      if (els.sub) els.sub.textContent = 'Transcribing speech…';

      const mimeType = this.mediaRecorder ? this.mediaRecorder.mimeType : 'audio/webm';
      const blob = new Blob(this.recordedChunks, { type: mimeType });
      this.recordedChunks = [];

      try {
        const res = await fetch('/api/transcribe', {
          method: 'POST',
          headers: { 'Content-Type': mimeType },
          body: blob
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const transcript = (data.text || '').trim();

        // Check for sleep command
        if (isSleepCommand(transcript)) {
          console.log('[VoiceManager] Sleep command detected:', transcript);
          setState('idle', 'Mark on standby · Waiting for “Hey Mark”');
          return;
        }

        // Requirement 1: Strict gate check before transitioning to PROCESSING:
        // If transcribed text is empty, contains only wake word, or is under 2 words:
        // DO NOT send to LLM. Return to LISTENING and play short audio ping.
        if (!isMeaningfulPrompt(transcript)) {
          console.log('[VoiceManager] Gate check failed for utterance:', transcript);
          playAudioPing();
          setState('listening', 'Listening for your command');
          this.startListeningWindow(this.wakeWindowTimeoutMs);
          return;
        }

        // Passed gate check -> NOW transition to PROCESSING and submit
        setState('processing', 'Local neural inference reasoning…');
        handleUserSubmit(transcript, 'VOICE');
      } catch (err) {
        console.warn('[VoiceManager] Transcription failed:', err);
        setState('listening', 'Listening for your command');
        this.startListeningWindow(this.wakeWindowTimeoutMs);
      }
    }
  };

  /* ════════════════════════════════════════════════════════════
     4. HOLOGRAPHIC SCENE (SVG Construction)
     ════════════════════════════════════════════════════════════ */
  const CX = 500, SY = 250, R = 140;

  function buildScene() {
    // 1. Perspective Floor Grid
    [334, 342, 356, 378, 410, 452, 508, 580, 672].forEach(y => {
      mk('path', { d: `M0 ${y}H1000`, class: 'fl' }, els.floor);
    });
    for (let i = -7; i <= 7; i++) {
      mk('path', { d: `M500 330L${500 + i * 150} 700`, class: 'fl' }, els.floor);
    }

    // 2. Pad Rings
    const spin = mk('g', { class: 'pad-spin' }, els.padrings);
    mk('ellipse', { cx: 500, cy: 520, rx: 300, ry: 70, class: 'ring', 'stroke-opacity': '.75', 'stroke-width': '2' }, spin);
    mk('ellipse', { cx: 500, cy: 520, rx: 268, ry: 60, class: 'ring', 'stroke-opacity': '.5', 'stroke-width': '6', 'stroke-dasharray': '1 10' }, spin);
    mk('ellipse', { cx: 500, cy: 520, rx: 205, ry: 45, class: 'ring', 'stroke-opacity': '.35' }, els.padrings);
    mk('ellipse', { cx: 500, cy: 520, rx: 92, ry: 20, class: 'ring', 'stroke-opacity': '.85', 'stroke-width': '2' }, els.padrings);

    // 3. Ascending Energy Particles
    for (let i = 1; i <= 36; i++) {
      const c = mk('circle', {
        cx: 400 + (i * 97) % 200,
        cy: 512,
        r: (1 + (i % 3) * 0.6).toFixed(1),
        class: 'pt',
      }, els.parts);
      c.style.animationDuration = `${4 + (i % 5)}s`;
      c.style.animationDelay = `${(-i * 0.41).toFixed(2)}s`;
    }

    // 4. Core Sphere Latitude Rings
    [-100, -60, -20, 20, 60, 100].forEach(dy => {
      const rx = Math.sqrt(R * R - dy * dy);
      mk('ellipse', {
        cx: CX,
        cy: SY + dy,
        rx: rx.toFixed(1),
        ry: (rx / 5).toFixed(1),
        class: 'ring',
        'stroke-opacity': '.5',
        'stroke-width': '1.1',
      }, els.lat);
    });

    // 5. Breathing Meridians
    for (let i = 0; i < 6; i++) {
      const e = mk('ellipse', { cx: CX, cy: SY, rx: R, ry: R, class: 'mer' }, els.meridians);
      e.style.animationDelay = `${(-i * 16 / 6).toFixed(2)}s`;
    }

    // 6. 3D Fibonacci Neural Node Mesh
    const N = 44, t = 0.35, P = [], rr = R - 8;
    for (let i = 0; i < N; i++) {
      const y = 1 - 2 * (i + 0.5) / N;
      const r = Math.sqrt(1 - y * y);
      const th = i * 2.399963;
      const x = r * Math.cos(th);
      const z = r * Math.sin(th);
      P.push({
        x,
        y: y * Math.cos(t) - z * Math.sin(t),
        z: y * Math.sin(t) + z * Math.cos(t),
      });
    }
    for (let i = 0; i < N; i++) {
      for (let j = i + 1; j < N; j++) {
        const a = P[i], b = P[j];
        if (Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z) < 0.5) {
          mk('line', {
            x1: CX + rr * a.x,
            y1: SY + rr * a.y,
            x2: CX + rr * b.x,
            y2: SY + rr * b.y,
            'stroke-opacity': (0.1 + 0.4 * ((a.z + b.z) / 2 + 1) / 2).toFixed(2),
            class: 'acc',
            'stroke-width': '1',
          }, els.mesh);
        }
      }
    }
    P.forEach((p, i) => {
      mk('circle', {
        cx: CX + rr * p.x,
        cy: SY + rr * p.y,
        r: (1.4 + 2 * (p.z + 1) / 2).toFixed(1),
        'fill-opacity': (0.25 + 0.7 * (p.z + 1) / 2).toFixed(2),
        class: 'accf' + (i % 7 === 0 ? ' tw' : ''),
      }, els.mesh);
    });

    // 7. Thinking Mode Segmented Arcs
    const C1 = 2 * Math.PI * (R + 34), C2 = 2 * Math.PI * (R + 52);
    const r1 = mk('g', { class: 'rot' }, els.think);
    mk('circle', {
      cx: CX, cy: SY, r: R + 34, class: 'ring',
      'stroke-width': '3', 'stroke-linecap': 'round',
      'stroke-dasharray': `${C1 * 0.17} ${C1}`,
    }, r1);
    mk('circle', {
      cx: CX, cy: SY, r: R + 34, class: 'ring',
      'stroke-width': '3', 'stroke-linecap': 'round',
      'stroke-dasharray': `${C1 * 0.07} ${C1}`,
      'stroke-dashoffset': -C1 * 0.5,
    }, r1);

    const r2 = mk('g', { class: 'rot2' }, els.think);
    mk('circle', {
      cx: CX, cy: SY, r: R + 52, class: 'ring',
      'stroke-width': '2', 'stroke-opacity': '.7', 'stroke-linecap': 'round',
      'stroke-dasharray': `${C2 * 0.11} ${C2}`,
    }, r2);

    // 8. Pipeline Arc Nodes
    [150, 90, 30].forEach(a => {
      const x = 500 + 300 * Math.cos(a * Math.PI / 180);
      const y = 520 + 70 * Math.sin(a * Math.PI / 180);
      mk('circle', {
        cx: x.toFixed(1), cy: y.toFixed(1), r: 7,
        fill: '#0A1220', class: 'ring', 'stroke-width': '2',
      }, els.nodes);
    });
  }

  /* ════════════════════════════════════════════════════════════
     5. AUDIO DYNAMICS & WAVEFORM RENDERING
     ════════════════════════════════════════════════════════════ */
  let amp = 0, raf = 0;

  function levelFor(t) {
    if (reduced.matches) {
      return (currentState === 'listening' || currentState === 'speaking') ? 0.35 : 0;
    }
    if (currentState === 'listening' || currentState === 'transcribing') {
      return 0.44 + 0.35 * Math.sin(t / 170) * Math.sin(t / 430 + 1);
    }
    if (currentState === 'speaking') {
      return 0.48 + 0.38 * Math.abs(Math.sin(t / 140)) * Math.abs(Math.sin(t / 390 + 0.5));
    }
    return 0;
  }

  function draw(t) {
    amp += (levelFor(t) - amp) * 0.25;
    const sA = (currentState === 'listening' || currentState === 'transcribing') ? 50 : currentState === 'speaking' ? 36 : 0;
    const bA = (currentState === 'listening' || currentState === 'transcribing') ? 44 : currentState === 'speaking' ? 30 : 0;
    const ph = t / 260;

    let d = '';
    if (sA) {
      for (let i = 0; i < 132; i++) {
        const a = 2 * Math.PI * i / 132;
        const h = sA * amp * (0.2 + 0.8 * (Math.sin(i * 1.7 + ph) * Math.sin(i * 0.53 + ph * 2) + 1) / 2);
        const r0 = 152;
        d += `M${(CX + r0 * Math.cos(a)).toFixed(1)} ${(SY + r0 * Math.sin(a)).toFixed(1)}L${(CX + (r0 + h) * Math.cos(a)).toFixed(1)} ${(SY + (r0 + h) * Math.sin(a)).toFixed(1)}`;
      }
    }
    if (els.spikes) els.spikes.setAttribute('d', d);

    let b = '';
    if (bA) {
      for (let i = 0; i < 150; i++) {
        const a = 2 * Math.PI * i / 150;
        const h = bA * amp * (0.15 + 0.85 * (Math.sin(i * 1.3 + ph) * Math.sin(i * 0.37 + ph * 3) + 1) / 2);
        const x = 500 + 322 * Math.cos(a);
        const y = 520 + 76 * Math.sin(a);
        const s = Math.sin(a);
        b += `M${x.toFixed(1)} ${y.toFixed(1)}L${x.toFixed(1)} ${(y - h * (0.5 + 0.5 * s * s)).toFixed(1)}`;
      }
    }
    if (els.bars) els.bars.setAttribute('d', b);
  }

  function loop(t) {
    draw(t);
    raf = requestAnimationFrame(loop);
  }

  function syncVisualizer() {
    const active = (currentState === 'listening' || currentState === 'transcribing' || currentState === 'speaking')
                   && !reduced.matches && !document.hidden;
    if (active && !raf) raf = requestAnimationFrame(loop);
    if (!active && raf) {
      cancelAnimationFrame(raf);
      raf = 0;
    }
  }

  document.addEventListener('visibilitychange', syncVisualizer);
  reduced.addEventListener('change', () => {
    syncVisualizer();
    draw(performance.now());
  });

  /* ════════════════════════════════════════════════════════════
     6. CONVERSATION RENDERING & HISTORY STREAMS
     ════════════════════════════════════════════════════════════ */
  const conversationHistory = [];
  let userTurnCount = 0;

  function maybeScrollToBottom(streamEl) {
    if (!streamEl) return;
    const isNearBottom = streamEl.scrollHeight - streamEl.scrollTop - streamEl.clientHeight < 160;
    if (isNearBottom) {
      streamEl.scrollTo({ top: streamEl.scrollHeight, behavior: 'smooth' });
    }
  }

  /* ════════════════════════════════════════════════════════════
     MARKDOWN RENDERING & SANITIZATION ENGINE
     ════════════════════════════════════════════════════════════ */
  function escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function sanitizeHtml(html) {
    if (!html) return '';
    return html
      .replace(/<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>/gi, '')
      .replace(/\s+on\w+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, '')
      .replace(/href\s*=\s*("[^"]*"|'[^']*')/gi, (match, url) => {
        const cleanUrl = url.slice(1, -1).trim();
        if (/^javascript:/i.test(cleanUrl)) return 'href="#"';
        return match;
      });
  }

  function initMarkedOptions() {
    if (typeof marked !== 'undefined') {
      const opts = { gfm: true, breaks: true };
      if (typeof marked.use === 'function') {
        marked.use(opts);
      } else if (typeof marked.setOptions === 'function') {
        marked.setOptions(opts);
      }
    }
  }
  initMarkedOptions();

  function renderMarkdown(text) {
    if (!text) return '';
    initMarkedOptions();

    // 1. Preserve LaTeX display math ($$ ... $$) and inline math ($ ... $)
    const mathBlocks = [];
    const mathInlines = [];

    // Protect display math: $$ ... $$
    let protectedText = text.replace(/\$\$([\s\S]+?)\$\$/g, (match, expr) => {
      const idx = mathBlocks.length;
      mathBlocks.push(expr.trim());
      return `MARKBLOCKMATH${idx}ENDMATH`;
    });

    // Protect inline math: $ ... $ (ignoring currency like $10 or $ 10.50)
    protectedText = protectedText.replace(/(^|[^\\])\$([^\$\n]+?)\$/g, (match, prefix, expr) => {
      if (/^\s*\d+([.,]\d+)?\s*$/.test(expr)) {
        return match; // currency
      }
      const idx = mathInlines.length;
      mathInlines.push(expr.trim());
      return `${prefix}MARKINLINEMATH${idx}ENDMATH`;
    });

    let renderedHtml = '';
    if (typeof marked !== 'undefined' && typeof marked.parse === 'function') {
      try {
        renderedHtml = marked.parse(protectedText);
      } catch (err) {
        console.warn('[Mark] Markdown parsing error, falling back:', err);
      }
    }

    if (!renderedHtml) {
      // High-fidelity fallback for offline or uninitialized library
      const escaped = escapeHtml(protectedText);
      renderedHtml = escaped
        .replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code class="language-$1">$2</code></pre>')
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
        .replace(/\*([^*]+)\*/g, '<em>$1</em>')
        .replace(/^### (.*$)/gim, '<h3>$1</h3>')
        .replace(/^## (.*$)/gim, '<h2>$1</h2>')
        .replace(/^# (.*$)/gim, '<h1>$1</h1>')
        .replace(/^\s*[-*]\s+(.*$)/gim, '<ul><li>$1</li></ul>')
        .replace(/\n\n+/g, '</p><p>')
        .replace(/\n/g, '<br>');
    }

    // Restore display math blocks (KaTeX rendering)
    renderedHtml = renderedHtml.replace(/MARKBLOCKMATH(\d+)ENDMATH/g, (match, idx) => {
      const expr = mathBlocks[Number(idx)] || '';
      if (typeof katex !== 'undefined') {
        try {
          return `<div class="math-block">${katex.renderToString(expr, { displayMode: true, throwOnError: false })}</div>`;
        } catch (e) { /* fallback below */ }
      }
      return `<div class="math-block"><code>${escapeHtml(expr)}</code></div>`;
    });

    // Restore inline math spans (KaTeX rendering)
    renderedHtml = renderedHtml.replace(/MARKINLINEMATH(\d+)ENDMATH/g, (match, idx) => {
      const expr = mathInlines[Number(idx)] || '';
      if (typeof katex !== 'undefined') {
        try {
          return `<span class="math-inline">${katex.renderToString(expr, { displayMode: false, throwOnError: false })}</span>`;
        } catch (e) { /* fallback below */ }
      }
      return `<span class="math-inline"><code>${escapeHtml(expr)}</code></span>`;
    });

    return sanitizeHtml(renderedHtml);
  }

  function formatContent(text) {
    const frag = document.createDocumentFragment();
    if (!text || !text.trim()) return frag;

    const temp = document.createElement('div');
    temp.innerHTML = renderMarkdown(text.trim());

    // Post-process <pre> blocks into interactive .code-wrap cards
    const pres = temp.querySelectorAll('pre');
    pres.forEach(pre => {
      const codeEl = pre.querySelector('code') || pre;
      const codeText = codeEl.textContent || '';
      const langMatch = (codeEl.className || '').match(/language-(\w+)/);
      const lang = langMatch ? langMatch[1].toUpperCase() : 'CODE';

      const codeBox = document.createElement('div');
      codeBox.className = 'code-wrap';

      const head = document.createElement('div');
      head.className = 'code-header';
      head.innerHTML = `<span>${escapeHtml(lang)}</span>`;

      const copyBtn = document.createElement('button');
      copyBtn.className = 'code-copy';
      copyBtn.type = 'button';
      copyBtn.textContent = 'COPY';
      copyBtn.onclick = () => {
        navigator.clipboard.writeText(codeText).then(() => {
          copyBtn.textContent = 'COPIED';
          setTimeout(() => (copyBtn.textContent = 'COPY'), 2000);
        }).catch(() => {});
      };
      head.appendChild(copyBtn);
      codeBox.appendChild(head);

      const clonedPre = pre.cloneNode(true);
      // Apply syntax highlighting if highlight.js is available
      const clonedCode = clonedPre.querySelector('code');
      if (clonedCode && typeof hljs !== 'undefined') {
        try {
          // Remove any existing hljs classes to allow re-highlighting
          clonedCode.classList.forEach(c => { if (c.startsWith('hljs')) clonedCode.classList.remove(c); });
          hljs.highlightElement(clonedCode);
        } catch (e) { /* graceful fallback to unstyled code */ }
      }
      codeBox.appendChild(clonedPre);

      // Check for verification badge blockquote
      const nextEl = pre.nextElementSibling;
      if (nextEl && nextEl.tagName === 'BLOCKQUOTE' && nextEl.textContent.includes('Verification')) {
        const bqText = nextEl.textContent;
        const verifMatch = bqText.match(/Verification:\s*(\[[^\]]+\][^\n*]+)(?:\s*Note:\s*([^\n*]+))?/);
        if (verifMatch) {
          const badgeText = verifMatch[1].trim();
          const disclaimerText = verifMatch[2] ? verifMatch[2].trim() : '';

          let bClass = 'badge-syntax';
          if (badgeText.includes('[VERIFIED]') || badgeText.includes('[PASSED]')) {
            bClass = 'badge-success';
          } else if (badgeText.includes('[BLOCKED]') || badgeText.includes('[REQUIRES PERMISSION]') || badgeText.includes('[MISSING TOOLCHAIN]')) {
            bClass = 'badge-blocked';
          } else if (badgeText.includes('[ERROR]') || badgeText.includes('[TIMEOUT]')) {
            bClass = 'badge-error';
          }

          const footer = document.createElement('div');
          footer.className = 'code-footer';
          footer.innerHTML = `<span class="code-verification-pill ${bClass}">${escapeHtml(badgeText)}</span>` +
            (disclaimerText ? `<span class="pill-disclaimer" title="${escapeHtml(disclaimerText)}">Verified</span>` : '');
          codeBox.appendChild(footer);
          nextEl.remove();
        }
      }

      pre.replaceWith(codeBox);
    });

    // Ensure external links open securely in a new tab and format as interactive citation links
    temp.querySelectorAll('a').forEach(a => {
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      a.classList.add('citation-link');
      if (!a.querySelector('.citation-icon')) {
        const icon = document.createElement('span');
        icon.className = 'citation-icon';
        icon.textContent = '🌐 ';
        a.prepend(icon);
      }
    });


    while (temp.firstChild) {
      frag.appendChild(temp.firstChild);
    }

    return frag;
  }

  function appendUserTurn(turnId, text, origin = 'VOICE', attachments = []) {
    if (!els.youStream || (!text.trim() && (!attachments || !attachments.length))) return;

    // Check if this turn was already rendered
    const existing = els.youStream.querySelector(`[data-turn-id="${turnId}"]`);
    if (existing) return;

    userTurnCount++;
    if (els.youCount) els.youCount.textContent = `${userTurnCount} TURN${userTurnCount === 1 ? '' : 'S'}`;

    const card = document.createElement('div');
    card.className = 'turn-bubble user-bubble';
    card.dataset.turnId = String(turnId);

    const header = document.createElement('div');
    header.className = 'turn-header';
    header.innerHTML = `
      <span class="turn-origin">${origin}</span>
      <span class="turn-timestamp">${formatTime()}</span>
    `;

    const body = document.createElement('div');
    body.className = 'turn-content you-text';

    const cleanText = text.trim();
    if (cleanText.includes('\n') || /[*#_`~-]/.test(cleanText)) {
      body.innerHTML = renderMarkdown(cleanText);
    } else {
      body.textContent = cleanText;
    }

    card.append(header, body);

    if (Array.isArray(attachments) && attachments.length > 0) {
      const attachWrap = document.createElement('div');
      attachWrap.className = 'turn-attachments';
      attachments.forEach(att => {
        const badge = document.createElement('span');
        badge.className = 'turn-attachment-badge';
        const typeEl = document.createElement('span');
        typeEl.className = 'badge-type';
        typeEl.textContent = (att.file_type || 'FILE').toUpperCase();
        badge.appendChild(typeEl);
        badge.appendChild(document.createTextNode(' ' + (att.filename || att.clean_filename || 'File')));
        attachWrap.appendChild(badge);
      });
      card.appendChild(attachWrap);
    }

    els.youStream.appendChild(card);
    maybeScrollToBottom(els.youStream);
  }

  function createArtifactCard(artifact) {
    if (!artifact) return null;
    const card = document.createElement('div');
    card.className = 'artifact-card';
    card.dataset.artifactId = artifact.artifact_id || '';
    const st = (artifact.status || 'ready').toLowerCase();
    card.dataset.status = st;

    const displayName = artifact.display_name || 'Document.pdf';

    // Top row: Type Badge + Sanitized Title (textContent: Rule 5/7)
    const header = document.createElement('div');
    header.className = 'artifact-header';

    const badge = document.createElement('span');
    badge.className = 'artifact-badge';
    badge.textContent = 'PDF';

    const titleEl = document.createElement('div');
    titleEl.className = 'artifact-title';
    titleEl.textContent = displayName;

    header.append(badge, titleEl);

    // Meta row: version, pages, size, status (textContent: Rule 5/7)
    const meta = document.createElement('div');
    meta.className = 'artifact-meta';

    if (artifact.version) {
      const versionTag = document.createElement('span');
      versionTag.className = 'artifact-tag';
      versionTag.textContent = `v${artifact.version}`;
      meta.append(versionTag);
    }

    if (artifact.page_count) {
      const pages = artifact.page_count;
      const pagesTag = document.createElement('span');
      pagesTag.className = 'artifact-tag';
      pagesTag.textContent = `${pages} PAGE${pages === 1 ? '' : 'S'}`;
      meta.append(pagesTag);
    }

    if (artifact.size_bytes) {
      const sizeTag = document.createElement('span');
      sizeTag.className = 'artifact-tag';
      sizeTag.textContent = `${Math.round(artifact.size_bytes / 1024)} KB`;
      meta.append(sizeTag);
    }

    const statusTag = document.createElement('span');
    statusTag.className = `artifact-status status-${st}`;
    statusTag.textContent = st.toUpperCase();
    meta.append(statusTag);

    // Actions & content
    const actions = document.createElement('div');
    actions.className = 'artifact-actions';

    const errorBanner = document.createElement('div');
    errorBanner.className = 'artifact-download-error';
    errorBanner.textContent = 'Download failed, retry';
    errorBanner.hidden = true;

    if (st === 'ready' && artifact.artifact_id) {
      card.classList.add('clickable');
      card.setAttribute('role', 'link');
      card.setAttribute('tabindex', '0');
      card.setAttribute('aria-label', `Download ${displayName}`);

      const downloadUrl = `/api/artifacts/${encodeURIComponent(artifact.artifact_id)}?download=1`;
      card.setAttribute('href', downloadUrl);

      // Real same-origin anchor for standard browser download behavior
      const dlLink = document.createElement('a');
      dlLink.className = 'btn primary btn-sm artifact-btn artifact-download-btn';
      dlLink.href = downloadUrl;
      dlLink.setAttribute('download', displayName);
      dlLink.textContent = '⬇ Download';
      dlLink.setAttribute('aria-label', `Download ${displayName}`);

      // Secondary Preview button opening ?preview=1 inline
      const prevLink = document.createElement('a');
      prevLink.className = 'btn plain btn-sm artifact-btn artifact-preview-btn';
      prevLink.href = `/api/artifacts/${encodeURIComponent(artifact.artifact_id)}?preview=1`;
      prevLink.target = '_blank';
      prevLink.rel = 'noopener noreferrer';
      prevLink.textContent = '👁 Preview';
      prevLink.setAttribute('aria-label', `Preview ${displayName} in new tab`);

      prevLink.addEventListener('click', (e) => {
        e.stopPropagation();
      });

      actions.append(dlLink, prevLink);

      const triggerDownload = () => {
        try {
          dlLink.click();
        } catch (err) {
          errorBanner.hidden = false;
        }
      };

      // Clicking anywhere on the card starts download
      card.addEventListener('click', (e) => {
        if (e.target.closest('.artifact-preview-btn')) return;
        triggerDownload();
      });

      card.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          if (e.target.closest('.artifact-preview-btn')) return;
          e.preventDefault();
          triggerDownload();
        }
      });

      errorBanner.addEventListener('click', (e) => {
        e.stopPropagation();
        triggerDownload();
      });
    } else if (st === 'failed') {
      const errEl = document.createElement('div');
      errEl.className = 'artifact-error';
      errEl.textContent = artifact.error_message || 'Generation failed.';
      actions.append(errEl);
    } else if (st === 'generating') {
      const progEl = document.createElement('div');
      progEl.className = 'artifact-progress';
      progEl.textContent = artifact.progress_message || 'Generating document...';

      const stopBtn = document.createElement('button');
      stopBtn.type = 'button';
      stopBtn.className = 'btn plain btn-sm artifact-btn stop-btn';
      stopBtn.innerHTML = '&#9632; Stop Generation';
      stopBtn.setAttribute('aria-label', 'Stop Generation');
      stopBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        stopBtn.disabled = true;
        stopBtn.textContent = 'Stopping...';
        try {
          if (activeGenerationEventSource) {
            activeGenerationEventSource.close();
            activeGenerationEventSource = null;
          }
          if (activeTextAbort) {
            activeTextAbort.abort();
            activeTextAbort = null;
          }
          await Backend.cancelGeneration();
        } catch (err) {
          console.warn('[Mark] Cancel generation notice:', err);
        }
        progEl.textContent = 'Generation aborted by user.';
        card.dataset.status = 'failed';
        stopBtn.remove();
        setState('idle', 'Generation aborted by user');
      });

      actions.append(progEl, stopBtn);
    }

    card.append(header, meta, actions, errorBanner);
    return card;
  }

  function renderSourcesBlock(sources) {
    const sourcesBox = document.createElement('div');
    sourcesBox.className = 'turn-sources';
    const titleSpan = document.createElement('span');
    titleSpan.className = 'turn-sources-title';
    titleSpan.textContent = 'Sources:';
    sourcesBox.appendChild(titleSpan);

    sources.forEach(src => {
      const pill = document.createElement('a');
      pill.className = 'turn-source-pill';
      pill.href = src.url;
      pill.target = '_blank';
      pill.rel = 'noopener noreferrer';
      pill.title = src.title || src.url;
      pill.innerHTML = `<span>🌐</span> <span>${escapeHtml(src.title || src.url)}</span>`;
      sourcesBox.appendChild(pill);
    });
    return sourcesBox;
  }

  function appendAssistantTurn(turnId, text, origin = 'VOICE', artifact = null, sources = []) {
    if (!els.markStream || !text.trim()) return;

    let card = els.markStream.querySelector(`[data-turn-id="${turnId}"]`);
    if (!card) {
      card = document.createElement('div');
      card.className = 'turn-bubble mark-bubble';
      card.dataset.turnId = String(turnId);

      const header = document.createElement('div');
      header.className = 'turn-header';
      const webBadge = (Array.isArray(sources) && sources.length > 0)
        ? `<span class="web-search-badge">🌐 Web Grounded</span>`
        : '';
      header.innerHTML = `
        <span class="turn-origin">MARK // ${Backend.model.toUpperCase()}</span>
        ${webBadge}
        <span class="turn-timestamp">${formatTime()}</span>
      `;

      const contentHolder = document.createElement('div');
      contentHolder.className = 'turn-content mark-text';
      contentHolder.appendChild(formatContent(text));

      card.append(header, contentHolder);
      if (artifact) {
        card.appendChild(createArtifactCard(artifact));
      }
      if (Array.isArray(sources) && sources.length > 0) {
        card.appendChild(renderSourcesBlock(sources));
      }
      els.markStream.appendChild(card);
    } else {
      const contentHolder = card.querySelector('.turn-content.mark-text');
      if (contentHolder) {
        contentHolder.replaceChildren(formatContent(text));
      }
      if (artifact) {
        const existingCard = card.querySelector('.artifact-card');
        if (existingCard) existingCard.remove();
        card.appendChild(createArtifactCard(artifact));
      }
      if (Array.isArray(sources) && sources.length > 0) {
        const existingSources = card.querySelector('.turn-sources');
        if (existingSources) existingSources.remove();
        card.appendChild(renderSourcesBlock(sources));
      }
    }

    maybeScrollToBottom(els.markStream);
    return card;
  }


  /* ════════════════════════════════════════════════════════════
     6.5. MULTIMODAL UPLOADS & ATTACHMENT TRAY
     ════════════════════════════════════════════════════════════ */
  let attachedFiles = [];

  function formatFileSize(bytes) {
    if (!bytes || bytes <= 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
  }

  function renderAttachedChips() {
    if (!els.attachedFiles) return;
    els.attachedFiles.innerHTML = '';
    if (attachedFiles.length === 0) {
      els.attachedFiles.style.display = 'none';
      return;
    }
    els.attachedFiles.style.display = 'flex';

    attachedFiles.forEach((file, index) => {
      const chip = document.createElement('div');
      chip.className = 'attached-chip';
      chip.dataset.fileId = file.file_id;

      const typeSpan = document.createElement('span');
      typeSpan.className = 'chip-type';
      typeSpan.textContent = (file.file_type || 'FILE').toUpperCase();

      const nameSpan = document.createElement('span');
      nameSpan.className = 'chip-name';
      nameSpan.textContent = file.filename || file.clean_filename || 'Attachment';
      nameSpan.title = file.filename;

      const sizeSpan = document.createElement('span');
      sizeSpan.className = 'chip-size';
      sizeSpan.textContent = formatFileSize(file.size_bytes);

      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'chip-remove';
      removeBtn.innerHTML = '&times;';
      removeBtn.setAttribute('aria-label', `Remove ${file.filename}`);
      removeBtn.title = 'Remove attached file';
      removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        removeAttachedFile(index);
      });

      chip.append(typeSpan, nameSpan, sizeSpan, removeBtn);
      els.attachedFiles.appendChild(chip);
    });
  }

  function removeAttachedFile(index) {
    if (index >= 0 && index < attachedFiles.length) {
      attachedFiles.splice(index, 1);
      renderAttachedChips();
    }
  }

  function clearAttachedFiles() {
    attachedFiles = [];
    renderAttachedChips();
  }

  function showUploadProgress(pct) {
    if (!els.uploadProgressBar || !els.uploadProgressFill) return;
    if (pct > 0 && pct < 100) {
      els.uploadProgressBar.style.display = 'block';
      els.uploadProgressFill.style.width = `${pct}%`;
    } else if (pct >= 100) {
      els.uploadProgressBar.style.display = 'block';
      els.uploadProgressFill.style.width = '100%';
      setTimeout(() => {
        if (els.uploadProgressBar) els.uploadProgressBar.style.display = 'none';
        if (els.uploadProgressFill) els.uploadProgressFill.style.width = '0%';
      }, 400);
    } else {
      els.uploadProgressBar.style.display = 'none';
      els.uploadProgressFill.style.width = '0%';
    }
  }

  async function handleFileUpload(files) {
    if (!files || files.length === 0) return;
    const fileList = Array.from(files);

    for (const file of fileList) {
      if (file.size > 50 * 1024 * 1024) {
        setState('idle', `"${file.name}" exceeds the 50 MB limit.`);
        continue;
      }
      try {
        showUploadProgress(20);
        setState('thinking', `Ingesting ${file.name}...`);
        const record = await Backend.uploadFile(file, (pct) => {
          showUploadProgress(pct);
        });
        showUploadProgress(100);
        attachedFiles.push(record);
        renderAttachedChips();
        setState('idle', `Attached: ${record.filename}`);
      } catch (err) {
        showUploadProgress(0);
        console.error('[Mark] File upload failed:', err);
        setState('idle', `Upload error: ${err.message}`);
      }
    }
  }

  /* ════════════════════════════════════════════════════════════
     7. UNIFIED INPUT SUBMISSION ENGINE (VOICE & TEXT)
     ════════════════════════════════════════════════════════════ */
  let activeTextAbort = null;
  let isPdfGenerating = false;
  let activeGenerationEventSource = null;

  function attachGenerationStream(statusData) {
    if (activeGenerationEventSource) return;

    const turnId = `recovered_${Date.now()}`;
    const assistantTurnCard = appendAssistantTurn(
      turnId,
      statusData.message || 'Connecting to ongoing document generation...',
      statusData.origin || 'RESTORED'
    );

    let artCard = createArtifactCard({
      status: 'generating',
      progress_message: statusData.message || 'Generating document...',
      display_name: statusData.display_title || 'Document.pdf',
      artifact_id: statusData.artifact_id,
    });
    assistantTurnCard.appendChild(artCard);

    setState('thinking', statusData.message || 'Generating document...');

    const es = new EventSource('/api/generation/stream');
    activeGenerationEventSource = es;

    es.onmessage = (event) => {
      if (!event.data) return;
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'progress') {
          setState('thinking', data.message);
          const progEl = artCard.querySelector('.artifact-progress');
          if (progEl) progEl.textContent = data.message;
        } else if (data.type === 'artifact') {
          es.close();
          activeGenerationEventSource = null;
          artCard.replaceWith(createArtifactCard(data.artifact));
          setState('idle', 'Document ready');
        } else if (data.type === 'cancelled') {
          es.close();
          activeGenerationEventSource = null;
          const progEl = artCard.querySelector('.artifact-progress');
          if (progEl) progEl.textContent = 'Generation aborted by user.';
          artCard.dataset.status = 'failed';
          const stopBtn = artCard.querySelector('.stop-btn');
          if (stopBtn) stopBtn.remove();
          setState('idle', 'Generation aborted by user');
        } else if (data.type === 'error' || data.done) {
          es.close();
          activeGenerationEventSource = null;
          artCard.replaceWith(createArtifactCard({ status: 'failed', error_message: data.error || 'Generation failed.' }));
          setState('idle', 'Standby');
        }
      } catch (e) {
        console.warn('[Mark] SSE parse notice:', e);
      }
    };

    es.onerror = () => {
      es.close();
      activeGenerationEventSource = null;
    };
  }

  async function handleUserSubmit(text, origin = 'TEXT', attachments = []) {
    const hasAttachments = Array.isArray(attachments) && attachments.length > 0;
    if ((!text.trim() && !hasAttachments) || currentState === 'offline') return;

    const cleanText = text.trim() || 'Please analyze and explain the attached document.';

    // Gate check for voice origin submissions
    if (origin === 'VOICE' && !hasAttachments && !isMeaningfulPrompt(cleanText)) {
      console.log('[handleUserSubmit] Voice prompt rejected by gate check:', cleanText);
      playAudioPing();
      setState('listening', 'Listening for your command');
      VoiceManager.startListeningWindow(5000);
      return;
    }

    const currentAttachments = [...attachments];
    const fileIds = currentAttachments.map(f => f.file_id);

    clearAttachedFiles();

    if (origin === 'TEXT') {
      Backend.interrupt().catch(() => {});
      AudioController.stop();
    }

    if (activeTextAbort && !isPdfGenerating) activeTextAbort.abort();
    activeTextAbort = new AbortController();
    const sig = activeTextAbort.signal;

    const turnId = `${origin.toLowerCase()}_${Date.now()}`;
    appendUserTurn(turnId, cleanText, origin, currentAttachments);
    conversationHistory.push({ role: 'user', content: cleanText });

    setState('thinking', 'Neural inference processing');

    let assistantTurnCard = null;
    let activeSources = [];

    try {
      const result = await Backend.ask(
        cleanText,
        conversationHistory,
        (token, accumulated, extra) => {
          if (extra && extra.type === 'search_start') {
            setState('searching', extra.message || 'Searching the web…');
            if (els.searchCardDesc) els.searchCardDesc.textContent = extra.message || 'Searching the web for live data…';
          } else if (extra && extra.type === 'search_done') {
            if (extra.sources) activeSources = extra.sources;
            setState('thinking', 'Neural inference processing');
          } else if (extra && extra.type === 'search_error') {
            setState('thinking', 'Neural inference processing');
          } else if (extra && extra.type === 'task_progress') {
            setState('thinking', extra.message || 'Executing workflow step…');
            if (els.task) {
              els.task.hidden = false;
              const li = document.createElement('li');
              li.textContent = `[${extra.stage || 'task'}] ${extra.message || ''}`;
              els.task.appendChild(li);
            }
          } else if (extra && extra.type === 'sentence' && extra.sentence) {
            AudioController.enqueueSentence(extra.sentence, extra.emotion_style);
          } else if (extra && extra.type === 'progress') {
            if (!isPdfGenerating) isPdfGenerating = true;
            if (els.liveSearchCard) els.liveSearchCard.hidden = true;
            if (els.liveThinkingCard) els.liveThinkingCard.hidden = true;
            setState('processing', extra.message);
            if (!assistantTurnCard) {
              assistantTurnCard = appendAssistantTurn(turnId, accumulated || 'Right away, sir. Generating document...', origin);
            }
            let card = assistantTurnCard.querySelector('.artifact-card');
            if (!card) {
              card = createArtifactCard({ status: 'generating', progress_message: extra.message, display_name: 'Document.pdf' });
              assistantTurnCard.appendChild(card);
            } else {
              const progEl = card.querySelector('.artifact-progress');
              if (progEl) progEl.textContent = extra.message;
            }
          } else if (extra && extra.type === 'artifact' && assistantTurnCard) {
            const existingCard = assistantTurnCard.querySelector('.artifact-card');
            if (existingCard) existingCard.remove();
            assistantTurnCard.appendChild(createArtifactCard(extra.artifact));
          } else if (extra && extra.type === 'cancelled' && assistantTurnCard) {
            const existingCard = assistantTurnCard.querySelector('.artifact-card');
            if (existingCard) {
              const progEl = existingCard.querySelector('.artifact-progress');
              if (progEl) progEl.textContent = 'Generation aborted by user.';
              existingCard.dataset.status = 'failed';
              const stopBtn = existingCard.querySelector('.stop-btn');
              if (stopBtn) stopBtn.remove();
            } else {
              assistantTurnCard.appendChild(createArtifactCard({ status: 'failed', error_message: 'Generation aborted by user.' }));
            }
          } else if (extra && extra.type === 'error' && assistantTurnCard) {
            const existingCard = assistantTurnCard.querySelector('.artifact-card');
            if (existingCard) existingCard.remove();
            assistantTurnCard.appendChild(createArtifactCard({ status: 'failed', error_message: extra.error || 'Generation failed.' }));
          }

          if (!assistantTurnCard) {
            assistantTurnCard = appendAssistantTurn(turnId, accumulated, origin, null, activeSources);
          } else {
            const contentHolder = assistantTurnCard.querySelector('.turn-content.mark-text');
            if (contentHolder && accumulated) contentHolder.replaceChildren(formatContent(accumulated));
            maybeScrollToBottom(els.markStream);
          }
        },
        sig,
        fileIds,
        alwaysSearchActive
      );

      const replyText = (result && typeof result === 'object') ? result.reply : result;
      const artifact = (result && typeof result === 'object') ? result.artifact : null;
      const sources = (result && typeof result === 'object' && result.sources) ? result.sources : activeSources;

      if (!assistantTurnCard) {
        appendAssistantTurn(turnId, replyText, origin, artifact, sources);
      } else {
        const contentHolder = assistantTurnCard.querySelector('.turn-content.mark-text');
        if (contentHolder) contentHolder.replaceChildren(formatContent(replyText));
        if (artifact) {
          const existingCard = assistantTurnCard.querySelector('.artifact-card');
          if (existingCard) existingCard.remove();
          assistantTurnCard.appendChild(createArtifactCard(artifact));
        }
        if (Array.isArray(sources) && sources.length > 0) {
          const existingSources = assistantTurnCard.querySelector('.turn-sources');
          if (existingSources) existingSources.remove();
          assistantTurnCard.appendChild(renderSourcesBlock(sources));
        }
      }

      conversationHistory.push({ role: 'assistant', content: replyText });
      isPdfGenerating = false;

      if (!AudioController.isPlaying && AudioController.queue.length === 0) {
        // Part 1 #5, Part 2D & Part 3: Return cleanly to IDLE after response finishes without starting mic listening
        setState('idle', 'Waiting for “Hey Mark”');
      }
    } catch (err) {
      isPdfGenerating = false;
      if (err.name !== 'AbortError') {
        if (!assistantTurnCard) {
          appendAssistantTurn(turnId, `I encountered an error processing that: ${err.message}`, origin);
        } else {
          const existingCard = assistantTurnCard.querySelector('.artifact-card');
          if (existingCard) existingCard.remove();
          assistantTurnCard.appendChild(createArtifactCard({ status: 'failed', error_message: err.message }));
        }
        setState('error', err.message);
      }
    } finally {
      if (els.liveSearchCard) els.liveSearchCard.hidden = true;
      if (els.liveThinkingCard) els.liveThinkingCard.hidden = true;
      activeTextAbort = null;
      if (els.msg) els.msg.focus();
    }
  }

  function handleTypedSubmit(text) {
    return handleUserSubmit(text, 'TEXT', attachedFiles);
  }

  /* ════════════════════════════════════════════════════════════
     8. VOICE TELEMETRY POLLING & LIFECYCLE
     ════════════════════════════════════════════════════════════ */
  let lastSeenVoiceTurnId = 0;
  const renderedVoiceTurnIds = new Set();
  let handsFreeActive = true;
  let pollFailureCount = 0;
  let disconnectBackoffMs = 1000;
  let isVoicePollInFlight = false;

  async function pollVoiceTelemetry() {
    if (isVoicePollInFlight) return;
    isVoicePollInFlight = true;
    try {
      const data = await Backend.getVoiceStatus();

      pollFailureCount = 0;
      if (!Backend.isOnline) {
        Backend.isOnline = true;
        setConnectionState(ConnectionState.CONNECTED, Backend.model);
        if (els.liveOfflineCard) els.liveOfflineCard.hidden = true;
      }

      handsFreeActive = !!data.hands_free;
      if (els.hfBtn) {
        els.hfBtn.setAttribute('aria-pressed', handsFreeActive ? 'true' : 'false');
      }
      if (data.headphones_mode !== undefined && els.headphonesBtn) {
        headphonesActive = !!data.headphones_mode;
        els.headphonesBtn.setAttribute('aria-pressed', headphonesActive ? 'true' : 'false');
      }

      const vState = data.state;
      const isRecentlyInterrupted = (Date.now() - lastInterruptTimestamp) < 3000;

      // Real state machine synchronization
      if (currentState !== 'permission') {
        if (isRecentlyInterrupted && currentState === 'listening') {
          // Preserve hot listening state during barge-in window, suppress stale speaking telemetry
        } else if (vState === 'SPEAKING' || AudioController.isPlaying) {
          if (!isRecentlyInterrupted && currentState !== 'speaking') setState('speaking');
        } else if (vState === 'THINKING' || vState === 'PROCESSING') {
          if (isMeaningfulPrompt(data.last_transcript)) {
            if (!isRecentlyInterrupted && currentState !== 'processing') setState('processing');
          } else if (!isRecentlyInterrupted && !AudioController.isPlaying && currentState === 'processing') {
            setState('idle', 'Waiting for “Hey Mark”');
          }
        } else if (vState === 'INTERRUPT_VALIDATION') {
          // Keep current state until 5-stage speaker/language gate approves or rejects interruption
        } else if (vState === 'WAKE_WORD_DETECTED') {
          if (!isRecentlyInterrupted && currentState !== 'listening') setState('listening', 'Wake word detected…');
        } else if (vState === 'LISTENING_FOR_COMMAND' || vState === 'LISTENING TO COMMAND' || vState === 'LISTENING') {
          if (currentState !== 'listening') {
            setState('listening', 'Microphone active · Listening to you');
            if (els.captureTitle) els.captureTitle.textContent = 'LISTENING FOR COMMAND';
            if (!handsFreeActive) VoiceManager.startListeningWindow(5000);
          }
        } else if (vState === 'TRANSCRIBING') {
          // While decoding speech acoustic stream, keep state in listening to avoid deadlock
          if (currentState !== 'listening') {
            setState('listening', 'Transcribing speech…');
          }
        } else if (vState === 'GREETING' || vState === 'HEY MARK DETECTED') {
          if (!isRecentlyInterrupted && currentState !== 'speaking') setState('speaking', 'Greeting · Active conversation');
        } else if (vState === 'WAKE_WORD_LISTENING' || vState === 'STANDBY' || vState === 'IDLE') {
          if (currentState !== 'idle' && !activeTextAbort && !AudioController.isPlaying && !isRecentlyInterrupted) {
            setState('idle', 'Waiting for “Hey Mark”');
          }
        } else if (vState === 'DISABLED') {
          if (currentState !== 'idle' && !activeTextAbort && !AudioController.isPlaying && !isRecentlyInterrupted) {
            setState('idle', 'Hands-free off · Standby');
          }
        } else if (vState === 'MICROPHONE ERROR' || vState === 'ERROR_RECOVERY') {
          setState('error', data.error || 'Voice subsystem recovering');
        }
      }

      // Synchronize authoritative voice turns into conversation HUD in real time
      if (typeof data.turn_id === 'number' && data.turn_id > 0) {
        const turnId = `voice_turn_${data.turn_id}`;
        const transcript = (data.last_transcript || '').trim();
        const reply = (data.last_reply || data.partial_reply || '').trim();
        const artifact = data.last_artifact || null;
        const isCancelled = !!(data.turn_cancelled || data.turn_status === 'CANCELLED');

        if (!isCancelled && transcript && isMeaningfulPrompt(transcript) && !isSleepCommand(transcript)) {
          // 1. Sync User spoken prompt to left side of chat HUD (You stream) - at most once per turn_id
          if (!renderedVoiceTurnIds.has(data.turn_id)) {
            appendUserTurn(turnId, transcript, 'VOICE');
            renderedVoiceTurnIds.add(data.turn_id);
            lastSeenVoiceTurnId = Math.max(lastSeenVoiceTurnId, data.turn_id);
          }

          // 2. Sync Mark's generated response to right side of chat HUD (Mark stream)
          if (reply) {
            appendAssistantTurn(turnId, reply, 'VOICE', artifact);
            if (data.turn_status === 'COMPLETE' && !conversationHistory.some(m => m._turnId === turnId)) {
              conversationHistory.push({ role: 'user', content: transcript, _turnId: turnId });
              conversationHistory.push({ role: 'assistant', content: reply, _turnId: turnId });
            }
          }
        } else if (transcript && isSleepCommand(transcript)) {
          if (data.turn_id > lastSeenVoiceTurnId) {
            lastSeenVoiceTurnId = data.turn_id;
            console.log('[Telemetry] Sleep command detected:', transcript);
            setState('idle', 'Mark on standby · Waiting for “Hey Mark”');
          }
        }
      }
    } catch {
      pollFailureCount++;
      if (pollFailureCount >= 3) {
        if (Backend.isOnline) {
          Backend.isOnline = false;
          setConnectionState(ConnectionState.CONNECTION_LOST, 'Backend busy or unreachable — click Reconnect only if persistent.');
          setState('offline', 'Backend connection lost');
          // Part 1 & Part 5E: NEVER automatically trigger /api/supervisor/restart on busy/slow polls.
          // Non-destructive health checks will auto-reconnect as soon as backend responds.
        } else {
          Backend.checkHealth().catch(() => {});
        }
      }
    } finally {
      isVoicePollInFlight = false;
    }
  }

  /* ════════════════════════════════════════════════════════════
     9. EVENT WIRING & KEYBOARD SHORTCUTS
     ════════════════════════════════════════════════════════════ */
  function interruptAll() {
    lastInterruptTimestamp = Date.now();
    AudioController.stop();
    VoiceManager.stopMediaRecorder();
    if (activeTextAbort && !isPdfGenerating) {
      activeTextAbort.abort();
      activeTextAbort = null;
    }
    Backend.interrupt().catch(() => {});
    Backend.stopVoice().catch(() => {});
    setState('idle', 'Interrupted · Standby');
  }

  // Form submit (typed text)
  if (els.form) {
    els.form.addEventListener('submit', e => {
      e.preventDefault();
      const v = els.msg ? els.msg.value : '';
      if (!v.trim() && attachedFiles.length === 0) {
        return;
      }
      if (els.msg) {
        els.msg.value = '';
        els.msg.style.height = 'auto';
      }
      handleTypedSubmit(v);
    });
  }

  // Send button explicit click
  if (els.sendBtn) {
    els.sendBtn.addEventListener('click', e => {
      e.preventDefault();
      const v = els.msg ? els.msg.value : '';
      if (!v.trim() && attachedFiles.length === 0) {
        return;
      }
      if (els.msg) {
        els.msg.value = '';
        els.msg.style.height = 'auto';
      }
      handleTypedSubmit(v);
    });
  }

  // Textarea auto-resize, Enter submit, Shift+Enter newline, and IME composition safety
  if (els.msg) {
    els.msg.addEventListener('keydown', e => {
      if (e.key === 'Enter') {
        // Prevent accidental submit during IME character composition
        if (e.isComposing || e.keyCode === 229) {
          return;
        }
        if (!e.shiftKey) {
          e.preventDefault();
          const v = els.msg.value;
          if (!v.trim() && attachedFiles.length === 0) {
            return;
          }
          els.msg.value = '';
          els.msg.style.height = 'auto';
          handleTypedSubmit(v);
        }
      }
    });

    els.msg.addEventListener('input', () => {
      els.msg.style.height = 'auto';
      els.msg.style.height = Math.min(els.msg.scrollHeight, 140) + 'px';
    });
  }

  // Mic Button Action
  if (els.mic) {
    els.mic.addEventListener('click', async () => {
      await VoiceManager.init();
      if (currentState === 'listening') {
        interruptAll();
      } else {
        if (!handsFreeActive) {
          try {
            await Backend.toggleHandsFree(true);
            handsFreeActive = true;
            if (els.hfBtn) els.hfBtn.setAttribute('aria-pressed', 'true');
          } catch {}
        }
        await Backend.triggerVoice();
        setState('listening', 'Microphone active');
        VoiceManager.startListeningWindow(5000);
      }
    });
  }

  if (els.stopListen) {
    els.stopListen.addEventListener('click', interruptAll);
  }

  if (els.cancelListen) {
    els.cancelListen.addEventListener('click', interruptAll);
  }

  if (els.interrupt) {
    els.interrupt.addEventListener('click', () => VoiceManager.handleBargeIn());
  }

  if (els.stopThink) {
    els.stopThink.addEventListener('click', interruptAll);
  }

  if (els.reconnect) {
    els.reconnect.addEventListener('click', async () => {
      await attemptBackendRecovery(true);
    });
  }

  if (els.toggleDiagBtn && els.offlineDiagnostics) {
    els.toggleDiagBtn.addEventListener('click', () => {
      const isHidden = els.offlineDiagnostics.hidden;
      els.offlineDiagnostics.hidden = !isHidden;
      els.toggleDiagBtn.textContent = isHidden ? 'Hide Diagnostics' : 'Diagnostics';
      if (isHidden && (!els.diagnosticLogs || !els.diagnosticLogs.textContent || els.diagnosticLogs.textContent === 'No recent logs available.')) {
        fetchSupervisorDiagnostics();
      }
    });
  }

  if (els.copyDiagBtn && els.diagnosticLogs) {
    els.copyDiagBtn.addEventListener('click', () => {
      const text = `${els.diagnosticCategory ? els.diagnosticCategory.textContent : ''}\n${els.diagnosticSummary ? els.diagnosticSummary.textContent : ''}\n${els.diagnosticRemediation ? els.diagnosticRemediation.textContent : ''}\n\nLOGS:\n${els.diagnosticLogs.textContent || ''}`;
      if (navigator.clipboard) {
        navigator.clipboard.writeText(text).then(() => {
          const orig = els.copyDiagBtn.textContent;
          els.copyDiagBtn.textContent = 'COPIED!';
          setTimeout(() => { els.copyDiagBtn.textContent = orig; }, 1500);
        }).catch(() => {});
      }
    });
  }

  let headphonesActive = false;
  let alwaysSearchActive = false;

  // Headphones Mode Toggle Button (Bug 1)
  if (els.headphonesBtn) {
    els.headphonesBtn.addEventListener('click', async () => {
      headphonesActive = !headphonesActive;
      els.headphonesBtn.setAttribute('aria-pressed', headphonesActive ? 'true' : 'false');
      await Backend.setHeadphonesMode(headphonesActive);
    });
  }

  // Always Search Toggle Button (Bug 5.1)
  if (els.alwaysSearchBtn) {
    els.alwaysSearchBtn.addEventListener('click', () => {
      alwaysSearchActive = !alwaysSearchActive;
      els.alwaysSearchBtn.setAttribute('aria-pressed', alwaysSearchActive ? 'true' : 'false');
    });
  }

  // Hands-free Toggle Button
  if (els.hfBtn) {
    els.hfBtn.addEventListener('click', async () => {
      const next = !handsFreeActive;
      els.hfBtn.disabled = true;
      try {
        if (!next) await Backend.stopVoice();
        const res = await Backend.toggleHandsFree(next);
        handsFreeActive = !!res.hands_free;
        els.hfBtn.setAttribute('aria-pressed', handsFreeActive ? 'true' : 'false');
        if (!handsFreeActive) {
          setState('idle', 'Hands-free disabled');
        } else {
          setState('idle', 'Waiting for “Hey Mark”');
        }
      } catch (e) {
        console.error('Hands-free toggle error:', e);
      } finally {
        els.hfBtn.disabled = false;
      }
    });
  }

  // Clear Log Button
  if (els.clearBtn) {
    els.clearBtn.addEventListener('click', async () => {
      interruptAll();
      clearAttachedFiles();
      if (els.youStream) els.youStream.replaceChildren();
      if (els.markStream) els.markStream.replaceChildren();
      conversationHistory.length = 0;
      userTurnCount = 0;
      if (els.youCount) els.youCount.textContent = '0 TURNS';
      await Backend.clearChat();
      setState('idle', 'Conversation history cleared');
      if (els.msg) els.msg.focus();
    });
  }

  // Multimodal File Attachment & Drag-and-Drop
  let dragCounter = 0;
  window.addEventListener('dragenter', (e) => {
    e.preventDefault();
    dragCounter++;
    if (els.dropOverlay) {
      els.dropOverlay.classList.add('active');
      els.dropOverlay.setAttribute('aria-hidden', 'false');
    }
  });

  window.addEventListener('dragover', (e) => {
    e.preventDefault();
    if (e.dataTransfer) {
      e.dataTransfer.dropEffect = 'copy';
    }
  });

  window.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dragCounter--;
    if (dragCounter <= 0) {
      dragCounter = 0;
      if (els.dropOverlay) {
        els.dropOverlay.classList.remove('active');
        els.dropOverlay.setAttribute('aria-hidden', 'true');
      }
    }
  });

  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragCounter = 0;
    if (els.dropOverlay) {
      els.dropOverlay.classList.remove('active');
      els.dropOverlay.setAttribute('aria-hidden', 'true');
    }
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileUpload(e.dataTransfer.files);
    }
  });

  if (els.attachBtn && els.fileInput) {
    els.attachBtn.addEventListener('click', () => {
      els.fileInput.click();
    });

    els.fileInput.addEventListener('change', () => {
      if (els.fileInput.files && els.fileInput.files.length > 0) {
        handleFileUpload(els.fileInput.files);
        els.fileInput.value = '';
      }
    });
  }

  // Global Keyboard Shortcuts
  document.addEventListener('keydown', e => {
    const isTyping = /^(INPUT|TEXTAREA)$/.test(e.target.tagName);

    if (e.key === 'Escape') {
      interruptAll();
    } else if (e.key === ' ' && currentState === 'speaking' && !isTyping) {
      e.preventDefault();
      VoiceManager.handleBargeIn();
    } else if (e.key === '/' && !isTyping) {
      e.preventDefault();
      if (els.msg) els.msg.focus();
    }
  });

  // Client Unload Beacons
  window.addEventListener('pagehide', () => {
    try { navigator.sendBeacon('/api/voice/leave'); } catch {}
  });
  window.addEventListener('beforeunload', () => {
    try { navigator.sendBeacon('/api/voice/leave'); } catch {}
  });

  /* ════════════════════════════════════════════════════════════
     10. BOOTSTRAP & INITIALIZATION
     ════════════════════════════════════════════════════════════ */
  setConnectionState(ConnectionState.CONNECTING);
  buildScene();
  setState('idle', 'Connecting to neural interface...');

  // Warmed up voice manager on user gesture
  const initVoiceGesture = () => {
    VoiceManager.init();
    window.removeEventListener('click', initVoiceGesture);
    window.removeEventListener('keydown', initVoiceGesture);
  };
  window.addEventListener('click', initVoiceGesture);
  window.addEventListener('keydown', initVoiceGesture);

  // Verify backend health
  Backend.checkHealth().then(ok => {
    if (ok) {
      setState('idle');
      if (els.pipeLlmText) els.pipeLlmText.textContent = Backend.model.toUpperCase();
      if (els.youStream && els.youStream.children.length === 0) {
        fetch('/api/history').then(r => r.ok ? r.json() : null).then(hist => {
          const turns = (hist && Array.isArray(hist.turns)) ? hist.turns : [];
          let tIdx = 0;
          for (let i = 0; i < turns.length; i++) {
            const t = turns[i];
            if (t.role === 'user') {
              tIdx++;
              appendUserTurn(`restored_${tIdx}`, t.content, 'RESTORED');
            } else if (t.role === 'assistant') {
              appendAssistantTurn(`restored_${tIdx || i}`, t.content, 'RESTORED');
            }
          }
        }).catch(() => {});
      }
      Backend.getStatus().then(status => {
        if (status && status.is_generating) {
          console.log('[Mark] Active background generation detected. Re-attaching to stream...');
          attachGenerationStream(status);
        }
      }).catch(() => {});
    } else {
      setConnectionState(ConnectionState.CONNECTION_LOST);
      setState('offline');
    }
  }).catch(() => {
    setConnectionState(ConnectionState.CONNECTION_LOST);
    setState('offline');
  });

  // SSE voice event stream to avoid hammering /api/voice/status (Part 4), with low-frequency fallback poll
  let voiceEventStream = null;
  let sseVoiceConnected = false;
  function startVoiceEventStream() {
    if (typeof EventSource === 'undefined' || voiceEventStream) return;
    try {
      voiceEventStream = new EventSource('/api/voice/events');
      voiceEventStream.onopen = () => { sseVoiceConnected = true; };
      voiceEventStream.onmessage = (evt) => {
        if (!evt.data) return;
        const payload = jsonParseSafe(evt.data);
        if (payload && payload.type === 'interrupt_accepted') {
          VoiceManager.handleBargeIn();
        } else if (payload && payload.state) {
          pollVoiceTelemetry();
        }
      };
      voiceEventStream.onerror = () => {
        sseVoiceConnected = false;
      };
    } catch {}
  }
  startVoiceEventStream();

  // Adaptive polling: 3500ms low-overhead check when SSE stream active, 1200ms otherwise, exponential backoff on disconnect
  let pollTimer = null;
  async function pollLoop() {
    await pollVoiceTelemetry();
    const isActive = (currentState === 'listening' || currentState === 'transcribing' || currentState === 'thinking' || currentState === 'speaking');
    let delay = sseVoiceConnected ? (isActive ? 2000 : 4000) : (isActive ? 500 : 1200);
    if (currentConnState !== ConnectionState.CONNECTED || !Backend.isOnline) {
      disconnectBackoffMs = Math.min(disconnectBackoffMs * 1.5, 5000);
      delay = disconnectBackoffMs;
    } else {
      disconnectBackoffMs = 1000;
    }
    pollTimer = setTimeout(pollLoop, delay);
  }
  pollLoop();
})();

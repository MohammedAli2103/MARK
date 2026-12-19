/**
 * Mark 2.0 — AI Chat Screen (Streaming, Voice I/O, Attachments, Model Selector,
 * Retry, Stop Generation, Markdown/Code Rendering, and Live Execution Visualization).
 */
(() => {
  'use strict';

  const { get, post, esc, toast } = window.MarkAPI;
  const { icon, hydrateIcons } = window.MarkIcons;

  let initialized = false;
  let messages = [];
  let attachments = [];
  let isStreaming = false;
  let activeAbort = null;
  let selectedModel = localStorage.getItem('mark2_chat_model') || 'auto';
  let alwaysSearch = false;
  let liveExecState = null;

  function renderMarkdownSafe(text) {
    if (!text) return '';
    if (typeof marked !== 'undefined' && marked.parse) {
      const html = marked.parse(String(text));
      return html;
    }
    return `<p>${esc(text).replace(/\n/g, '<br>')}</p>`;
  }

  function highlightCodeBlocks(container) {
    if (typeof hljs !== 'undefined' && container) {
      container.querySelectorAll('pre code').forEach(block => {
        try { hljs.highlightElement(block); } catch {}
      });
    }
  }

  function renderExecPanel() {
    const panel = document.getElementById('chatExecBody');
    const statusEl = document.getElementById('chatExecOverall');
    if (!panel || !statusEl) return;

    if (!liveExecState) {
      statusEl.innerHTML = `<span class="badge">Idle</span>`;
      panel.innerHTML = `<div class="empty-state" style="padding:18px">Multi-step tool executions, web searches, and verifications appear here in real time.</div>`;
      return;
    }

    const st = liveExecState.status || 'running';
    const badgeCls = st === 'completed' ? 'badge-green' : (st === 'failed' ? 'badge-red' : 'badge-blue');
    statusEl.innerHTML = `<span class="badge ${badgeCls}">${esc(st)}</span> <span class="muted" style="font:400 11px var(--mono)">${esc(liveExecState.elapsed_sec || 0)}s</span>`;

    const steps = liveExecState.steps || [];
    panel.innerHTML = steps.map((s, idx) => `
      <div class="exec-step ${esc(s.status)}">
        <div class="row-wrap" style="justify-content:space-between">
          <strong style="font-size:12.5px">${idx + 1}. ${esc(s.description || s.tool_name)}</strong>
          <span class="badge ${s.status === 'completed' ? 'badge-green' : (s.status === 'failed' ? 'badge-red' : 'badge-blue')}">${esc(s.status)}</span>
        </div>
        <div class="muted" style="font:400 11px var(--mono)">${esc(s.tool_name)}${s.verified ? ' · verified' : ''}</div>
        ${s.error ? `<div style="color:var(--red);font-size:11.5px">${esc(s.error)}</div>` : ''}
      </div>
    `).join('');
  }

  function renderMessages() {
    const feed = document.getElementById('chatMessagesFeed');
    if (!feed) return;
    if (!messages.length) {
      feed.innerHTML = `
        <div class="empty-state" style="margin:auto;max-width:520px">
          <h3 style="margin:0 0 8px;color:var(--text)">Mark 2.0 Ready</h3>
          <p style="margin:0 0 12px">Give natural instructions: manage tasks and deadlines, control Windows apps, automate Chrome, organize downloads, compare ChatGPT &amp; Gemini, or generate PDF/DOCX/Excel reports.</p>
          <div class="row-wrap" style="justify-content:center">
            <button type="button" class="btn btn-sm" data-sample="What are my pending tasks and upcoming deadlines?">Check my deadlines</button>
            <button type="button" class="btn btn-sm" data-sample="Give me my daily briefing">Daily briefing</button>
            <button type="button" class="btn btn-sm" data-sample="Prepare a professional PDF containing my upcoming deadlines and pending responsibilities.">Generate task PDF</button>
          </div>
        </div>
      `;
      feed.querySelectorAll('[data-sample]').forEach(b => {
        b.addEventListener('click', () => {
          const inp = document.getElementById('chatInputBox');
          if (inp) { inp.value = b.dataset.sample; sendChatMessage(); }
        });
      });
      return;
    }

    feed.innerHTML = messages.map((m, idx) => `
      <div class="chat-msg ${esc(m.role)}" data-msg-idx="${idx}">
        <div class="chat-msg-head">
          <span>${m.role === 'user' ? 'YOU' : `MARK // ${esc((m.model || selectedModel).toUpperCase())}`}</span>
          <span>${esc(m.time || '')}</span>
        </div>
        <div class="chat-msg-body">${m.role === 'user' ? esc(m.content).replace(/\n/g, '<br>') : renderMarkdownSafe(m.content || (m.streaming ? 'Thinking…' : ''))}</div>
        ${m.artifact ? `<div style="margin-top:8px"><a class="btn btn-sm btn-secondary" href="/api/artifacts/${encodeURIComponent(m.artifact.artifact_id)}?download=1">${icon('download', 14)} Download ${esc(m.artifact.display_name || 'PDF')}</a></div>` : ''}
        ${m.sources && m.sources.length ? `<div class="row-wrap" style="margin-top:8px">${m.sources.slice(0, 4).map(s => `<a class="badge badge-blue" href="${esc(s.url)}" target="_blank" rel="noopener">${esc((s.title || s.url).slice(0, 34))}</a>`).join('')}</div>` : ''}
        ${m.failed ? `<div style="margin-top:8px"><button type="button" class="btn btn-sm btn-danger" data-retry-idx="${idx}">${icon('refresh', 13)} Retry</button></div>` : ''}
      </div>
    `).join('');

    highlightCodeBlocks(feed);
    hydrateIcons(feed);
    feed.querySelectorAll('[data-retry-idx]').forEach(btn => {
      btn.addEventListener('click', () => {
        const i = Number(btn.dataset.retryIdx);
        const target = messages[i];
        if (target && target.retryPrompt) {
          messages.splice(i, 1);
          sendChatMessage(target.retryPrompt);
        }
      });
    });
    feed.scrollTop = feed.scrollHeight;
  }

  function renderAttachments() {
    const bar = document.getElementById('chatAttachmentsBar');
    if (!bar) return;
    bar.innerHTML = attachments.map((a, idx) => `
      <span class="att-chip">
        <span>${esc(a.filename)}</span>
        <button type="button" class="text-btn" data-rm-att="${idx}">&times;</button>
      </span>
    `).join('');
    bar.querySelectorAll('[data-rm-att]').forEach(b => {
      b.addEventListener('click', () => {
        attachments.splice(Number(b.dataset.rmAtt), 1);
        renderAttachments();
      });
    });
  }

  async function populateModelSelector() {
    const sel = document.getElementById('chatModelSelect');
    if (!sel) return;
    try {
      const mRes = await get('/api/models/status');
      const localModels = mRes.ollama?.models || ['qwen3.5:4b'];
      const options = [
        { val: 'auto', label: `Auto (Mark Operator + ${mRes.ollama?.active_model || 'qwen3.5:4b'})` },
        ...localModels.map(m => ({ val: `ollama:${m}`, label: `Ollama: ${m}` })),
        { val: 'gemini', label: `Gemini (${mRes.providers?.gemini?.configured ? 'Configured' : 'Key Missing'})` },
        { val: 'chatgpt', label: `ChatGPT (${mRes.providers?.chatgpt?.configured ? 'Configured' : 'Key Missing'})` },
        { val: 'collaborate', label: 'Collaborate: ChatGPT + Gemini' },
      ];
      sel.innerHTML = options.map(o => `<option value="${esc(o.val)}" ${o.val === selectedModel ? 'selected' : ''}>${esc(o.label)}</option>`).join('');
    } catch {}
  }

  async function loadHistoryIfEmpty() {
    if (messages.length > 0) return;
    try {
      const h = await get('/api/history');
      const turns = h.turns || [];
      messages = turns.map(t => ({
        role: t.role,
        content: t.content,
        model: 'history',
        time: '',
      }));
      renderMessages();
    } catch {}
  }

  async function sendChatMessage(overrideText = null) {
    if (isStreaming) return;
    const inp = document.getElementById('chatInputBox');
    const text = (overrideText !== null ? overrideText : (inp?.value || '')).trim();
    if (!text && !attachments.length) return;
    const promptText = text || 'Analyze the attached file(s).';
    if (overrideText === null && inp) inp.value = '';

    const nowStr = new Date().toTimeString().slice(0, 5);
    messages.push({ role: 'user', content: promptText, time: nowStr });
    const assistantMsg = { role: 'assistant', content: '', model: selectedModel, time: nowStr, streaming: true };
    messages.push(assistantMsg);
    const aIdx = messages.length - 1;

    const fileIds = attachments.map(a => a.file_id);
    attachments = [];
    renderAttachments();

    isStreaming = true;
    liveExecState = null;
    renderExecPanel();
    updateComposerButtons();
    renderMessages();

    activeAbort = new AbortController();
    window.MarkVoice.AudioController.stop();

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: activeAbort.signal,
        body: JSON.stringify({
          message: promptText,
          stream: true,
          file_ids: fileIds,
          always_search: alwaysSearch,
          model_choice: selectedModel,
        }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.error || `HTTP ${res.status}`);
      }

      const ctype = res.headers.get('Content-Type') || '';
      if (ctype.includes('text/event-stream')) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let accum = '';

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop() || '';
          for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed.startsWith('data:')) continue;
            const rawJson = trimmed.slice(5).trim();
            if (!rawJson) continue;
            let evt;
            try { evt = JSON.parse(rawJson); } catch { continue; }

            if (evt.turn_id) window.MarkVoice.AudioController.setTurnId(evt.turn_id);
            if (evt.type === 'operator_execution') {
              liveExecState = evt;
              renderExecPanel();
            } else if (evt.type === 'task_progress' || evt.type === 'search_start') {
              if (!liveExecState) liveExecState = { status: 'running', steps: [], elapsed_sec: 0 };
              liveExecState.steps = [...(liveExecState.steps || []).filter(s => s.tool_name !== evt.stage), {
                tool_name: evt.stage || 'step',
                description: evt.message || evt.query || 'Working…',
                status: 'running',
              }];
              renderExecPanel();
            } else if (evt.type === 'sentence' && evt.sentence) {
              window.MarkVoice.AudioController.enqueueSentence(evt.sentence, evt.emotion_style, evt.turn_id);
            } else if (evt.token) {
              accum += evt.token;
              messages[aIdx].content = accum;
              renderMessages();
            } else if (evt.type === 'artifact' && evt.artifact) {
              messages[aIdx].artifact = evt.artifact;
              messages[aIdx].content = evt.reply || accum;
              renderMessages();
            } else if (evt.done) {
              messages[aIdx].streaming = false;
              messages[aIdx].content = evt.reply || accum;
              if (evt.model) messages[aIdx].model = evt.model;
              if (evt.sources) messages[aIdx].sources = evt.sources;
              if (evt.operator && Array.isArray(evt.operator.steps)) {
                liveExecState = {
                  status: evt.operator.status || 'completed',
                  elapsed_sec: evt.operator.elapsed_sec || 0,
                  steps: evt.operator.steps,
                };
                renderExecPanel();
              } else if (liveExecState) {
                liveExecState.status = 'completed';
                liveExecState.steps = (liveExecState.steps || []).map(s => ({ ...s, status: 'completed' }));
                renderExecPanel();
              }
              renderMessages();
            } else if (evt.type === 'error' || evt.error) {
              messages[aIdx].streaming = false;
              messages[aIdx].failed = true;
              messages[aIdx].retryPrompt = promptText;
              messages[aIdx].content = evt.reply || evt.error || 'Request failed.';
              renderMessages();
            }
          }
        }
      } else {
        const data = await res.json();
        messages[aIdx].streaming = false;
        messages[aIdx].content = data.reply || '';
        if (data.artifact) messages[aIdx].artifact = data.artifact;
        if (data.sources) messages[aIdx].sources = data.sources;
        renderMessages();
      }
      window.MarkShell.refreshGlobalStatus();
    } catch (err) {
      if (err.name === 'AbortError') {
        messages[aIdx].streaming = false;
        messages[aIdx].content = (messages[aIdx].content || '') + '\n\n*(Stopped by user)*';
      } else {
        messages[aIdx].streaming = false;
        messages[aIdx].failed = true;
        messages[aIdx].retryPrompt = promptText;
        messages[aIdx].content = `Error: ${err.message}`;
      }
      renderMessages();
    } finally {
      isStreaming = false;
      activeAbort = null;
      updateComposerButtons();
    }
  }

  function updateComposerButtons() {
    const sendBtn = document.getElementById('chatSendBtn');
    const stopBtn = document.getElementById('chatStopBtn');
    const modeInd = document.getElementById('chatModeIndicator');
    if (sendBtn) sendBtn.hidden = isStreaming;
    if (stopBtn) stopBtn.hidden = !isStreaming;
    if (modeInd) modeInd.textContent = isStreaming ? 'EXECUTING' : (window.MarkVoice.Recorder.isRecording ? 'LISTENING' : 'READY');
  }

  async function render() {
    const root = document.getElementById('view-chat');
    if (!root) return;

    if (!initialized) {
      initialized = true;
      root.innerHTML = `
        <div class="chat-layout">
          <div class="chat-main">
            <div class="chat-toolbar">
              <div class="row-wrap">
                <select id="chatModelSelect" class="select" aria-label="AI Model Selector">
                  <option value="auto">Auto (Mark Operator + Local)</option>
                </select>
                <button type="button" class="btn btn-sm" id="chatAlwaysSearchBtn">Web Search: Off</button>
                <button type="button" class="btn btn-sm" id="chatSpeechToggleBtn">${icon('volume-2', 14)} Speech: On</button>
                <button type="button" class="btn btn-sm" id="chatHandsFreeBtn">Hands-Free: On</button>
              </div>
              <div class="row-wrap">
                <span class="badge badge-accent" id="chatModeIndicator">READY</span>
                <button type="button" class="btn btn-sm" id="chatNewConvBtn">${icon('plus', 14)} New Chat</button>
              </div>
            </div>

            <div class="chat-messages" id="chatMessagesFeed"></div>

            <div class="chat-composer-wrap">
              <div class="chat-attachments-bar" id="chatAttachmentsBar"></div>
              <input type="file" id="chatFileInput" multiple hidden>
              <div class="chat-input-row">
                <button type="button" class="icon-btn" id="chatAttachBtn" title="Attach file">${icon('paperclip', 17)}</button>
                <textarea id="chatInputBox" rows="1" placeholder="Tell Mark what to do, ask a question, or press Mic to speak…"></textarea>
                <button type="button" class="icon-btn" id="chatMicBtn" title="Voice Input (Whisper)">${icon('mic', 17)}</button>
                <button type="button" class="btn btn-primary" id="chatSendBtn">${icon('send', 16)} Send</button>
                <button type="button" class="btn btn-danger" id="chatStopBtn" hidden>${icon('square', 15)} Stop</button>
              </div>
              <div class="chat-composer-meta">
                <span id="chatVoiceHint">Whisper STT &amp; Kokoro TTS integrated · Enter to send, Shift+Enter for newline</span>
                <span id="chatModelMeta">Model: ${esc(selectedModel)}</span>
              </div>
            </div>
          </div>

          <aside class="chat-exec-panel">
            <div class="card-head" style="margin-bottom:4px">
              <h3>Live Execution</h3>
              <div id="chatExecOverall"><span class="badge">Idle</span></div>
            </div>
            <div id="chatExecBody" class="stack"></div>
          </aside>
        </div>
      `;

      hydrateIcons(root);
      renderExecPanel();

      document.getElementById('chatModelSelect')?.addEventListener('change', e => {
        selectedModel = e.target.value;
        localStorage.setItem('mark2_chat_model', selectedModel);
        const mm = document.getElementById('chatModelMeta');
        if (mm) mm.textContent = `Model: ${selectedModel}`;
      });

      document.getElementById('chatAlwaysSearchBtn')?.addEventListener('click', e => {
        alwaysSearch = !alwaysSearch;
        e.currentTarget.textContent = `Web Search: ${alwaysSearch ? 'On' : 'Off'}`;
        e.currentTarget.classList.toggle('btn-secondary', alwaysSearch);
      });

      document.getElementById('chatSpeechToggleBtn')?.addEventListener('click', e => {
        const next = !window.MarkVoice.VoiceState.speechEnabled;
        window.MarkVoice.VoiceState.speechEnabled = next;
        if (!next) window.MarkVoice.AudioController.stop();
        e.currentTarget.innerHTML = `${icon(next ? 'volume-2' : 'volume-x', 14)} Speech: ${next ? 'On' : 'Off'}`;
      });

      document.getElementById('chatHandsFreeBtn')?.addEventListener('click', async e => {
        const next = !window.MarkVoice.VoiceState.handsFree;
        await window.MarkVoice.toggleHandsFree(next);
        e.currentTarget.textContent = `Hands-Free: ${next ? 'On' : 'Off'}`;
      });

      document.getElementById('chatNewConvBtn')?.addEventListener('click', async () => {
        await post('/api/chat/clear', {});
        messages = [];
        liveExecState = null;
        renderExecPanel();
        renderMessages();
        toast('Started a new conversation.', 'info');
      });

      document.getElementById('chatAttachBtn')?.addEventListener('click', () => {
        document.getElementById('chatFileInput')?.click();
      });
      document.getElementById('chatFileInput')?.addEventListener('change', async e => {
        const files = [...(e.target.files || [])];
        for (const f of files) {
          try {
            const up = await window.MarkVoice.uploadFile(f);
            attachments.push({ file_id: up.file_id, filename: up.filename || f.name });
            renderAttachments();
          } catch (err) {
            toast(`Upload failed: ${err.message}`, 'error');
          }
        }
        e.target.value = '';
      });

      document.getElementById('chatMicBtn')?.addEventListener('click', () => {
        window.MarkVoice.Recorder.start();
        updateComposerButtons();
      });

      window.MarkVoice.VoiceState.onTranscriptReady = text => {
        sendChatMessage(text);
      };
      window.MarkVoice.VoiceState.onStateChange = (st, detail) => {
        const hint = document.getElementById('chatVoiceHint');
        if (hint && detail) hint.textContent = detail;
        updateComposerButtons();
      };

      document.getElementById('chatSendBtn')?.addEventListener('click', () => sendChatMessage());
      document.getElementById('chatStopBtn')?.addEventListener('click', async () => {
        if (activeAbort) activeAbort.abort();
        await post('/api/cancel', {}).catch(() => {});
        await window.MarkVoice.interruptAll();
      });

      const inp = document.getElementById('chatInputBox');
      inp?.addEventListener('keydown', e => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          sendChatMessage();
        }
      });

      await loadHistoryIfEmpty();
    }

    await populateModelSelector();
    renderMessages();
  }

  window.MarkShell.registerPage('chat', render);
})();

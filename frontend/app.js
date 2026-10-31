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
    pipeLlm: $('#pipeLlm'),
    pipeTts: $('#pipeTts'),
    pipeSttText: $('#pipeSttText'),
    pipeLlmText: $('#pipeLlmText'),
    pipeTtsText: $('#pipeTtsText'),

    // Mark Column
    markTag: $('#markTag'),
    markMeta: $('#markMeta'),
    markStream: $('#markStream'),
    liveThinkingCard: $('#liveThinkingCard'),
    liveSpeakingCard: $('#liveSpeakingCard'),
    speakingStatusText: $('#speakingStatusText'),
    liveOfflineCard: $('#liveOfflineCard'),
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
     2. BACKEND API ADAPTER
     ════════════════════════════════════════════════════════════ */
  const Backend = {
    isOnline: false,
    model: 'Qwen 3.5 4B',

    async checkHealth(signal) {
      try {
        const res = await fetch('/api/health', { signal, cache: 'no-store' });
        if (!res.ok) throw new Error(`Health check returned HTTP ${res.status}`);
        const data = await res.json();
        this.isOnline = true;
        if (data.model) this.model = data.model;
        return true;
      } catch {
        this.isOnline = false;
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

    async ask(message, history = [], onChunk = null, signal, fileIds = []) {
      const isStreaming = typeof onChunk === 'function';
      const postPayload = { message, history, stream: isStreaming };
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
              if (parsed.type === 'progress') {
                onChunk('', fullReply, { type: 'progress', message: parsed.message, stage: parsed.stage });
              } else if (parsed.type === 'artifact') {
                fullReply = parsed.reply || fullReply;
                artifactData = parsed.artifact;
                if (parsed.documents) docsData = parsed.documents;
                onChunk('', fullReply, { type: 'artifact', artifact: parsed.artifact });
              } else if (parsed.type === 'error') {
                fullReply = parsed.reply || parsed.error || fullReply;
                onChunk('', fullReply, { type: 'error', error: parsed.error });
              } else if (parsed.type === 'sentence' && parsed.sentence) {
                onChunk('', fullReply, { type: 'sentence', sentence: parsed.sentence, emotion_style: parsed.emotion_style });
              } else if (parsed.token) {
                fullReply += parsed.token;
                onChunk(parsed.token, fullReply);
              } else if (parsed.done && parsed.reply) {
                fullReply = parsed.reply;
                if (parsed.artifact) artifactData = parsed.artifact;
                if (parsed.documents) docsData = parsed.documents;
              }
            } catch {}
          }
        }
        return { reply: fullReply, artifact: artifactData, documents: docsData };
      } else {
        const data = await res.json();
        return { reply: data.reply || '', artifact: data.artifact || null, documents: data.documents || [] };
      }
    },

    async getVoiceStatus(signal) {
      const res = await fetch('/api/voice/status', { signal, cache: 'no-store' });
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
        return await res.json();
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

  function setState(s, customSub) {
    if (!STATES[s]) s = 'idle';
    currentState = s;
    const cfg = STATES[s];

    // Canonical 4 visual phases: IDLE, LISTENING, PROCESSING, SPEAKING
    const visualPhase = (s === 'thinking' || s === 'transcribing') ? 'processing' : s;
    document.body.dataset.state = visualPhase;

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
    const isOff = visualPhase === 'offline';
    if (els.msg) {
      els.msg.disabled = isOff;
      els.msg.placeholder = isOff
        ? 'Backend disconnected: reconnect to send'
        : 'Say “Hey Mark”, ask about an attached file, or type here…';
    }

    // Header connection text
    if (els.connTxt) {
      els.connTxt.textContent = isOff
        ? 'BACKEND DISCONNECTED'
        : `BACKEND CONNECTED // ${Backend.model.toUpperCase()}`;
    }

    // Strict Live operational card visibility for the 4 states
    const isListening = (visualPhase === 'listening');
    const isProcessing = (visualPhase === 'processing');
    const isSpeaking = (visualPhase === 'speaking');
    const isOffline = (visualPhase === 'offline');

    if (els.liveCaptureCard) els.liveCaptureCard.hidden = !isListening;
    if (els.liveThinkingCard) els.liveThinkingCard.hidden = !isProcessing;
    if (els.liveSpeakingCard) els.liveSpeakingCard.hidden = !isSpeaking;
    if (els.liveOfflineCard) els.liveOfflineCard.hidden = !isOffline;

    syncVisualizer();
    draw(performance.now());
  }

  /* ════════════════════════════════════════════════════════════
     3B. AUDIO PLAYBACK & LIFECYCLE CONTROLLER
     ════════════════════════════════════════════════════════════ */
  const AudioController = {
    currentAudio: null,
    queue: [],
    isPlaying: false,

    enqueueSentence(sentenceText, emotionStyle = null) {
      if (!sentenceText || !sentenceText.trim()) return;
      this.queue.push({ text: sentenceText.trim(), style: emotionStyle });
      if (!this.isPlaying) {
        this.playNext();
      }
    },

    async playNext() {
      if (this.queue.length === 0) {
        this.isPlaying = false;
        this.currentAudio = null;
        // Requirement 1: Audio Lifecycle Hook:
        // When Mark finishes speaking (using HTML5 Audio onended event),
        // the UI MUST automatically transition back to the LISTENING state.
        // Do not leave the UI stuck in "processing".
        if (handsFreeActive && currentState !== 'offline' && currentState !== 'error') {
          setState('listening', 'Listening for your command');
          VoiceManager.startListeningWindow(5000);
        } else {
          setState('idle', 'Waiting for “Hey Mark”');
        }
        return;
      }

      const item = this.queue.shift();
      const sentence = (typeof item === 'object' && item !== null) ? item.text : item;
      const style = (typeof item === 'object' && item !== null) ? item.style : null;
      this.isPlaying = true;
      setState('speaking', 'Voice playback active · Space to interrupt');

      try {
        let audioUrl = `/api/tts?text=${encodeURIComponent(sentence)}`;
        if (style) {
          audioUrl += `&style=${encodeURIComponent(style)}`;
        }
        const audio = new Audio(audioUrl);
        this.currentAudio = audio;

        audio.onended = () => {
          this.playNext();
        };

        audio.onerror = (err) => {
          console.warn('[AudioController] Speech playback notice, advancing queue:', err);
          this.playNext();
        };

        await audio.play();
      } catch (e) {
        console.warn('[AudioController] Audio play failed:', e);
        this.playNext();
      }
    },

    stop() {
      this.queue = [];
      if (this.currentAudio) {
        try {
          this.currentAudio.pause();
          this.currentAudio.currentTime = 0;
        } catch {}
        this.currentAudio = null;
      }
      this.isPlaying = false;
    }
  };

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
    vadThreshold: 0.035,
    silenceTimeoutMs: 1500,
    wakeWindowTimeoutMs: 5000,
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
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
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

        // Requirement 2: Full-Duplex Interruption (Barge-in)
        // Keep microphone active continuously during SPEAKING.
        // If user speaks while audio is playing, immediately pause audio,
        // clear frontend audio queue, send POST /api/interrupt, and start transcribing.
        if (currentState === 'speaking') {
          if (rms > this.vadThreshold) {
            this.bargeInConsecutive++;
            if (this.bargeInConsecutive >= 2) {
              console.log('[VoiceManager] Barge-in speech detected during speaking! Halting playback and interrupting...');
              this.bargeInConsecutive = 0;
              this.handleBargeIn();
            }
          } else {
            this.bargeInConsecutive = 0;
          }
        }

        // Requirement 1: Local VAD silence detection during LISTENING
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
                console.log('[VoiceManager] Silence detected after speech. Finalizing command utterance.');
                this.finishRecordingAndSubmit();
              }, this.silenceTimeoutMs);
            }
          }
        }
      }, 50);
    },

    async handleBargeIn() {
      AudioController.stop();
      if (activeTextAbort) {
        activeTextAbort.abort();
        activeTextAbort = null;
      }
      try {
        await Backend.interrupt();
      } catch {}

      setState('listening', 'Interrupted · Listening to you');
      this.startListeningWindow(this.wakeWindowTimeoutMs);
    },

    startListeningWindow(timeoutMs = 5000) {
      this.speechDetected = false;
      if (this.silenceTimer) {
        clearTimeout(this.silenceTimer);
        this.silenceTimer = null;
      }
      if (this.wakeWindowTimer) {
        clearTimeout(this.wakeWindowTimer);
      }

      this.startMediaRecorder();

      // Requirement 1: After wake word detected, increase listening window from 1s to 5s.
      this.wakeWindowTimer = setTimeout(() => {
        if (!this.speechDetected && currentState === 'listening') {
          console.log('[VoiceManager] 5-second listening window timed out without speech.');
          this.stopMediaRecorder();
          if (handsFreeActive) {
            setState('idle', 'Waiting for “Hey Mark”');
          } else {
            setState('idle');
          }
        }
      }, timeoutMs);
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

    stopMediaRecorder() {
      this.isRecording = false;
      if (this.mediaRecorder && this.mediaRecorder.state !== 'inactive') {
        try { this.mediaRecorder.stop(); } catch {}
      }
    },

    async finishRecordingAndSubmit() {
      this.stopMediaRecorder();
      if (this.silenceTimer) clearTimeout(this.silenceTimer);
      if (this.wakeWindowTimer) clearTimeout(this.wakeWindowTimer);

      setState('processing', 'Transcribing speech…');
      await new Promise(r => setTimeout(r, 120));

      if (this.recordedChunks.length === 0) {
        setState('listening');
        return;
      }

      const mimeType = this.mediaRecorder ? this.mediaRecorder.mimeType : 'audio/webm';
      const blob = new Blob(this.recordedChunks, { type: mimeType });

      try {
        const res = await fetch('/api/transcribe', {
          method: 'POST',
          headers: { 'Content-Type': mimeType },
          body: blob
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const transcript = (data.text || '').trim();
        if (transcript) {
          handleUserSubmit(transcript, 'VOICE');
        } else {
          setState('listening', 'No speech detected · Listening');
          this.startListeningWindow(5000);
        }
      } catch (err) {
        console.warn('[VoiceManager] Transcription failed:', err);
        setState('listening', 'Listening for your command');
        this.startListeningWindow(5000);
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

    // Restore display math blocks
    renderedHtml = renderedHtml.replace(/MARKBLOCKMATH(\d+)ENDMATH/g, (match, idx) => {
      const expr = mathBlocks[Number(idx)] || '';
      return `<div class="math-block"><code>${escapeHtml(expr)}</code></div>`;
    });

    // Restore inline math spans
    renderedHtml = renderedHtml.replace(/MARKINLINEMATH(\d+)ENDMATH/g, (match, idx) => {
      const expr = mathInlines[Number(idx)] || '';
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

    // Ensure external links open securely in a new tab
    temp.querySelectorAll('a').forEach(a => {
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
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

  function appendAssistantTurn(turnId, text, origin = 'VOICE', artifact = null) {
    if (!els.markStream || !text.trim()) return;

    let card = els.markStream.querySelector(`[data-turn-id="${turnId}"]`);
    if (!card) {
      card = document.createElement('div');
      card.className = 'turn-bubble mark-bubble';
      card.dataset.turnId = String(turnId);

      const header = document.createElement('div');
      header.className = 'turn-header';
      header.innerHTML = `
        <span class="turn-origin">MARK // ${Backend.model.toUpperCase()}</span>
        <span class="turn-timestamp">${formatTime()}</span>
      `;

      const contentHolder = document.createElement('div');
      contentHolder.className = 'turn-content mark-text';
      contentHolder.appendChild(formatContent(text));

      card.append(header, contentHolder);
      if (artifact) {
        card.appendChild(createArtifactCard(artifact));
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
    const currentAttachments = [...attachments];
    const fileIds = currentAttachments.map(f => f.file_id);

    clearAttachedFiles();

    if (activeTextAbort) activeTextAbort.abort();
    activeTextAbort = new AbortController();
    const sig = activeTextAbort.signal;

    const turnId = `${origin.toLowerCase()}_${Date.now()}`;
    appendUserTurn(turnId, cleanText, origin, currentAttachments);
    conversationHistory.push({ role: 'user', content: cleanText });

    setState('thinking', 'Neural inference processing');

    let assistantTurnCard = null;

    try {
      const result = await Backend.ask(
        cleanText,
        conversationHistory,
        (token, accumulated, extra) => {
          if (extra && extra.type === 'sentence' && extra.sentence) {
            AudioController.enqueueSentence(extra.sentence, extra.emotion_style);
          } else if (extra && extra.type === 'progress') {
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
            assistantTurnCard = appendAssistantTurn(turnId, accumulated, origin);
          } else {
            const contentHolder = assistantTurnCard.querySelector('.turn-content.mark-text');
            if (contentHolder && accumulated) contentHolder.replaceChildren(formatContent(accumulated));
            maybeScrollToBottom(els.markStream);
          }
        },
        sig,
        fileIds
      );

      const replyText = (result && typeof result === 'object') ? result.reply : result;
      const artifact = (result && typeof result === 'object') ? result.artifact : null;

      if (!assistantTurnCard) {
        appendAssistantTurn(turnId, replyText, origin, artifact);
      } else {
        const contentHolder = assistantTurnCard.querySelector('.turn-content.mark-text');
        if (contentHolder) contentHolder.replaceChildren(formatContent(replyText));
        if (artifact) {
          const existingCard = assistantTurnCard.querySelector('.artifact-card');
          if (existingCard) existingCard.remove();
          assistantTurnCard.appendChild(createArtifactCard(artifact));
        }
      }
      conversationHistory.push({ role: 'assistant', content: replyText });

      if (!AudioController.isPlaying && AudioController.queue.length === 0) {
        if (origin === 'VOICE' && handsFreeActive) {
          setState('listening', 'Listening for your command');
          VoiceManager.startListeningWindow(5000);
        } else {
          setState('idle', 'Local intelligence online');
        }
      }
    } catch (err) {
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
  let handsFreeActive = true;

  async function pollVoiceTelemetry() {
    try {
      const data = await Backend.getVoiceStatus();

      if (!Backend.isOnline) {
        Backend.isOnline = true;
        if (els.liveOfflineCard) els.liveOfflineCard.hidden = true;
        if (els.connPill) els.connPill.classList.remove('offline');
      }

      handsFreeActive = !!data.hands_free;
      if (els.hfBtn) {
        els.hfBtn.setAttribute('aria-pressed', handsFreeActive ? 'true' : 'false');
      }

      const vState = data.state;

      // Real state machine synchronization
      if (currentState !== 'permission') {
        if (vState === 'SPEAKING' || AudioController.isPlaying) {
          if (currentState !== 'speaking') setState('speaking');
        } else if (vState === 'THINKING' || vState === 'PROCESSING') {
          if (currentState !== 'processing') setState('processing');
        } else if (vState === 'LISTENING_FOR_COMMAND' || vState === 'LISTENING TO COMMAND' || vState === 'LISTENING') {
          if (currentState !== 'listening') {
            setState('listening');
            if (els.captureTitle) els.captureTitle.textContent = 'LISTENING FOR COMMAND';
            VoiceManager.startListeningWindow(5000);
          }
        } else if (vState === 'TRANSCRIBING') {
          if (currentState !== 'processing') {
            setState('processing');
            if (els.captureTitle) els.captureTitle.textContent = 'PROCESSING SPEECH';
          }
        } else if (vState === 'GREETING' || vState === 'HEY MARK DETECTED') {
          if (currentState !== 'speaking') setState('speaking', 'Greeting · Active conversation');
        } else if (vState === 'WAKE_WORD_LISTENING' || vState === 'STANDBY') {
          if (currentState !== 'idle' && !activeTextAbort && !AudioController.isPlaying) {
            setState('idle', 'Waiting for “Hey Mark”');
          }
        } else if (vState === 'DISABLED') {
          if (currentState !== 'idle' && !activeTextAbort && !AudioController.isPlaying) {
            setState('idle', 'Hands-free off · Standby');
          }
        } else if (vState === 'MICROPHONE ERROR') {
          setState('error', data.error || 'Microphone unavailable');
        }
      }

      // Synchronize authoritative voice turn into conversation feeds in real time
      if (typeof data.turn_id === 'number' && data.turn_id > lastSeenVoiceTurnId) {
        lastSeenVoiceTurnId = data.turn_id;
        const transcript = (data.last_transcript || '').trim();

        if (transcript && !activeTextAbort) {
          // Route the final transcribed text from the voice module directly into the unified submission handler
          handleUserSubmit(transcript, 'VOICE');
        }
      }
    } catch {
      if (Backend.isOnline) {
        Backend.isOnline = false;
        setState('offline');
      }
    }
  }

  /* ════════════════════════════════════════════════════════════
     9. EVENT WIRING & KEYBOARD SHORTCUTS
     ════════════════════════════════════════════════════════════ */
  function interruptAll() {
    AudioController.stop();
    VoiceManager.stopMediaRecorder();
    if (activeTextAbort) {
      activeTextAbort.abort();
      activeTextAbort = null;
    }
    Backend.interrupt();
    Backend.stopVoice();
    setState('idle', 'Interrupted · Standby');
  }

  // Form submit (typed text)
  if (els.form) {
    els.form.addEventListener('submit', e => {
      e.preventDefault();
      const v = els.msg ? els.msg.value : '';
      if (els.msg) {
        els.msg.value = '';
        els.msg.style.height = 'auto';
      }
      handleTypedSubmit(v);
    });
  }

  // Textarea auto-resize and Enter/Shift+Enter
  if (els.msg) {
    els.msg.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        const v = els.msg.value;
        els.msg.value = '';
        els.msg.style.height = 'auto';
        handleTypedSubmit(v);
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
    els.interrupt.addEventListener('click', interruptAll);
  }

  if (els.stopThink) {
    els.stopThink.addEventListener('click', interruptAll);
  }

  if (els.reconnect) {
    els.reconnect.addEventListener('click', async () => {
      setState('idle', 'Reconnecting to backend...');
      const ok = await Backend.checkHealth();
      if (ok) {
        setState('idle', 'Backend restored');
      } else {
        setState('offline');
      }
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
      interruptAll();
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
  buildScene();
  setState('idle');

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
      // Generation state recovery check on startup/refresh (Requirement 3)
      Backend.getStatus().then(status => {
        if (status && status.is_generating) {
          console.log('[Mark] Active background generation detected. Re-attaching to stream...');
          attachGenerationStream(status);
        }
      }).catch(() => {});
    } else {
      setState('offline');
    }
  }).catch(() => setState('offline'));

  // Adaptive polling: fast (160ms) during active voice/text turns, relaxed (650ms) during idle
  let pollTimer = null;
  async function pollLoop() {
    await pollVoiceTelemetry();
    const isActive = (currentState === 'listening' || currentState === 'transcribing' || currentState === 'thinking' || currentState === 'speaking');
    const delay = isActive ? 160 : 650;
    pollTimer = setTimeout(pollLoop, delay);
  }
  pollLoop();
})();

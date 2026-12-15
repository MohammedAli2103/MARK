/**
 * Mark 2.0 — Voice, Whisper STT, Kokoro TTS & File Upload Subsystem
 * Preserves existing Whisper + Kokoro + Hands-Free Wake Word + Barge-In endpoints.
 */
(() => {
  'use strict';

  const VoiceState = {
    state: 'idle',
    handsFree: true,
    headphonesMode: false,
    speechEnabled: true,
    onTranscriptReady: null,
    onStateChange: null,
  };

  function emitState(s, detail = '') {
    VoiceState.state = s;
    if (typeof VoiceState.onStateChange === 'function') {
      VoiceState.onStateChange(s, detail);
    }
  }

  /* ── Kokoro TTS Audio Pipeline ── */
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
      if (!VoiceState.speechEnabled) return;
      if (!sentenceText || !sentenceText.trim()) return;
      if (turnId !== null && turnId !== undefined && turnId < this.activeTurnId) return;
      if (turnId !== null && turnId !== undefined && turnId > this.activeTurnId) {
        this.activeTurnId = turnId;
        this.seenSentences.clear();
      }
      const normKey = `${this.activeTurnId}:${sentenceText.trim()}`;
      if (this.seenSentences.has(normKey)) return;
      this.seenSentences.add(normKey);

      this.ensureContext();
      this.queue.push({
        text: sentenceText.trim(),
        style: emotionStyle,
        turnId: this.activeTurnId,
        playbackId: this.activePlaybackId,
        status: 'queued',
        buffer: null,
      });
      this.processPipeline();
    },

    async processPipeline() {
      if (!this.fetchAbort) this.fetchAbort = new AbortController();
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
        if (item.style) url += `&style=${encodeURIComponent(item.style)}`;
        const res = await fetch(url, { signal: this.fetchAbort ? this.fetchAbort.signal : undefined });
        if (res.status === 204 || !res.ok) {
          item.status = 'failed';
          this.schedulePlayback();
          return;
        }
        if (tid !== this.activeTurnId || pid !== this.activePlaybackId) { item.status = 'stale'; return; }
        const arrayBuf = await res.arrayBuffer();
        if (tid !== this.activeTurnId || pid !== this.activePlaybackId) { item.status = 'stale'; return; }
        const audioBuf = await this.audioCtx.decodeAudioData(arrayBuf);
        if (tid !== this.activeTurnId || pid !== this.activePlaybackId) { item.status = 'stale'; return; }
        item.buffer = audioBuf;
        item.status = 'ready';
        this.schedulePlayback();
      } catch {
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
        if (nextItem.status !== 'ready') break;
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
            this.isPlaying = false;
            emitState('idle', 'Ready');
          }
        };

        this.isPlaying = true;
        this.nextPlayTime = startTime + nextItem.buffer.duration;
        emitState('speaking', 'Kokoro TTS playing');

        if (this.checkTimer) clearTimeout(this.checkTimer);
        const remainingMs = Math.max(0, (this.nextPlayTime - now) * 1000 + 80);
        this.checkTimer = setTimeout(() => {
          if (this.activeSources.length === 0 && this.queue.length === 0) {
            this.isPlaying = false;
            emitState('idle', 'Ready');
          }
        }, remainingMs);
      }
    },

    stop() {
      this.activePlaybackId++;
      if (this.checkTimer) { clearTimeout(this.checkTimer); this.checkTimer = null; }
      if (this.fetchAbort) {
        try { this.fetchAbort.abort(); } catch {}
        this.fetchAbort = null;
      }
      this.queue = [];
      this.activeSources.forEach(src => {
        try { src.onended = null; src.stop(0); } catch {}
      });
      this.activeSources = [];
      this.isPlaying = false;
      this.nextPlayTime = 0;
    },
  };

  /* ── Microphone Recorder & Whisper STT ── */
  const Recorder = {
    mediaRecorder: null,
    stream: null,
    chunks: [],
    isRecording: false,

    async start() {
      if (this.isRecording) {
        await this.stopAndTranscribe();
        return;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        window.MarkAPI.toast('Microphone access unavailable in this browser.', 'error');
        return;
      }
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        this.chunks = [];
        this.mediaRecorder = new MediaRecorder(this.stream);
        this.mediaRecorder.ondataavailable = e => {
          if (e.data && e.data.size > 0) this.chunks.push(e.data);
        };
        this.mediaRecorder.start(250);
        this.isRecording = true;
        emitState('listening', 'Listening via microphone… Click mic again to send');
      } catch (err) {
        window.MarkAPI.toast(`Microphone error: ${err.message || err}`, 'error');
        emitState('idle', 'Ready');
      }
    },

    async stopAndTranscribe() {
      if (!this.isRecording || !this.mediaRecorder) return;
      this.isRecording = false;
      const rec = this.mediaRecorder;
      const mimeType = rec.mimeType || 'audio/webm';
      await new Promise(resolve => {
        rec.onstop = resolve;
        try { rec.stop(); } catch { resolve(); }
      });
      if (this.stream) {
        this.stream.getTracks().forEach(t => t.stop());
        this.stream = null;
      }
      if (!this.chunks.length) {
        emitState('idle', 'Ready');
        return;
      }
      emitState('transcribing', 'Whisper transcribing speech…');
      const blob = new Blob(this.chunks, { type: mimeType });
      this.chunks = [];
      try {
        const res = await fetch('/api/transcribe', {
          method: 'POST',
          headers: { 'Content-Type': mimeType },
          body: blob,
        });
        const data = await res.json();
        const text = (data.text || '').trim();
        emitState('idle', 'Ready');
        if (text && typeof VoiceState.onTranscriptReady === 'function') {
          VoiceState.onTranscriptReady(text);
        } else if (!text) {
          window.MarkAPI.toast('No speech detected.', 'info');
        }
      } catch (err) {
        emitState('idle', 'Ready');
        window.MarkAPI.toast(`Transcription failed: ${err.message || err}`, 'error');
      }
    },
  };

  async function toggleHandsFree(enabled) {
    VoiceState.handsFree = Boolean(enabled);
    try {
      await window.MarkAPI.post('/api/voice/toggle', { enabled: VoiceState.handsFree });
    } catch {}
  }

  async function toggleHeadphones(enabled) {
    VoiceState.headphonesMode = Boolean(enabled);
    try {
      await window.MarkAPI.post('/api/voice/headphones', { enabled: VoiceState.headphonesMode });
    } catch {}
  }

  async function interruptAll() {
    AudioController.stop();
    try {
      await fetch('/api/interrupt', { method: 'POST' });
    } catch {}
    emitState('idle', 'Interrupted');
  }

  async function uploadFile(file) {
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch('/api/upload', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `Upload failed (${res.status})`);
    return data;
  }

  // Subscribe to backend voice SSE events cleanly
  let voiceSource = null;
  function initVoiceEvents() {
    if (typeof EventSource === 'undefined' || voiceSource) return;
    try {
      voiceSource = new EventSource('/api/voice/events');
      voiceSource.onmessage = evt => {
        if (!evt.data) return;
        try {
          const payload = JSON.parse(evt.data);
          if (payload.type === 'interrupt_accepted') {
            AudioController.stop();
            emitState('idle', 'Interrupted');
          } else if (payload.state) {
            emitState(String(payload.state).toLowerCase(), payload.detail || '');
          }
        } catch {}
      };
    } catch {}
  }

  window.MarkVoice = {
    VoiceState,
    AudioController,
    Recorder,
    toggleHandsFree,
    toggleHeadphones,
    interruptAll,
    uploadFile,
    initVoiceEvents,
  };
})();

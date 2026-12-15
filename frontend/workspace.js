/**
 * MARK — Agentic Workspace IDE Controller
 * Manages Chat <-> Workspace navigation, Project Explorer, Monaco Editor & Diffs,
 * Integrated Multi-Session Terminal & Dev Server Preview, Git, Agent Transparency,
 * and Isolated Push-to-Talk Whisper Dictation (zero TTS / zero auto-submit).
 */
(() => {
  'use strict';

  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];

  const els = {
    modeChatBtn: $('#modeChatBtn'),
    modeWorkspaceBtn: $('#modeWorkspaceBtn'),
    workspaceShell: $('#workspaceShell'),

    wsSelect: $('#wsSelect'),
    wsAddFolderBtn: $('#wsAddFolderBtn'),
    wsAddPathBtn: $('#wsAddPathBtn'),
    wsTrustBadge: $('#wsTrustBadge'),
    wsGitBadge: $('#wsGitBadge'),
    wsRunningIndicator: $('#wsRunningIndicator'),
    wsToggleAgentBtn: $('#wsToggleAgentBtn'),
    wsToggleBottomBtn: $('#wsToggleBottomBtn'),
    wsSettingsBtn: $('#wsSettingsBtn'),

    wsNewFileBtn: $('#wsNewFileBtn'),
    wsNewDirBtn: $('#wsNewDirBtn'),
    wsRefreshTreeBtn: $('#wsRefreshTreeBtn'),
    wsSearchInput: $('#wsSearchInput'),
    wsSearchResults: $('#wsSearchResults'),
    wsRecentList: $('#wsRecentList'),
    wsFileTree: $('#wsFileTree'),

    wsEditorTabs: $('#wsEditorTabs'),
    wsSaveFileBtn: $('#wsSaveFileBtn'),
    wsReadOnlyBtn: $('#wsReadOnlyBtn'),
    wsDiffModeBtn: $('#wsDiffModeBtn'),
    wsRenameFileBtn: $('#wsRenameFileBtn'),
    wsDeleteFileBtn: $('#wsDeleteFileBtn'),
    wsMonacoContainer: $('#wsMonacoContainer'),
    wsFallbackEditorWrap: $('#wsFallbackEditorWrap'),
    wsFallbackTextarea: $('#wsFallbackTextarea'),
    wsEmptyEditorState: $('#wsEmptyEditorState'),

    wsBottomResize: $('#wsBottomResize'),
    wsBottomPanel: $('#wsBottomPanel'),
    wsCollapseBottomBtn: $('#wsCollapseBottomBtn'),
    wsTermSessionSelect: $('#wsTermSessionSelect'),
    wsNewTermBtn: $('#wsNewTermBtn'),
    wsTermInput: $('#wsTermInput'),
    wsTermServerChk: $('#wsTermServerChk'),
    wsTermRunBtn: $('#wsTermRunBtn'),
    wsTermStopBtn: $('#wsTermStopBtn'),
    wsTermLastCmd: $('#wsTermLastCmd'),
    wsTermLastCwd: $('#wsTermLastCwd'),
    wsTermLastStatus: $('#wsTermLastStatus'),
    wsTermLastExit: $('#wsTermLastExit'),
    wsTermNlNotice: $('#wsTermNlNotice'),
    wsTermNlText: $('#wsTermNlText'),
    wsTermSendToAgentBtn: $('#wsTermSendToAgentBtn'),
    wsTermOutput: $('#wsTermOutput'),
    wsProblemsList: $('#wsProblemsList'),
    wsBuildOutput: $('#wsBuildOutput'),
    wsTestResultsPane: $('#wsTestResultsPane'),
    wsExecLogsPane: $('#wsExecLogsPane'),
    wsGitBranchSelect: $('#wsGitBranchSelect'),
    wsGitRefreshBtn: $('#wsGitRefreshBtn'),
    wsGitCommitMsg: $('#wsGitCommitMsg'),
    wsGitCommitBtn: $('#wsGitCommitBtn'),
    wsGitPullBtn: $('#wsGitPullBtn'),
    wsGitPushBtn: $('#wsGitPushBtn'),
    wsGitChangesList: $('#wsGitChangesList'),
    wsPreviewStatus: $('#wsPreviewStatus'),
    wsPreviewUrlInput: $('#wsPreviewUrlInput'),
    wsPreviewReloadBtn: $('#wsPreviewReloadBtn'),
    wsPreviewFrame: $('#wsPreviewFrame'),

    wsPanesGrid: $('#wsPanesGrid'),
    wsAgentElapsed: $('#wsAgentElapsed'),
    wsAgentStateLabel: $('#wsAgentStateLabel'),
    wsTaskTitle: $('#wsTaskTitle'),
    wsTaskMeta: $('#wsTaskMeta'),
    wsProgressLabel: $('#wsProgressLabel'),
    wsProgressFill: $('#wsProgressFill'),
    wsLiveTag: $('#wsLiveTag'),
    wsProblemsCount: $('#wsProblemsCount'),
    wsCurrentStep: $('#wsCurrentStep'),
    wsNextAction: $('#wsNextAction'),
    wsPlanStepsList: $('#wsPlanStepsList'),
    wsFilesInspectedCount: $('#wsFilesInspectedCount'),
    wsFilesModifiedCount: $('#wsFilesModifiedCount'),
    wsVerificationBadge: $('#wsVerificationBadge'),
    wsFileActivityChips: $('#wsFileActivityChips'),
    wsActivityFeed: $('#wsActivityFeed'),
    wsAgentMessages: $('#wsAgentMessages'),
    wsPromptForm: $('#wsPromptForm'),
    wsPromptInput: $('#wsPromptInput'),
    wsAlwaysSearchChk: $('#wsAlwaysSearchChk'),
    wsPttBtn: $('#wsPttBtn'),
    wsSendPromptBtn: $('#wsSendPromptBtn'),

    wsInfoModal: $('#wsInfoModal'),
    wsCloseModalBtn: $('#wsCloseModalBtn'),
    wsModalBody: $('#wsModalBody'),
  };

  if (!els.workspaceShell || !els.modeChatBtn || !els.modeWorkspaceBtn) {
    return;
  }

  /* ── Persistent Client Workspace State (Survives Chat <-> Workspace switches) ── */
  const state = {
    mode: 'chat',
    workspaces: [],
    activeWorkspaceId: localStorage.getItem('mark_active_workspace_id') || null,
    tree: null,
    git: null,
    openTabs: [], // { path, content, savedContent, dirty, readOnly, language }
    activeTabPath: null,
    recentFiles: [],
    expandedDirs: new Set(),
    diffMode: false,
    monacoReady: false,
    monacoLoading: false,
    monacoEditor: null,
    monacoDiffEditor: null,
    terminalSessions: { term_1: '', agent_exec: '' },
    activeTermSession: 'term_1',
    activeProcessId: null,
    eventSource: null,
    agentRunning: false,
    agentTimer: null,
    agentStartMs: 0,
    planTasks: [],
    fileActivity: {},
    inspectedFiles: [],
    modifiedFiles: [],
    seenEventIds: new Set(),
    treeRefreshTimer: null,
  };

  function langFromPath(p) {
    const ext = (p.split('.').pop() || '').toLowerCase();
    const map = {
      py: 'python', js: 'javascript', mjs: 'javascript', ts: 'typescript', tsx: 'typescript',
      jsx: 'javascript', html: 'html', htm: 'html', css: 'css', json: 'json',
      md: 'markdown', yaml: 'yaml', yml: 'yaml', sql: 'sql', sh: 'shell', ps1: 'powershell',
      c: 'c', cpp: 'cpp', h: 'c', rs: 'rust', go: 'go', dart: 'dart',
    };
    return map[ext] || 'plaintext';
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(data.error || `HTTP ${res.status}`);
      err.data = data;
      err.status = res.status;
      throw err;
    }
    return data;
  }

  /* ── Mode Navigation (One-click Chat <-> Workspace without reload/restart) ── */
  function setAppMode(nextMode) {
    const mode = nextMode === 'workspace' ? 'workspace' : 'chat';
    state.mode = mode;
    document.body.dataset.mode = mode;
    els.workspaceShell.hidden = (mode !== 'workspace');

    els.modeChatBtn.classList.toggle('active', mode === 'chat');
    els.modeChatBtn.setAttribute('aria-pressed', mode === 'chat' ? 'true' : 'false');
    els.modeWorkspaceBtn.classList.toggle('active', mode === 'workspace');
    els.modeWorkspaceBtn.setAttribute('aria-pressed', mode === 'workspace' ? 'true' : 'false');

    if (mode === 'workspace') {
      ensureMonacoLoaded();
      if (state.monacoEditor) {
        setTimeout(() => { try { state.monacoEditor.layout(); } catch {} }, 60);
      }
      if (state.workspaces.length === 0) {
        loadWorkspaces();
      } else if (state.activeWorkspaceId) {
        refreshProcesses();
      }
    }
  }

  els.modeChatBtn.addEventListener('click', () => setAppMode('chat'));
  els.modeWorkspaceBtn.addEventListener('click', () => setAppMode('workspace'));

  /* ── Monaco Editor Loader + Resilient Fallback ── */
  function ensureMonacoLoaded() {
    if (state.monacoReady || state.monacoLoading) return;
    state.monacoLoading = true;

    const showFallback = () => {
      state.monacoLoading = false;
      state.monacoReady = false;
      renderActiveTab();
    };

    const existingScript = document.querySelector('script[data-monaco-loader]');
    if (existingScript) return;

    const script = document.createElement('script');
    script.dataset.monacoLoader = '1';
    script.src = 'https://cdn.jsdelivr.net/npm/monaco-editor@0.52.2/min/vs/loader.min.js';
    script.onload = () => {
      try {
        window.require.config({ paths: { vs: 'https://cdn.jsdelivr.net/npm/monaco-editor@0.52.2/min/vs' } });
        window.require(['vs/editor/editor.main'], () => {
          monaco.editor.defineTheme('mark-obsidian', {
            base: 'vs-dark',
            inherit: true,
            rules: [],
            colors: {
              'editor.background': '#070d17',
              'editorLineNumber.foreground': '#5a7393',
            },
          });
          state.monacoEditor = monaco.editor.create(els.wsMonacoContainer, {
            value: '',
            language: 'plaintext',
            theme: 'mark-obsidian',
            automaticLayout: true,
            minimap: { enabled: true },
            fontFamily: '"JetBrains Mono", "Fira Code", monospace',
            fontSize: 13,
          });
          state.monacoEditor.onDidChangeModelContent(() => {
            const tab = getActiveTab();
            if (!tab || state.diffMode) return;
            const val = state.monacoEditor.getValue();
            tab.content = val;
            tab.dirty = (val !== tab.savedContent);
            renderTabs();
          });
          state.monacoEditor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.KeyS, () => saveActiveTab());
          state.monacoReady = true;
          state.monacoLoading = false;
          renderActiveTab();
        }, showFallback);
      } catch {
        showFallback();
      }
    };
    script.onerror = showFallback;
    document.head.appendChild(script);
  }

  /* ── Workspace Registry & Folder Picker ── */
  async function loadWorkspaces() {
    try {
      const data = await api('/api/workspaces');
      state.workspaces = data.workspaces || [];
      renderWorkspaceSelect();
      if (state.workspaces.length > 0) {
        const match = state.workspaces.find((w) => w.workspace_id === state.activeWorkspaceId) || state.workspaces[0];
        await selectWorkspace(match.workspace_id);
      }
    } catch (e) {
      appendActivity('error', `Failed to load workspaces: ${e.message}`);
    }
  }

  function renderWorkspaceSelect() {
    els.wsSelect.replaceChildren();
    if (state.workspaces.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'No workspaces registered';
      els.wsSelect.appendChild(opt);
      return;
    }
    for (const w of state.workspaces) {
      const opt = document.createElement('option');
      opt.value = w.workspace_id;
      opt.textContent = `${w.name} (${w.root_path})`;
      if (w.workspace_id === state.activeWorkspaceId) opt.selected = true;
      els.wsSelect.appendChild(opt);
    }
  }

  async function selectWorkspace(wsId) {
    if (!wsId) return;
    state.activeWorkspaceId = wsId;
    localStorage.setItem('mark_active_workspace_id', wsId);
    renderWorkspaceSelect();
    await refreshTreeAndGit();
    await refreshProcesses();
    await refreshMemoryView(false);
    connectWorkspaceEvents(wsId);
  }

  els.wsSelect.addEventListener('change', () => {
    if (els.wsSelect.value) selectWorkspace(els.wsSelect.value);
  });

  els.wsAddFolderBtn.addEventListener('click', async () => {
    els.wsAddFolderBtn.disabled = true;
    try {
      const data = await api('/api/workspaces/select-folder', { method: 'POST', body: JSON.stringify({ trusted_mode: true }) });
      if (!data.cancelled && data.workspace) {
        await loadWorkspaces();
        await selectWorkspace(data.workspace.workspace_id);
      }
    } catch (e) {
      alert(`Could not select workspace: ${e.message}`);
    } finally {
      els.wsAddFolderBtn.disabled = false;
    }
  });

  els.wsAddPathBtn.addEventListener('click', async () => {
    const p = prompt('Enter full local folder path (e.g. C:\\Projects\\MyApp):');
    if (!p || !p.trim()) return;
    try {
      const data = await api('/api/workspaces', {
        method: 'POST',
        body: JSON.stringify({ path: p.trim(), trusted_mode: true }),
      });
      if (data.workspace) {
        await loadWorkspaces();
        await selectWorkspace(data.workspace.workspace_id);
      }
    } catch (e) {
      alert(`Workspace registration blocked: ${e.message}`);
    }
  });

  /* ── Project Explorer, Tree, File CRUD & Search ── */
  async function refreshTreeAndGit() {
    if (!state.activeWorkspaceId) return;
    try {
      const data = await api(`/api/workspaces/${state.activeWorkspaceId}/tree`);
      state.tree = data.tree;
      state.git = data.git;
      if (data.workspace) {
        els.wsTrustBadge.textContent = data.workspace.trusted_mode ? 'TRUSTED WORKSPACE' : 'RESTRICTED WORKSPACE';
        if (!state.agentRunning && els.wsTaskTitle && els.wsTaskTitle.textContent === 'Awaiting workspace task') {
          els.wsTaskTitle.textContent = data.workspace.name;
        }
        if (!state.agentRunning && els.wsTaskMeta && data.scan) {
          const stack = (data.scan.tech_stack || []).join(' · ') || 'Ready';
          els.wsTaskMeta.textContent = `${stack} · ${data.scan.file_count || 0} files indexed`;
        }
      }
      if (data.git && data.git.is_repo) {
        els.wsGitBadge.hidden = false;
        els.wsGitBadge.textContent = `git: ${data.git.branch}${data.git.clean ? '' : ' *'}`;
      } else {
        els.wsGitBadge.hidden = true;
      }
      renderFileTree();
      renderGitPane();
    } catch (e) {
      appendActivity('error', `Tree refresh failed: ${e.message}`);
    }
  }

  function renderFileTree() {
    els.wsFileTree.replaceChildren();
    if (!state.tree || !state.tree.children) return;
    const gitStatusMap = {};
    if (state.git && Array.isArray(state.git.changes)) {
      for (const ch of state.git.changes) {
        gitStatusMap[ch.path] = ch.status;
      }
    }

    function walk(nodes, depth) {
      for (const node of nodes) {
        const row = document.createElement('div');
        row.className = 'ws-tree-item' + (node.path === state.activeTabPath ? ' active' : '');
        row.style.paddingLeft = `${8 + depth * 12}px`;
        const icon = node.type === 'dir' ? (state.expandedDirs.has(node.path) ? '▾ 📁' : '▸ 📁') : fileIcon(node.name);
        const leftSpan = document.createElement('span');
        leftSpan.textContent = `${icon} ${node.name}`;
        row.appendChild(leftSpan);
        if (gitStatusMap[node.path]) {
          const badge = document.createElement('span');
          badge.className = 'ws-git-tag';
          badge.textContent = gitStatusMap[node.path];
          row.appendChild(badge);
        }
        row.addEventListener('click', () => {
          if (node.type === 'dir') {
            if (state.expandedDirs.has(node.path)) state.expandedDirs.delete(node.path);
            else state.expandedDirs.add(node.path);
            renderFileTree();
          } else {
            openFile(node.path);
          }
        });
        els.wsFileTree.appendChild(row);
        if (node.type === 'dir' && state.expandedDirs.has(node.path) && Array.isArray(node.children)) {
          walk(node.children, depth + 1);
        }
      }
    }
    walk(state.tree.children, 0);
  }

  function fileIcon(name) {
    const ext = (name.split('.').pop() || '').toLowerCase();
    if (ext === 'py') return '🐍';
    if (ext === 'js' || ext === 'ts') return '📜';
    if (ext === 'html') return '🌐';
    if (ext === 'css') return '🎨';
    if (ext === 'json') return '📋';
    if (ext === 'md') return '📝';
    return '📄';
  }

  /* ── Tabs, Monaco & Fallback Save/Diff/Rename/Delete ── */
  function getActiveTab() {
    return state.openTabs.find((t) => t.path === state.activeTabPath) || null;
  }

  async function openFile(relPath) {
    if (!state.activeWorkspaceId) return;
    const existing = state.openTabs.find((t) => t.path === relPath);
    if (existing) {
      state.activeTabPath = relPath;
      renderTabs();
      renderActiveTab();
      renderFileTree();
      return;
    }
    try {
      const data = await api(`/api/workspaces/${state.activeWorkspaceId}/file?path=${encodeURIComponent(relPath)}`);
      const tab = {
        path: relPath,
        content: data.content || '',
        savedContent: data.content || '',
        dirty: false,
        readOnly: false,
        language: langFromPath(relPath),
      };
      state.openTabs.push(tab);
      state.activeTabPath = relPath;
      state.recentFiles = [relPath, ...state.recentFiles.filter((r) => r !== relPath)].slice(0, 6);
      renderRecent();
      renderTabs();
      renderActiveTab();
      renderFileTree();
    } catch (e) {
      alert(`Unable to open file: ${e.message}`);
    }
  }

  function renderRecent() {
    els.wsRecentList.replaceChildren();
    for (const p of state.recentFiles) {
      const d = document.createElement('div');
      d.className = 'ws-tree-item';
      d.textContent = p;
      d.addEventListener('click', () => openFile(p));
      els.wsRecentList.appendChild(d);
    }
  }

  function renderTabs() {
    els.wsEditorTabs.replaceChildren();
    for (const tab of state.openTabs) {
      const el = document.createElement('div');
      el.className = 'ws-tab' + (tab.path === state.activeTabPath ? ' active' : '');
      const lbl = document.createElement('span');
      lbl.textContent = `${tab.path}${tab.dirty ? ' ●' : ''}`;
      lbl.addEventListener('click', () => {
        state.activeTabPath = tab.path;
        state.diffMode = false;
        renderTabs();
        renderActiveTab();
      });
      const closeBtn = document.createElement('span');
      closeBtn.className = 'ws-tab-close';
      closeBtn.textContent = '×';
      closeBtn.addEventListener('click', (ev) => {
        ev.stopPropagation();
        if (tab.dirty && !confirm(`Discard unsaved changes in ${tab.path}?`)) return;
        state.openTabs = state.openTabs.filter((t) => t.path !== tab.path);
        if (state.activeTabPath === tab.path) {
          state.activeTabPath = state.openTabs.length ? state.openTabs[state.openTabs.length - 1].path : null;
        }
        renderTabs();
        renderActiveTab();
      });
      el.appendChild(lbl);
      el.appendChild(closeBtn);
      els.wsEditorTabs.appendChild(el);
    }
  }

  function renderActiveTab() {
    const tab = getActiveTab();
    if (!tab) {
      els.wsEmptyEditorState.hidden = false;
      els.wsMonacoContainer.hidden = true;
      els.wsFallbackEditorWrap.hidden = true;
      return;
    }
    els.wsEmptyEditorState.hidden = true;
    els.wsReadOnlyBtn.textContent = `RO: ${tab.readOnly ? 'On' : 'Off'}`;

    if (state.monacoReady && state.monacoEditor && !state.diffMode) {
      els.wsMonacoContainer.hidden = false;
      els.wsFallbackEditorWrap.hidden = true;
      if (state.monacoDiffEditor) {
        try { state.monacoDiffEditor.dispose(); } catch {}
        state.monacoDiffEditor = null;
      }
      const model = state.monacoEditor.getModel();
      if (model && model.getValue() !== tab.content) {
        state.monacoEditor.setValue(tab.content);
      }
      if (model) {
        monaco.editor.setModelLanguage(model, tab.language);
      }
      state.monacoEditor.updateOptions({ readOnly: !!tab.readOnly });
      state.monacoEditor.layout();
    } else if (!state.diffMode) {
      els.wsMonacoContainer.hidden = true;
      els.wsFallbackEditorWrap.hidden = false;
      els.wsFallbackTextarea.value = tab.content;
      els.wsFallbackTextarea.readOnly = !!tab.readOnly;
    }
  }

  els.wsFallbackTextarea.addEventListener('input', () => {
    const tab = getActiveTab();
    if (!tab) return;
    tab.content = els.wsFallbackTextarea.value;
    tab.dirty = (tab.content !== tab.savedContent);
    renderTabs();
  });

  async function saveActiveTab() {
    const tab = getActiveTab();
    if (!tab || !state.activeWorkspaceId) return;
    try {
      await api(`/api/workspaces/${state.activeWorkspaceId}/file`, {
        method: 'PUT',
        body: JSON.stringify({ path: tab.path, content: tab.content }),
      });
      tab.savedContent = tab.content;
      tab.dirty = false;
      renderTabs();
      refreshTreeAndGit();
      appendActivity('info', `Saved ${tab.path}`);
    } catch (e) {
      alert(`Save failed: ${e.message}`);
    }
  }

  els.wsSaveFileBtn.addEventListener('click', saveActiveTab);
  els.wsReadOnlyBtn.addEventListener('click', () => {
    const tab = getActiveTab();
    if (!tab) return;
    tab.readOnly = !tab.readOnly;
    renderActiveTab();
  });

  els.wsDiffModeBtn.addEventListener('click', async () => {
    const tab = getActiveTab();
    if (!tab || !state.activeWorkspaceId) return;
    state.diffMode = !state.diffMode;
    if (!state.diffMode) {
      renderActiveTab();
      return;
    }
    try {
      const diffData = await api(`/api/workspaces/${state.activeWorkspaceId}/diff?path=${encodeURIComponent(tab.path)}`);
      els.wsFallbackEditorWrap.hidden = false;
      els.wsMonacoContainer.hidden = true;
      els.wsFallbackTextarea.value = diffData.diff || 'No uncommitted Git diff for this file.';
      els.wsFallbackTextarea.readOnly = true;
    } catch (e) {
      state.diffMode = false;
      alert(`Diff unavailable: ${e.message}`);
    }
  });

  els.wsNewFileBtn.addEventListener('click', async () => {
    if (!state.activeWorkspaceId) return;
    const p = prompt('New file relative path (e.g. src/utils.py):');
    if (!p || !p.trim()) return;
    await api(`/api/workspaces/${state.activeWorkspaceId}/file`, {
      method: 'PUT',
      body: JSON.stringify({ path: p.trim(), content: '' }),
    });
    await refreshTreeAndGit();
    await openFile(p.trim());
  });

  els.wsNewDirBtn.addEventListener('click', async () => {
    if (!state.activeWorkspaceId) return;
    const p = prompt('New directory path:');
    if (!p || !p.trim()) return;
    await api(`/api/workspaces/${state.activeWorkspaceId}/file`, {
      method: 'PUT',
      body: JSON.stringify({ path: p.trim(), mkdir: true }),
    });
    await refreshTreeAndGit();
  });

  els.wsRenameFileBtn.addEventListener('click', async () => {
    const tab = getActiveTab();
    if (!tab || !state.activeWorkspaceId) return;
    const nextPath = prompt('Rename / move file to:', tab.path);
    if (!nextPath || !nextPath.trim() || nextPath.trim() === tab.path) return;
    await api(`/api/workspaces/${state.activeWorkspaceId}/file`, {
      method: 'PUT',
      body: JSON.stringify({ old_path: tab.path, new_path: nextPath.trim() }),
    });
    tab.path = nextPath.trim();
    tab.language = langFromPath(tab.path);
    state.activeTabPath = tab.path;
    renderTabs();
    renderActiveTab();
    refreshTreeAndGit();
  });

  els.wsDeleteFileBtn.addEventListener('click', async () => {
    const tab = getActiveTab();
    if (!tab || !state.activeWorkspaceId) return;
    if (!confirm(`Delete ${tab.path} from workspace?`)) return;
    await api(`/api/workspaces/${state.activeWorkspaceId}/file?path=${encodeURIComponent(tab.path)}`, {
      method: 'DELETE',
    });
    state.openTabs = state.openTabs.filter((t) => t.path !== tab.path);
    state.activeTabPath = state.openTabs.length ? state.openTabs[0].path : null;
    renderTabs();
    renderActiveTab();
    refreshTreeAndGit();
  });

  els.wsRefreshTreeBtn.addEventListener('click', refreshTreeAndGit);

  els.wsSearchInput.addEventListener('input', async () => {
    const q = els.wsSearchInput.value.trim();
    if (!q || !state.activeWorkspaceId) {
      els.wsSearchResults.hidden = true;
      return;
    }
    try {
      const data = await api(`/api/workspaces/${state.activeWorkspaceId}/search`, {
        method: 'POST',
        body: JSON.stringify({ query: q }),
      });
      els.wsSearchResults.hidden = false;
      els.wsSearchResults.replaceChildren();
      const items = [
        ...(data.files || []).map((f) => ({ label: `📄 ${f.path}`, path: f.path })),
        ...(data.symbols || []).map((s) => ({ label: `ƒ ${s.symbol} (${s.path})`, path: s.path })),
        ...(data.text || []).map((t) => ({ label: `${t.path}:${t.line} — ${t.text}`, path: t.path })),
      ].slice(0, 20);
      if (items.length === 0) {
        els.wsSearchResults.textContent = 'No matches.';
        return;
      }
      for (const it of items) {
        const div = document.createElement('div');
        div.className = 'ws-tree-item';
        div.textContent = it.label;
        div.addEventListener('click', () => openFile(it.path));
        els.wsSearchResults.appendChild(div);
      }
    } catch {}
  });

  /* ── Bottom Resizable & Collapsible Panel ── */
  $$('.ws-btab').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab;
      $$('.ws-btab').forEach((b) => b.classList.toggle('active', b === btn));
      $$('.ws-bpane').forEach((p) => p.classList.toggle('active', p.dataset.pane === target));
      els.wsBottomPanel.classList.remove('collapsed');
    });
  });

  els.wsCollapseBottomBtn.addEventListener('click', () => {
    els.wsBottomPanel.classList.toggle('collapsed');
    els.wsCollapseBottomBtn.textContent = els.wsBottomPanel.classList.contains('collapsed') ? 'Expand' : 'Collapse';
  });

  els.wsToggleBottomBtn.addEventListener('click', () => {
    els.wsBottomPanel.classList.toggle('collapsed');
  });

  els.wsToggleAgentBtn.addEventListener('click', () => {
    if (els.wsPanesGrid) els.wsPanesGrid.classList.toggle('hide-agent');
  });

  let isResizingBottom = false;
  els.wsBottomResize.addEventListener('mousedown', (e) => {
    e.preventDefault();
    isResizingBottom = true;
  });
  window.addEventListener('mousemove', (e) => {
    if (!isResizingBottom) return;
    const rect = els.wsBottomPanel.getBoundingClientRect();
    const h = Math.max(90, Math.min(380, rect.bottom - e.clientY));
    els.wsBottomPanel.classList.remove('collapsed');
    els.wsBottomPanel.style.height = `${h}px`;
    if (state.monacoEditor) {
      try { state.monacoEditor.layout(); } catch {}
    }
  });
  window.addEventListener('mouseup', () => { isResizingBottom = false; });

  /* ── Integrated Terminal & Process / Preview Manager ── */
  function renderTerminalSessions() {
    els.wsTermSessionSelect.replaceChildren();
    for (const sid of Object.keys(state.terminalSessions)) {
      const o = document.createElement('option');
      o.value = sid;
      o.textContent = sid;
      if (sid === state.activeTermSession) o.selected = true;
      els.wsTermSessionSelect.appendChild(o);
    }
    els.wsTermOutput.textContent = state.terminalSessions[state.activeTermSession] || '';
    els.wsTermOutput.scrollTop = els.wsTermOutput.scrollHeight;
  }
  renderTerminalSessions();

  els.wsTermSessionSelect.addEventListener('change', () => {
    state.activeTermSession = els.wsTermSessionSelect.value;
    renderTerminalSessions();
  });

  els.wsNewTermBtn.addEventListener('click', () => {
    const sid = `term_${Object.keys(state.terminalSessions).length + 1}`;
    state.terminalSessions[sid] = '';
    state.activeTermSession = sid;
    renderTerminalSessions();
  });

  function looksLikeTaskInstruction(rawCmd) {
    const trimmed = (rawCmd || '').trim();
    if (!trimmed) return false;
    const unquoted = trimmed.replace(/(['"]).*?\1/g, ' ').trim();
    const words = unquoted.split(/\s+/).filter(Boolean);
    if (words.length < 2) return false;
    const head = words[0].toLowerCase();
    const proseLeaders = new Set([
      'build', 'create', 'develop', 'design', 'explain', 'fix', 'generate',
      'help', 'implement', 'make', 'plan', 'please', 'refactor', 'research',
      'tell', 'update', 'write', 'can', 'could', 'would', 'how', 'what', 'why',
    ]);
    if (proseLeaders.has(head)) return true;
    const proseStops = new Set(['a', 'an', 'and', 'app', 'application', 'for', 'from', 'in', 'into', 'of', 'project', 'that', 'the', 'this', 'to', 'using', 'with']);
    const hits = words.filter((w) => proseStops.has(w.toLowerCase())).length;
    const hasFlags = words.some((w) => w.startsWith('-'));
    return words.length >= 5 && hits >= 2 && !hasFlags;
  }

  let pendingRedirectPrompt = '';
  if (els.wsTermSendToAgentBtn) {
    els.wsTermSendToAgentBtn.addEventListener('click', () => {
      if (!pendingRedirectPrompt) return;
      els.wsPromptInput.value = pendingRedirectPrompt;
      els.wsTermInput.value = '';
      pendingRedirectPrompt = '';
      if (els.wsTermNlNotice) els.wsTermNlNotice.hidden = true;
      runWorkspaceAgentPrompt();
    });
  }

  function updateTerminalMeta(cmd, cwd, status, exitCode) {
    if (els.wsTermLastCmd && cmd !== undefined) els.wsTermLastCmd.textContent = cmd || '—';
    if (els.wsTermLastCwd && cwd !== undefined) els.wsTermLastCwd.textContent = cwd || '—';
    if (els.wsTermLastStatus && status !== undefined) {
      els.wsTermLastStatus.textContent = String(status).toUpperCase();
      els.wsTermLastStatus.className = `ws-term-status ${status === 'running' ? 'running' : (status === 'exited' || status === 'ok' ? 'ok' : (status === 'failed' || status === 'error' ? 'failed' : ''))}`;
    }
    if (els.wsTermLastExit && exitCode !== undefined && exitCode !== null) {
      els.wsTermLastExit.textContent = String(exitCode);
    } else if (els.wsTermLastExit && exitCode === null) {
      els.wsTermLastExit.textContent = '…';
    }
  }

  function ensureTermSession(sid) {
    if (!(sid in state.terminalSessions)) {
      state.terminalSessions[sid] = '';
    }
  }

  function appendTermText(sid, text) {
    ensureTermSession(sid);
    const clean = String(text || '').replace(/\x1b\[[0-9;]*[A-Za-z]/g, '');
    state.terminalSessions[sid] += clean;
    if (sid === state.activeTermSession) {
      els.wsTermOutput.textContent = state.terminalSessions[sid];
      els.wsTermOutput.scrollTop = els.wsTermOutput.scrollHeight;
      els.wsBuildOutput.textContent = state.terminalSessions[sid];
    }
  }

  async function runTerminalCommand() {
    const cmd = els.wsTermInput.value.trim();
    if (!cmd || !state.activeWorkspaceId) return;
    if (els.wsTermNlNotice) els.wsTermNlNotice.hidden = true;

    if (looksLikeTaskInstruction(cmd)) {
      pendingRedirectPrompt = cmd;
      if (els.wsTermNlNotice && els.wsTermNlText) {
        els.wsTermNlText.textContent = `"${cmd.slice(0, 70)}${cmd.length > 70 ? '…' : ''}" looks like a task instruction, not a shell command.`;
        els.wsTermNlNotice.hidden = false;
      }
      return;
    }

    const sid = state.activeTermSession === 'agent_exec' ? 'term_1' : state.activeTermSession;
    state.activeTermSession = sid;
    const isServer = !!els.wsTermServerChk.checked;
    try {
      const res = await api(`/api/workspaces/${state.activeWorkspaceId}/execute`, {
        method: 'POST',
        body: JSON.stringify({ command: cmd, session_id: sid, is_server: isServer, wait: !isServer }),
      });
      if (res.process_id) state.activeProcessId = res.process_id;
      await refreshProcesses();
    } catch (e) {
      if (e.data && e.data.is_natural_language_task) {
        pendingRedirectPrompt = cmd;
        if (els.wsTermNlNotice && els.wsTermNlText) {
          els.wsTermNlText.textContent = e.data.error;
          els.wsTermNlNotice.hidden = false;
        }
        return;
      }
      if (e.data && e.data.requires_approval && e.data.approval) {
        const allow = confirm(`Command requires elevated approval:\n${e.data.error}\n\nApprove and execute?`);
        if (allow) {
          const res2 = await api(`/api/workspaces/${state.activeWorkspaceId}/approvals`, {
            method: 'POST',
            body: JSON.stringify({ approval_id: e.data.approval.approval_id, decision: 'approved' }),
          });
          if (res2.execution && res2.execution.output_tail) {
            appendTermText(sid, res2.execution.output_tail.join('\n') + `\n[exit ${res2.execution.exit_code}]\n`);
          }
          return;
        }
      }
      appendTermText(sid, `\n$ ${cmd}\n[Blocked/Error] ${e.message}\n`);
    }
  }

  els.wsTermRunBtn.addEventListener('click', runTerminalCommand);
  els.wsTermInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      runTerminalCommand();
    }
  });

  els.wsTermStopBtn.addEventListener('click', async () => {
    if (!state.activeWorkspaceId || !state.activeProcessId) return;
    await api(`/api/workspaces/${state.activeWorkspaceId}/stop-process`, {
      method: 'POST',
      body: JSON.stringify({ process_id: state.activeProcessId }),
    }).catch(() => {});
    refreshProcesses();
  });

  async function refreshProcesses() {
    if (!state.activeWorkspaceId) return;
    try {
      const data = await api(`/api/workspaces/${state.activeWorkspaceId}/processes`);
      const procs = data.processes || [];
      const running = procs.find((p) => p.status === 'running');
      if (running) state.activeProcessId = running.process_id;
      const previewProc = procs.find((p) => p.status === 'running' && p.preview_verified && p.preview_url);
      if (previewProc) {
        els.wsPreviewStatus.textContent = `Verified Live Preview (PID ${previewProc.pid})`;
        if (els.wsPreviewUrlInput.value !== previewProc.preview_url) {
          els.wsPreviewUrlInput.value = previewProc.preview_url;
          els.wsPreviewFrame.src = previewProc.preview_url;
        }
      } else {
        els.wsPreviewStatus.textContent = running ? `Server starting / running (${running.command})` : 'No verified dev server running.';
      }
    } catch {}
  }

  els.wsPreviewReloadBtn.addEventListener('click', () => {
    if (els.wsPreviewFrame.src) els.wsPreviewFrame.src = els.wsPreviewFrame.src;
  });

  /* ── Git Pane ── */
  function renderGitPane() {
    if (!state.git || !state.git.is_repo) {
      els.wsGitChangesList.textContent = 'Current workspace is not a Git repository.';
      return;
    }
    els.wsGitBranchSelect.replaceChildren();
    for (const b of (state.git.branches || [])) {
      const o = document.createElement('option');
      o.value = b;
      o.textContent = b;
      if (b === state.git.branch) o.selected = true;
      els.wsGitBranchSelect.appendChild(o);
    }
    const changesHtml = (state.git.changes || []).map((c) => `<div><strong>${c.status}</strong> ${c.path}</div>`).join('') || '<div>Working tree clean.</div>';
    const commitsHtml = (state.git.commits || []).map((c) => `<div><code>${c.hash}</code> ${c.subject} <small>(${c.when})</small></div>`).join('');
    els.wsGitChangesList.innerHTML = `<strong>Changes</strong>${changesHtml}<hr><strong>Recent Commits</strong>${commitsHtml}`;
  }

  els.wsGitRefreshBtn.addEventListener('click', refreshTreeAndGit);
  els.wsGitBranchSelect.addEventListener('change', async () => {
    if (!state.activeWorkspaceId || !els.wsGitBranchSelect.value) return;
    try {
      await api(`/api/workspaces/${state.activeWorkspaceId}/git`, {
        method: 'POST',
        body: JSON.stringify({ action: 'switch_branch', branch: els.wsGitBranchSelect.value }),
      });
      refreshTreeAndGit();
    } catch (e) {
      alert(e.message);
      renderGitPane();
    }
  });
  els.wsGitCommitBtn.addEventListener('click', async () => {
    const msg = els.wsGitCommitMsg.value.trim();
    if (!msg || !state.activeWorkspaceId) return;
    try {
      await api(`/api/workspaces/${state.activeWorkspaceId}/git`, {
        method: 'POST',
        body: JSON.stringify({ action: 'commit', message: msg }),
      });
      els.wsGitCommitMsg.value = '';
      refreshTreeAndGit();
    } catch (e) {
      alert(e.message);
    }
  });
  els.wsGitPullBtn.addEventListener('click', async () => {
    if (!state.activeWorkspaceId) return;
    try {
      const res = await api(`/api/workspaces/${state.activeWorkspaceId}/git`, { method: 'POST', body: JSON.stringify({ action: 'pull' }) });
      alert(res.message || 'Pulled.');
      refreshTreeAndGit();
    } catch (e) { alert(e.message); }
  });
  els.wsGitPushBtn.addEventListener('click', async () => {
    if (!state.activeWorkspaceId) return;
    try {
      const res = await api(`/api/workspaces/${state.activeWorkspaceId}/git`, { method: 'POST', body: JSON.stringify({ action: 'push' }) });
      alert(res.message || 'Pushed.');
    } catch (e) { alert(e.message); }
  });

  /* ── SSE Live Workspace Stream (Terminal + Preview + File Activity + Agent Steps) ── */
  function scheduleTreeRefresh() {
    if (state.treeRefreshTimer) clearTimeout(state.treeRefreshTimer);
    state.treeRefreshTimer = setTimeout(() => {
      state.treeRefreshTimer = null;
      refreshTreeAndGit();
    }, 240);
  }

  function connectWorkspaceEvents(wsId) {
    if (state.eventSource) {
      try { state.eventSource.close(); } catch {}
      state.eventSource = null;
    }
    if (typeof EventSource === 'undefined') return;
    const es = new EventSource(`/api/workspaces/${wsId}/events`);
    state.eventSource = es;
    es.onmessage = (evt) => {
      if (!evt.data) return;
      try {
        const d = JSON.parse(evt.data);
        if (d.type === 'terminal_command_started') {
          const sid = d.session_id || 'term_1';
          ensureTermSession(sid);
          if (sid === 'agent_exec') {
            state.activeTermSession = 'agent_exec';
            renderTerminalSessions();
          }
          updateTerminalMeta(d.command, d.cwd, 'running', null);
          appendTermText(sid, `\n$ ${d.command}\n[cwd: ${d.cwd}]\n`);
        } else if (d.type === 'terminal_output') {
          const sid = d.session_id || 'term_1';
          const prefix = d.stream === 'stderr' ? '[stderr] ' : '';
          appendTermText(sid, `${prefix}${d.line}\n`);
        } else if (d.type === 'terminal_command_finished') {
          const sid = d.session_id || 'term_1';
          updateTerminalMeta(d.command, d.cwd, d.status || 'exited', d.exit_code);
          appendTermText(sid, `[status: ${d.status} | exit_code: ${d.exit_code} | ${d.duration_sec || 0}s]\n`);
          refreshProcesses();
        } else if (d.type === 'file_activity') {
          recordFileActivity(d.path, d.action);
          if (d.action === 'created' || d.action === 'modified' || d.action === 'deleted') {
            scheduleTreeRefresh();
          }
        } else if (d.type === 'preview_detected' && d.verified && d.preview_url) {
          els.wsPreviewStatus.textContent = `Verified Live Preview: ${d.preview_url}`;
          els.wsPreviewUrlInput.value = d.preview_url;
          els.wsPreviewFrame.src = d.preview_url;
        } else if (d.type === 'agent_step') {
          updateAgentStepUI(d);
        }
      } catch {}
    };
  }

  /* ── Right Agent Panel & Antigravity Live Activity Timeline ── */
  function recordFileActivity(relPath, action) {
    if (!relPath) return;
    state.fileActivity[relPath] = action || 'inspected';
    if (action === 'inspected' && !state.inspectedFiles.includes(relPath)) {
      state.inspectedFiles.push(relPath);
    }
    if ((action === 'created' || action === 'modified') && !state.modifiedFiles.includes(relPath)) {
      state.modifiedFiles.push(relPath);
    }
    els.wsFilesInspectedCount.textContent = String(state.inspectedFiles.length);
    els.wsFilesModifiedCount.textContent = String(state.modifiedFiles.length);
    renderFileActivityChips();
  }

  function renderFileActivityChips() {
    if (!els.wsFileActivityChips) return;
    els.wsFileActivityChips.replaceChildren();
    for (const [fpath, act] of Object.entries(state.fileActivity)) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = `ws-file-chip ${act}`;
      chip.textContent = `${act === 'created' ? '+' : (act === 'modified' ? '~' : (act === 'deleted' ? '×' : '○'))} ${fpath}`;
      chip.title = `${act.toUpperCase()}: click to open ${fpath}`;
      if (act !== 'deleted') {
        chip.addEventListener('click', () => openFile(fpath));
      }
      els.wsFileActivityChips.appendChild(chip);
    }
  }

  function renderPlanSteps() {
    els.wsPlanStepsList.replaceChildren();
    const total = state.planTasks.length;
    const completed = state.planTasks.filter((t) => t.status === 'completed').length;
    const hasFail = state.planTasks.some((t) => t.status === 'failed');
    if (els.wsProgressLabel) {
      els.wsProgressLabel.textContent = `${completed}/${total} steps`;
    }
    if (els.wsProgressFill) {
      const pct = total > 0 ? Math.round((completed / total) * 100) : 0;
      els.wsProgressFill.style.width = `${pct}%`;
      const bar = els.wsProgressFill.parentElement;
      if (bar) bar.classList.toggle('failed', hasFail);
    }
    for (const t of state.planTasks) {
      const st = t.status || 'pending';
      const sym = st === 'running' ? '⟳' : (st === 'completed' ? '✓' : (st === 'failed' ? '✕' : (st === 'retrying' ? '↻' : '○')));
      const row = document.createElement('div');
      row.className = `ws-plan-row ${st}`;
      row.textContent = `${sym} [${t.task_id}] ${t.description}`;
      els.wsPlanStepsList.appendChild(row);
    }
  }

  function renderVerificationUI(vrep) {
    if (!vrep) return;
    const overall = (vrep.status_summary && vrep.status_summary.overall) || (vrep.passed ? 'PASS' : 'FAIL');
    els.wsVerificationBadge.textContent = overall;
    els.wsVerificationBadge.className = `ws-verify-pill ${overall === 'PASS' ? 'pass' : (overall === 'FAIL' ? 'fail' : 'not-run')}`;
    els.wsTestResultsPane.textContent = JSON.stringify(vrep, null, 2);
    const errList = Array.isArray(vrep.errors) ? vrep.errors : [];
    if (els.wsProblemsCount) {
      els.wsProblemsCount.textContent = String(errList.length);
      els.wsProblemsCount.classList.toggle('has-errors', errList.length > 0);
    }
    if (errList.length) {
      els.wsProblemsList.textContent = errList.join('\n');
    } else if (vrep.passed) {
      els.wsProblemsList.textContent = 'No problems detected.';
    }
  }

  function appendActivity(stage, message, evt = {}) {
    const eid = evt.event_id || '';
    if (eid) {
      if (state.seenEventIds.has(eid)) return;
      state.seenEventIds.add(eid);
    }
    const status = evt.status || 'completed';
    const title = evt.title || message || stage;
    const elapsed = evt.elapsed_sec !== undefined ? `+${Number(evt.elapsed_sec).toFixed(1)}s` : '';

    // Clear initial placeholder on first real event
    if (els.wsActivityFeed.firstElementChild && !els.wsActivityFeed.firstElementChild.tagName.match(/details/i)) {
      els.wsActivityFeed.replaceChildren();
    }

    const det = document.createElement('details');
    det.className = `ws-step ${status}`;
    if (status === 'failed') det.open = true;

    const sum = document.createElement('summary');

    const ttl = document.createElement('span');
    ttl.className = 'ws-step-title';
    ttl.textContent = title;
    sum.appendChild(ttl);

    if (evt.file_path && evt.file_action !== 'deleted') {
      const fbtn = document.createElement('button');
      fbtn.type = 'button';
      fbtn.className = 'ws-file-chip';
      fbtn.textContent = evt.file_path;
      fbtn.addEventListener('click', (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        openFile(evt.file_path);
      });
      sum.appendChild(fbtn);
    }

    if (elapsed) {
      const tm = document.createElement('span');
      tm.className = 'ws-tl-time';
      tm.textContent = elapsed;
      sum.appendChild(tm);
    }

    const sub = document.createElement('small');
    sub.textContent = message || stage;

    const body = document.createElement('pre');
    body.className = 'ws-tl-details';
    const detailObj = {
      stage,
      message,
      ...(evt.error ? { error: evt.error } : {}),
      ...(evt.command ? { command: evt.command, cwd: evt.cwd, exit_code: evt.exit_code } : {}),
      ...(evt.details && Object.keys(evt.details).length ? evt.details : {}),
    };
    body.textContent = JSON.stringify(detailObj, null, 2);

    det.appendChild(sum);
    det.appendChild(sub);
    det.appendChild(body);
    els.wsActivityFeed.appendChild(det);
    els.wsActivityFeed.scrollTop = els.wsActivityFeed.scrollHeight;
  }

  function updateAgentStepUI(evt) {
    const stage = evt.stage || 'step';
    els.wsCurrentStep.textContent = evt.title || `${stage}: ${evt.message || ''}`;

    if (Array.isArray(evt.files_inspected)) {
      for (const f of evt.files_inspected) recordFileActivity(f, 'inspected');
    }
    if (evt.file_path && evt.file_action) {
      recordFileActivity(evt.file_path, evt.file_action);
      if (evt.file_action === 'created' || evt.file_action === 'modified' || evt.file_action === 'deleted') {
        scheduleTreeRefresh();
      }
    }
    if (Array.isArray(evt.files_modified)) {
      for (const f of evt.files_modified) recordFileActivity(f, 'modified');
    }

    if (evt.plan && Array.isArray(evt.plan.tasks)) {
      state.planTasks = evt.plan.tasks.map((t) => ({ ...t }));
      if (els.wsTaskMeta && evt.plan.plan_summary) {
        els.wsTaskMeta.textContent = evt.plan.plan_summary;
      }
      renderPlanSteps();
      const firstPend = state.planTasks.find((t) => t.status === 'pending');
      els.wsNextAction.textContent = firstPend ? firstPend.description : 'Verifying output';
    }

    if (evt.task_id && state.planTasks.length) {
      const target = state.planTasks.find((t) => t.task_id === evt.task_id);
      if (target) {
        if (stage === 'task_started') target.status = 'running';
        else if (stage === 'task_completed') target.status = 'completed';
        else if (stage === 'task_failed') target.status = 'failed';
        else if (stage === 'task_retrying') target.status = 'retrying';
        renderPlanSteps();
        const nextPend = state.planTasks.find((t) => t.status === 'pending');
        if (nextPend) els.wsNextAction.textContent = `[${nextPend.task_id}] ${nextPend.description}`;
      }
    }

    appendActivity(stage, evt.message || '', evt);

    if (evt.verification) {
      renderVerificationUI(evt.verification);
    }
  }

  function appendAgentMessage(role, text) {
    const card = document.createElement('div');
    card.className = `msg ${role === 'user' ? 'usermsg' : 'markmsg'}`;
    const label = document.createElement('b');
    label.textContent = role === 'user' ? 'YOU' : 'MARK';
    const content = document.createElement('div');
    if (role === 'assistant' && typeof window.marked !== 'undefined') {
      content.innerHTML = window.marked.parse(text || '');
    } else {
      const p = document.createElement('p');
      p.textContent = text || '';
      content.appendChild(p);
    }
    card.appendChild(label);
    card.appendChild(content);
    els.wsAgentMessages.appendChild(card);
    els.wsAgentMessages.scrollTop = els.wsAgentMessages.scrollHeight;
  }

  async function runWorkspaceAgentPrompt() {
    const promptTxt = els.wsPromptInput.value.trim();
    if (!promptTxt || !state.activeWorkspaceId || state.agentRunning) return;

    els.wsPromptInput.value = '';
    appendAgentMessage('user', promptTxt);
    state.agentRunning = true;
    state.agentStartMs = performance.now();
    state.planTasks = [];
    state.fileActivity = {};
    state.inspectedFiles = [];
    state.modifiedFiles = [];
    state.seenEventIds.clear();
    els.wsPlanStepsList.replaceChildren();
    renderPlanSteps();
    if (els.wsFileActivityChips) els.wsFileActivityChips.replaceChildren();
    if (els.wsTaskTitle) els.wsTaskTitle.textContent = promptTxt.slice(0, 72) + (promptTxt.length > 72 ? '…' : '');
    if (els.wsTaskMeta) els.wsTaskMeta.textContent = 'Running through Orchestrator → Planner → Execution';
    els.wsFilesInspectedCount.textContent = '0';
    els.wsFilesModifiedCount.textContent = '0';
    els.wsVerificationBadge.textContent = 'NOT RUN';
    els.wsVerificationBadge.className = 'ws-verify-pill not-run';
    if (els.wsProblemsCount) {
      els.wsProblemsCount.textContent = '0';
      els.wsProblemsCount.classList.remove('has-errors');
    }
    els.wsRunningIndicator.textContent = 'WORKING';
    els.wsRunningIndicator.classList.add('running');
    els.wsRunningIndicator.classList.remove('failed');
    if (els.wsAgentStateLabel) {
      els.wsAgentStateLabel.textContent = 'WORKING';
      els.wsAgentStateLabel.className = 'ws-agent-state-txt working';
    }
    if (els.wsLiveTag) {
      els.wsLiveTag.textContent = 'LIVE';
      els.wsLiveTag.className = 'ws-live-tag live';
    }
    els.wsSendPromptBtn.disabled = true;
    els.wsActivityFeed.replaceChildren();
    if (state.agentTimer) clearInterval(state.agentTimer);
    state.agentTimer = setInterval(() => {
      els.wsAgentElapsed.textContent = `${((performance.now() - state.agentStartMs) / 1000).toFixed(1)}s`;
    }, 100);

    let failedRun = false;
    try {
      const res = await fetch(`/api/workspaces/${state.activeWorkspaceId}/agent`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: promptTxt,
          stream: true,
          always_search: !!els.wsAlwaysSearchChk.checked,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const reader = res.body.getReader();
      const dec = new TextDecoder('utf-8');
      let buf = '';
      let finalData = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const chunks = buf.split(/\r?\n\r?\n/);
        buf = chunks.pop() || '';
        for (const ch of chunks) {
          const clean = ch.replace(/^data:\s*/, '').trim();
          if (!clean) continue;
          try {
            const evt = JSON.parse(clean);
            if (evt.type === 'agent_step') {
              updateAgentStepUI(evt);
            } else if (evt.done) {
              finalData = evt;
            }
          } catch {}
        }
      }

      if (finalData) {
        failedRun = (finalData.status !== 'completed');
        appendAgentMessage('assistant', finalData.reply || '');
        if (finalData.plan && Array.isArray(finalData.plan.tasks)) {
          state.planTasks = finalData.plan.tasks;
          renderPlanSteps();
        }
        const vrep = (finalData.execution && finalData.execution.verification_report) || finalData.verification;
        if (vrep) renderVerificationUI(vrep);
        if (Array.isArray(finalData.commands) && finalData.commands.length) {
          els.wsExecLogsPane.textContent = JSON.stringify(finalData.commands, null, 2);
        }
        els.wsCurrentStep.textContent = !failedRun ? 'Completed cleanly' : 'Finished with errors';
        els.wsNextAction.textContent = !failedRun ? 'Ready for follow-up' : 'Inspect timeline / Problems tab';
        await refreshTreeAndGit();
        const firstMod = (finalData.files_modified || [])[0] || (finalData.execution && (finalData.execution.files_created || [])[0]);
        if (firstMod) {
          await openFile(firstMod);
        }
      }
    } catch (e) {
      failedRun = true;
      appendAgentMessage('assistant', `Workspace task error: ${e.message}`);
      appendActivity('failed', e.message, { status: 'failed', category: 'error', title: 'Workspace Request Failed', error: e.message });
      els.wsCurrentStep.textContent = `Error: ${e.message}`;
    } finally {
      state.agentRunning = false;
      els.wsRunningIndicator.textContent = failedRun ? 'FAILED' : 'IDLE';
      els.wsRunningIndicator.classList.remove('running');
      els.wsRunningIndicator.classList.toggle('failed', failedRun);
      if (els.wsAgentStateLabel) {
        els.wsAgentStateLabel.textContent = failedRun ? 'ERROR' : 'READY';
        els.wsAgentStateLabel.className = `ws-agent-state-txt${failedRun ? ' failed' : ''}`;
      }
      if (els.wsLiveTag) {
        els.wsLiveTag.textContent = failedRun ? 'ERROR' : 'IDLE';
        els.wsLiveTag.className = 'ws-live-tag';
      }
      els.wsSendPromptBtn.disabled = false;
      if (state.agentTimer) {
        clearInterval(state.agentTimer);
        state.agentTimer = null;
      }
    }
  }

  els.wsPromptForm.addEventListener('submit', (e) => {
    e.preventDefault();
    runWorkspaceAgentPrompt();
  });

  els.wsPromptInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      els.wsPromptForm.requestSubmit();
    }
  });

  /* ── Memory / Audit Modal ── */
  async function refreshMemoryView(openModal = true) {
    if (!state.activeWorkspaceId) return;
    try {
      const data = await api(`/api/workspaces/${state.activeWorkspaceId}/memory`);
      els.wsExecLogsPane.textContent = JSON.stringify(data.audit_log || [], null, 2);
      if (openModal) {
        els.wsModalBody.textContent = JSON.stringify(data, null, 2);
        els.wsInfoModal.hidden = false;
      }
    } catch {}
  }

  els.wsSettingsBtn.addEventListener('click', () => refreshMemoryView(true));
  els.wsCloseModalBtn.addEventListener('click', () => { els.wsInfoModal.hidden = true; });

  /* ── Isolated Push-to-Talk Transcription (No TTS, No Wake Word, Never Auto-Sends) ── */
  let pttRecorder = null;
  let pttStream = null;
  let pttChunks = [];
  let isPttRecording = false;

  els.wsPttBtn.addEventListener('click', async () => {
    if (!isPttRecording) {
      try {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          alert('Browser microphone API unavailable.');
          return;
        }
        pttStream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
          video: false,
        });
        pttChunks = [];
        pttRecorder = new MediaRecorder(pttStream);
        pttRecorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0) pttChunks.push(e.data);
        };
        pttRecorder.start(120);
        isPttRecording = true;
        els.wsPttBtn.classList.add('recording');
        els.wsPttBtn.textContent = '■ Stop Recording';
      } catch (e) {
        alert(`Microphone permission/error: ${e.message}`);
      }
    } else {
      isPttRecording = false;
      els.wsPttBtn.classList.remove('recording');
      els.wsPttBtn.textContent = '🎙 Transcribing…';
      els.wsPttBtn.disabled = true;

      try {
        await new Promise((resolve) => {
          if (pttRecorder && pttRecorder.state !== 'inactive') {
            pttRecorder.addEventListener('stop', resolve, { once: true });
            try { pttRecorder.stop(); } catch { resolve(); }
          } else {
            resolve();
          }
        });
        if (pttStream) {
          pttStream.getTracks().forEach((tr) => tr.stop());
          pttStream = null;
        }
        const mimeType = (pttRecorder && pttRecorder.mimeType) || 'audio/webm';
        const blob = new Blob(pttChunks, { type: mimeType });
        pttChunks = [];
        const res = await fetch('/api/transcribe', {
          method: 'POST',
          headers: { 'Content-Type': mimeType },
          body: blob,
        });
        const data = await res.json().catch(() => ({}));
        const transcript = (data.text || '').trim();
        if (transcript) {
          const cur = els.wsPromptInput.value;
          els.wsPromptInput.value = cur ? `${cur.trim()} ${transcript}` : transcript;
          // Focus composer for manual review/edit; NEVER auto-send or invoke TTS
          els.wsPromptInput.focus();
        }
      } catch (e) {
        appendActivity('error', `Dictation error: ${e.message}`);
      } finally {
        els.wsPttBtn.textContent = '🎙 Dictate';
        els.wsPttBtn.disabled = false;
      }
    }
  });
})();

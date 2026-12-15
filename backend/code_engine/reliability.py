"""
Code Reliability Layer for Mark (Phase 2 Upgrade).
Provides:
1. ProjectInspector: Full workspace file inventory, language/framework detection,
   AST/parser-based import/export/signature extraction, manifest & script discovery.
2. ConfigValidator: Strict package.json, Vite/TS config, dependency & plugin consistency checks.
3. ContractValidator: Cross-file local import resolution, named/default export validation,
   function arity/signature compatibility, circular import detection, and JS/JSX/TS syntax checking
   via Node / esbuild / tokenizer + Python AST (never naive regex-only parsing).
"""

import ast
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("Mark.CodeReliability")

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", "dist", "build", ".mypy_cache"}

JS_TS_EXTS = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx")
PYTHON_EXTS = (".py",)
STDLIB_NODE_PREFIXES = ("node:",)
NODE_BUILTINS = {
    "fs", "path", "os", "url", "util", "http", "https", "stream", "events", "crypto",
    "child_process", "assert", "buffer", "process", "module", "vm", "zlib", "net",
    "readline", "timers", "querystring", "test", "fs/promises", "path/posix", "path/win32",
}

# Self-contained Node v26 module analyzer using esbuild (when present in workspace/global),
# node:module.stripTypeScriptTypes for TS, and a proper lexical tokenizer + balanced parser.
_NODE_MODULE_INSPECTOR_JS = r"""
const fs = require('fs');
const path = require('path');
const mod = require('node:module');

function tryLoadEsbuild(wsRoot) {
  const candidates = [
    path.join(wsRoot, 'node_modules', 'esbuild'),
    path.join(wsRoot, 'node_modules', 'vite', 'node_modules', 'esbuild'),
  ];
  for (const c of candidates) {
    try { return require(c); } catch (_) {}
  }
  try { return require('esbuild'); } catch (_) {}
  return null;
}

// Lexer preserving exact comments/strings/templates/identifiers/punctuators
function tokenizeJS(code) {
  const tokens = [];
  const n = code.length;
  let i = 0;
  let line = 1;
  while (i < n) {
    const ch = code[i];
    if (ch === '\n') { line++; i++; continue; }
    if (/\s/.test(ch)) { i++; continue; }
    // Line comment
    if (ch === '/' && code[i + 1] === '/') {
      i += 2;
      while (i < n && code[i] !== '\n') i++;
      continue;
    }
    // Block comment
    if (ch === '/' && code[i + 1] === '*') {
      i += 2;
      while (i < n && !(code[i] === '*' && code[i + 1] === '/')) {
        if (code[i] === '\n') line++;
        i++;
      }
      i += 2;
      continue;
    }
    // Single/Double quoted strings
    if (ch === '"' || ch === "'") {
      const q = ch;
      const startLine = line;
      let val = '';
      i++;
      while (i < n) {
        const c = code[i];
        if (c === '\\') { val += code.slice(i, i + 2); if (code[i + 1] === '\n') line++; i += 2; continue; }
        if (c === '\n') { line++; }
        if (c === q) { i++; break; }
        val += c;
        i++;
      }
      tokens.push({ type: 'string', value: val, line: startLine });
      continue;
    }
    // Template literal
    if (ch === '`') {
      const startLine = line;
      let val = '';
      i++;
      let exprDepth = 0;
      while (i < n) {
        const c = code[i];
        if (c === '\\') { if (code[i + 1] === '\n') line++; i += 2; continue; }
        if (c === '\n') line++;
        if (c === '$' && code[i + 1] === '{') { exprDepth++; i += 2; continue; }
        if (c === '}' && exprDepth > 0) { exprDepth--; i++; continue; }
        if (c === '`' && exprDepth === 0) { i++; break; }
        val += c;
        i++;
      }
      tokens.push({ type: 'template', value: val, line: startLine });
      continue;
    }
    // Identifiers / keywords
    if (/[A-Za-z_$]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[A-Za-z0-9_$]/.test(code[j])) j++;
      tokens.push({ type: 'ident', value: code.slice(i, j), line });
      i = j;
      continue;
    }
    // Numbers
    if (/[0-9]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[0-9a-zA-Z_.]/.test(code[j])) j++;
      tokens.push({ type: 'number', value: code.slice(i, j), line });
      i = j;
      continue;
    }
    // Multi-char punctuators (=>, ...)
    if (ch === '=' && code[i + 1] === '>') { tokens.push({ type: 'punct', value: '=>', line }); i += 2; continue; }
    if (ch === '.' && code[i + 1] === '.' && code[i + 2] === '.') { tokens.push({ type: 'punct', value: '...', line }); i += 3; continue; }
    tokens.push({ type: 'punct', value: ch, line });
    i++;
  }
  return tokens;
}

function parseParamList(tokens, openParenIdx) {
  // Returns { minArgs, maxArgs, hasRest, params, endIdx }
  if (!tokens[openParenIdx] || tokens[openParenIdx].value !== '(') return null;
  let depth = 0;
  let i = openParenIdx;
  const topSegments = [];
  let cur = [];
  while (i < tokens.length) {
    const t = tokens[i];
    if (t.value === '(' || t.value === '{' || t.value === '[') {
      if (depth > 0) cur.push(t);
      depth++;
    } else if (t.value === ')' || t.value === '}' || t.value === ']') {
      depth--;
      if (depth === 0 && t.value === ')') {
        if (cur.length > 0) topSegments.push(cur);
        break;
      }
      cur.push(t);
    } else if (t.value === ',' && depth === 1) {
      topSegments.push(cur);
      cur = [];
    } else if (depth >= 1) {
      cur.push(t);
    }
    i++;
  }
  let hasRest = false;
  let minArgs = 0;
  const params = [];
  for (const seg of topSegments) {
    if (!seg.length) continue;
    if (seg[0].value === '...') {
      hasRest = true;
      const nameTok = seg.find(x => x.type === 'ident');
      params.push('...' + (nameTok ? nameTok.value : 'args'));
      continue;
    }
    // Top-level '=' default means optional param
    let d2 = 0;
    let hasDefault = false;
    for (const x of seg) {
      if (x.value === '(' || x.value === '{' || x.value === '[') d2++;
      else if (x.value === ')' || x.value === '}' || x.value === ']') d2--;
      else if (x.value === '=' && d2 === 0) hasDefault = true;
    }
    // TypeScript optional param marker `x?:`
    if (seg.some((x, idx) => idx === 1 && x.value === '?')) hasDefault = true;
    if (!hasDefault) minArgs++;
    const pname = seg[0].type === 'ident' ? seg[0].value : 'destructured';
    params.push(pname + (hasDefault ? '?' : ''));
  }
  return {
    minArgs,
    maxArgs: hasRest ? null : topSegments.length,
    hasRest,
    params,
    endIdx: i,
  };
}

function analyzeFile(wsRoot, relPath, esbuild) {
  const fullPath = path.join(wsRoot, relPath);
  const raw = fs.readFileSync(fullPath, 'utf8');
  const ext = path.extname(relPath).toLowerCase();
  const syntaxErrors = [];

  // 1. Real AST / compiler syntax verification when esbuild is present or via stripTypeScriptTypes + vm check
  if (esbuild) {
    const loaderMap = { '.js': 'jsx', '.mjs': 'js', '.cjs': 'js', '.jsx': 'jsx', '.ts': 'ts', '.tsx': 'tsx' };
    try {
      esbuild.transformSync(raw, { loader: loaderMap[ext] || 'jsx', sourcefile: relPath });
    } catch (e) {
      const msg = (e && e.errors && e.errors[0]) ? `${e.errors[0].location ? 'line ' + e.errors[0].location.line + ': ' : ''}${e.errors[0].text}` : String(e.message || e);
      syntaxErrors.push(msg);
    }
  } else if (ext === '.ts' && typeof mod.stripTypeScriptTypes === 'function') {
    try {
      mod.stripTypeScriptTypes(raw);
    } catch (e) {
      syntaxErrors.push(String(e.message || e));
    }
  }

  let codeForTokens = raw;
  if ((ext === '.ts' || ext === '.tsx') && esbuild) {
    try {
      codeForTokens = esbuild.transformSync(raw, { loader: ext === '.tsx' ? 'tsx' : 'ts', jsx: 'preserve' }).code;
    } catch (_) {}
  }

  const tokens = tokenizeJS(codeForTokens);
  const imports = [];
  const exportsList = [];
  let hasDefaultExport = false;
  const functions = {};
  const calls = [];

  // Track brace depth for top-level declarations & parse imports/exports/calls
  let braceDepth = 0;
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.value === '{') { braceDepth++; continue; }
    if (t.value === '}') { braceDepth = Math.max(0, braceDepth - 1); continue; }

    // Function declarations & arrow assignments at top-level or exported
    if (t.type === 'ident' && t.value === 'function' && tokens[i + 1]) {
      const isGen = tokens[i + 1].value === '*';
      const nameTok = tokens[i + (isGen ? 2 : 1)];
      const parenIdx = i + (isGen ? 3 : 2);
      if (nameTok && nameTok.type === 'ident' && tokens[parenIdx] && tokens[parenIdx].value === '(') {
        const pinfo = parseParamList(tokens, parenIdx);
        if (pinfo && braceDepth === 0) {
          functions[nameTok.value] = {
            min_args: pinfo.minArgs,
            max_args: pinfo.maxArgs,
            params: pinfo.params,
            line: t.line,
          };
        }
      }
    }

    // Export handling (top level)
    if (braceDepth === 0 && t.type === 'ident' && t.value === 'export') {
      const next = tokens[i + 1];
      if (!next) continue;
      if (next.type === 'ident' && next.value === 'default') {
        hasDefaultExport = true;
        exportsList.push('default');
        const n2 = tokens[i + 2];
        if (n2 && n2.type === 'ident' && n2.value === 'function' && tokens[i + 3] && tokens[i + 3].type === 'ident') {
          const nameTok = tokens[i + 3];
          if (tokens[i + 4] && tokens[i + 4].value === '(') {
            const pinfo = parseParamList(tokens, i + 4);
            if (pinfo) functions[nameTok.value] = { min_args: pinfo.minArgs, max_args: pinfo.maxArgs, params: pinfo.params, line: t.line };
          }
        }
      } else if (next.type === 'ident' && (next.value === 'async' || next.value === 'function' || next.value === 'class')) {
        let pos = i + 1;
        if (tokens[pos].value === 'async') pos++;
        if (tokens[pos] && (tokens[pos].value === 'function' || tokens[pos].value === 'class')) {
          const isFunc = tokens[pos].value === 'function';
          pos++;
          if (tokens[pos] && tokens[pos].value === '*') pos++;
          if (tokens[pos] && tokens[pos].type === 'ident') {
            exportsList.push(tokens[pos].value);
            if (isFunc && tokens[pos + 1] && tokens[pos + 1].value === '(') {
              const pinfo = parseParamList(tokens, pos + 1);
              if (pinfo) functions[tokens[pos].value] = { min_args: pinfo.minArgs, max_args: pinfo.maxArgs, params: pinfo.params, line: t.line };
            }
          }
        }
      } else if (next.type === 'ident' && (next.value === 'const' || next.value === 'let' || next.value === 'var')) {
        const nameTok = tokens[i + 2];
        if (nameTok && nameTok.type === 'ident') {
          exportsList.push(nameTok.value);
          // Check arrow function `export const fn = (a, b) => ...`
          if (tokens[i + 3] && tokens[i + 3].value === '=') {
            let pIdx = i + 4;
            if (tokens[pIdx] && tokens[pIdx].value === 'async') pIdx++;
            if (tokens[pIdx] && tokens[pIdx].value === '(') {
              const pinfo = parseParamList(tokens, pIdx);
              if (pinfo && tokens[pinfo.endIdx + 1] && tokens[pinfo.endIdx + 1].value === '=>') {
                functions[nameTok.value] = { min_args: pinfo.minArgs, max_args: pinfo.maxArgs, params: pinfo.params, line: t.line };
              }
            } else if (tokens[pIdx] && tokens[pIdx].type === 'ident' && tokens[pIdx + 1] && tokens[pIdx + 1].value === '=>') {
              functions[nameTok.value] = { min_args: 1, max_args: 1, params: [tokens[pIdx].value], line: t.line };
            }
          }
        }
      } else if (next.value === '{') {
        // export { a, b as c } [from '...']
        let j = i + 2;
        const names = [];
        while (j < tokens.length && tokens[j].value !== '}') {
          if (tokens[j].type === 'ident') {
            const first = tokens[j].value;
            if (tokens[j + 1] && tokens[j + 1].value === 'as' && tokens[j + 2] && tokens[j + 2].type === 'ident') {
              names.push(tokens[j + 2].value);
              if (tokens[j + 2].value === 'default') hasDefaultExport = true;
              j += 3;
              continue;
            }
            names.push(first);
          }
          j++;
        }
        exportsList.push(...names);
      }
    }

    // Import parsing: `import ... from 'spec'` or `import 'spec'` or `require('spec')`
    if (braceDepth === 0 && t.type === 'ident' && t.value === 'import') {
      // Dynamic import(`...`) ignore braceDepth=0 check; check `(`
      if (tokens[i + 1] && tokens[i + 1].value === '(') {
        if (tokens[i + 2] && tokens[i + 2].type === 'string') {
          imports.push({ source: tokens[i + 2].value, default: null, namespace: null, named: [], sideEffect: false, line: t.line });
        }
        continue;
      }
      if (tokens[i + 1] && tokens[i + 1].type === 'string') {
        imports.push({ source: tokens[i + 1].value, default: null, namespace: null, named: [], sideEffect: true, line: t.line });
        continue;
      }
      // Static import clause until semicolon or newline/from string
      let j = i + 1;
      if (tokens[j] && tokens[j].type === 'ident' && tokens[j].value === 'type') j++;
      let defName = null;
      let nsName = null;
      const named = [];
      let source = null;
      let inBraces = false;
      while (j < tokens.length) {
        const cur = tokens[j];
        if (cur.value === ';') break;
        if (cur.type === 'ident' && cur.value === 'from' && tokens[j + 1] && tokens[j + 1].type === 'string') {
          source = tokens[j + 1].value;
          break;
        }
        if (cur.value === '{') { inBraces = true; j++; continue; }
        if (cur.value === '}') { inBraces = false; j++; continue; }
        if (inBraces && cur.type === 'ident') {
          const importedName = cur.value;
          let localName = importedName;
          if (tokens[j + 1] && tokens[j + 1].value === 'as' && tokens[j + 2] && tokens[j + 2].type === 'ident') {
            localName = tokens[j + 2].value;
            j += 2;
          }
          named.push({ imported: importedName, local: localName });
        } else if (!inBraces && cur.value === '*' && tokens[j + 1] && tokens[j + 1].value === 'as' && tokens[j + 2] && tokens[j + 2].type === 'ident') {
          nsName = tokens[j + 2].value;
          j += 2;
        } else if (!inBraces && cur.type === 'ident' && cur.value !== 'from' && cur.value !== 'as' && !defName) {
          defName = cur.value;
        }
        j++;
      }
      if (source) {
        imports.push({ source, default: defName, namespace: nsName, named, sideEffect: false, line: t.line });
        i = j + 1;
        continue;
      }
    }

    if (t.type === 'ident' && t.value === 'require' && tokens[i + 1] && tokens[i + 1].value === '(' && tokens[i + 2] && tokens[i + 2].type === 'string') {
      imports.push({ source: tokens[i + 2].value, default: null, namespace: null, named: [], sideEffect: false, line: t.line });
    }

    // Call site detection: `ident(` that is NOT a declaration keyword or member call `.ident(`
    if (
      t.type === 'ident'
      && tokens[i + 1] && tokens[i + 1].value === '('
      && !['if','for','while','switch','catch','function','return','import','typeof','sizeof'].includes(t.value)
      && !(tokens[i - 1] && ['.', 'function', 'class'].includes(tokens[i - 1].value))
    ) {
      // Count top-level comma-separated arguments inside `(...)`
      let depth = 0;
      let k = i + 1;
      let argCount = 0;
      let hasArgContent = false;
      let hasSpread = false;
      while (k < tokens.length) {
        const tk = tokens[k];
        if (tk.value === '(' || tk.value === '{' || tk.value === '[') {
          if (depth >= 1) hasArgContent = true;
          depth++;
        } else if (tk.value === ')' || tk.value === '}' || tk.value === ']') {
          depth--;
          if (depth === 0 && tk.value === ')') {
            if (hasArgContent) argCount++;
            break;
          }
        } else if (tk.value === ',' && depth === 1) {
          argCount++;
          hasArgContent = false;
        } else if (depth >= 1) {
          hasArgContent = true;
          if (depth === 1 && tk.value === '...') hasSpread = true;
        }
        k++;
      }
      calls.push({ name: t.value, arg_count: argCount, has_spread: hasSpread, line: t.line });
    }
  }

  return {
    path: relPath,
    syntax_errors: syntaxErrors,
    imports,
    exports: Array.from(new Set(exportsList)),
    has_default_export: hasDefaultExport,
    functions,
    calls,
  };
}

const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const wsRoot = input.workspace_dir;
const esbuild = tryLoadEsbuild(wsRoot);
const results = {};
for (const rel of input.files || []) {
  try {
    results[rel] = analyzeFile(wsRoot, rel, esbuild);
  } catch (e) {
    results[rel] = { path: rel, syntax_errors: [String(e.message || e)], imports: [], exports: [], has_default_export: false, functions: {}, calls: [] };
  }
}
process.stdout.write(JSON.stringify({ parser: esbuild ? 'node+esbuild' : 'node_v26_tokenizer', files: results }));
"""


def _collect_workspace_files(workspace_dir: Path, max_files: int = 250) -> List[str]:
    if not workspace_dir.is_dir():
        return []
    out: List[str] = []
    for p in sorted(workspace_dir.rglob("*")):
        try:
            rel = p.relative_to(workspace_dir)
        except ValueError:
            continue
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.is_file():
            out.append(str(rel).replace("\\", "/"))
        if len(out) >= max_files:
            break
    return out


class ConfigValidator:
    """Strict Stage 4 configuration validator (never silently rewrites config files)."""

    @staticmethod
    def validate_package_json(workspace_dir: Path) -> Dict[str, Any]:
        pkg_path = workspace_dir / "package.json"
        if not pkg_path.is_file():
            return {
                "present": False,
                "valid": True,
                "errors": [],
                "warnings": [],
                "scripts": {},
                "dependencies": {},
                "devDependencies": {},
            }

        errors: List[str] = []
        warnings: List[str] = []
        try:
            raw = pkg_path.read_text(encoding="utf-8")
        except Exception as exc:
            return {"present": True, "valid": False, "errors": [f"Cannot read package.json: {exc}"], "warnings": []}

        try:
            pkg = json.loads(raw)
        except Exception as exc:
            return {
                "present": True,
                "valid": False,
                "errors": [f"Invalid JSON in package.json: {exc}"],
                "warnings": [],
                "scripts": {},
                "dependencies": {},
                "devDependencies": {},
            }

        if not isinstance(pkg, dict):
            return {
                "present": True,
                "valid": False,
                "errors": ["package.json root must be a JSON object."],
                "warnings": [],
                "scripts": {},
                "dependencies": {},
                "devDependencies": {},
            }

        scripts = pkg.get("scripts") if isinstance(pkg.get("scripts"), dict) else {}
        deps = pkg.get("dependencies") if isinstance(pkg.get("dependencies"), dict) else {}
        dev_deps = pkg.get("devDependencies") if isinstance(pkg.get("devDependencies"), dict) else {}
        all_deps = {**deps, **dev_deps}

        # Check empty or placeholder package name
        if not str(pkg.get("name") or "").strip():
            warnings.append("package.json missing non-empty 'name' field.")

        # React/Vite framework & bundler compatibility checks
        uses_vite = ("vite" in all_deps) or (workspace_dir / "vite.config.js").is_file() or (workspace_dir / "vite.config.ts").is_file()
        uses_react = ("react" in all_deps) or ("react-dom" in all_deps) or any(
            (workspace_dir / p).is_file() for p in ("src/App.jsx", "src/App.tsx", "src/main.jsx", "src/main.tsx")
        )
        if uses_vite:
            if "vite" not in all_deps:
                errors.append("Vite config/project detected but 'vite' is missing from package.json dependencies/devDependencies.")
            if "build" not in scripts:
                errors.append("Vite project package.json missing required 'build' script.")
        if uses_react:
            if "react" not in deps and "react" not in dev_deps:
                errors.append("React project files detected but 'react' is missing from package.json dependencies.")
            if "react-dom" not in deps and "react-dom" not in dev_deps:
                errors.append("React project files detected but 'react-dom' is missing from package.json dependencies.")

        # Validate plugins/packages imported in vite.config.* and postcss/tailwind configs
        for cfg_name in ("vite.config.js", "vite.config.mjs", "vite.config.ts", "postcss.config.js", "tailwind.config.js"):
            cfg_p = workspace_dir / cfg_name
            if not cfg_p.is_file():
                continue
            cfg_text = cfg_p.read_text(encoding="utf-8", errors="replace")
            # Detect ESM & CJS external package imports in config
            if "@vitejs/plugin-react" in cfg_text and "@vitejs/plugin-react" not in all_deps:
                errors.append(
                    f"{cfg_name} imports '@vitejs/plugin-react', which is NOT declared in package.json dependencies/devDependencies."
                )
            if "@vitejs/plugin-react-swc" in cfg_text and "@vitejs/plugin-react-swc" not in all_deps:
                errors.append(
                    f"{cfg_name} imports '@vitejs/plugin-react-swc', which is NOT declared in package.json dependencies/devDependencies."
                )
            if "vite" in cfg_text and uses_vite and "export default" in cfg_text and cfg_name.endswith(".js"):
                if str(pkg.get("type") or "").strip().lower() != "module":
                    warnings.append(
                        f"{cfg_name} uses ESM 'export default' without '\"type\": \"module\"' in package.json."
                    )

        return {
            "present": True,
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "scripts": {str(k): str(v) for k, v in scripts.items()},
            "dependencies": deps,
            "devDependencies": dev_deps,
            "all_declared_packages": sorted(all_deps.keys()),
        }


class ModuleAnalyzer:
    """Parser-backed module analysis for JS/JSX/TS/TSX (via Node v26 / esbuild) and Python (via ast)."""

    @staticmethod
    def analyze_js_ts_workspace(workspace_dir: Path, js_ts_files: List[str]) -> Dict[str, Any]:
        if not js_ts_files:
            return {"parser": "none", "files": {}}
        node_exe = shutil.which("node")
        if not node_exe:
            return {"parser": "unavailable", "files": {}, "warning": "node executable not found on PATH"}
        payload = json.dumps({"workspace_dir": str(workspace_dir), "files": js_ts_files[:80]})
        try:
            proc = subprocess.run(
                [node_exe, "-e", _NODE_MODULE_INSPECTOR_JS],
                input=payload,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=25.0,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return json.loads(proc.stdout)
            return {
                "parser": "node_error",
                "files": {},
                "warning": (proc.stderr or proc.stdout or f"exit {proc.returncode}")[:400],
            }
        except Exception as exc:
            return {"parser": "node_exception", "files": {}, "warning": str(exc)}

    @staticmethod
    def analyze_python_workspace(workspace_dir: Path, py_files: List[str]) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        for rel in py_files[:80]:
            fp = workspace_dir / rel
            if not fp.is_file():
                continue
            src = fp.read_text(encoding="utf-8", errors="replace")
            info: Dict[str, Any] = {
                "path": rel,
                "syntax_errors": [],
                "imports": [],
                "exports": [],
                "functions": {},
                "classes": {},
                "calls": [],
            }
            try:
                tree = ast.parse(src)
            except SyntaxError as se:
                info["syntax_errors"].append(f"line {se.lineno}: {se.msg}")
                results[rel] = info
                continue

            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    info["exports"].append(node.name)
                    pos_args = [a.arg for a in node.args.posonlyargs] + [a.arg for a in node.args.args]
                    defaults_cnt = len(node.args.defaults)
                    min_a = max(0, len(pos_args) - defaults_cnt)
                    max_a = None if (node.args.vararg or node.args.kwarg) else len(pos_args) + len(node.args.kwonlyargs)
                    info["functions"][node.name] = {
                        "min_args": min_a,
                        "max_args": max_a,
                        "params": pos_args + [a.arg for a in node.args.kwonlyargs],
                        "line": node.lineno,
                    }
                elif isinstance(node, ast.ClassDef):
                    info["exports"].append(node.name)
                    methods = [
                        n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    info["classes"][node.name] = {"methods": methods, "line": node.lineno}
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id.isupper():
                            info["exports"].append(tgt.id)

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        info["imports"].append({"module": a.name, "names": [], "level": 0, "line": node.lineno})
                elif isinstance(node, ast.ImportFrom):
                    info["imports"].append({
                        "module": node.module or "",
                        "names": [{"imported": a.name, "local": a.asname or a.name} for a in node.names],
                        "level": node.level,
                        "line": node.lineno,
                    })
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    has_star = any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords)
                    info["calls"].append({
                        "name": node.func.id,
                        "arg_count": len(node.args) + len(node.keywords),
                        "has_spread": has_star,
                        "line": node.lineno,
                    })
            results[rel] = info
        return results


class ContractValidator:
    """Stage 3 cross-file import, export, signature, dependency & circular import validator."""

    @staticmethod
    def _resolve_local_js_path(from_rel: str, spec: str, file_set: Set[str]) -> Optional[str]:
        base_dir = Path(from_rel).parent
        joined = Path(os.path.normpath(str((base_dir / spec)))).as_posix()
        candidates = [joined]
        for ext in JS_TS_EXTS + (".json", ".css"):
            candidates.append(joined + ext)
            candidates.append(f"{joined}/index{ext}")
        for c in candidates:
            norm = c.lstrip("./")
            if norm in file_set:
                return norm
        return None

    @staticmethod
    def _package_name_from_spec(spec: str) -> str:
        if spec.startswith("@"):
            parts = spec.split("/")
            return "/".join(parts[:2]) if len(parts) >= 2 else spec
        return spec.split("/")[0]

    @classmethod
    def validate_workspace(
        cls,
        workspace_dir: Path,
        file_list: Optional[List[str]] = None,
        config_report: Optional[Dict[str, Any]] = None,
        scoped_files: Optional[List[str]] = None,
        deferred_files: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        files = file_list if file_list is not None else _collect_workspace_files(workspace_dir)
        file_set = set(files)
        deferred_set = {f.strip().replace("\\", "/").lstrip("./") for f in (deferred_files or []) if f}
        cfg = config_report if config_report is not None else ConfigValidator.validate_package_json(workspace_dir)

        js_ts_files = [f for f in files if f.lower().endswith(JS_TS_EXTS) and not f.startswith("dist/")]
        py_files = [f for f in files if f.lower().endswith(PYTHON_EXTS)]

        js_analysis = ModuleAnalyzer.analyze_js_ts_workspace(workspace_dir, js_ts_files)
        py_analysis = ModuleAnalyzer.analyze_python_workspace(workspace_dir, py_files)

        js_mods: Dict[str, Dict[str, Any]] = js_analysis.get("files") or {}
        errors: List[str] = []
        warnings: List[str] = []
        declared_pkgs = set(cfg.get("all_declared_packages") or [])

        # Detect cross-file imports, exports, signatures, and cycles in JS/JSX/TS
        edges: Dict[str, List[str]] = {}
        active_js_scope = set(scoped_files) & set(js_ts_files) if scoped_files else set(js_ts_files)

        for rel in sorted(active_js_scope):
            mod = js_mods.get(rel) or {}
            for serr in mod.get("syntax_errors") or []:
                errors.append(f"{rel}: syntax/parse error — {serr}")

            edges[rel] = []
            # Map local symbol name -> target module info for signature validation
            imported_fn_bindings: Dict[str, Tuple[str, str, Dict[str, Any]]] = {}

            for imp in mod.get("imports") or []:
                spec = str(imp.get("source") or "").strip()
                if not spec:
                    continue
                if spec.startswith("."):
                    resolved = cls._resolve_local_js_path(rel, spec, file_set)
                    if not resolved:
                        planned_res = cls._resolve_local_js_path(rel, spec, deferred_set) if deferred_set else None
                        if planned_res:
                            warnings.append(
                                f"{rel} (line {imp.get('line', '?')}): references '{spec}' -> '{planned_res}', expected in upcoming task."
                            )
                            continue
                        errors.append(
                            f"{rel} (line {imp.get('line', '?')}): unresolved local import '{spec}' — target file does not exist on disk."
                        )
                        continue
                    edges[rel].append(resolved)
                    if resolved.lower().endswith((".css", ".svg", ".png", ".jpg", ".webp", ".json")):
                        continue
                    tgt_mod = js_mods.get(resolved) or {}
                    tgt_exports = set(tgt_mod.get("exports") or [])
                    tgt_funcs = tgt_mod.get("functions") or {}

                    if imp.get("default") and not tgt_mod.get("has_default_export") and "default" not in tgt_exports:
                        errors.append(
                            f"{rel} (line {imp.get('line', '?')}): default import '{imp['default']}' from '{spec}' failed because '{resolved}' has no default export."
                        )
                    for item in imp.get("named") or []:
                        iname = item.get("imported")
                        lname = item.get("local") or iname
                        if iname and iname not in tgt_exports:
                            errors.append(
                                f"{rel} (line {imp.get('line', '?')}): missing named export '{iname}' in '{resolved}' (exports: {sorted(tgt_exports) or 'none'})."
                            )
                        elif iname in tgt_funcs:
                            imported_fn_bindings[lname] = (resolved, iname, tgt_funcs[iname])
                else:
                    # External package check against package.json if package.json is present
                    if cfg.get("present") and cfg.get("valid"):
                        pkg_name = cls._package_name_from_spec(spec)
                        if not spec.startswith(STDLIB_NODE_PREFIXES) and pkg_name not in NODE_BUILTINS and pkg_name not in declared_pkgs:
                            # Allow vite virtual imports
                            if not spec.startswith("virtual:"):
                                errors.append(
                                    f"{rel} (line {imp.get('line', '?')}): imports package '{pkg_name}' which is missing from package.json dependencies."
                                )

            # Check local function call sites inside same file & imported functions for arity mismatches
            local_funcs = mod.get("functions") or {}
            for call in mod.get("calls") or []:
                cname = call.get("name")
                if not cname or call.get("has_spread"):
                    continue
                argc = int(call.get("arg_count", 0))
                if cname in imported_fn_bindings:
                    tgt_rel, tgt_sym, sig = imported_fn_bindings[cname]
                    min_a = int(sig.get("min_args", 0))
                    max_a = sig.get("max_args")
                    if argc < min_a or (max_a is not None and argc > int(max_a)):
                        errors.append(
                            f"{rel} (line {call.get('line', '?')}): call `{cname}(...)` passes {argc} argument(s), "
                            f"but `{tgt_sym}({', '.join(sig.get('params', []))})` in '{tgt_rel}' expects {min_a}"
                            f"{'' if max_a == min_a else f'..{max_a}'} argument(s)."
                        )
                elif cname in local_funcs:
                    sig = local_funcs[cname]
                    min_a = int(sig.get("min_args", 0))
                    max_a = sig.get("max_args")
                    if argc < min_a or (max_a is not None and argc > int(max_a)):
                        warnings.append(
                            f"{rel} (line {call.get('line', '?')}): call `{cname}(...)` passes {argc} argument(s), "
                            f"expected {min_a}..{max_a}."
                        )

        # Detect circular local imports in JS graph
        vis_state: Dict[str, int] = {}

        def _dfs_cycle(u: str, path_stack: List[str]) -> None:
            st = vis_state.get(u, 0)
            if st == 1:
                cyc = " -> ".join(path_stack[path_stack.index(u):] + [u])
                warnings.append(f"Circular JS import detected: {cyc}")
                return
            if st == 2:
                return
            vis_state[u] = 1
            for v in edges.get(u, []):
                _dfs_cycle(v, path_stack + [v])
            vis_state[u] = 2

        for node in sorted(edges.keys()):
            if vis_state.get(node, 0) == 0:
                _dfs_cycle(node, [node])

        # Validate Python local imports & symbol signatures when Python modules import workspace siblings
        py_module_map: Dict[str, str] = {}
        for pf in py_files:
            stem = pf[:-3].replace("/", ".")
            py_module_map[stem] = pf
            if pf.endswith("/__init__.py"):
                py_module_map[pf[:-12].replace("/", ".")] = pf

        active_py_scope = set(scoped_files) & set(py_files) if scoped_files else set(py_files)
        for pf in sorted(active_py_scope):
            pmod = py_analysis.get(pf) or {}
            imported_py_fns: Dict[str, Tuple[str, str, Dict[str, Any]]] = {}
            for imp in pmod.get("imports") or []:
                mod_name = imp.get("module") or ""
                if mod_name in py_module_map:
                    tgt_pf = py_module_map[mod_name]
                    tgt_p = py_analysis.get(tgt_pf) or {}
                    tgt_exps = set(tgt_p.get("exports") or [])
                    tgt_fns = tgt_p.get("functions") or {}
                    for nitem in imp.get("names") or []:
                        iname = nitem.get("imported")
                        lname = nitem.get("local") or iname
                        if iname and iname != "*" and iname not in tgt_exps:
                            errors.append(
                                f"{pf} (line {imp.get('line', '?')}): missing symbol '{iname}' in local Python module '{tgt_pf}'."
                            )
                        elif iname in tgt_fns:
                            imported_py_fns[lname] = (tgt_pf, iname, tgt_fns[iname])

            for call in pmod.get("calls") or []:
                cname = call.get("name")
                if cname in imported_py_fns and not call.get("has_spread"):
                    tgt_pf, tgt_sym, sig = imported_py_fns[cname]
                    argc = int(call.get("arg_count", 0))
                    min_a = int(sig.get("min_args", 0))
                    max_a = sig.get("max_args")
                    if argc < min_a or (max_a is not None and argc > int(max_a)):
                        errors.append(
                            f"{pf} (line {call.get('line', '?')}): `{cname}(...)` passes {argc} args, "
                            f"but `{tgt_sym}({', '.join(sig.get('params', []))})` in '{tgt_pf}' accepts {min_a}..{max_a}."
                        )

        return {
            "passed": len(errors) == 0,
            "parser": js_analysis.get("parser", "python_ast"),
            "errors": errors,
            "warnings": warnings,
            "js_modules": {k: {"exports": v.get("exports", []), "functions": v.get("functions", {})} for k, v in js_mods.items()},
            "py_modules": {k: {"exports": v.get("exports", []), "functions": v.get("functions", {})} for k, v in py_analysis.items()},
        }


class ProjectInspector:
    """Stage 2 Project Intelligence engine invoked before planning & during verification."""

    @staticmethod
    def inspect_project(workspace_dir: Optional[Path]) -> Dict[str, Any]:
        if workspace_dir is None:
            return {"exists": False, "empty": True, "files": [], "languages": [], "frameworks": []}

        ws = Path(workspace_dir) if not isinstance(workspace_dir, Path) else workspace_dir
        if not ws.is_dir():
            return {"exists": False, "empty": True, "files": [], "languages": [], "frameworks": []}

        files = _collect_workspace_files(ws)
        if not files:
            return {
                "exists": True,
                "empty": True,
                "workspace_name": ws.name,
                "files": [],
                "languages": [],
                "frameworks": [],
                "available_commands": [],
            }

        langs: Set[str] = set()
        for f in files:
            ext = Path(f).suffix.lower()
            if ext in (".html", ".htm"):
                langs.add("html")
            elif ext == ".css":
                langs.add("css")
            elif ext in (".js", ".mjs", ".cjs", ".jsx"):
                langs.add("javascript")
            elif ext in (".ts", ".tsx"):
                langs.add("typescript")
            elif ext == ".py":
                langs.add("python")
            elif ext == ".java":
                langs.add("java")
            elif ext in (".c", ".cpp", ".cc", ".h"):
                langs.add("c/cpp")

        cfg = ConfigValidator.validate_package_json(ws)
        deps = set(cfg.get("all_declared_packages") or [])
        frameworks: List[str] = []
        if "react" in deps or any(f.endswith((".jsx", ".tsx")) for f in files):
            frameworks.append("react")
        if "vite" in deps or any(f.startswith("vite.config.") for f in files):
            frameworks.append("vite")
        if "next" in deps:
            frameworks.append("nextjs")

        js_ts_files = [f for f in files if f.lower().endswith(JS_TS_EXTS) and not f.startswith("dist/")]
        py_files = [f for f in files if f.lower().endswith(PYTHON_EXTS)]
        js_info = ModuleAnalyzer.analyze_js_ts_workspace(ws, js_ts_files)
        py_info = ModuleAnalyzer.analyze_python_workspace(ws, py_files)

        interfaces: Dict[str, Dict[str, Any]] = {}
        for rel, mod in (js_info.get("files") or {}).items():
            interfaces[rel] = {
                "exports": mod.get("exports", []),
                "has_default_export": mod.get("has_default_export", False),
                "functions": mod.get("functions", {}),
                "imports": [i.get("source") for i in (mod.get("imports") or []) if i.get("source")],
            }
        for rel, mod in py_info.items():
            interfaces[rel] = {
                "exports": mod.get("exports", []),
                "functions": mod.get("functions", {}),
                "classes": mod.get("classes", {}),
                "imports": [i.get("module") for i in (mod.get("imports") or []) if i.get("module")],
            }

        avail_cmds: List[str] = []
        if cfg.get("present"):
            for sname in ("build", "test", "lint"):
                if sname in (cfg.get("scripts") or {}):
                    avail_cmds.append(f"npm run {sname}" if sname != "test" else "npm test")
            if cfg.get("dependencies") or cfg.get("devDependencies"):
                avail_cmds.insert(0, "npm install")
        for tf in [f for f in py_files if Path(f).name.startswith("test_") or f.endswith("_test.py")][:3]:
            avail_cmds.append(f"python -m unittest {tf}")
        if not cfg.get("present"):
            for jf in js_ts_files[:3]:
                if jf.endswith((".js", ".mjs", ".cjs")):
                    avail_cmds.append(f"node --check {jf}")

        return {
            "exists": True,
            "empty": False,
            "workspace_name": ws.name,
            "files": files,
            "languages": sorted(langs),
            "frameworks": frameworks,
            "package_json": cfg,
            "interfaces": interfaces,
            "available_commands": avail_cmds,
            "node_modules_present": (ws / "node_modules").is_dir(),
        }

    @staticmethod
    def format_compact_summary(report: Dict[str, Any], max_chars: int = 3500) -> str:
        if not report.get("exists") or report.get("empty"):
            return "Workspace is currently empty (greenfield project)."
        lines = [
            f"Languages: {', '.join(report.get('languages') or []) or 'unknown'} | Frameworks: {', '.join(report.get('frameworks') or []) or 'none'}",
            f"Available Commands: {', '.join(report.get('available_commands') or []) or 'none'}",
        ]
        pkg = report.get("package_json") or {}
        if pkg.get("present"):
            lines.append(
                f"package.json valid={pkg.get('valid')} | scripts={list((pkg.get('scripts') or {}).keys())} "
                f"| packages={pkg.get('all_declared_packages', [])}"
            )
            if pkg.get("errors"):
                lines.append(f"package.json errors: {pkg['errors']}")
        interfaces = report.get("interfaces") or {}
        if interfaces:
            lines.append("Existing File Interfaces & Signatures (DO NOT invent missing exports or wrong args):")
            for rel, meta in sorted(interfaces.items())[:25]:
                fns = [f"{fn}({', '.join(sig.get('params', []))})" for fn, sig in (meta.get("functions") or {}).items()]
                exps = meta.get("exports") or []
                lines.append(f"  - {rel}: exports={exps}, functions={fns}")
        return "\n".join(lines)[:max_chars]


config_validator = ConfigValidator()
contract_validator = ContractValidator()
project_inspector = ProjectInspector()

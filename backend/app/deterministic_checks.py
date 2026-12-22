"""Deterministic checks (no LLM) executed on every full_code review (Tasks 8 & 9).

Checks cover:
- Tracked node_modules in git (high, git-hygiene)
- Dependency declared in package.json but missing in node_modules (critical, runtime)
- node --check on all JS files
- ejs.compile (or balanced tag + JS scriptlet check) on all EJS templates
- Startup smoke test with short timeout (local checkout only)
- Secret scan in git history (critical, security — NEVER writes secret value to report or logs)
- package.json "main" pointing to a missing file
- Unused dependencies in package.json
- npm start needing devDependencies
- Missing .env.example when dotenv / process.env is used
- express.static mounted after routes
- PORT without fallback
- No global error-handling middleware
- Duplicate images by sha256 (or git blob sha fallback)
- Empty templates
- Runtime data files tracked in git (data/*.json)
"""

import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
from typing import Any

from app.agents.base import extract_source_lines_from_patch
from app.state import ReviewState

logger = logging.getLogger(__name__)

_SKIP_DIRS = frozenset({"node_modules", ".git", "dist", "build", "venv", ".venv", "__pycache__"})
_JS_SUFFIXES = (".js", ".mjs", ".cjs")
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")

_REQUIRE_RE = re.compile(r"""\brequire\s*\(\s*['"]([^'"]+)['"]\s*\)""")
_IMPORT_RE = re.compile(r"""\b(?:import|export)\s+(?:[^'"]*?\s+from\s+)?['"]([^'"]+)['"]""")
_PORT_ASSIGN_RE = re.compile(r"""\b(?:const|let|var)\s+PORT\s*=\s*process\.env\.PORT\s*(?:;|$)""", re.M)
_ERROR_MW_RE = re.compile(r"""(?:app|router)\.use\s*\(\s*(?:async\s*)?\(\s*[A-Za-z_$]\w*\s*,\s*[A-Za-z_$]\w*\s*,\s*[A-Za-z_$]\w*\s*,\s*[A-Za-z_$]\w*\s*\)\s*=>|(?:app|router)\.use\s*\(\s*function\s*\w*\s*\(\s*[A-Za-z_$]\w*\s*,\s*[A-Za-z_$]\w*\s*,\s*[A-Za-z_$]\w*\s*,\s*[A-Za-z_$]\w*\s*\)""")
_STATIC_USE_RE = re.compile(r"""app\.use\s*\([^)]*express\.static\s*\(""", re.I)
_ROUTE_USE_RE = re.compile(r"""app\.(?:use|get|post|put|patch|delete)\s*\(\s*(?:['"][^'"]+['"]\s*,\s*)?[A-Za-z_$][\w$]*Router\b""", re.I)
_SECRET_LINE_RE = re.compile(
    r"""(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token|private[_-]?key|auth[_-]?token)\b\s*[:=]\s*['"]?([^\s'",;){}\]]{3,})['"]?"""
)
_ENV_SAFE_VAL_RE = re.compile(r"^(?:process\.env|os\.getenv|os\.environ|\$|your_|<|changeme|example|none|null|undefined|''|\"\"|true|false)", re.I)
_NODE_BUILTINS = frozenset({
    "fs", "path", "http", "https", "url", "util", "os", "crypto", "stream",
    "events", "buffer", "querystring", "zlib", "net", "tls", "child_process",
    "assert", "readline", "timers", "dns", "cluster", "module", "worker_threads",
})


def _make_finding(
    *,
    file: str,
    line: int,
    severity: str,
    category: str,
    title: str,
    message: str,
    evidence: str = "",
    impact: str = "",
    recommendation: str = "",
    code_fix: str = "",
) -> dict[str, Any]:
    ln = max(1, int(line or 1))
    return {
        "agent": "deterministic",
        "file": file.replace("\\", "/"),
        "line": ln,
        "lines": [ln],
        "severity": severity,
        "category": category,
        "title": title,
        "description": message,
        "message": message,
        "evidence": evidence,
        "impact": impact,
        "recommendation": recommendation,
        "suggestion": recommendation or message,
        "code_fix": code_fix,
        "line_unverified": False,
        "fix_needs_review": False,
        "merged_agents": ["deterministic"],
    }


def _reconstruct_file_texts(diff_files: list[dict]) -> dict[str, str]:
    texts: dict[str, str] = {}
    for item in diff_files:
        fname = (item.get("filename") or "").replace("\\", "/")
        patch = item.get("patch") or ""
        if not fname or not patch:
            continue
        lmap = extract_source_lines_from_patch(patch)
        if not lmap:
            continue
        max_ln = max(lmap.keys())
        texts[fname] = "\n".join(lmap.get(i, "") for i in range(1, max_ln + 1))
    return texts


def _extract_pkg_name(specifier: str) -> str:
    spec = specifier.strip()
    if spec.startswith("node:"):
        spec = spec[5:]
    if spec.startswith("@"):
        parts = spec.split("/")
        return "/".join(parts[:2]) if len(parts) >= 2 else spec
    return spec.split("/")[0]


def _check_node_syntax(filename: str, source: str) -> dict[str, Any] | None:
    node_bin = shutil.which("node")
    if not node_bin:
        return None
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tmp:
            tmp.write(source)
            tmp_path = tmp.name
        proc = subprocess.run(
            [node_bin, "--check", tmp_path],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            return None
        stderr = (proc.stderr or proc.stdout or "JavaScript syntax error").strip()
        line_match = re.search(r":(\d+)\b", stderr)
        line_no = int(line_match.group(1)) if line_match else 1
        first_err = next(
            (ln.strip() for ln in stderr.splitlines() if "Error" in ln or ln.strip()),
            "JavaScript syntax error",
        )
        return _make_finding(
            file=filename,
            line=line_no,
            severity="high",
            category="runtime",
            title=f"JavaScript syntax error in {filename}",
            message=f"Syntax check (`node --check`) failed: {first_err}",
            evidence=first_err[:240],
            impact="Application will fail to load or crash at startup when this module is required.",
            recommendation="Fix the JavaScript syntax error and re-run `node --check`.",
        )
    except Exception as exc:
        logger.debug("node --check failed for %s: %s", filename, type(exc).__name__)
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _check_ejs_template(filename: str, source: str, local_root: Path | None = None) -> dict[str, Any] | None:
    if not source.strip():
        return None  # handled by empty template check

    opens = source.count("<%")
    closes = source.count("%>")
    if opens != closes:
        return _make_finding(
            file=filename,
            line=1,
            severity="high",
            category="bug",
            title=f"Unbalanced EJS tags in {filename}",
            message=f"Template has unbalanced EJS delimiters (<%: {opens}, %>: {closes}).",
            evidence=f"Found {opens} opening `<%` and {closes} closing `%>` tags.",
            impact="Rendering this view throws an EJS compile error (HTTP 500).",
            recommendation="Balance all `<%` and `%>` delimiters in the template.",
        )

    node_bin = shutil.which("node")
    if not node_bin:
        return None

    # Use real ejs.compile if ejs is available locally, otherwise compile scriptlet JS via node --check
    ejs_available = False
    if local_root is not None and (local_root / "node_modules" / "ejs").exists():
        ejs_available = True

    if ejs_available:
        try:
            script = (
                "const fs=require('fs');"
                "const ejs=require(process.argv[1]);"
                "const src=fs.readFileSync(process.argv[2],'utf8');"
                "ejs.compile(src,{filename:process.argv[2]});"
            )
            with tempfile.NamedTemporaryFile("w", suffix=".ejs", encoding="utf-8", delete=False) as tmp:
                tmp.write(source)
                tmp_path = tmp.name
            try:
                proc = subprocess.run(
                    [node_bin, "-e", script, str(local_root / "node_modules" / "ejs"), tmp_path],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "EJS compile error").strip().splitlines()
                detail = err[-1] if err else "EJS compile error"
                return _make_finding(
                    file=filename,
                    line=1,
                    severity="high",
                    category="runtime",
                    title=f"EJS compile failure in {filename}",
                    message=f"`ejs.compile` failed: {detail[:220]}",
                    evidence=detail[:240],
                    impact="Template fails to compile at runtime and returns HTTP 500.",
                    recommendation="Fix the EJS syntax error and verify with `ejs.compile`.",
                )
            return None
        except Exception:
            pass

    # Fallback: extract JS scriptlets and check with node --check
    chunks: list[str] = []
    for m in re.finditer(r"<%([-_=]?)(.*?)%>", source, re.DOTALL):
        mode, body = m.group(1), m.group(2).strip()
        if not body or m.group(0).startswith("<%#"):
            continue
        if mode in ("=", "-"):
            chunks.append(f"__ejs_out({body});")
        else:
            chunks.append(body)
    if not chunks:
        return None
    js_test = "async function __ejs_tpl() {\n" + "\n".join(chunks) + "\n}\n"
    err_finding = _check_node_syntax(filename, js_test)
    if err_finding is not None:
        err_finding["title"] = f"EJS scriptlet syntax error in {filename}"
        err_finding["message"] = err_finding["message"].replace("node --check", "EJS scriptlet check")
    return err_finding


def scan_git_history_secrets_local(local_root: Path, max_commits: int = 50) -> list[dict[str, Any]]:
    """Scan local git history diffs for committed secrets. NEVER records or logs the secret value."""
    git_dir = local_root / ".git"
    if not git_dir.exists() or not shutil.which("git"):
        return []
    hits: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    try:
        proc = subprocess.run(
            ["git", "-C", str(local_root), "log", "-p", f"-n{max_commits}", "--no-color"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=10,
            check=False,
        )
        cur_commit = ""
        cur_file = ""
        for line in proc.stdout.splitlines():
            if line.startswith("commit "):
                cur_commit = line.split()[1][:7]
            elif line.startswith("+++ b/"):
                cur_file = line[6:].strip()
            elif line.startswith("+") and not line.startswith("+++"):
                if any(part in _SKIP_DIRS for part in PurePosixPath(cur_file).parts[:-1]):
                    continue
                content = line[1:]
                for m in _SECRET_LINE_RE.finditer(content):
                    key_name = m.group(1)
                    val = m.group(2)
                    if _ENV_SAFE_VAL_RE.match(val):
                        continue
                    if "." in val and val.lower().startswith(("process.env", "req.", "config.", "env.", "os.")):
                        continue
                    dedup_key = (cur_file, key_name.lower(), cur_commit)
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    hits.append(
                        {"file": cur_file, "commit": cur_commit, "key_name": key_name, "line": 1}
                    )
    except Exception as exc:
        logger.debug("Local git history secret scan failed: %s", type(exc).__name__)
    return hits


def _startup_smoke_test(local_root: Path, entry_file: str) -> dict[str, Any] | None:
    """Run entry file briefly with a short timeout to catch immediate startup crashes (e.g. missing dotenv)."""
    node_bin = shutil.which("node")
    if not node_bin:
        return None
    entry_path = local_root / entry_file
    if not entry_path.is_file():
        return None
    try:
        env = dict(os.environ)
        env["PORT"] = "0"
        proc = subprocess.Popen(
            [node_bin, str(entry_path)],
            cwd=str(local_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            _out, err = proc.communicate(timeout=2.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=2)
            return None  # Server stayed up — smoke test passed
        if proc.returncode and proc.returncode != 0:
            err_text = (err or "").strip()
            mod_match = re.search(r"Cannot find module '([^']+)'", err_text)
            if mod_match:
                mod = mod_match.group(1)
                return _make_finding(
                    file=entry_file,
                    line=1,
                    severity="critical",
                    category="runtime",
                    title=f"Startup crash: Cannot find module '{mod}'",
                    message=f"Startup smoke test crashed with `Cannot find module '{mod}'`.",
                    evidence=f"`node {entry_file}` exited {proc.returncode}: Cannot find module '{mod}'",
                    impact="Application crashes immediately on startup and cannot serve requests.",
                    recommendation=f"Run `npm install` (or add `{mod}` to dependencies) and avoid committing partial `node_modules`.",
                )
            first_line = next((ln.strip() for ln in err_text.splitlines() if ln.strip()), "non-zero exit")
            return _make_finding(
                file=entry_file,
                line=1,
                severity="critical",
                category="runtime",
                title=f"Startup smoke test failed for {entry_file}",
                message=f"Startup smoke test exited with code {proc.returncode}: {first_line[:200]}",
                evidence=first_line[:240],
                impact="Application fails to boot cleanly.",
                recommendation="Resolve the startup error shown by running the entry file directly.",
            )
    except Exception as exc:
        logger.debug("Startup smoke test skipped: %s", type(exc).__name__)
    return None


def _compute_local_duplicate_images(local_root: Path) -> dict[str, list[str]]:
    by_hash: dict[str, list[str]] = {}
    for root, dirs, files in os.walk(local_root):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fname in files:
            if not fname.lower().endswith(_IMAGE_SUFFIXES):
                continue
            fpath = Path(root) / fname
            try:
                digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
                rel = fpath.relative_to(local_root).as_posix()
                by_hash.setdefault(digest, []).append(rel)
            except OSError:
                continue
    return by_hash


def run_deterministic_checks(
    diff_files: list[dict],
    repo_meta: dict | None = None,
    *,
    local_repo_path: str | None = None,
) -> list[dict[str, Any]]:
    """Run all deterministic static/runtime/git-hygiene checks (no LLM)."""
    meta = dict(repo_meta or {})
    findings: list[dict[str, Any]] = []
    file_texts = _reconstruct_file_texts(diff_files)

    local_root: Path | None = None
    if local_repo_path and Path(local_repo_path).is_dir():
        local_root = Path(local_repo_path)

    all_paths: set[str] = {p.replace("\\", "/") for p in (meta.get("all_paths") or [])}
    all_paths.update(file_texts.keys())
    if local_root is not None:
        for root, dirs, files in os.walk(local_root):
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
            for fn in files:
                fpath = Path(root) / fn
                rel = fpath.relative_to(local_root).as_posix()
                all_paths.add(rel)
                if rel not in file_texts and fn.lower().endswith(
                    (".js", ".mjs", ".cjs", ".ejs", ".html", ".json", ".sql", ".env.example")
                ):
                    try:
                        file_texts[rel] = fpath.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        pass

    lower_paths = {p.lower(): p for p in all_paths}

    # --- 1. Task 8: Tracked node_modules in git ---
    tracked_nm_count = int(meta.get("tracked_node_modules_count") or 0)
    tracked_nm_deps = set(meta.get("tracked_node_modules_deps") or [])
    if local_root is not None and tracked_nm_count == 0 and (local_root / ".git").exists() and shutil.which("git"):
        try:
            proc = subprocess.run(
                ["git", "-C", str(local_root), "ls-files", "node_modules"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            nm_files = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            tracked_nm_count = len(nm_files)
            for nf in nm_files:
                parts = PurePosixPath(nf.replace("\\", "/")).parts
                if len(parts) >= 2 and parts[0] == "node_modules":
                    pkg = parts[1]
                    if pkg.startswith("@") and len(parts) >= 3:
                        tracked_nm_deps.add(f"{pkg}/{parts[2]}")
                    elif not pkg.startswith("."):
                        tracked_nm_deps.add(pkg)
        except Exception:
            pass

    if tracked_nm_count > 0:
        findings.append(
            _make_finding(
                file="node_modules",
                line=1,
                severity="high",
                category="git-hygiene",
                title="node_modules directory is tracked in git",
                message=f"`node_modules/` is tracked in git ({tracked_nm_count} files). Remove it from version control and ignore it.",
                evidence=f"{tracked_nm_count} files tracked under `node_modules/`.",
                impact="Bloats repository history, slows clones/reviews, and can ship stale or incomplete platform-specific packages.",
                recommendation="Run `git rm -r --cached node_modules` and ensure `node_modules/` is listed in `.gitignore`.",
            )
        )

    # --- 2. package.json checks ---
    pkg_text = file_texts.get("package.json") or (
        (local_root / "package.json").read_text(encoding="utf-8", errors="ignore")
        if local_root and (local_root / "package.json").is_file()
        else ""
    )
    pkg_data: dict[str, Any] = {}
    if pkg_text:
        try:
            pkg_data = json.loads(pkg_text)
        except json.JSONDecodeError:
            pkg_data = {}

    declared_deps = dict(pkg_data.get("dependencies") or {})
    declared_dev_deps = dict(pkg_data.get("devDependencies") or {})
    scripts = dict(pkg_data.get("scripts") or {})
    main_field = str(pkg_data.get("main") or "").strip()

    # 2a. Missing declared dependency in node_modules => critical runtime
    missing_deps: list[str] = []
    if local_root is not None and (local_root / "node_modules").is_dir():
        for dep in sorted(declared_deps):
            if not (local_root / "node_modules" / dep).exists():
                missing_deps.append(dep)
    elif tracked_nm_count > 0 and tracked_nm_deps:
        for dep in sorted(declared_deps):
            if dep not in tracked_nm_deps:
                missing_deps.append(dep)
    elif tracked_nm_count > 0 and "dotenv" in declared_deps and "dotenv" not in tracked_nm_deps:
        missing_deps.append("dotenv")

    for dep in missing_deps:
        findings.append(
            _make_finding(
                file="package.json",
                line=1,
                severity="critical",
                category="runtime",
                title=f"Missing module on startup: '{dep}'",
                message=f"Dependency `{dep}` is declared in `package.json` but missing in `node_modules` (causes `Cannot find module '{dep}'` crash on startup).",
                evidence=f"`package.json` declares `\"{dep}\"`, which is absent from `node_modules/`.",
                impact="Application crashes immediately on startup before serving any request.",
                recommendation=f"Run `npm install` (or remove stale tracked `node_modules/` with `git rm -r --cached node_modules`).",
            )
        )

    # 2b. package.json "main" pointing to missing file
    if main_field:
        main_norm = main_field.lstrip("./").replace("\\", "/")
        main_exists = main_norm.lower() in lower_paths or (
            local_root is not None and (local_root / main_norm).is_file()
        )
        if not main_exists:
            findings.append(
                _make_finding(
                    file="package.json",
                    line=1,
                    severity="low",
                    category="configuration",
                    title=f"package.json main '{main_field}' points to a missing file",
                    message=f"`package.json` \"main\" field points to missing file `{main_field}`.",
                    evidence=f"\"main\": \"{main_field}\" does not exist in repository.",
                    impact="Module entry-point resolution fails for tools or consumers importing this package.",
                    recommendation="Update \"main\" in `package.json` to the actual entry file (e.g. `app.js`).",
                )
            )

    # 2c. Unused dependencies in package.json
    used_pkgs: set[str] = set()
    all_code_concat = "\n".join(
        text for p, text in file_texts.items() if p.lower().endswith(_JS_SUFFIXES + (".ejs",))
    )
    for m in _REQUIRE_RE.finditer(all_code_concat):
        spec = m.group(1)
        if not spec.startswith("."):
            used_pkgs.add(_extract_pkg_name(spec))
    for m in _IMPORT_RE.finditer(all_code_concat):
        spec = m.group(1)
        if not spec.startswith("."):
            used_pkgs.add(_extract_pkg_name(spec))
    scripts_blob = " ".join(str(v) for v in scripts.values())
    if pkg_data and declared_deps and all_code_concat:
        for dep in sorted(declared_deps):
            if dep in _NODE_BUILTINS or dep in used_pkgs or dep in scripts_blob:
                continue
            # Express implicitly loads ejs when app.set('view engine', 'ejs')
            if dep == "ejs" and "view engine" in all_code_concat and "'ejs'" in all_code_concat.replace('"', "'"):
                continue
            findings.append(
                _make_finding(
                    file="package.json",
                    line=1,
                    severity="low",
                    category="code-quality",
                    title=f"Unused dependency: {dep}",
                    message=f"Dependency `{dep}` is declared in `package.json` but never imported or referenced in scripts.",
                    evidence=f"`\"{dep}\"` not found in require()/import statements or npm scripts.",
                    impact="Increases install size, lockfile churn, and unnecessary vulnerability surface.",
                    recommendation=f"Remove unused dependency with `npm uninstall {dep}`.",
                )
            )

    # 2d. npm start needing devDependencies
    start_cmd = str(scripts.get("start") or "")
    if start_cmd:
        needed_dev: list[str] = []
        for dev_pkg in sorted(declared_dev_deps):
            # Match bare binary usage in start script (e.g. concurrently, nodemon)
            if re.search(rf"\b{re.escape(dev_pkg)}\b", start_cmd):
                needed_dev.append(dev_pkg)
            elif "npm run " in start_cmd:
                for ref_name in re.findall(r"npm\s+run\s+([A-Za-z0-9:_-]+)", start_cmd):
                    ref_cmd = str(scripts.get(ref_name) or "")
                    if re.search(rf"\b{re.escape(dev_pkg)}\b", ref_cmd):
                        needed_dev.append(dev_pkg)
        needed_dev = sorted(set(needed_dev))
        if needed_dev:
            findings.append(
                _make_finding(
                    file="package.json",
                    line=1,
                    severity="medium",
                    category="configuration",
                    title="npm start depends on devDependencies",
                    message=f"`npm start` invokes devDependency tool(s): {', '.join(needed_dev)}. Production installs (`npm ci --omit=dev`) will fail.",
                    evidence=f"`\"start\": \"{start_cmd}\"` requires devDependencies: {', '.join(needed_dev)}.",
                    impact="Fails to start in production environments where devDependencies are omitted.",
                    recommendation="Use `node app.js` for `start` and move dev watchers (`nodemon`, `concurrently`) to a `dev` script.",
                )
            )

    # --- 3. Missing .env.example ---
    uses_env = "dotenv" in declared_deps or "process.env." in all_code_concat
    has_env_example = any(
        PurePosixPath(p).name.lower() in (".env.example", ".env.sample", ".env.template")
        for p in all_paths
    )
    if uses_env and not has_env_example:
        findings.append(
            _make_finding(
                file=".env.example",
                line=1,
                severity="low",
                category="configuration",
                title="Missing .env.example template",
                message="Repository uses environment variables (`process.env` / `dotenv`) but has no `.env.example` file.",
                evidence="Found `dotenv` or `process.env.*` references without `.env.example`.",
                impact="New contributors and deployments cannot easily tell which environment variables are required.",
                recommendation="Add a `.env.example` listing required variable names with placeholder values (no real secrets).",
            )
        )

    # --- 4. Secret scan in git history (NEVER write secret value!) ---
    history_hits = list(meta.get("git_history_secret_hits") or [])
    if local_root is not None and not history_hits:
        history_hits = scan_git_history_secrets_local(local_root)
    for hit in history_hits:
        key_name = str(hit.get("key_name") or "secret")
        commit_sha = str(hit.get("commit") or "history")
        hit_file = str(hit.get("file") or "git-history")
        findings.append(
            _make_finding(
                file=hit_file,
                line=int(hit.get("line") or 1),
                severity="critical",
                category="security",
                title=f"Hardcoded {key_name} found in git history",
                message=f"Secret scan detected a committed `{key_name}` assignment in git history (commit `{commit_sha}`). Value redacted.",
                evidence=f"Commit `{commit_sha}` modified `{hit_file}` with a literal `{key_name}` assignment (value intentionally redacted).",
                impact="Anyone with repository access can extract the leaked credential from git history.",
                recommendation=f"Rotate the exposed `{key_name}` immediately, load it from environment variables, and scrub it from git history (`git filter-repo` or BFG).",
            )
        )

    # --- 5. JS syntax check (`node --check`), Express middleware order, PORT fallback, global error handler ---
    is_express_app = "express" in declared_deps or "express()" in all_code_concat
    has_global_error_handler = False
    entry_candidates = [p for p in ("app.js", "server.js", "index.js", main_field.lstrip("./")) if p and p in file_texts]

    for fname, source in sorted(file_texts.items()):
        low = fname.lower()
        if low.endswith(_JS_SUFFIXES):
            syn_err = _check_node_syntax(fname, source)
            if syn_err:
                findings.append(syn_err)
            if _ERROR_MW_RE.search(source):
                has_global_error_handler = True

            # PORT without fallback
            port_m = _PORT_ASSIGN_RE.search(source)
            if port_m:
                line_no = source.count("\n", 0, port_m.start()) + 1
                findings.append(
                    _make_finding(
                        file=fname,
                        line=line_no,
                        severity="medium",
                        category="configuration",
                        title="PORT has no default fallback",
                        message="`process.env.PORT` is used without a fallback value; server binds to a random port or crashes when `PORT` is unset.",
                        evidence=f"`{fname}:{line_no}`: `const PORT = process.env.PORT;`",
                        impact="Unpredictable listen port or startup misconfiguration when `.env` is missing.",
                        recommendation="Provide a fallback port: `const PORT = process.env.PORT || 3000;`",
                        code_fix="- const PORT = process.env.PORT;\n+ const PORT = process.env.PORT || 3000;",
                    )
                )

            # express.static mounted after routes
            static_m = _STATIC_USE_RE.search(source)
            route_matches = list(_ROUTE_USE_RE.finditer(source))
            if static_m and route_matches and static_m.start() > route_matches[0].start():
                s_line = source.count("\n", 0, static_m.start()) + 1
                r_line = source.count("\n", 0, route_matches[0].start()) + 1
                findings.append(
                    _make_finding(
                        file=fname,
                        line=s_line,
                        severity="low",
                        category="configuration",
                        title="express.static mounted after routes",
                        message=f"`express.static(...)` at line {s_line} is mounted after route handler(s) starting at line {r_line}.",
                        evidence=f"Route mounted at line {r_line} before `express.static` at line {s_line}.",
                        impact="Static asset requests pass through route handlers unnecessarily and can be intercepted or shadowed by dynamic routes.",
                        recommendation="Mount `app.use(express.static(...))` before routers.",
                    )
                )

        elif low.endswith(".ejs"):
            tpl_err = _check_ejs_template(fname, source, local_root=local_root)
            if tpl_err:
                findings.append(tpl_err)

    if is_express_app and not has_global_error_handler:
        target = entry_candidates[0] if entry_candidates else next(
            (p for p in file_texts if p.lower().endswith(_JS_SUFFIXES)),
            "app.js",
        )
        findings.append(
            _make_finding(
                file=target,
                line=1,
                severity="medium",
                category="error-handling",
                title="Missing global error-handling middleware",
                message="Express application has no global 4-argument error-handling middleware `(err, req, res, next)`.",
                evidence="No `app.use((err, req, res, next) => ...)` found across JS files.",
                impact="Unhandled route/controller errors can leak stack traces or leave requests hanging without a structured error response.",
                recommendation="Register `app.use((err, req, res, next) => { console.error(err); res.status(500).send('Internal Server Error'); });` after all routes.",
            )
        )

    # --- 6. Startup smoke test (local checkout only) ---
    if local_root is not None:
        smoke_entry = next(
            (c for c in ("app.js", "server.js", main_field.lstrip("./")) if c and (local_root / c).is_file()),
            None,
        )
        if smoke_entry:
            smoke_finding = _startup_smoke_test(local_root, smoke_entry)
            if smoke_finding:
                # Avoid duplicate critical finding if missing dep check already flagged the exact same module
                if not any(f["category"] == "runtime" and "Cannot find module" in f["message"] and f["severity"] == "critical" for f in findings):
                    findings.append(smoke_finding)

    # --- 7. Duplicate images by sha256 (or git blob sha) ---
    img_groups: dict[str, list[str]] = dict(meta.get("image_blob_shas") or {})
    if local_root is not None and not img_groups:
        img_groups = _compute_local_duplicate_images(local_root)
    for digest, paths in sorted(img_groups.items()):
        uniq = sorted(set(paths))
        if len(uniq) > 1:
            findings.append(
                _make_finding(
                    file=uniq[0],
                    line=1,
                    severity="low",
                    category="code-quality",
                    title=f"Duplicate image assets ({len(uniq)} identical files)",
                    message=f"Identical image content detected across {len(uniq)} files: {', '.join(uniq[:6])}.",
                    evidence=f"SHA-256/blob hash `{digest[:12]}` matches {', '.join(uniq[:6])}.",
                    impact="Increases repository size and wastes static asset storage.",
                    recommendation="Remove duplicate image copies and reference a single canonical asset file.",
                )
            )

    # --- 8. Empty templates ---
    empty_templates: set[str] = set(meta.get("empty_templates") or [])
    for fname, source in file_texts.items():
        if fname.lower().endswith((".ejs", ".html", ".htm")) and not source.strip():
            empty_templates.add(fname)
    if local_root is not None:
        for rel in all_paths:
            if rel.lower().endswith((".ejs", ".html", ".htm")):
                fpath = local_root / rel
                if fpath.is_file() and fpath.stat().st_size == 0:
                    empty_templates.add(rel)
    for tpl in sorted(empty_templates):
        findings.append(
            _make_finding(
                file=tpl,
                line=1,
                severity="low",
                category="code-quality",
                title=f"Empty template file: {tpl}",
                message=f"Template `{tpl}` is empty (0 bytes or whitespace only).",
                evidence=f"`{tpl}` contains no markup.",
                impact="Dead template file or incomplete feature page.",
                recommendation="Either implement the template markup or remove the unused file.",
            )
        )

    # --- 9. Runtime data files tracked in git ---
    tracked_data = sorted(
        {
            p
            for p in (meta.get("tracked_data_files") or [])
            if p.lower().endswith(".json")
        }
        | {
            p
            for p in all_paths
            if p.lower().endswith(".json") and "data" in [seg.lower() for seg in PurePosixPath(p).parts[:-1]]
        }
    )
    for data_file in tracked_data:
        findings.append(
            _make_finding(
                file=data_file,
                line=1,
                severity="low",
                category="git-hygiene",
                title=f"Runtime data file tracked in git: {data_file}",
                message=f"Runtime data file `{data_file}` is tracked in version control.",
                evidence=f"`{data_file}` resides under `data/` and is committed to the repository.",
                impact="User/runtime mutations dirty the working tree, cause merge conflicts, and can leak runtime data.",
                recommendation=f"Remove from git (`git rm --cached {data_file}`), ignore `data/*.json`, and seed via a fixture or database.",
            )
        )

    return findings


def deterministic_checks_node(state: ReviewState) -> dict:
    """LangGraph node: run deterministic checks on every full_code review (no LLM)."""
    if state.get("mode") != "full_code":
        return {}
    found = run_deterministic_checks(
        state.get("diff_files") or [],
        state.get("repo_meta") or {},
        local_repo_path=state.get("local_repo_path"),
    )
    logger.info("Deterministic checks finished: %d finding(s)", len(found))
    if not found:
        return {}
    return {"findings": found}

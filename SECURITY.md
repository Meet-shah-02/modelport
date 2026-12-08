# Security boundary

ModelPort is an unauthenticated, local-only prototype for synthetic inputs. It
does not handle real customer data, expose administration tools, accept model
uploads, run generated code or call external services while scoring. Do not
expose it publicly. Use a trusted OS account and MCP host. Host/origin checks
and tool annotations do not replace authentication, authorization, TLS, process
isolation or production controls.

## Security Report

### Premature streaming-response cancellation
- **Issue**: Incorrect connection lifecycle/resource shutdown (CWE-404).
- **Location**: `modelport/api.py`, buffered request receive wrapper.
- **Severity**: Medium.
- **Status**: Remediated.
- **Action**: Request-body EOF no longer creates a fake `http.disconnect`.
  Subsequent receive calls are delegated to the actual server. A deterministic
  ASGI test and real HTTP checks verify full HTML/JavaScript/CSS bodies against
  Content-Length and release bytes. Guided by: api-web-services.
- **Residual risk**: Prior unit-only evidence did not cover actual file streaming
  and is superseded by the current real-network regression report.

### Executable model deserialization
- **Issue**: Unsafe deserialization (CWE-502).
- **Location**: `modelport/engine.py`, release loader.
- **Severity**: High.
- **Status**: Prevented.
- **Action**: Uses bounded JSON and strict parameter schemas rather than pickle,
  joblib loading or arbitrary estimator imports. Rejects duplicate keys,
  non-finite parameters, wrong feature ordering and invalid scales. Guided by:
  xml-and-serialization, file-handling-and-uploads.
- **Residual risk**: The trusted Python dependencies still execute as normal
  installed code; JSON safety is not a dependency sandbox.

### Artifact substitution and path selection
- **Issue**: Untrusted artifact loading/path traversal (CWE-22, CWE-494).
- **Location**: `modelport/engine.py`, `modelport/train.py`.
- **Severity**: Medium.
- **Status**: Mitigated.
- **Action**: Only fixed v1/v2 slots are available. The loader checks regular
  local paths, size, schema, version and SHA-256 against the fixed manifest;
  symlink escapes fail. Training refuses different bytes in an existing release.
  No user-supplied path or URL is accepted. Guided by: file-handling-and-uploads,
  supply-chain-security.
- **Residual risk**: A manifest is not signed publisher identity. An attacker
  with write access to both artifact and manifest can replace both; protect the
  local directory and independently review release hashes.

### Invalid input and resource exhaustion
- **Issue**: Improper validation/unbounded resource consumption (CWE-20, CWE-400).
- **Location**: `modelport/schemas.py`, `modelport/api.py`.
- **Severity**: Medium.
- **Status**: Mitigated.
- **Action**: Strict finite typed fields, 1–64-record batches, bounded ranges,
  32-KiB actual HTTP bodies, a process-local request budget and launcher
  concurrency/keepalive limits. Error bodies omit submitted values. Guided by:
  api-web-services, input-validation-injection.
- **Residual risk**: Not a distributed rate limiter. The MCP SDK parses stdio
  framing before bounded tool validation; the HTTP body cap does not govern
  stdio. Run only with a trusted local host, not an untrusted remote bridge.

### Cross-origin access and accidental exposure
- **Issue**: Untrusted origins/DNS rebinding and absent authentication (CWE-346).
- **Location**: `modelport/api.py`, `modelport/__main__.py`, MCP transport.
- **Severity**: Medium.
- **Status**: Mitigated.
- **Action**: Normal launcher binds only 127.0.0.1. HTTP accepts loopback Host
  values, exact same-host Origin when present, and rejects cross-site fetch
  metadata; MCP uses direct local stdio. No permissive CORS. Guided by:
  api-web-services, client-side-web-security, mcp-security.
- **Residual risk**: Any sufficiently privileged local process can call the
  synthetic demo; this is not an authenticated service. Bypassing the launcher
  or adding a public proxy invalidates the intended deployment boundary.

### Browser code injection
- **Issue**: DOM cross-site scripting (CWE-79).
- **Location**: `modelport/static/`, HTTP response security headers.
- **Severity**: Informational.
- **Status**: Prevented.
- **Action**: Fixed same-origin requests, `textContent` rendering, no external
  scripts/fonts, restrictive CSP, nosniff and frame protection. Guided by:
  client-side-web-security.
- **Residual risk**: No public hosting or cross-browser security certification
  is claimed. Future UI changes must preserve these boundaries.

### Secrets and sensitive logs
- **Issue**: Sensitive information disclosure (CWE-532).
- **Location**: Audit output and release contents.
- **Severity**: Informational.
- **Status**: Prevented.
- **Action**: No API keys, real records or candidate profile data. MCP tool
  audit output contains only tool/outcome metadata; HTTP access logging is off.
  Virtual environments, caches, .env files and logs are excluded from release.
  Guided by: logging, mcp-security.
- **Residual risk**: Future use with real records requires a separate privacy
  design, retention policy and operational logging review.

### Dependency integrity
- **Issue**: Third-party supply-chain risk (CWE-1104).
- **Location**: `requirements.in`, `requirements.lock`.
- **Severity**: Informational.
- **Status**: Mitigated.
- **Action**: Official package documentation and PyPI identities checked; exact
  direct/transitive versions pinned, isolated virtual environment and binary
  wheels used. `pip check` passes. Guided by: supply-chain-security.
- **Residual risk**: Version lock is not hash locking or a vulnerability audit.
  No SBOM attestation, artifact signature, dependency sandbox or guarantee that
  every dependency is vulnerability-free is claimed.

"""SysML v2 artifact checker for SE-Harness-Routing.

Validates a generated artifact with the selab-rust-lsp language server
(headless JSON-RPC over stdio) plus optional keyword coverage, and exits
0 on pass, 1 on validation failure, 2 on infrastructure failure (missing
LSP binary, protocol timeout). Intended as the harness "command" verifier;
the runner saves every artifact, so any result can be re-verified offline.

    python -B sysml_check.py artifact.md --require kw1,kw2
    python -B sysml_check.py --selftest

The LSP binary path comes from --lsp-bin or SELAB_LSP_BIN. Pass policy:
a diagnostic fails the check if its severity is Error (1) or its message
reports an unresolved reference — generated task models are single-file
and self-contained, so an unresolved reference is a real defect even
though the editor surfaces it as a hint. This checks well-formedness
only, never semantic equivalence with a reference model.
"""

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading

FENCE_PATTERN = re.compile(r"```(?:sysml)?[ \t]*\r?\n(.*?)```", re.DOTALL)
UNRESOLVED_PREFIX = "Unresolved reference:"
UNRESOLVED_NAME = re.compile(r"Unresolved reference: '([^']*)'")

SELFTEST_VALID = "package P {\n    part def A;\n    part a: A;\n}\n"
SELFTEST_BROKEN = "package P {\n    part def A {\n    part a: A;\n}\n"


def extract_sysml(text):
    """Return fenced sysml/code blocks joined, or the raw text if none."""
    blocks = FENCE_PATTERN.findall(text)
    return "\n".join(blocks) if blocks else text


class LspClient:
    """Minimal LSP JSON-RPC client (Content-Length framing over stdio)."""

    def __init__(self, bin_path, timeout_sec=60):
        try:
            self.proc = subprocess.Popen([bin_path], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL)
        except OSError as error:
            raise RuntimeError(f"cannot spawn LSP binary {bin_path!r}: {error}")
        self.timeout_sec = timeout_sec
        self._id = 0
        self._messages = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self):
        stream = self.proc.stdout
        try:
            while True:
                headers = {}
                while True:
                    line = stream.readline()
                    if not line:
                        return
                    line = line.decode("utf-8").strip()
                    if not line:
                        break
                    key, _, value = line.partition(":")
                    headers[key.strip().lower()] = value.strip()
                body = stream.read(int(headers.get("content-length", 0)))
                self._messages.put(json.loads(body.decode("utf-8")))
        except (ValueError, OSError):
            return

    def _send(self, obj):
        body = json.dumps(obj).encode("utf-8")
        self.proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("utf-8") + body)
        self.proc.stdin.flush()

    def request(self, method, params):
        self._id += 1
        request_id = self._id
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method,
                    "params": params})
        while True:
            message = self._messages.get(timeout=self.timeout_sec)
            if message.get("id") == request_id:
                return message.get("result")

    def notify(self, method, params):
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def diagnostics(self, uri, text):
        self.notify("textDocument/didOpen", {
            "textDocument": {"uri": uri, "languageId": "sysml",
                             "version": 1, "text": text}})
        while True:
            message = self._messages.get(timeout=self.timeout_sec)
            if message.get("method") == "textDocument/publishDiagnostics" \
                    and message["params"]["uri"] == uri:
                return message["params"]["diagnostics"]

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=5)
        self._reader.join(timeout=5)
        self.proc.stdin.close()
        self.proc.stdout.close()


def lsp_failures(diags):
    """Split diagnostics into (errors, unresolved) per the pass policy."""
    errors = [d for d in diags if d.get("severity") == 1]
    unresolved = [d for d in diags
                  if str(d.get("message", "")).startswith(UNRESOLVED_PREFIX)]
    return errors, unresolved


def unresolved_names(unresolved):
    return {UNRESOLVED_NAME.match(d["message"]).group(1)
            for d in unresolved if UNRESOLVED_NAME.match(d["message"])}


def describe(model_text, lsp_bin, timeout_sec, uri="file:///c:/sysml-check/model.sysml"):
    client = LspClient(lsp_bin, timeout_sec)
    try:
        client.request("initialize", {"processId": None, "rootUri": None,
                                      "capabilities": {}})
        client.notify("initialized", {})
        return lsp_failures(client.diagnostics(uri, model_text))
    except queue.Empty as error:
        raise RuntimeError(f"LSP timed out after {timeout_sec}s") from error
    finally:
        client.close()


def summarize(errors, unresolved, missing, present, tolerated=0):
    parts = [f"lsp_errors={len(errors)}", f"unresolved={len(unresolved)}",
             f"unresolved_tolerated={tolerated}",
             f"missing={len(missing)}", f"forbidden={len(present)}"]
    if missing:
        parts.append("missing_kw=" + ",".join(missing[:3]))
    if present:
        parts.append("forbidden_kw=" + ",".join(present[:3]))
    if errors:
        first = errors[0]
        line = first["range"]["start"]["line"] + 1
        parts.append(f"| L{line}: {first['message'][:120]}")
    elif unresolved:
        parts.append(f"| {unresolved[0]['message'][:120]}")
    return " ".join(parts)


def check(path, require, forbid, allow_unresolved, lsp_bin, timeout_sec):
    with open(path, encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    missing = [kw for kw in require if kw not in text]
    present = [kw for kw in forbid if kw in text]
    errors, unresolved = describe(extract_sysml(text), lsp_bin, timeout_sec)
    tolerated = [d for d in unresolved
                 if str(d.get("message", "")) in
                 {f"Unresolved reference: '{name}'" for name in allow_unresolved}]
    unresolved = [d for d in unresolved if d not in tolerated]
    passed = not (errors or unresolved or missing or present)
    print(("ok " if passed else "fail ")
          + summarize(errors, unresolved, missing, present, len(tolerated)))
    return 0 if passed else 1


def selftest(lsp_bin, timeout_sec):
    errors, _ = describe(SELFTEST_VALID, lsp_bin, timeout_sec,
                         "file:///c:/sysml-check/selftest-valid.sysml")
    if errors:
        print(f"selftest fail: valid model produced {len(errors)} error(s)")
        return 2
    errors, _ = describe(SELFTEST_BROKEN, lsp_bin, timeout_sec,
                          "file:///c:/sysml-check/selftest-broken.sysml")
    if not errors:
        print("selftest fail: broken model produced no errors")
        return 2
    print("selftest ok: valid passes, broken is rejected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifact", nargs="?", help="artifact file to check")
    parser.add_argument("--require", default="",
                        help="comma-separated keywords that must appear")
    parser.add_argument("--forbid", default="",
                        help="comma-separated keywords that must not appear")
    parser.add_argument("--allow-unresolved", default="",
                        help="comma-separated reference names tolerated as "
                             "unresolved (derived from the task's reference "
                             "model at build time)")
    parser.add_argument("--lsp-bin", default=os.environ.get("SELAB_LSP_BIN"),
                        help="sysml-lsp binary path (default SELAB_LSP_BIN)")
    parser.add_argument("--timeout-sec", type=float, default=60,
                        help="LSP response timeout per message")
    parser.add_argument("--selftest", action="store_true",
                        help="verify the LSP accepts a valid and rejects a broken model")
    args = parser.parse_args(argv)

    if not args.lsp_bin:
        print("infra error: --lsp-bin or SELAB_LSP_BIN is required", file=sys.stderr)
        return 2
    if not os.path.isfile(args.lsp_bin):
        print(f"infra error: LSP binary not found: {args.lsp_bin}", file=sys.stderr)
        return 2
    if args.selftest:
        return selftest(args.lsp_bin, args.timeout_sec)
    if not args.artifact:
        parser.error("artifact file is required without --selftest")
    require = [k for k in args.require.split(",") if k]
    forbid = [k for k in args.forbid.split(",") if k]
    allow_unresolved = [k for k in args.allow_unresolved.split(",") if k]
    try:
        return check(args.artifact, require, forbid, allow_unresolved,
                     args.lsp_bin, args.timeout_sec)
    except RuntimeError as error:
        print(f"infra error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

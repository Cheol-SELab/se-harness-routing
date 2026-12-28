"""Public diagnostic projection; never consult reference or hidden coverage."""
import json
from pathlib import Path

import sysml_check


def for_task(task, artifact):
    command = task.verifier.get('command', [])
    if task.verifier.get('type') != 'command' or '--lsp-bin' not in command:
        return None
    index = command.index('--lsp-bin')
    if index + 1 >= len(command):
        raise ValueError('missing LSP binary in verifier command')
    return public_feedback(artifact, Path(command[index+1]))


def public_feedback(artifact, lsp):
    errors, unresolved = sysml_check.describe(sysml_check.extract_sysml(artifact), lsp, 30)
    unique = {}
    for d in errors + unresolved:
        line = d['range']['start']['line'] + 1
        message = str(d['message'])[:500]
        unique[(line, message)] = {'line': line, 'message': message}
    return ('Public SysML language-server diagnostics for your previous output:\n'
            + json.dumps(list(unique.values())[:12], ensure_ascii=False))

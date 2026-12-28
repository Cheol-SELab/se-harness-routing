"""Request-selected, fixed SysML syntax examples; no reference/verifier access.

Examples pass the local LSP, which is not SysML semantic conformance evidence.
This module receives only request text and never reads task metadata or files.
"""
import re


EXAMPLES={
    'parts':'package SyntaxExample { part def Component; part component: Component; }',
    'actions':('package SyntaxExample { part def Item; '
        'action def Produce { out result: Item; } '
        'action def Consume { in argument: Item; } '
        'action pipeline { action source: Produce; action target: Consume; '
        'flow source.result to target.argument; } }'),
    'requirements':('package SyntaxExample { requirement def LimitRequirement { '
        'doc /* A requirement statement. */ } requirement limit: LimitRequirement; }'),
}


def select(request):
    """Return stable example keys, based only on explicit request words."""
    if not isinstance(request,str): raise TypeError('request must be text')
    words=set(re.findall(r'[a-z]+',request.lower()))
    if 'sysml' not in words: return ()
    keys=[]
    if words & {'part','parts','package','packages'}: keys.append('parts')
    if words & {'action','actions','flow','flows'}: keys.append('actions')
    if words & {'requirement','requirements'}: keys.append('requirements')
    return tuple(keys)


def render(request):
    keys=select(request)
    if not keys: return ''
    return ('Independent syntax examples only, not task content. '
        'Do not copy their placeholder names or add their elements to the answer. '
        'Preserve every requested element, ownership, type, multiplicity, flow and constraint. '
        'Use only examples relevant to the requested constructs; do not replace unsupported constructs.\n'
        +'\n'.join(f'{key}: {EXAMPLES[key]}' for key in keys))

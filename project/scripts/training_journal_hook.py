"""Narrow non-executing Python-module dispatch; retain the existing training guard."""
import json
from pathlib import Path
import re
import shlex
import sys
from training_journal import hook,ENV_ALLOW


def is_syntax_compilation(command):
    if re.search(r'[;&|`$()\n]',command):return False
    try:tokens=shlex.split(command)
    except ValueError:return False
    while tokens and re.match(r'^[A-Za-z_][A-Za-z0-9_]*=',tokens[0]):
        if tokens[0].split('=',1)[0] not in ENV_ALLOW:return False
        tokens.pop(0)
    return len(tokens)>=4 and bool(re.fullmatch(r'python(?:[0-9.]+)?',Path(tokens[0]).name)) and tokens[1:3]==['-m','py_compile']


def dispatch(payload):
    if payload.get('tool_name')=='Bash' and is_syntax_compilation(payload.get('tool_input',{}).get('command','')):
        return {'hookSpecificOutput':{'hookEventName':'PreToolUse','additionalContext':'标准py_compile仅编译语法，不加载或训练模型；实际训练仍保留记录与权限门禁。'}}
    return hook(payload)


if __name__=='__main__':print(json.dumps(dispatch(json.load(sys.stdin)),ensure_ascii=False))

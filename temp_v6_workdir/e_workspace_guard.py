"""Process-local file write guard for E-drive experiments."""
from pathlib import Path
import os,sys
from v11_paths import WORKSPACE_ROOT
WRITES=set()
BLOCKED=[]
INSTALLED=False

def check(path):
    if path is None or isinstance(path,int):return None
    resolved=Path(os.fsdecode(path)).resolve()
    try:resolved.relative_to(WORKSPACE_ROOT.resolve())
    except ValueError:raise RuntimeError("Experiment write outside E workspace denied: "+str(resolved))
    if os.name=="nt" and resolved.drive.upper()!="E:":
        raise RuntimeError("Experiment write outside E drive denied: "+str(resolved))
    return resolved

def _audit(event,args):
    paths=[]
    if event=="open":
        path,mode,flags=args
        writable=(isinstance(mode,str) and any(c in mode for c in "wax+")) or (
            isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
        if writable:paths=[path]
    elif event in ("os.mkdir","os.remove","os.rmdir"):paths=[args[0]]
    elif event in ("os.rename","os.replace"):paths=[args[0],args[1]]
    for path in paths:
        try:
            resolved=check(path)
            if resolved is not None:WRITES.add(str(resolved))
        except Exception:
            BLOCKED.append(str(path));raise

def install():
    global INSTALLED
    sys.dont_write_bytecode=True
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    if not INSTALLED:
        sys.addaudithook(_audit);INSTALLED=True

def report():
    return dict(passed=not BLOCKED,blocked_writes=BLOCKED,write_paths=sorted(WRITES),
        bytecode_disabled=sys.dont_write_bytecode,
        definition="Python file mutations guarded; runtime environment routes framework/native caches to E")

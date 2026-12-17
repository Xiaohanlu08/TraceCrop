"""Linux Landlock filesystem isolation for inference, without root/namespaces.

Allows runtime libraries, model, upstream code, questions, selected images and
one fresh output directory. Ground-truth files and original annotated datasets
are outside the allowlist. Refuses to run if the kernel cannot enforce this.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import runpy
import sys

parser=argparse.ArgumentParser()
parser.add_argument("--questions",required=True)
parser.add_argument("--model",required=True)
parser.add_argument("--upstream",required=True)
parser.add_argument("--output",required=True)
parser.add_argument("--deny-probe",required=True,action="append")
parser.add_argument("--cuda-probe-only",action="store_true")
parser.add_argument("--runner",choices=["smoke","research","research_v2","research_v5","research_v6","research_v7","research_v8","research_universal","research_universal_v2","research_multibench","budget_direct","cache_parity_probe","cached_research","direct_native"],default="smoke")
parser.add_argument("--bank")
parser.add_argument("--config")
args=parser.parse_args()
if sys.platform!="linux":
    raise RuntimeError("Landlock inference requires Linux")
root=Path(__file__).resolve().parents[1]
questions=Path(args.questions).resolve()
model=Path(args.model).resolve()
upstream=Path(args.upstream).resolve()
output=Path(args.output).resolve()
assert not output.exists(),"Output must be fresh"
assert all(Path(p).is_file() for p in args.deny_probe),"Deny probes must exist"
rows=[json.loads(line) for line in questions.read_text().splitlines()]
assert all(set(r)=={"sample_id","image_path","question"} for r in rows)
images={Path(r["image_path"]).resolve() for r in rows}
assert all(p.is_file() for p in images)
read_paths={Path(p).resolve() for p in ["/usr","/lib","/lib64","/etc","/proc","/sys",sys.base_prefix] if Path(p).exists()}
read_paths|={root/"scripts",root/".venv",root/"verified_model.json",questions,model,upstream}|images
list_only_paths=set()
if args.runner.startswith("research") or args.runner=="cached_research":
    assert args.config,"Research runner needs a frozen configuration"
    read_paths|={root/"tracecrop",Path(args.config).resolve()}
    list_only_paths.add(root)  # package discovery, without permitting file reads
if args.runner=="research_v8":
    assert args.bank,"Critic replay requires an exact own-output bank"
    bank=Path(args.bank).resolve()
    read_paths|={bank,bank.parent/"manifest.json"}
if args.runner=="cache_parity_probe":
    read_paths.add(root/"tracecrop")
    list_only_paths.add(root)
output.mkdir(parents=True)
# CUDA names its worker threads through /proc/self/task/<tid>/comm.
write_paths={output,Path("/tmp"),Path("/dev"),Path("/proc/self/task").resolve()}
libc=ctypes.CDLL(None,use_errno=True)
abi=libc.syscall(444,0,0,1)
if abi<3:
    raise RuntimeError("Landlock ABI >=3 required")
handled=(1<<15)-1  # through TRUNCATE; device ioctl remains available to CUDA
class Ruleset(ctypes.Structure):
    _fields_=[("handled_access_fs",ctypes.c_uint64)]
class Rule(ctypes.Structure):
    _pack_=1
    _fields_=[("allowed_access",ctypes.c_uint64),("parent_fd",ctypes.c_int32)]
def checked(value):
    if value<0:
        err=ctypes.get_errno()
        raise OSError(err,os.strerror(err))
    return value
attr=Ruleset(handled)
fd=checked(libc.syscall(444,ctypes.byref(attr),ctypes.sizeof(attr),0))
try:
    for path in sorted(read_paths|write_paths|list_only_paths,key=str):
        allowed=handled if path in write_paths else 8 if path in list_only_paths else (1|4|8)
        if path.is_file():
            allowed &= (1|2|4|16384)
        path_fd=os.open(path,os.O_PATH|os.O_CLOEXEC)
        try:
            rule=Rule(allowed,path_fd)
            checked(libc.syscall(445,fd,1,ctypes.byref(rule),0))
        finally:
            os.close(path_fd)
    checked(libc.prctl(38,1,0,0,0))
    checked(libc.syscall(446,fd,0))
finally:
    os.close(fd)
proof={"landlock_abi":abi,"ground_truth_read_probes":[]}
for name in args.deny_probe:
    try:
        with open(name,"rb") as stream:
            stream.read(1)
    except PermissionError:
        proof["ground_truth_read_probes"].append({"file":Path(name).name,"result":"PermissionError"})
    else:
        raise RuntimeError("Ground truth remained readable")
with questions.open() as stream:
    assert stream.readline()
# The smoke runner creates its fresh output itself. The parent directory exists
# but only this exact output subtree is writable after entering the sandbox.
proof_path=output/"isolation.json"
proof_path.write_text(json.dumps(proof,indent=2))
if args.cuda_probe_only:
    import torch
    torch.cuda.init()
    print("CUDA initialization under Landlock succeeded",flush=True)
    sys.exit(0)
runner=root/("scripts/"+args.runner+".py")
sys.argv=[str(runner),"--questions",str(questions),"--model",str(model),
    "--upstream",str(upstream),"--output",str(output),"--precreated-isolated-output"]
if args.config:
    sys.argv.extend(["--config",str(Path(args.config).resolve())])
if args.bank:
    assert args.runner=="research_v8"
    sys.argv.extend(["--bank",str(Path(args.bank).resolve())])
runpy.run_path(str(runner),run_name="__main__")

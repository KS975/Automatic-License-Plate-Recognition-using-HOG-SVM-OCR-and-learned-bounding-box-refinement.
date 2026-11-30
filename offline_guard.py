"""Linux-only runner that denies network socket creation and transmission.

Use after downloading the public dataset and installing dependencies. This
keeps the experimental inference process local, including native libraries.
Normal reproduction on Windows or macOS can run run_experiments.py directly;
that script also disables ONNX Runtime telemetry and requires a local OCR model.
"""
import ctypes
import errno
import os
import runpy
import socket
import sys
from pathlib import Path


def restrict_network():
    if sys.platform!='linux':
        raise RuntimeError('The syscall-level offline runner requires Linux/libseccomp.')
    lib=ctypes.CDLL('libseccomp.so.2',use_errno=True)
    lib.seccomp_init.argtypes=[ctypes.c_uint32]; lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p]; lib.seccomp_syscall_resolve_name.restype=ctypes.c_int
    lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]; lib.seccomp_rule_add.restype=ctypes.c_int
    lib.seccomp_load.argtypes=[ctypes.c_void_p]; lib.seccomp_load.restype=ctypes.c_int
    lib.seccomp_release.argtypes=[ctypes.c_void_p]; lib.seccomp_release.restype=None
    allow=0x7fff0000; deny=0x00050000 | errno.EPERM
    ctx=lib.seccomp_init(allow)
    if not ctx:
        raise RuntimeError('Unable to initialize offline syscall filter')
    try:
        for name in ('socket','connect','sendto','sendmsg','sendmmsg','socketcall'):
            number=lib.seccomp_syscall_resolve_name(name.encode())
            if number>=0 and lib.seccomp_rule_add(ctx,deny,number,0)!=0:
                raise RuntimeError(f'Unable to restrict {name}')
        if lib.seccomp_load(ctx)!=0:
            raise RuntimeError('Unable to enforce offline execution; stopping before inference.')
    finally:
        lib.seccomp_release(ctx)
    try:
        sock=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    except PermissionError:
        pass
    else:
        sock.close()
        raise RuntimeError('Network socket unexpectedly allowed; refusing to run inference.')
    os.environ['ALPR_NETWORK_DISABLED']='Linux seccomp; socket/connect/send operations denied'
    print('Offline guard verified: IPv4 socket creation denied; no outbound inference traffic allowed.',flush=True)


if __name__=='__main__':
    restrict_network()
    if len(sys.argv)>1 and sys.argv[1]=='--check':
        sys.exit(0)
    if len(sys.argv)<2:
        sys.exit('Usage: python offline_guard.py run_experiments.py [options]')
    script=Path(sys.argv[1]).resolve()
    sys.argv=[str(script)]+sys.argv[2:]
    runpy.run_path(str(script),run_name='__main__')

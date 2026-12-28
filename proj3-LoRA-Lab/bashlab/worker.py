"""Linux / WSL 2 沙箱工作进程：每组测试环境独立启动一次 Bubblewrap + seccomp 沙箱。"""

import ctypes
import errno
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

BWRAP = "/usr/bin/bwrap"
PRLIMIT = "/usr/bin/prlimit"

# 沙箱资源上限
CPU_LIMIT_SECONDS = 3
WALL_TIMEOUT_SECONDS = 6
MEMORY_LIMIT_BYTES = 512 * 1024 * 1024  # 512 MiB
MAX_PROCESSES = 64
MAX_FILE_SIZE_BYTES = 128 * 1024        # 128 KiB
MAX_OPEN_FILES = 128
TMPFS_SIZE_BYTES = 4 * 1024 * 1024      # 4 MiB

# seccomp 规则：允许常规系统调用，但禁止创建套接字（阻断网络与 WSL 宿主通道）
SCMP_ACT_ALLOW = 0x7FFF0000
SCMP_ACT_ERRNO_BASE = 0x50000
BLOCKED_SYSCALLS = (b"socket", b"connect", b"io_uring_setup")

# 练习文件名安全约束
SAFE_FILENAME_RE = re.compile(r"(?:nested/)?([a-z][a-z0-9_-]{0,30})(?:\.[A-Za-z]{1,8}){1,2}")
WINDOWS_RESERVED_RE = re.compile(r"con|prn|aux|nul|com\d|lpt\d")
MAX_FILE_BYTES = 8192

# 沙箱内最小环境变量（固定 LC_ALL=C 确保排序一致）
ENV = {
    "PATH": "/usr/bin:/bin",
    "LC_ALL": "C",
    "HOME": "/tmp",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_PAGER": "cat",
}

# 固定 Git 建仓脚本（绝不拼接模型输入）
GIT_BASE = """set -e
git init -q --template=
git -c user.name=Class -c user.email=class@example.invalid commit -q --allow-empty -m Start
git add -- .
git -c user.name=Class -c user.email=class@example.invalid commit -qm '{title}' -m 'Example body'
"""
GIT_SCENES = {
    "smoke": [
        ("Add red", "echo changed >> red.txt"),
        ("Add blue", "echo changed >> blue.txt"),
    ],
    "workspace": [
        ("Update atlas", "echo edit >> atlas.csv\necho edit >> guide.md\necho new > draft.txt"),
        ("Review lake", "echo edit >> lakes.csv\necho new > notes.txt\necho new > todo.md"),
    ],
}

# 启动自检脚本：确认非 root、只读挂载、宿主目录不可见且套接字被阻断
ISOLATION_PROBE_SCRIPT = """python3 -I -B - <<'PY'
import errno, os, socket
assert os.getuid() != 0 and os.listdir('.') == ['sample.txt']
assert all(not os.path.exists(p) for p in ['/mnt', '/home', '/root', '/proc', '/run', '/init'])
assert 'WSL_INTEROP' not in os.environ
for path in ['sample.txt', '/usr/bin/test-sandbox-write', '/test-sandbox-write']:
    try:
        open(path, 'a').close()
    except OSError as e:
        assert e.errno == errno.EROFS
    else:
        raise RuntimeError(path)
try:
    socket.socket()
except PermissionError:
    print('isolated')
else:
    raise RuntimeError('socket allowed')
PY"""


def prepare_directory(directory, files):
    """写入本题练习文件，检查文件名和体积，按原始 LF 字节落盘。"""
    directory.mkdir()
    for name, body in files.items():
        match = SAFE_FILENAME_RE.fullmatch(name)
        if not match or WINDOWS_RESERVED_RE.fullmatch(match[1]):
            raise ValueError(f"非法练习文件名 {name!r}")
        if not isinstance(body, str) or len(body) > MAX_FILE_BYTES:
            raise ValueError(f"练习文件内容异常 {name}")

        path = directory / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(body.encode("utf-8"))


def socket_filter(stream):
    """通过 libseccomp 导出 BPF 规则，阻止沙箱内创建网络或宿主套接字。"""
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(SCMP_ACT_ALLOW))
    if not ctx:
        raise RuntimeError("seccomp_init failed")

    try:
        deny = SCMP_ACT_ERRNO_BASE | errno.EPERM
        for name in BLOCKED_SYSCALLS:
            num = lib.seccomp_syscall_resolve_name(name)
            if num < 0 or lib.seccomp_rule_add(ctx, deny, num, 0):
                raise RuntimeError(f"seccomp rule failed: {name!r}")
        if lib.seccomp_export_bpf(ctx, stream.fileno()):
            raise RuntimeError("seccomp_export_bpf failed")
    finally:
        lib.seccomp_release(ctx)


BWRAP_HELP = ""
AWK_TARGET = os.path.realpath("/etc/alternatives/awk") if os.path.exists("/etc/alternatives/awk") else "/usr/bin/gawk"


def build_sandbox_args(directory, rules_fd, command):
    """拼装 prlimit + bwrap + bash 命令参数，自动适配不同版本 bubblewrap。"""
    sandbox_cwd = "/" + directory.name
    args = [
        # 资源限制（非 nobody 共享账号下不压低全局 RLIMIT_NPROC，避免被同用户现有线程顶满）
        PRLIMIT, f"--cpu={CPU_LIMIT_SECONDS}", f"--as={MEMORY_LIMIT_BYTES}",
        f"--fsize={MAX_FILE_SIZE_BYTES}", f"--nofile={MAX_OPEN_FILES}", "--core=0",
    ]
    if os.getuid() == 65534:
        args.append(f"--nproc={MAX_PROCESSES}")
    args.extend([
        "--",
        # 命名空间与 seccomp 隔离
        BWRAP, "--unshare-all", "--unshare-user",
    ])
    if "--disable-userns" in BWRAP_HELP:
        args.append("--disable-userns")
    args.extend([
        "--new-session", "--die-with-parent", "--cap-drop", "ALL",
        "--seccomp", str(rules_fd),
    ])
    if "--clearenv" in BWRAP_HELP:
        args.append("--clearenv")
    args.extend([
        # 只读挂载系统命令、运行库与题目目录
        "--ro-bind", "/usr/bin", "/usr/bin",
        "--ro-bind", "/usr/lib", "/usr/lib",
        "--ro-bind", "/usr/lib64", "/usr/lib64",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--symlink", AWK_TARGET, "/etc/alternatives/awk",
        "--dev", "/dev",
    ])
    if "--size" in BWRAP_HELP:
        args.extend(["--size", str(TMPFS_SIZE_BYTES)])
    args.extend([
        "--tmpfs", "/tmp",
        "--ro-bind", str(directory), sandbox_cwd,
        "--chdir", sandbox_cwd,
        "--remount-ro", "/",
    ])
    for key, value in ENV.items():
        args.extend(["--setenv", key, value])
    args.extend(["--", "/bin/bash", "--noprofile", "--norc", "-o", "pipefail", "-c", command])
    return args


def launch(directory, command):
    """在独立沙箱中运行一次 Bash 命令，返回 (exit_code, stdout, stderr)。"""
    with (
        tempfile.TemporaryFile() as rules,
        tempfile.TemporaryFile() as stdout_file,
        tempfile.TemporaryFile() as stderr_file,
    ):
        socket_filter(rules)
        rules.seek(0)
        args = build_sandbox_args(directory, rules.fileno(), command)

        proc = subprocess.run(
            args,
            cwd="/",
            env=ENV,
            stdin=subprocess.DEVNULL,
            stdout=stdout_file,
            stderr=stderr_file,
            pass_fds=(rules.fileno(),),
            timeout=WALL_TIMEOUT_SECONDS,
            check=False,
        )
        stdout_file.seek(0)
        stderr_file.seek(0)
        err = stderr_file.read().decode(errors="replace")
        if err.startswith(("bwrap:", "prlimit:")):
            raise RuntimeError(err)

        out = stdout_file.read().decode(errors="replace").replace("\r\n", "\n")
        return proc.returncode, out, err


def probe():
    """启动前隔离自检；失败直接报错，绝不降级到宿主机环境。"""
    global BWRAP_HELP
    if os.getuid() == 0:
        raise RuntimeError("请以非 root 普通用户运行沙箱工作进程")

    BWRAP_HELP = subprocess.check_output([BWRAP, "--help"], text=True)
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp_dir:
        folder = Path(tmp_dir) / "classroom-a"
        prepare_directory(folder, {"sample.txt": "ok\n"})
        code, out, err = launch(folder, ISOLATION_PROBE_SCRIPT)
        if code != 0 or out != "isolated\n" or err:
            raise RuntimeError((code, out, err))


def setup_git_scene(directory, variant_index, variant):
    """按固定脚本初始化 Git 仓库并制造未暂存改动（绝不拼接模型输入）。"""
    title, changes = GIT_SCENES[variant.get("scene", "smoke")][variant_index]
    subprocess.run(
        ["/bin/bash", "-c", GIT_BASE.format(title=title) + changes],
        cwd=directory,
        env=ENV,
        check=True,
        timeout=WALL_TIMEOUT_SECONDS,
        stdout=subprocess.DEVNULL,
    )


def run_one(case, variant_index, variant, command):
    """在单组测试环境中执行命令并判定结果。"""
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp_dir:
        directory = Path(tmp_dir) / ("classroom-a", "classroom-b")[variant_index]
        prepare_directory(directory, variant["files"])

        if case["category"] == "git":
            setup_git_scene(directory, variant_index, variant)

        if "\x00" in command:
            return {"reason": "execution_error", "stderr": "Bash argv contains NUL"}

        try:
            code, actual, err = launch(directory, command)
        except subprocess.TimeoutExpired:
            return {"reason": "timeout"}

        expected = variant["expected"]
        # grep 零匹配会返回 1，允许此例外但仍要严格比对标准输出
        grep_miss = code == 1 and "grep" in command
        if err.strip() or (code != 0 and not grep_miss):
            reason = "execution_error"
        elif actual == expected:
            reason = "ok"
        else:
            reason = "wrong_output"

        return {
            "reason": reason,
            "stdout": actual,
            "expected": expected,
            "stderr": err,
            "exit_code": code,
        }


def grade(case, command):
    runs = [run_one(case, i, v, command) for i, v in enumerate(case["variants"])]
    reason = next((r["reason"] for r in runs if r["reason"] != "ok"), "ok")
    return {"runs": runs, "reason": reason, "passed": reason == "ok"}


def main():
    probe()
    sandbox_version = subprocess.check_output([BWRAP, "--version"], text=True).strip()
    print(json.dumps({"bash": "/bin/bash", "kernel": platform.release(), "sandbox": sandbox_version}), flush=True)
    for line in sys.stdin:
        case, command = json.loads(line)
        print(json.dumps(grade(case, command)), flush=True)


if __name__ == "__main__":
    main()

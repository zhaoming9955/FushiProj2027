"""运行题库参考命令，验证标准答案与 WSL 沙箱（无需 GPU）。"""

from bashlab.dataset import read_cases
from bashlab.runner import open_sandbox

# 设为 None 验证全部 500 题；也可改成 "reading" / "fields" / "ordering" / "workspace"
SHARD = None


def verify(shard=SHARD):
    cases = read_cases(shard or "full")
    failures = 0

    with open_sandbox() as sandbox:
        print(sandbox.info, flush=True)
        for i, case in enumerate(cases, 1):
            result = sandbox.grade(case, case["reference"])
            if result["reason"] != "ok":
                failures += 1
                print(case["id"], case["reference"], result, flush=True)
            if i % 50 == 0:
                print(f"{i}/{len(cases)}", flush=True)

    print(f"通过 {len(cases) - failures}/{len(cases)} 题")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    verify()

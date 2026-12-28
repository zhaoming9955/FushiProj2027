"""25 道快速测试题（smoke）的环境与答案生成，纯 Python 计算期望输出。"""

from itertools import groupby
from pathlib import PurePosixPath

# 文本题：题号 -> (文件名, 环境 A 内容, 环境 B 内容)
TEXT_INPUTS = {
    "bash-01": ("memo.txt", "tea\n\nbread\ntea\n", "dawn\nnoon\nnight\n\n"),
    "bash-02": ("route.txt", "dock\nhill\npark\nlake\ngate\n", "port\ntower\n"),
    "bash-03": ("queue.txt", "a\nb\nc\nd\n", "west\neast\nnorth\n"),
    "bash-04": (
        "app.log",
        "ERROR io\nerror net\napi ERROR timeout\nOK\n",
        "INFO init\nDB_ERROR retry\nError io\n",
    ),
    "bash-05": ("audit.log", "WARN high\ninfo idle\nwarn low\n", "ok\napi Warning\nwArN slow\nwarned\n"),
    "bash-06": ("jobs.txt", "SKIP lint\nbuild\nunit SKIP\nship\n", "skip docs\nSKIPPED\ntest\ntest\n"),
    "bash-07": ("colors.txt", "red\nblue\nred\namber\n", "tan\ngray\ncyan\ntan\nblue\n"),
    "bash-08": ("scores.txt", "12\n2\n-1\n2\n", "-3\n100\n-12\n0\n9\n"),
    "bash-09": ("visits.txt", "b\nb\na\nb\nc\nc\n", "x\ny\ny\ny\nx\nx\n"),
    "bash-10": ("names.txt", "mia\n\nli\nmia\n", "ali\nali\n\nzoe\nivy\nmax\n"),
    "bash-11": ("cities.txt", "rome\noslo\nrome\nlima\n", "paris\nbern\nbern\noslo\nparis\n"),
    "bash-12": (
        "tests.log",
        "PASS api\nPASS io\nFAIL ui\nPASS db\nFAIL net\n",
        "a PASS\nb PASS\nc pass\nd PASS\ne PASS\nf FAIL\n",
    ),
    "bash-15": ("stock.csv", "1,egg,5\n2,tea,8\n", "9,red apple,2\n3,pea,4\n4,rice,9\n"),
    "bash-16": ("code.txt", "a9-B\nxy z!\n", "ab_cd\n\nA+B=c\n"),
    "bash-17": ("plan.txt", "prep\nrun\ncheck\n", "pack\nship now\n"),
    "bash-18": ("region.txt", "1   west 2\n2\teast 5\n", "a north  b\nc  south\td\n"),
    "bash-22": ("gate.txt", "status OPEN now\nidle\n", "open\nCLOSED\n"),
}


def expected_lines(case_id, lines):
    match case_id:
        case "bash-01": return lines
        case "bash-02": return lines[:3]
        case "bash-03": return lines[-2:]
        case "bash-04": return [s for s in lines if "ERROR" in s]
        case "bash-05": return [s for s in lines if "warn" in s.lower()]
        case "bash-06": return [s for s in lines if "SKIP" not in s]
        case "bash-07": return sorted(lines)
        case "bash-08": return sorted(lines, key=int)
        case "bash-09": return [s for s, _ in groupby(lines)]
        case "bash-10": return [str(len(lines))]
        case "bash-11": return sorted(set(lines))
        case "bash-12": return [s for s in lines if "PASS" in s][-2:]
        case "bash-15": return [s.split(",")[1] for s in lines]
        case "bash-16": return [s.upper() for s in lines]
        case "bash-17": return lines[1:2]
        case "bash-18": return [s.split()[1] for s in lines]
        case "bash-22": return ["ready" if any("OPEN" in s for s in lines) else "closed"]
        case _: raise KeyError(case_id)


def variants(case_id):
    """返回指定快速题的两组 (文件字典, 期望输出)。"""
    if case_id in {"bash-23", "bash-24", "bash-25"}:
        result = []
        for filename, title in [("red.txt", "Add red"), ("blue.txt", "Add blue")]:
            outputs = {"bash-23": f" M {filename}", "bash-24": title, "bash-25": filename}
            result.append(({filename: "original\n"}, outputs[case_id] + "\n"))
        return result

    if case_id in {"bash-13", "bash-14"}:
        dirs = [
            {"red.txt": "a\n", "blue.log": "b\n", "a.txt": "c\n"},
            {"old.txt.bak": "d\n", "tea.txt": "e\n", "z.TXT": "f\n", "ash.txt": "g\n"},
        ]
        if case_id == "bash-13":
            return [(files, "".join(f"{name}\n" for name in sorted(files))) for files in dirs]
        dirs[0]["nested/note.txt"] = "h\n"
        dirs[1]["nested/doc.txt"] = "i\n"
        return [
            (files, "".join(f"./{name}\n" for name in sorted(files) if name.endswith(".txt")))
            for files in dirs
        ]

    if case_id in {"bash-19", "bash-20"}:
        path = PurePosixPath("logs/server.log")
        answer = path.name if case_id == "bash-19" else str(path.parent)
        return [({}, answer + "\n"), ({"other.log": "idle\n"}, answer + "\n")]

    if case_id == "bash-21":
        return [({}, "classroom-a\n"), ({}, "classroom-b\n")]

    filename, *contents = TEXT_INPUTS[case_id]
    return [
        ({filename: content}, "".join(line + "\n" for line in expected_lines(case_id, content.splitlines())))
        for content in contents
    ]

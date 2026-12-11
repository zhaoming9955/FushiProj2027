
"""将本地四科 SQLite 题库清洗、分层划分并导出 text,label CSV。"""

import argparse
import csv
import random
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from difflib import SequenceMatcher
from pathlib import Path

from src.dataset import LABEL_NAMES

FIGURE_REFERENCE = re.compile(
    r"!\[|<img\b|<table\b|\|[-: ]+\||"
    r"如[上下]?[图表]|[上下右左][图表](?:所示|给出|为|中|是)|"
    r"[图表][\s\d一二三四]*(?:所示|如下|给出|中所)|见[上下]?[图表]|根据[下上]?[图表]|"
    r"以下[图表]|下表|下图|\\begin\s*\{(?:array|tabular|matrix|bmatrix|pmatrix)\}",
    flags=re.IGNORECASE,
)
MATH_OPERATORS = {
    "times": "×", "cdot": "·", "rightarrow": "→", "leftarrow": "←", "to": "→",
    "leqslant": "≤", "geqslant": "≥", "neq": "≠", "infty": "∞",
    "cdots": "…", "dots": "…", "pm": "±", "oplus": "⊕",
}


def replace_math_operator(match):
    """把正则匹配到的 LaTeX 命令名换成符号，未知命令保留名字。"""
    name = match.group(1)
    return MATH_OPERATORS.get(name, name)


def clean_stem(stem):
    stem = unicodedata.normalize("NFKC", stem)
    if FIGURE_REFERENCE.search(stem):
        return None

    # 去掉来源标签和题号，再转换常见数学符号。保留公式里的字母和数字。
    stem = re.sub(r"^(?:\s*【[^】]*(?:真题|模拟题)[^】]*】)+\s*", "", stem)
    stem = re.sub(r"^\s*(?:\(?\d{1,3}\)|\d{1,3}[.、])\s*", "", stem)
    stem = re.sub(r"\\n(?![a-z])|<br\s*/?>", " ", stem, flags=re.IGNORECASE)
    stem = re.sub(r"\\(?:text|mathrm|mathbf|left|right)\b", "", stem)
    # re.sub 每匹配一个命令，就把匹配结果交给替换函数。
    stem = re.sub(r"\\([a-zA-Z]+)", replace_math_operator, stem)
    stem = re.sub(r"\\([{}$%_])", r"\1", stem)
    stem = stem.translate(str.maketrans("", "", "{}$"))
    stem = re.sub(r"\s+", " ", stem).strip()
    character_count = 0
    for char in stem:
        if char.isalnum():
            character_count += 1
    if character_count < 10:
        return None
    return stem


def stem_key(stem):
    # 数值改写、空格和标点变化也会命中同一个去重键。
    stem = re.sub(r"\d+", "0", stem.casefold())
    characters = []
    for char in stem:
        if char.isalnum():
            characters.append(char)
    return "".join(characters)


class StemIndex:
    """用四字符片段找出候选，再对归一化后的题干比较相似度。"""

    def __init__(self):
        self.keys = set()
        self.by_fragment = defaultdict(set)

    @staticmethod
    def fragments(key):
        fragment_length = 4
        fragments = set()
        for start in range(len(key) - fragment_length + 1):
            fragment = key[start:start + fragment_length]
            fragments.add(fragment)
        return fragments

    def add(self, key):
        self.keys.add(key)
        for fragment in self.fragments(key):
            self.by_fragment[fragment].add(key)

    def contains(self, key):
        if key in self.keys:
            return True
        if len(key) < 12:
            return False

        candidates = set()
        for fragment in self.fragments(key):
            candidates.update(self.by_fragment.get(fragment, ()))
        for candidate in candidates:
            matcher = SequenceMatcher(None, key, candidate, autojunk=False)
            # 先用计算成本较低的上界排除差得很远的候选题。
            if matcher.real_quick_ratio() >= 0.9 and matcher.quick_ratio() >= 0.9:
                if matcher.ratio() >= 0.9:
                    return True
        return False


def read_subjects(raw_dir):
    subjects = {}
    seen = set()
    for label, subject in LABEL_NAMES.items():
        db_path = raw_dir / subject / "bank.db"
        kept = []
        near_seen = StemIndex()
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute(
                """
                SELECT question_text, chapter FROM questions AS q
                WHERE subject = ?
                  AND coalesce(image_path, '') = ''
                  AND NOT EXISTS (
                      SELECT 1 FROM question_assets AS a
                      WHERE a.question_text_hash = q.text_hash AND a.asset_type = 'image'
                  )
                ORDER BY id
                """,
                (subject,),
            )
            for text, chapter in rows:
                stem = clean_stem(text)
                if stem is None:
                    continue
                # 根据模型可见的前 64 字去重，同科轻微改写也只留一条。
                key = stem_key(stem[:64])
                if key in seen or near_seen.contains(key):
                    continue
                kept.append((stem, chapter or ""))
                seen.add(key)
                near_seen.add(key)
        if len(kept) < 10:
            raise ValueError(f"{subject} 的有效题太少，共 {len(kept)} 条")
        subjects[label] = kept
    return subjects


def split_subjects(subjects, rng):
    """每科各自随机打乱，约 80% 训练、10% 验证、10% 测试。"""
    training = []
    validation = []
    testing = []
    for label, entries in subjects.items():
        entries = entries.copy()
        rng.shuffle(entries)
        split_count = max(1, round(len(entries) * 0.1))
        test_end = 2 * split_count

        # 训练样本保留章节，供后续生成短概念练习。
        for text, _ in entries[:split_count]:
            validation.append((text, label))
        for text, _ in entries[split_count:test_end]:
            testing.append((text, label))
        for text, chapter in entries[test_end:]:
            training.append((text, label, chapter))
    return training, validation, testing


def augment_training(training, occupied, held_out, budget, rng):
    """改写训练题的问法和长度，并用训练题章节生成少量短概念练习。"""
    chapters = set()
    for _, label, chapter in training:
        chapters.add((chapter, label))

    candidates = []
    # 集合只负责去重。排序后再生成样本，得到可复现的顺序。
    for chapter, label in sorted(chapters):
        concept = re.sub(r"^\d+(?:\.\d+)*\s+", "", chapter).strip()
        if len(concept) < 2:
            continue

        # 跳过直接写有科目名的概念题，避免题干透露标签。
        has_subject_name = False
        for subject in LABEL_NAMES.values():
            if subject in concept:
                has_subject_name = True
                break
        if has_subject_name:
            continue
        candidates.extend([
            (f"请说明{concept}的基本工作过程", label),
            (f"{concept}在什么情况下使用？为什么？", label),
        ])

    shuffled = training.copy()
    rng.shuffle(shuffled)
    for text, label, _ in shuffled:
        # 尽量取一个完整分句，模拟课堂上手写的简短概念输入。
        clause = re.split(r"[。？！；?!;]", text, maxsplit=1)[0]
        if len(clause) < 12 or clause == text or len(clause) > 56:
            clause = text
        candidates.append((f"请分析：{clause}", label))
    for text, label, _ in shuffled:
        candidates.append((f"试判断下面的说法或情形：{text}", label))

    augmented = []
    for text, label in candidates:
        if len(augmented) >= budget:
            break
        key = stem_key(text[:64])
        if key not in occupied and not held_out[label].contains(key):
            occupied.add(key)
            augmented.append((text, label))
    return augmented


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-total", type=int, default=4000, help="含扩增的目标总数")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有 CSV")
    args = parser.parse_args()

    names = ("train", "val", "test")
    if not args.overwrite:
        for name in names:
            csv_path = args.output_dir / f"{name}.csv"
            if csv_path.exists():
                parser.error("目标 CSV 已存在。请换输出目录，或明确使用 --overwrite")

    missing = []
    for subject in LABEL_NAMES.values():
        db_path = args.raw_dir / subject / "bank.db"
        if not db_path.is_file():
            missing.append(subject)
    if missing:
        parser.error(f"缺少题库：{'、'.join(missing)}。请按 README 放入本地题库文件")

    rng = random.Random(args.seed)
    subjects = read_subjects(args.raw_dir)
    training, validation, testing = split_subjects(subjects, rng)
    original_count = len(training) + len(validation) + len(testing)
    # 扩增时用原题的前 64 字挡住重复项，并单独检查留出集的近似题。
    occupied = set()
    for entries in subjects.values():
        for text, _ in entries:
            occupied.add(stem_key(text[:64]))

    held_out = {}
    for label in LABEL_NAMES:
        held_out[label] = StemIndex()
    for text, label in validation + testing:
        held_out[label].add(stem_key(text[:64]))
    augmented = augment_training(training, occupied, held_out, args.target_total - original_count, rng)
    train_rows = []
    for text, label, _ in training:
        train_rows.append((text, label))
    train_rows.extend(augmented)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(names, (train_rows, validation, testing)):
        rng.shuffle(rows)
        with (args.output_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("text", "label"))
            writer.writerows(rows)
        counts = Counter()
        for _, label in rows:
            counts[label] += 1

        subject_counts = []
        for label in LABEL_NAMES:
            subject_counts.append(counts[label])
        print(f"{name:5} {len(rows):4} 条，各科数量 {subject_counts}")
    print(f"清洗去重后的原题 {original_count} 条，训练扩增 {len(augmented)} 条。")


if __name__ == "__main__":
    main()

"""第 8 步：先分配故事里的事实，再为每篇短故事生成四道英文阅读题。"""
import argparse
import itertools
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

NAMES = "Lily Tom Lucy Sam Jack Ben Anna Emma Max Bob Jane Rose Kate Tim Mia John".split()
PLACES = "park beach garden school zoo farm lake store library forest".split()
COLORS = "red blue green yellow white black pink purple".split()
ITEMS = "ball book kite bag hat toy cup box doll car".split()
TYPES = ("who", "where", "color", "what")


def questions(fact, rephrase=False):
    """答案都来自同一组事实。改写测试只换问法，答案和故事保持一致。"""
    name, place, color, item = fact
    if rephrase:
        return [
            f"Which person went to the {place}?",
            f"Which place did {name} visit?",
            f"What was the color of the {item}?",
            f"Which object did {name} take along?",
        ]
    return [
        f"Who went to the {place}?",
        f"Where did {name} go?",
        f"What color was {name}'s {item}?",
        f"What did {name} bring?",
    ]


def build_splits(seed=42):
    rng = random.Random(seed)
    # 笛卡尔积中每个四元组只出现一次。即使两句交换顺序，也不能跨集合复用。
    pool = list(itertools.product(NAMES, PLACES, COLORS, ITEMS))
    rng.shuffle(pool)
    splits = {"train": [], "val": [], "test": [], "rephrased": []}
    for split, count in (("train", 3000), ("val", 100), ("pilot", 100), ("test", 100)):
        for _ in range(count):
            first = pool.pop()
            second = pool.pop()
            # 两人、地点、颜色、物品都不同，保证四类问题只有一个答案。
            while any(a == b for a, b in zip(first, second)):
                second = pool.pop()
            facts = [first, second]
            sentences = [f"{n} went to the {p} with a {c} {obj}." for n, p, c, obj in facts]
            story = " ".join(sentences)
            for i, kind in enumerate(TYPES):
                target = rng.choice(facts)
                row = {"context": story, "type": kind, "question": questions(target)[i],
                       "answer": target[i]}
                # 首轮探索用过的故事永久留出，正式测试使用新故事。
                if split == "pilot":
                    continue
                splits[split].append(row)
                if split == "test":
                    splits["rephrased"].append(dict(row, question=questions(target, True)[i]))
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    splits = build_splits(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as tmp:
        for name, rows in splits.items():
            path = Path(tmp) / f"{name}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            path.replace(args.output_dir / path.name)
            print(f"{name:10} {len(rows)} 题")
    print("第一条训练样本", splits["train"][0])


if __name__ == "__main__":
    main()

import os
import json
import re
from collections import Counter

GITMOJI_MAP = {
    ":bug:": "bugfix",
    ":beetle:": "bugfix",
    ":ambulance:": "bugfix",
    ":sparkles:": "feature",
    ":rocket:": "feature",
    ":tada:": "feature",
    ":fire:": "refactor",
    ":hammer:": "refactor",
    ":recycle:": "refactor",
    ":wrench:": "chore",
    ":green_heart:": "ci",
    ":white_check_mark:": "test",
    ":memo:": "docs",
    ":books:": "docs",
    ":pencil:": "docs",
    ":art:": "style",
    ":lipstick:": "style",
    ":zap:": "perf",
    ":arrow_up:": "build",
    ":arrow_down:": "build",
    ":package:": "build",
    ":bookmark:": "chore",
    ":lock:": "bugfix",
}

CONVENTIONAL_PREFIXES = [
    (r"^fix(\(.+\))?:", "bugfix"),
    (r"^feat(\(.+\))?:", "feature"),
    (r"^chore(\(.+\))?:", "chore"),
    (r"^refactor(\(.+\))?:", "refactor"),
    (r"^docs(\(.+\))?:", "docs"),
    (r"^test(\(.+\))?:", "test"),
    (r"^perf(\(.+\))?:", "perf"),
    (r"^ci(\(.+\))?:", "ci"),
    (r"^build(\(.+\))?:", "build"),
    (r"^style(\(.+\))?:", "style"),
    (r"^revert(\(.+\))?:", "revert"),
]

STRIP_PREFIX_RE = re.compile(
    r"^(fix|feat|chore|refactor|docs|test|perf|ci|build|style|revert)"
    r"(\([^)]*\))?:\s*",
    re.IGNORECASE,
)
STRIP_GITMOJI_RE = re.compile(r"^:[a-z_]+:\s*")

SOURCE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cc", ".cpp",
    ".h", ".hpp", ".rs", ".go", ".rb", ".php", ".swift", ".kt",
    ".scala", ".cs", ".vue", ".svelte", ".mjs", ".cjs",
}

TEST_PATTERNS = re.compile(
    r"(^|[/\\])(test|spec|__tests__|testing)([/\\]|$)|\.test\.|\.spec\.|_test\.|_spec\.",
    re.IGNORECASE,
)
DOC_PATTERNS = re.compile(
    r"(^|[/\\])(docs?|documentation)([/\\]|$)|readme|\.md$",
    re.IGNORECASE,
)


def detect_label(first_line, files):
    lowered = first_line.lower()

    for pattern, label in CONVENTIONAL_PREFIXES:
        if re.match(pattern, lowered):
            return label

    m = re.match(r"^:[a-z_]+:", lowered)
    if m and m.group() in GITMOJI_MAP:
        return GITMOJI_MAP[m.group()]

    _all_docs = all(DOC_PATTERNS.search(f.get("filename", "")) for f in files)
    _all_tests = all(TEST_PATTERNS.search(f.get("filename", "")) for f in files)

    starts = first_line.split()[0].lower() if first_line.split() else ""

    if re.match(r"^revert\b", lowered) or re.match(r"^rollback\b", lowered):
        return "revert"

    if re.match(r"^fix\b", lowered) or re.match(r"^correct\b", lowered):
        if re.search(r"\blint", lowered):
            return "chore"
        if re.search(r"\btypo", lowered):
            return "docs"
        if re.search(r"\bformat", lowered):
            return "style"
        if _all_docs:
            return "docs"
        return "bugfix"

    if re.match(r"^crash\b", lowered) or re.match(r"^broken\b", lowered):
        return "bugfix"

    if re.match(r"^(docs?|readme|changelog)\b", lowered):
        return "docs"

    if re.match(r"^(add|new|support|implement|introduce|expose|allow|enable)\b", lowered):
        return "feature"

    if re.match(r"^(remove|cleanup|deprecat|rename|simplif|extract|split|decoupl|migrat)\b", lowered):
        if re.search(r"\btest", lowered) and _all_tests:
            return "test"
        if _all_docs:
            return "docs"
        return "refactor"

    if re.match(r"^updat", lowered) or re.match(r"^(bump|roll|upgrade|downgrade|rev|pin)\b", lowered):
        if re.search(r"\bdep(s|endenc)", lowered):
            return "build"
        return "chore"

    if re.match(r"^(test|spec)\b", lowered):
        return "test"

    if re.match(r"^(format|style|prettier|eslint|beautif)\b", lowered):
        return "style"

    if re.match(r"^(perf|optimize|perform)\b", lowered):
        return "perf"

    if re.search(r"\bbump\b", lowered) and re.search(r"\*", first_line):
        return "chore"

    if re.search(r"\b(crash|corrupt|leak|deadlock|hang|freeze|panic)\b", lowered):
        return "bugfix"
    if re.search(r"\b(prevent|avoid|guard)\b", lowered):
        return "bugfix"

    if re.search(r"\b(cleanup|clean.up|tidy|polish|housekeep)\b", lowered):
        return "refactor"
    if re.search(r"\brenam|mov(e|ing)\b", lowered):
        return "refactor"
    if re.search(r"\brefactor|restruct|redesign|rewrite|overhaul|rework", lowered):
        return "refactor"

    if _all_docs and files:
        return "docs"
    if _all_tests and files:
        return "test"

    return None


def strip_prefix(text):
    text = STRIP_PREFIX_RE.sub("", text)
    text = STRIP_GITMOJI_RE.sub("", text)
    return text.strip().lstrip(",").strip()


def count_categories(files):
    tests = docs = source = 0
    for f in files:
        fn = f.get("filename", "")
        if TEST_PATTERNS.search(fn):
            tests += 1
        if DOC_PATTERNS.search(fn):
            docs += 1
        if any(fn.endswith(ext) for ext in SOURCE_EXTENSIONS):
            source += 1
    return tests, docs, source


def has_tests(files):
    return any(TEST_PATTERNS.search(f.get("filename", "")) for f in files)


def has_docs(files):
    return any(DOC_PATTERNS.search(f.get("filename", "")) for f in files)


def get_extensions(files):
    exts = set()
    for f in files:
        fn = f.get("filename", "")
        if "." in fn:
            exts.add(fn.rsplit(".", 1)[1].lower())
    return sorted(exts)


def get_directories(files):
    dirs = set()
    for f in files:
        fn = f.get("filename", "")
        parts = fn.replace("\\", "/").split("/")
        if len(parts) > 1:
            dirs.add(parts[0])
    return sorted(dirs)


INPUT = "commits.jsonl"
OUTPUT = "dataset.jsonl"

if __name__ == "__main__":
    seen = set()
    labels = Counter()
    total = 0
    kept = 0

    with open(INPUT, encoding="utf-8") as f_in, open(
        OUTPUT, "w", encoding="utf-8"
    ) as f_out:
        for line in f_in:
            c = json.loads(line)
            total += 1
            msg = c.get("message", "")
            sha = c.get("sha", "")
            if sha in seen:
                continue
            seen.add(sha)

            files = c.get("files") or []
            first_line = msg.split("\n")[0].strip()
            label = detect_label(first_line, files)
            if label is None:
                continue

            stats = c.get("stats") or {}
            changed_tests, changed_docs, changed_source = count_categories(files)

            item = {
                "text": strip_prefix(first_line),
                "files_count": len(files),
                "additions": stats.get("additions", 0),
                "deletions": stats.get("deletions", 0),
                "changed_tests": changed_tests,
                "changed_docs": changed_docs,
                "changed_source": changed_source,
                "has_tests": has_tests(files),
                "has_docs": has_docs(files),
                "extensions": get_extensions(files),
                "directories": get_directories(files),
                "label": label,
            }
            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
            labels[label] += 1
            kept += 1

    print(f"Total commits read: {total}")
    print(f"Kept (with label): {kept} ({kept/total*100:.1f}%)")
    print(f"Output: {OUTPUT}")
    print()
    for label, count in labels.most_common():
        print(f"  {label:>10}: {count:>5}  ({count/kept*100:5.1f}%)")

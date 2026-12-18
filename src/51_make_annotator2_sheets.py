"""Create shuffled, label-blank copies of the two researcher audit sheets."""
import os
import random
import re


SEED = 7
HEAD_RE = re.compile(r"^=== AUDIT (\d+) \(id=(\d+)\) ===$", re.M)
FIELDS = ("QUESTION:", "PASSAGE:", "GOLD:", "ANSWER:")
BLANK_LABEL = "LABEL: supported= correct= abstained="
RESEARCHER_LABEL_PATTERNS = (
    "supported=FULL",
    "supported=NONE",
    "supported=PARTIAL",
    "abstained=yes",
    "abstained=no",
)
SHEETS = (
    (
        os.path.join("data", "labeling", "audit", "audit_sheet.txt"),
        os.path.join(
            "data", "labeling", "audit_annotator2", "tamil_sheet.txt"),
        60,
    ),
    (
        os.path.join("data", "labeling_tanglish", "audit", "audit_sheet.txt"),
        os.path.join(
            "data", "labeling", "audit_annotator2", "tanglish_sheet.txt"),
        40,
    ),
)


def parse_sheet(path):
    with open(path, "r", encoding="utf-8") as file:
        text = file.read()
    matches = list(HEAD_RE.finditer(text))
    blocks = []
    for index, match in enumerate(matches):
        end = (matches[index + 1].start()
               if index + 1 < len(matches) else len(text))
        body = text[match.end():end]
        blocks.append({
            "audit_no": int(match.group(1)),
            "id": int(match.group(2)),
            "lines": body.splitlines(),
        })
    return blocks


def make_blank_sheet(source, destination, expected_count):
    blocks = parse_sheet(source)
    if len(blocks) != expected_count:
        raise ValueError(
            f"Expected {expected_count} blocks in {source}, found {len(blocks)}")
    if len({block["audit_no"] for block in blocks}) != expected_count:
        raise ValueError(f"Duplicate audit numbers in {source}")
    if {block["audit_no"] for block in blocks} != set(
            range(1, expected_count + 1)):
        raise ValueError(
            f"Audit numbers in {source} must be 1 through {expected_count}")

    blank_blocks = []
    for block in sorted(blocks, key=lambda item: item["audit_no"]):
        kept_lines = []
        seen_fields = {field: 0 for field in FIELDS}
        label_count = 0
        for line in block["lines"]:
            stripped = line.strip()
            upper = stripped.upper()
            if upper.startswith("LABEL:"):
                label_count += 1
                kept_lines.append(BLANK_LABEL)
            else:
                field = next(
                    (name for name in FIELDS if upper.startswith(name)), None)
                if field is not None:
                    seen_fields[field] += 1
                    kept_lines.append(line)
        if label_count != 1:
            raise ValueError(
                f"Expected one LABEL line in audit block {block['audit_no']}")
        if any(count != 1 for count in seen_fields.values()):
            raise ValueError(
                f"Expected one QUESTION, PASSAGE, GOLD, and ANSWER in "
                f"audit block {block['audit_no']}")
        blank_blocks.append((block["id"], kept_lines))

    random.Random(SEED).shuffle(blank_blocks)
    output_blocks = []
    for audit_no, (item_id, lines) in enumerate(blank_blocks, start=1):
        output_blocks.append(
            f"=== AUDIT {audit_no} (id={item_id}) ===\n"
            + "\n".join(lines)
        )
    text = "\n\n".join(output_blocks) + "\n"

    lower_text = text.lower()
    hit_counts = {
        pattern: lower_text.count(pattern.lower())
        for pattern in RESEARCHER_LABEL_PATTERNS
    }
    if any(hit_counts.values()):
        raise ValueError("Researcher label values remain in blank sheet")
    metadata_markers = (
        "stratum:", "retrieval:", "judge:", "rationale:",
        "hit_at_1:", "top1_score:", "passage_answers_question:",
    )
    if any(marker in lower_text for marker in metadata_markers):
        raise ValueError("Judge, stratum, or retrieval metadata remains")
    if text.count(BLANK_LABEL) != expected_count:
        raise ValueError("Blank LABEL line count does not match item count")

    os.makedirs(os.path.dirname(destination), exist_ok=True)
    with open(destination, "w", encoding="utf-8") as file:
        file.write(text)
    return len(output_blocks), hit_counts


def main():
    existing = [destination for _, destination, _ in SHEETS
                if os.path.exists(destination)]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite annotator sheets: "
            + ", ".join(existing))
    for source, destination, expected_count in SHEETS:
        count, hit_counts = make_blank_sheet(
            source, destination, expected_count)
        print(f"{destination}: items={count}")
        for pattern, hits in hit_counts.items():
            print(f"  {pattern}: {hits}")
        print("  judge/stratum/retrieval metadata lines: 0")


if __name__ == "__main__":
    main()

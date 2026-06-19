from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from normalize import normalize_text


@dataclass(frozen=True)
class GhigliottinaExample:
    id: int
    hints: tuple[str, str, str, str, str]
    solution: str
    description: str
    ttg: bool

    @property
    def normalized_hints(self) -> tuple[str, str, str, str, str]:
        return tuple(normalize_text(hint) for hint in self.hints)

    @property
    def normalized_solution(self) -> str:
        return normalize_text(self.solution)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_examples(path: Path) -> list[GhigliottinaExample]:
    examples = []
    for row in load_jsonl(path):
        examples.append(
            GhigliottinaExample(
                id=int(row["id"]),
                hints=(
                    row["hint1"],
                    row["hint2"],
                    row["hint3"],
                    row["hint4"],
                    row["hint5"],
                ),
                solution=row["sol"],
                description=row.get("desc", ""),
                ttg=bool(row.get("ttg", False)),
            )
        )
    return examples


def train_validation_split(
    examples: list[GhigliottinaExample], validation_ratio: float = 0.2
) -> tuple[list[GhigliottinaExample], list[GhigliottinaExample]]:
    ordered = sorted(examples, key=lambda item: item.id)
    val_size = int(round(len(ordered) * validation_ratio))
    validation = ordered[:val_size]
    train = ordered[val_size:]
    return train, validation

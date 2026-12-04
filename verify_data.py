"""Проверка точного входного CSV, правомерно полученного для локального запуска."""

import csv
import hashlib
import io
import sys
from pathlib import Path


EXPECTED = {'titanic.csv': ('7d118fef8b6ccf7f81111877bc388536f7b1e498a655e3d649d19aaa010e9f6f', 891), 'test.csv': ('56023b9948236f3c7a1c9448fcf418b283e109ef177fa8c7e069158dd7dd52b2', 418)}
COMMON = "PassengerId,Pclass,Name,Sex,Age,SibSp,Parch,Ticket,Fare,Cabin,Embarked".split(",")


def main():
    folder = Path(__file__).resolve().parent / "data"
    errors = 0
    for name, (digest, expected_count) in EXPECTED.items():
        path = folder / name
        if not path.is_file():
            print(f"Отсутствует data/{name}. См. DATA_RIGHTS.md.", file=sys.stderr)
            errors += 1
            continue
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != digest:
            print(f"SHA-256 файла data/{name} не совпадает. См. DATA_RIGHTS.md.", file=sys.stderr)
            errors += 1
            continue
        header = COMMON.copy()
        if name == "titanic.csv":
            header.insert(1, "Survived")
        with io.StringIO(contents.decode("utf-8-sig"), newline="") as stream:
            rows = csv.reader(stream)
            actual_header = next(rows, [])
            widths = [len(row) for row in rows]
        if actual_header != header or len(widths) != expected_count or any(width != len(header) for width in widths):
            print(f"Неожиданная структура data/{name}.", file=sys.stderr)
            errors += 1
            continue
        print(f"data/{name}: SHA-256 совпадает, {len(widths)} строк, {len(header)} столбцов.")
    return int(errors != 0)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Export upstream BEAM parquet files into the exported/conv_*.json layout expected by beam/log.ts and beam/icl.ts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def export_parquet(parquet_path: Path, out_dir: Path) -> int:
    table = pq.read_table(parquet_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = table.to_pylist()
    for idx, row in enumerate(rows, 1):
        conv_id = str(row.get("conversation_id") or row.get("id") or idx)
        raw_chat = row.get("chat") or row.get("turns") or []
        if isinstance(raw_chat, str):
            raw_chat = json.loads(raw_chat)
        turns = []
        seq = 0
        if isinstance(raw_chat, list) and raw_chat and isinstance(raw_chat[0], dict) and "turns" in raw_chat[0]:
            for batch in raw_chat:
                batch_num = int(batch.get("batch_number", 0))
                anchor = str(batch.get("time_anchor", ""))
                for pair in batch.get("turns", []):
                    for msg in pair if isinstance(pair, list) else [pair]:
                        seq += 1
                        turns.append({
                            "seq": seq,
                            "plan": str(msg.get("plan", f"{batch_num},1")),
                            "batch": batch_num,
                            "timeAnchor": anchor,
                            "role": str(msg.get("role", "user")),
                            "content": str(msg.get("content", "")),
                        })
        else:
            for msg in raw_chat:
                seq += 1
                turns.append({
                    "seq": int(msg.get("seq", seq)),
                    "plan": str(msg.get("plan", "1,1")),
                    "batch": int(msg.get("batch", 1)),
                    "timeAnchor": str(msg.get("timeAnchor", msg.get("time_anchor", ""))),
                    "role": str(msg.get("role", "user")),
                    "content": str(msg.get("content", "")),
                })

        raw_qs = row.get("probing_questions") or row.get("questions") or {}
        if isinstance(raw_qs, str):
            raw_qs = json.loads(raw_qs)
        questions = []
        if isinstance(raw_qs, dict):
            for cat, qlist in raw_qs.items():
                for qi, q in enumerate(qlist or []):
                    item = dict(q)
                    item.setdefault("category", cat)
                    item.setdefault("qid", f"{conv_id}_{cat}_{qi:03d}")
                    questions.append(item)
        elif isinstance(raw_qs, list):
            for qi, q in enumerate(raw_qs):
                item = dict(q)
                cat = str(item.get("category", "general"))
                item.setdefault("qid", f"{conv_id}_{cat}_{qi:03d}")
                questions.append(item)

        out_path = out_dir / f"conv_{conv_id}.json"
        out_path.write_text(
            json.dumps({"conversation_id": conv_id, "turns": turns, "questions": questions}, ensure_ascii=False),
            encoding="utf-8",
        )
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert BEAM parquet to exported/conv_*.json")
    parser.add_argument("--parquet", required=True, type=Path, help="Path to BEAM parquet file (e.g. 100K.parquet)")
    parser.add_argument("--out", required=True, type=Path, help="Output directory (e.g. datasets/beam/100k/exported)")
    args = parser.parse_args()
    count = export_parquet(args.parquet, args.out)
    print(f"Exported {count} conversations to {args.out}")


if __name__ == "__main__":
    main()

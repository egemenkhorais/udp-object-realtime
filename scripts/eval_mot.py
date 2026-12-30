from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation import evaluate_dataset, evaluate_sequence, format_metrics_markdown


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VisDrone-MOT Ground-Truth Evaluator (HOTA, MOTA, IDF1, IDSW)")
    p.add_argument("--gt", type=Path, required=True, help="VisDrone-MOT annotation .txt dosyası veya klasörü")
    p.add_argument("--pred", type=Path, required=True, help="MOT prediction .txt dosyası veya klasörü")
    p.add_argument("--iou", type=float, default=0.5, help="CLEAR-MOT / IDF1 IoU eşiği")
    p.add_argument("--min-conf", type=float, default=0.0, help="Tahmin güven eşiği")
    p.add_argument("--scale-x", type=float, default=1.0, help="GT X ölçek katsayısı (resize durumunda)")
    p.add_argument("--scale-y", type=float, default=1.0, help="GT Y ölçek katsayısı (resize durumunda)")
    p.add_argument("--output", type=Path, default=None, help="JSON rapor çıktı yolu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.gt.is_dir() and args.pred.is_dir():
        res = evaluate_dataset(args.gt, args.pred, iou_thresh=args.iou, min_conf=args.min_conf)
        table = format_metrics_markdown(res["sequences"] + [res["overall"]])
        payload = res
    elif args.gt.is_file() and args.pred.is_file():
        seq_res = evaluate_sequence(
            args.gt,
            args.pred,
            iou_thresh=args.iou,
            min_conf=args.min_conf,
            scale_x=args.scale_x,
            scale_y=args.scale_y,
        )
        table = format_metrics_markdown([seq_res])
        payload = {"overall": seq_res, "sequences": [seq_res]}
    else:
        raise ValueError("--gt ve --pred ikisi de dosya veya ikisi de klasör olmalıdır.")

    print(table)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nRapor kaydedildi: {args.output}")


if __name__ == "__main__":
    main()

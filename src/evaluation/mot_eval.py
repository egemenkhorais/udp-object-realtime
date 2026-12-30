from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except ImportError:  # pragma: no cover
    _scipy_lsa = None


VALID_VISDRONE_CATEGORIES = set(range(1, 11))  # 1..10 -> 0..9


def _linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if _scipy_lsa is not None:
        return _scipy_lsa(cost_matrix)
    # Pure-NumPy greedy fallback when SciPy is unavailable
    n_rows, n_cols = cost_matrix.shape
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    flat_order = np.argsort(cost_matrix, axis=None)
    rows_out: list[int] = []
    cols_out: list[int] = []
    for idx in flat_order:
        r, c = divmod(int(idx), n_cols)
        if r in used_rows or c in used_cols:
            continue
        used_rows.add(r)
        used_cols.add(c)
        rows_out.append(r)
        cols_out.append(c)
        if len(rows_out) == min(n_rows, n_cols):
            break
    return np.array(rows_out, dtype=np.int64), np.array(cols_out, dtype=np.int64)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Computes pairwise IoU for boxes in (x1, y1, x2, y2) format."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = boxes_a.astype(np.float64)
    b = boxes_b.astype(np.float64)

    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def load_visdrone_mot_gt(
    gt_path: str | Path,
    valid_categories: set[int] | None = None,
    min_frame_id: int | None = None,
    max_frame_id: int | None = None,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Loads VisDrone-MOT GT file:
      <frame_id>,<track_id>,<x>,<y>,<w>,<h>,<score>,<category>,<trunc>,<occ>
    Filters score == 0 and categories outside 1..10 (mapped to 0..9).
    Returns: {frame_id (1-indexed): (track_ids, xyxy_boxes, class_ids)}.
    """
    cats = valid_categories if valid_categories is not None else VALID_VISDRONE_CATEGORIES
    per_frame: dict[int, list[tuple[int, float, float, float, float, int]]] = defaultdict(list)

    path = Path(gt_path)
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip().rstrip(",")
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 8:
                continue
            frame_id = int(float(parts[0]))
            if min_frame_id is not None and frame_id < min_frame_id:
                continue
            if max_frame_id is not None and frame_id > max_frame_id:
                continue
            track_id = int(float(parts[1]))
            x, y, w, h = map(float, parts[2:6])
            score = int(float(parts[6]))
            category = int(float(parts[7]))
            if score == 0 or category not in cats or w <= 0.0 or h <= 0.0:
                continue
            x1 = x * scale_x
            y1 = y * scale_y
            x2 = (x + w) * scale_x
            y2 = (y + h) * scale_y
            per_frame[frame_id].append((track_id, x1, y1, x2, y2, category - 1))

    return _pack_frames(per_frame)


def load_mot_predictions(
    pred_path: str | Path,
    min_conf: float = 0.0,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Loads standard MOT prediction file:
      <frame_id>,<track_id>,<x>,<y>,<w>,<h>,<conf>,<cls_id>,-1,-1
    Returns: {frame_id (1-indexed): (track_ids, xyxy_boxes, class_ids)}.
    """
    per_frame: dict[int, list[tuple[int, float, float, float, float, int]]] = defaultdict(list)
    path = Path(pred_path)
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip().rstrip(",")
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            frame_id = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x, y, w, h = map(float, parts[2:6])
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            cls_id = int(float(parts[7])) if len(parts) > 7 else -1
            if conf < min_conf or w <= 0.0 or h <= 0.0 or track_id < 0:
                continue
            per_frame[frame_id].append((track_id, x, y, x + w, y + h, cls_id))

    return _pack_frames(per_frame)


def write_mot_predictions(
    pred_path: str | Path,
    rows: list[tuple[int, int, float, float, float, float, float, int]],
) -> None:
    """
    Writes MOT predictions: (frame_id_1idx, track_id, x1, y1, x2, y2, conf, cls_id).
    """
    out = Path(pred_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for fid, tid, x1, y1, x2, y2, conf, cls_id in rows:
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        lines.append(f"{fid},{tid},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.4f},{cls_id},-1,-1")
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _pack_frames(
    per_frame: dict[int, list[tuple[int, float, float, float, float, int]]],
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    packed: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for fid, items in per_frame.items():
        arr = np.array(items, dtype=np.float64)
        tids = arr[:, 0].astype(np.int64)
        boxes = arr[:, 1:5]
        cids = arr[:, 5].astype(np.int64)
        packed[fid] = (tids, boxes, cids)
    return packed


def _eval_clear_mot(
    gt_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    pred_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    all_frame_ids: list[int],
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    tp = 0
    fp = 0
    fn = 0
    idsw = 0
    frag = 0
    total_gt = 0
    iou_sum = 0.0

    last_match: dict[int, int] = {}
    was_tracked: dict[int, bool] = {}

    for fid in all_frame_ids:
        g_entry = gt_frames.get(fid)
        p_entry = pred_frames.get(fid)
        g_ids = g_entry[0] if g_entry is not None else np.empty(0, dtype=np.int64)
        g_boxes = g_entry[1] if g_entry is not None else np.empty((0, 4), dtype=np.float64)
        p_ids = p_entry[0] if p_entry is not None else np.empty(0, dtype=np.int64)
        p_boxes = p_entry[1] if p_entry is not None else np.empty((0, 4), dtype=np.float64)

        total_gt += len(g_ids)
        if len(g_ids) == 0:
            fp += len(p_ids)
            continue
        if len(p_ids) == 0:
            fn += len(g_ids)
            for gid in g_ids:
                was_tracked[int(gid)] = False
            continue

        iou = compute_iou_matrix(g_boxes, p_boxes)
        matched_g: set[int] = set()
        matched_p: set[int] = set()
        pairs: list[tuple[int, int, float]] = []

        # Step 1: Carry over previous matches when IoU >= threshold (CLEAR-MOT rule)
        g_id_to_idx = {int(gid): i for i, gid in enumerate(g_ids)}
        p_id_to_idx = {int(pid): j for j, pid in enumerate(p_ids)}
        for gid_int, gi in g_id_to_idx.items():
            prev_pid = last_match.get(gid_int)
            if prev_pid is not None and prev_pid in p_id_to_idx:
                pj = p_id_to_idx[prev_pid]
                if iou[gi, pj] >= iou_thresh and pj not in matched_p:
                    matched_g.add(gi)
                    matched_p.add(pj)
                    pairs.append((gi, pj, float(iou[gi, pj])))

        # Step 2: Hungarian matching on remaining detections
        rem_g = [i for i in range(len(g_ids)) if i not in matched_g]
        rem_p = [j for j in range(len(p_ids)) if j not in matched_p]
        if rem_g and rem_p:
            sub_iou = iou[np.ix_(rem_g, rem_p)]
            cost = np.where(sub_iou >= iou_thresh, 1.0 - sub_iou, 1e6)
            row_ind, col_ind = _linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < 1e5:
                    gi = rem_g[int(r)]
                    pj = rem_p[int(c)]
                    matched_g.add(gi)
                    matched_p.add(pj)
                    pairs.append((gi, pj, float(iou[gi, pj])))

        cur_matched_gids: set[int] = set()
        for gi, pj, sim in pairs:
            gid_int = int(g_ids[gi])
            pid_int = int(p_ids[pj])
            cur_matched_gids.add(gid_int)
            tp += 1
            iou_sum += sim

            if gid_int in last_match:
                if last_match[gid_int] != pid_int:
                    idsw += 1
                if not was_tracked.get(gid_int, True):
                    frag += 1
            last_match[gid_int] = pid_int
            was_tracked[gid_int] = True

        for gi in range(len(g_ids)):
            gid_int = int(g_ids[gi])
            if gid_int not in cur_matched_gids:
                if gid_int in was_tracked:
                    was_tracked[gid_int] = False

        fn += len(g_ids) - len(matched_g)
        fp += len(p_ids) - len(matched_p)

    mota = 1.0 - (fn + fp + idsw) / max(total_gt, 1)
    motp = iou_sum / max(tp, 1) if tp > 0 else 0.0
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "MOTA": float(mota),
        "MOTP": float(motp),
        "Precision": float(precision),
        "Recall": float(recall),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "IDSW": int(idsw),
        "Frag": int(frag),
        "num_gt": int(total_gt),
    }


def _eval_idf1(
    gt_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    pred_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    all_frame_ids: list[int],
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    gt_ids_all = sorted({int(gid) for f in gt_frames.values() for gid in f[0]})
    pr_ids_all = sorted({int(pid) for f in pred_frames.values() for pid in f[0]})

    gt_counts = defaultdict(int)
    pr_counts = defaultdict(int)
    for f in gt_frames.values():
        for gid in f[0]:
            gt_counts[int(gid)] += 1
    for f in pred_frames.values():
        for pid in f[0]:
            pr_counts[int(pid)] += 1

    total_gt = sum(gt_counts.values())
    total_pr = sum(pr_counts.values())
    if total_gt == 0 or total_pr == 0:
        return {"IDF1": 0.0, "IDP": 0.0, "IDR": 0.0, "IDTP": 0, "IDFP": total_pr, "IDFN": total_gt}

    g_map = {gid: i for i, gid in enumerate(gt_ids_all)}
    p_map = {pid: j for j, pid in enumerate(pr_ids_all)}
    n_g, n_p = len(gt_ids_all), len(pr_ids_all)

    # Number of frames where (gid, pid) overlap with IoU >= thresh
    id_tp_mat = np.zeros((n_g, n_p), dtype=np.int64)
    for fid in all_frame_ids:
        g_entry = gt_frames.get(fid)
        p_entry = pred_frames.get(fid)
        if g_entry is None or p_entry is None:
            continue
        g_ids, g_boxes, _ = g_entry
        p_ids, p_boxes, _ = p_entry
        if len(g_ids) == 0 or len(p_ids) == 0:
            continue
        iou = compute_iou_matrix(g_boxes, p_boxes)
        ys, xs = np.where(iou >= iou_thresh)
        for gi, pj in zip(ys, xs):
            id_tp_mat[g_map[int(g_ids[gi])], p_map[int(p_ids[pj])]] += 1

    # Cost matrix per Ristani et al. (2016): IDFP + IDFN = |G| + |P| - 2 * IDTP
    g_len_vec = np.array([gt_counts[gid] for gid in gt_ids_all], dtype=np.float64)
    p_len_vec = np.array([pr_counts[pid] for pid in pr_ids_all], dtype=np.float64)

    # Full assignment matrix padded to allow unmatching
    size = n_g + n_p
    cost = np.zeros((size, size), dtype=np.float64)
    # Top-left: matching gt_i to pr_j
    cost[:n_g, :n_p] = g_len_vec[:, None] + p_len_vec[None, :] - 2.0 * id_tp_mat
    # Top-right: gt_i unmatched
    cost[:n_g, n_p:] = 1e9
    np.fill_diagonal(cost[:n_g, n_p:], g_len_vec)
    # Bottom-left: pr_j unmatched
    cost[n_g:, :n_p] = 1e9
    np.fill_diagonal(cost[n_g:, :n_p], p_len_vec)

    row_ind, col_ind = _linear_sum_assignment(cost)
    idtp = 0
    for r, c in zip(row_ind, col_ind):
        if r < n_g and c < n_p:
            idtp += int(id_tp_mat[r, c])

    idfp = total_pr - idtp
    idfn = total_gt - idtp
    idp = idtp / max(idtp + idfp, 1)
    idr = idtp / max(idtp + idfn, 1)
    idf1 = (2.0 * idtp) / max(total_gt + total_pr, 1)
    return {
        "IDF1": float(idf1),
        "IDP": float(idp),
        "IDR": float(idr),
        "IDTP": int(idtp),
        "IDFP": int(idfp),
        "IDFN": int(idfn),
    }


def _eval_hota(
    gt_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    pred_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    all_frame_ids: list[int],
) -> dict[str, float]:
    """
    Exact HOTA implementation (Luiten et al., IJCV 2021) over
    alpha = 0.05, 0.10, ..., 0.95.
    """
    alphas = np.arange(0.05, 0.99, 0.05)
    num_a = len(alphas)

    gt_ids_all = sorted({int(gid) for f in gt_frames.values() for gid in f[0]})
    pr_ids_all = sorted({int(pid) for f in pred_frames.values() for pid in f[0]})
    n_g, n_p = len(gt_ids_all), len(pr_ids_all)

    total_gt = sum(len(f[0]) for f in gt_frames.values())
    total_pr = sum(len(f[0]) for f in pred_frames.values())
    if total_gt == 0 or total_pr == 0 or n_g == 0 or n_p == 0:
        return {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "LocA": 0.0}

    g_map = {gid: i for i, gid in enumerate(gt_ids_all)}
    p_map = {pid: j for j, pid in enumerate(pr_ids_all)}

    gt_id_count = np.zeros(n_g, dtype=np.float64)
    pr_id_count = np.zeros(n_p, dtype=np.float64)
    for f in gt_frames.values():
        for gid in f[0]:
            gt_id_count[g_map[int(gid)]] += 1.0
    for f in pred_frames.values():
        for pid in f[0]:
            pr_id_count[p_map[int(pid)]] += 1.0

    # Per-frame precomputation of IoUs and global potential matches
    # (for speed, accumulate pairwise match counts across all alphas)
    tp_a = np.zeros(num_a, dtype=np.float64)
    fn_a = np.zeros(num_a, dtype=np.float64)
    fp_a = np.zeros(num_a, dtype=np.float64)
    loc_a_sum = np.zeros(num_a, dtype=np.float64)
    potential_matches_a = np.zeros((num_a, n_g, n_p), dtype=np.float64)

    # First pass: global potential_matches_count weighted by IoU (fast approximation check? No, exact per-alpha!)
    frame_cache = []
    for fid in all_frame_ids:
        g_entry = gt_frames.get(fid)
        p_entry = pred_frames.get(fid)
        g_len = len(g_entry[0]) if g_entry is not None else 0
        p_len = len(p_entry[0]) if p_entry is not None else 0
        if g_len == 0 or p_len == 0:
            fn_a += g_len
            fp_a += p_len
            continue
        g_idx = np.array([g_map[int(gid)] for gid in g_entry[0]], dtype=np.int64)
        p_idx = np.array([p_map[int(pid)] for pid in p_entry[0]], dtype=np.int64)
        sim = compute_iou_matrix(g_entry[1], p_entry[1])
        frame_cache.append((g_idx, p_idx, sim))

    # Build global similarity accumulator to break ties per HOTA reference spec
    global_sim = np.zeros((n_g, n_p), dtype=np.float64)
    for g_idx, p_idx, sim in frame_cache:
        global_sim[np.ix_(g_idx, p_idx)] += sim
    denom_global = gt_id_count[:, None] + pr_id_count[None, :] - global_sim
    global_align = np.where(denom_global > 0, global_sim / denom_global, 0.0)

    matches_a = [np.zeros((n_g, n_p), dtype=np.float64) for _ in range(num_a)]
    for ai, alpha in enumerate(alphas):
        for g_idx, p_idx, sim in frame_cache:
            score = global_align[np.ix_(g_idx, p_idx)] * sim
            # Only consider pairs meeting threshold alpha
            valid = sim >= alpha - 1e-12
            if not np.any(valid):
                fn_a[ai] += len(g_idx)
                fp_a[ai] += len(p_idx)
                continue
            cost = np.where(valid, -score, 1e6)
            r_ind, c_ind = _linear_sum_assignment(cost)
            matched = 0
            for r, c in zip(r_ind, c_ind):
                if valid[r, c]:
                    matched += 1
                    matches_a[ai][g_idx[r], p_idx[c]] += 1.0
                    loc_a_sum[ai] += sim[r, c]
            tp_a[ai] += matched
            fn_a[ai] += len(g_idx) - matched
            fp_a[ai] += len(p_idx) - matched

    det_a_arr = np.zeros(num_a, dtype=np.float64)
    ass_a_arr = np.zeros(num_a, dtype=np.float64)
    loc_a_arr = np.zeros(num_a, dtype=np.float64)
    for ai in range(num_a):
        tp = tp_a[ai]
        if tp == 0:
            continue
        det_a_arr[ai] = tp / max(tp + fn_a[ai] + fp_a[ai], 1e-12)
        loc_a_arr[ai] = loc_a_sum[ai] / tp
        mc = matches_a[ai]
        denom_ass = gt_id_count[:, None] + pr_id_count[None, :] - mc
        ass_iou = np.where(denom_ass > 0, mc / denom_ass, 0.0)
        ass_a_arr[ai] = float((mc * ass_iou).sum() / tp)

    hota_arr = np.sqrt(det_a_arr * ass_a_arr)
    return {
        "HOTA": float(np.mean(hota_arr)),
        "DetA": float(np.mean(det_a_arr)),
        "AssA": float(np.mean(ass_a_arr)),
        "LocA": float(np.mean(loc_a_arr)),
    }


def evaluate_arrays(
    gt_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    pred_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    all_frame_ids = sorted(set(gt_frames.keys()) | set(pred_frames.keys()))
    clear = _eval_clear_mot(gt_frames, pred_frames, all_frame_ids, iou_thresh=iou_thresh)
    idf1 = _eval_idf1(gt_frames, pred_frames, all_frame_ids, iou_thresh=iou_thresh)
    hota = _eval_hota(gt_frames, pred_frames, all_frame_ids)
    return {
        "num_frames": len(all_frame_ids),
        **hota,
        **clear,
        **idf1,
    }


def evaluate_sequence(
    gt_path: str | Path,
    pred_path: str | Path,
    iou_thresh: float = 0.5,
    min_conf: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> dict[str, Any]:
    gt_frames = load_visdrone_mot_gt(gt_path, scale_x=scale_x, scale_y=scale_y)
    pred_frames = load_mot_predictions(pred_path, min_conf=min_conf)
    metrics = evaluate_arrays(gt_frames, pred_frames, iou_thresh=iou_thresh)
    metrics["sequence"] = Path(gt_path).stem
    return metrics


def evaluate_dataset(
    gt_dir: str | Path,
    pred_dir: str | Path,
    iou_thresh: float = 0.5,
    min_conf: float = 0.0,
) -> dict[str, Any]:
    gt_root = Path(gt_dir)
    pred_root = Path(pred_dir)
    seq_results: list[dict[str, Any]] = []

    for gt_file in sorted(gt_root.glob("*.txt")):
        pred_file = pred_root / gt_file.name
        if not pred_file.exists():
            continue
        seq_results.append(
            evaluate_sequence(gt_file, pred_file, iou_thresh=iou_thresh, min_conf=min_conf)
        )

    if not seq_results:
        raise FileNotFoundError(f"Eşleşen GT/pred çifti bulunamadı: gt={gt_root}, pred={pred_root}")

    weights = np.array([max(r["num_gt"], 1) for r in seq_results], dtype=np.float64)
    weights /= weights.sum()

    agg_keys = ["HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1", "IDP", "IDR", "Precision", "Recall"]
    overall: dict[str, Any] = {"sequence": "OVERALL", "num_sequences": len(seq_results)}
    for k in agg_keys:
        overall[k] = float(sum(w * r[k] for w, r in zip(weights, seq_results)))
    for k in ["TP", "FP", "FN", "IDSW", "Frag", "IDTP", "IDFP", "IDFN", "num_gt", "num_frames"]:
        overall[k] = int(sum(r[k] for r in seq_results))

    return {"overall": overall, "sequences": seq_results}


def format_metrics_markdown(results: list[dict[str, Any]]) -> str:
    header = (
        "| Sequence | HOTA | DetA | AssA | MOTA | IDF1 | Prec | Rec | IDSW | Frag |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = []
    for r in results:
        rows.append(
            f"| `{r.get('sequence', 'seq')}` "
            f"| {r['HOTA']*100:.2f} "
            f"| {r['DetA']*100:.2f} "
            f"| {r['AssA']*100:.2f} "
            f"| {r['MOTA']*100:.2f} "
            f"| {r['IDF1']*100:.2f} "
            f"| {r['Precision']*100:.2f} "
            f"| {r['Recall']*100:.2f} "
            f"| {r['IDSW']} "
            f"| {r['Frag']} |"
        )
    return header + "\n" + "\n".join(rows)

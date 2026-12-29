from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel
import json
import logging


logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("yolo11-predictor")

# ---------------------------------------------------------------------------
# Class definitions matching your data.yaml
# ---------------------------------------------------------------------------
CLASS_NAMES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    80: "person",
    81: "car",
    82: "truck",
    83: "bus",
    84: "motorcycle",
    85: "red light",
    86: "green light",
    87: "stop sign",
    88: "no entry",
    89: "no overtaking",
    90: "speed limit 20",
    91: "speed limit 30",
    92: "speed limit 40",
    93: "speed limit 50",
    94: "speed limit 60",
    95: "speed limit 70",
    96: "speed limit 80",
    97: "speed limit 100",
    98: "speed limit 120",
    99: "no left turn",
    100: "no right turn",
    101: "no stopping",
    102: "no u-turn",
}

VEHICLE_CLS_IDS = { 2, 3, 5,7}
SPEED_LIMIT_BY_CLS = {
    90: 20, 91: 30, 92: 40, 93: 50, 94: 60,
    95: 70, 96: 80, 97: 100, 98: 120,
}


# ---------------------------------------------------------------------------
# Input / Output Schemas (Pydantic)
# ---------------------------------------------------------------------------
class Detection(BaseModel):
    cls_id: int
    conf: float
    bbox: List[float]                # [x1, y1, x2, y2]
    track_id: Optional[int] = None   # ByteTrack ID (needed for vehicles)


class FrameDetections(BaseModel):
    frame_idx: int
    timestamp: float                 # seconds (e.g., frame_idx / fps)
    detections: List[Detection]


class SuggestedViolation(BaseModel):
    violation_type: str
    track_id: int
    vehicle_type: str
    trigger_sign: str
    start_sec: float
    end_sec: float
    confidence_level: str            # "low" | "medium" | "high"
    evidence_frame: int
    evidence_bbox: List[float]
    reason: str


class AnalysisResult(BaseModel):
    suggested_violations: List[SuggestedViolation]
    detected_speed_limits_kmh: List[int]
    notes: List[str] = []


# ---------------------------------------------------------------------------
# Scene Configuration (all optional — improves accuracy when provided)
# ---------------------------------------------------------------------------
@dataclass
class SceneConfig:
    # Optional horizontal stop line Y-coordinate (pixels) for red light
    stop_line_y: Optional[float] = None
    # Optional polygon [(x, y), ...] marking a restricted "no entry" zone
    no_entry_polygon: Optional[List[Tuple[float, float]]] = None
    # Optional 3x3 homography matrix mapping image (x, y) -> ground meters (X, Y)
    homography_matrix: Optional[np.ndarray] = None

    # Tuning thresholds (normalized to vehicle bbox size so near/far stay consistent)
    min_sign_hits: int = 2
    sign_window_pad_sec: float = 2.0
    stop_speed_thresh: float = 0.15       # vehicle-lengths / sec considered "stopped"
    moving_speed_thresh: float = 0.55     # vehicle-lengths / sec considered "moving"
    min_stop_sign_sec: float = 1.0        # must stop >= 1.0s at a stop sign
    min_no_stopping_sec: float = 5.0      # stopped >= 5.0s triggers no-stopping
    speed_tolerance_kmh: float = 5.0


@dataclass
class TrackPoint:
    frame_idx: int
    t: float
    bbox: List[float]
    bx: float          # bottom-center x (ground contact point)
    by: float          # bottom-center y
    scale: float       # max(width, height) in px for scale-invariant thresholds
    conf: float
    cls_id: int


# ---------------------------------------------------------------------------
# Geometry & Signal Helpers
# ---------------------------------------------------------------------------
def _point_in_polygon(x: float, y: float, poly: Sequence[Tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-9) + x1):
            inside = not inside
    return inside


def _signed_angle_deg(v1: Tuple[float, float], v2: Tuple[float, float]) -> float:
    """Signed turn angle in degrees (image coords: x right, y down).
    Negative = driver's LEFT turn, Positive = driver's RIGHT turn, ~±180 = U-turn.
    """
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    return math.degrees(math.atan2(cross, dot))


def _norm_speeds(pts: List[TrackPoint]) -> List[Tuple[int, float, float]]:
    """Returns list of (index_in_pts, dt, speed_in_body_lengths_per_sec)."""
    out = []
    for i in range(1, len(pts)):
        dt = pts[i].t - pts[i - 1].t
        if dt <= 1e-6:
            continue
        dist = math.hypot(pts[i].bx - pts[i - 1].bx, pts[i].by - pts[i - 1].by)
        scale = max(0.5 * (pts[i].scale + pts[i - 1].scale), 1.0)
        out.append((i, dt, (dist / scale) / dt))
    return out


def _project_to_meters(H: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    vec = H @ np.array([x, y, 1.0], dtype=np.float64)
    w = vec[2] if abs(vec[2]) > 1e-9 else 1e-9
    return float(vec[0] / w), float(vec[1] / w)


# ---------------------------------------------------------------------------
# Main Violation Analyzer
# ---------------------------------------------------------------------------
class TrafficViolationAnalyzer:
    def __init__(self, config: Optional[SceneConfig] = None):
        self.cfg = config or SceneConfig()

    def analyze(self, frames: List[FrameDetections]) -> AnalysisResult:
        frames = sorted(frames, key=lambda f: f["frame_index"])

        # 1. Index sign/signal detections over time & build vehicle tracks
        sign_events: Dict[int, List[Tuple[float, List[float]]]] = defaultdict(list)
        tracks: Dict[int, List[TrackPoint]] = defaultdict(list)

        for f in frames:
            for d in f["objects"]:
                x1, y1, x2, y2 = d["bbox_xyxy"]
                """
                If vehicle objects thenF
                """
                if d["class_id"] in VEHICLE_CLS_IDS:
                    if d["track_id"] is None:
                        continue
                    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)

                    """
                    Use track id and track each object using this dictionary frame by frame
                    """
                    tracks[d["track_id"]].append(
                        TrackPoint(
                            frame_idx=f["frame_index"],
                            t=f["timestamp_sec"],
                            bbox=d["bbox_xyxy"],
                            bx=0.5 * (x1 + x2),
                            by=y2,
                            scale=max(w, h),
                            conf=d["confidence"],
                            cls_id=d["class_id"],
                        )
                    )
                elif d["class_id"] >= 85:  # traffic lights & signs
                    """
                    If it was sign even then track the timestamp for the event base on frame time stamp
                    """
                    sign_events[d["class_id"]].append((f["timestamp_sec"], d["bbox_xyxy"]))

        logger.info(json.dumps({
            "metric_type": "yolo11_video_inference",
            "message": "Tracking points all got",
        }))

        """
        What a specific sign detected between t0 and t1
        We will loop through the sign events dictionary to check this
        """
        def sign_active(cls_id: int, t0: float, t1: float, pad: Optional[float] = None) -> bool:
            p = self.cfg.sign_window_pad_sec if pad is None else pad
            hits = sum(1 for ts, _ in sign_events.get(cls_id, []) if (t0 - p) <= ts <= (t1 + p))
            return hits >= self.cfg.min_sign_hits

        """
        Is there a red hit , green hit within 0.6 secs from given timestamp t (this could be before or after t)
        """
        def is_red_light_at(t: float) -> bool:
            red_hits = sum(1 for ts, _ in sign_events.get(85, []) if abs(ts - t) <= 0.6)
            green_hits = sum(1 for ts, _ in sign_events.get(86, []) if abs(ts - t) <= 0.6)
            return red_hits >= 1 and red_hits > green_hits

        """
        What is most dominant vehicle class in the whole clip
        """

        def dominant_vehicle_name(pts: List[TrackPoint]) -> str:
            counts: Dict[int, int] = defaultdict(int)
            for p in pts:
                counts[p.cls_id] += 1
            best_cls = max(counts, key=counts.get)
            return CLASS_NAMES[best_cls]

        violations: List[SuggestedViolation] = []
        notes: List[str] = []

        # Collect detected speed limits across the clip
        detected_limits = sorted(
            {
                limit
                for cls_id, limit in SPEED_LIMIT_BY_CLS.items()
                if len(sign_events.get(cls_id, [])) >= self.cfg.min_sign_hits
            }
        )
        if detected_limits and self.cfg.homography_matrix is None:
            notes.append(
                f"Detected speed limit sign(s) {detected_limits} km/h, but homography_matrix "
                "is not configured; skipping pixel-to-km/h speed violation checks."
            )

        # 2. Run single-vehicle rules
        for tid, pts in tracks.items():
            if len(pts) < 4:
                continue
            """
            Time between first tracking point and last tracking point for a specific track id
            """
            t0, t1 = pts[0].t, pts[-1].t
            vtype = dominant_vehicle_name(pts)
            speeds = _norm_speeds(pts)
            if not speeds:
                continue
            med_scale = float(np.median([p.scale for p in pts]))
            net_disp_norm = math.hypot(pts[-1].bx - pts[0].bx, pts[-1].by - pts[0].by) / med_scale

            # --- Rule 1: Red Light Running  ---
            if sign_active(85, t0, t1, pad=0.5):
                v = self._check_red_light(tid, vtype, pts, med_scale, is_red_light_at)
                if v:
                    violations.append(v)

            # --- Rule 2: Stop Sign Violation  ---
            if sign_active(11, t0, t1):
                v = self._check_stop_sign(tid, vtype, pts, speeds, net_disp_norm)
                if v:
                    violations.append(v)

            # --- Rule 3: No Stopping  ---
            if sign_active(101, t0, t1):
                v = self._check_no_stopping(tid, vtype, pts, med_scale, is_red_light_at)
                if v:
                    violations.append(v)

            # --- Rules 4–6: Prohibited Turns  ---
            for cls_id in (99, 100, 101):
                if sign_active(cls_id, t0, t1):
                    v = self._check_prohibited_turn(tid, vtype, pts, med_scale, cls_id)
                    if v:
                        violations.append(v)

            # --- Rule 7: No Entry  ---
            if sign_active(88, t0, t1):
                v = self._check_no_entry(tid, vtype, pts, sign_events[8], net_disp_norm)
                if v:
                    violations.append(v)

            # --- Rule 8: Speed Limit  ---
            if self.cfg.homography_matrix is not None:
                active_limits = [
                    limit for cls_id, limit in SPEED_LIMIT_BY_CLS.items()
                    if sign_active(cls_id, t0, t1)
                ]
                if active_limits:
                    v = self._check_speed_limit(tid, vtype, pts, min(active_limits))
                    if v:
                        violations.append(v)

        # --- Rule 9: No Overtaking  ---
        if len(sign_events.get(89, [])) >= self.cfg.min_sign_hits:
            violations.extend(
                self._check_no_overtaking(tracks, dominant_vehicle_name, sign_active)
            )

        return AnalysisResult(
            suggested_violations=violations,
            detected_speed_limits_kmh=detected_limits,
            notes=notes,
        )

    # -----------------------------------------------------------------------
    # Individual Rule Evaluators
    # -----------------------------------------------------------------------
    def _check_red_light(
        self, tid: int, vtype: str, pts: List[TrackPoint], med_scale: float, is_red_light_at
    ) -> Optional[SuggestedViolation]:
        """
        Red light is there within 0.6 time duration from the tracking point more than 3 times
        Which means the tracking object is in the vicinity of red light
        """
        red_pts = [p for p in pts if is_red_light_at(p.t)]
        if len(red_pts) < 3:
            return None

        # Option A: Exact stop-line crossing (recommended)
        if self.cfg.stop_line_y is not None:
            line_y = self.cfg.stop_line_y
            for i in range(1, len(red_pts)):
                crossed = (red_pts[i - 1].by < line_y <= red_pts[i].by) or (
                    red_pts[i - 1].by > line_y >= red_pts[i].by
                )
                if crossed:
                    ev = red_pts[i]
                    return SuggestedViolation(
                        violation_type="red_light_running",
                        track_id=tid,
                        vehicle_type=vtype,
                        trigger_sign="red light",
                        start_sec=round(red_pts[0].t, 2),
                        end_sec=round(red_pts[-1].t, 2),
                        confidence_level="high",
                        evidence_frame=ev.frame_idx,
                        evidence_bbox=ev.bbox,
                        reason=f"{vtype} #{tid} crossed stop line (y={line_y:.0f}) during red light.",
                    )
            return None

        # Option B: Heuristic fallback (sustained movement while red light is active)
        """
        Duration when red light is in vicinity for this track
        """
        #red_dur = red_pts[-1].t - red_pts[0].t
        """
        Compute displacement during this duration
        """
        red_disp = math.hypot(red_pts[-1].bx - red_pts[0].bx, red_pts[-1].by - red_pts[0].by) / med_scale
        """
        Compute speed during this duration between each point in the tracking points
        """
        red_speeds = [spd for _, _, spd in _norm_speeds(red_pts)]
        """
        Take the median speed 
        """
        med_spd = float(np.median(red_speeds)) if red_speeds else 0.0

        """
        Speed above threshold then it is violation
        """
        if red_disp >= 1.5 and med_spd >= self.cfg.moving_speed_thresh:
            ev = red_pts[len(red_pts) // 2]
            return SuggestedViolation(
                violation_type="red_light_running",
                track_id=tid,
                vehicle_type=vtype,
                trigger_sign="red light",
                start_sec=round(red_pts[0].t, 2),
                end_sec=round(red_pts[-1].t, 2),
                confidence_level="medium",
                evidence_frame=ev.frame_idx,
                evidence_bbox=ev.bbox,
                reason=(
                    f"{vtype} #{tid} kept moving ({red_disp:.1f} body-lengths) for "
                   # f"{red_dur:.1f}s while red light was active (configure stop_line_y to verify)."
                ),
            )
        return None

    def _check_stop_sign(
        self, tid: int, vtype: str, pts: List[TrackPoint],
        speeds: List[Tuple[int, float, float]], net_disp_norm: float
    ) -> Optional[SuggestedViolation]:
        duration = pts[-1].t - pts[0].t
        if duration < 1.5 or net_disp_norm < 1.5:
            return None  # Didn't travel through the scene

        # Find longest contiguous stop duration
        """
        Check whether vehicle was stationary for threshold or not
        """
        max_stop_sec = 0.0
        cur_stop_sec = 0.0
        for _, dt, spd in speeds:
            if spd <= self.cfg.stop_speed_thresh:
                cur_stop_sec += dt
                max_stop_sec = max(max_stop_sec, cur_stop_sec)
            else:
                cur_stop_sec = 0.0

        if max_stop_sec < self.cfg.min_stop_sign_sec:
            ev = pts[len(pts) // 2]
            return SuggestedViolation(
                violation_type="stop_sign_violation",
                track_id=tid,
                vehicle_type=vtype,
                trigger_sign="stop sign",
                start_sec=round(pts[0].t, 2),
                end_sec=round(pts[-1].t, 2),
                confidence_level="medium",
                evidence_frame=ev.frame_idx,
                evidence_bbox=ev.bbox,
                reason=(
                    f"{vtype} #{tid} passed while stop sign was present with longest "
                    f"pause of only {max_stop_sec:.2f}s (< {self.cfg.min_stop_sign_sec}s)."
                ),
            )
        return None

    def _check_no_stopping(
        self, tid: int, vtype: str, pts: List[TrackPoint], med_scale: float, is_red_light_at
    ) -> Optional[SuggestedViolation]:
        best_span: Optional[Tuple[int, int, float]] = None
        anchor_idx = 0

        for i in range(len(pts)):
            if is_red_light_at(pts[i].t):
                # Do not flag vehicles lawfully stopped at a red light
                anchor_idx = i + 1
                continue
            if anchor_idx >= len(pts):
                break
            disp = math.hypot(pts[i].bx - pts[anchor_idx].bx, pts[i].by - pts[anchor_idx].by) / med_scale
            if disp <= 0.25:
                dur = pts[i].t - pts[anchor_idx].t
                if best_span is None or dur > best_span[2]:
                    best_span = (anchor_idx, i, dur)
            else:
                anchor_idx = i

        if best_span and best_span[2] >= self.cfg.min_no_stopping_sec:
            i0, i1, dur = best_span
            ev = pts[(i0 + i1) // 2]
            return SuggestedViolation(
                violation_type="no_stopping_violation",
                track_id=tid,
                vehicle_type=vtype,
                trigger_sign="no stopping",
                start_sec=round(pts[i0].t, 2),
                end_sec=round(pts[i1].t, 2),
                confidence_level="high",
                evidence_frame=ev.frame_idx,
                evidence_bbox=ev.bbox,
                reason=f"{vtype} #{tid} remained stationary for {dur:.1f}s in a no-stopping zone.",
            )
        return None

    def _check_prohibited_turn(
        self, tid: int, vtype: str, pts: List[TrackPoint], med_scale: float, sign_cls_id: int
    ) -> Optional[SuggestedViolation]:
        if len(pts) < 6:
            return None
        k = max(2, len(pts) // 4)
        v_start = (pts[k].bx - pts[0].bx, pts[k].by - pts[0].by)
        v_end = (pts[-1].bx - pts[-1 - k].bx, pts[-1].by - pts[-1 - k].by)

        # Require meaningful motion in both entry & exit legs to ignore jitter
        if math.hypot(*v_start) < 0.5 * med_scale or math.hypot(*v_end) < 0.5 * med_scale:
            return None

        angle = _signed_angle_deg(v_start, v_end)
        matched = False
        if sign_cls_id == 19 and -135.0 <= angle <= -50.0:
            vname, matched = "no_left_turn_violation", True
        elif sign_cls_id == 20 and 50.0 <= angle <= 135.0:
            vname, matched = "no_right_turn_violation", True
        elif sign_cls_id == 22 and abs(angle) >= 145.0:
            vname, matched = "no_u_turn_violation", True
        else:
            vname = ""

        if matched:
            ev = pts[len(pts) // 2]
            return SuggestedViolation(
                violation_type=vname,
                track_id=tid,
                vehicle_type=vtype,
                trigger_sign=CLASS_NAMES[sign_cls_id],
                start_sec=round(pts[0].t, 2),
                end_sec=round(pts[-1].t, 2),
                confidence_level="medium",
                evidence_frame=ev.frame_idx,
                evidence_bbox=ev.bbox,
                reason=f"{vtype} #{tid} changed heading by {angle:+.1f}° while '{CLASS_NAMES[sign_cls_id]}' was active.",
            )
        return None

    def _check_no_entry(
        self, tid: int, vtype: str, pts: List[TrackPoint],
        sign_boxes: List[Tuple[float, List[float]]], net_disp_norm: float
    ) -> Optional[SuggestedViolation]:
        # Option A: Configured restricted zone polygon (recommended)
        if self.cfg.no_entry_polygon:
            inside_pts = [p for p in pts if _point_in_polygon(p.bx, p.by, self.cfg.no_entry_polygon)]
            if len(inside_pts) >= 3:
                ev = inside_pts[len(inside_pts) // 2]
                return SuggestedViolation(
                    violation_type="no_entry_violation",
                    track_id=tid,
                    vehicle_type=vtype,
                    trigger_sign="no entry",
                    start_sec=round(inside_pts[0].t, 2),
                    end_sec=round(inside_pts[-1].t, 2),
                    confidence_level="high",
                    evidence_frame=ev.frame_idx,
                    evidence_bbox=ev.bbox,
                    reason=f"{vtype} #{tid} entered configured no-entry zone.",
                )
            return None

        # Option B: Heuristic fallback — vehicle moves away/past the sign (shrinking bbox)
        if net_disp_norm < 1.2 or not sign_boxes:
            return None
        sign_y = float(np.median([b[3] for _, b in sign_boxes]))
        # Vehicle crosses upward past the sign level and shrinks (driving deeper into restricted lane)
        if pts[0].by > sign_y >= pts[-1].by and pts[-1].scale < 0.85 * pts[0].scale:
            ev = pts[len(pts) // 2]
            return SuggestedViolation(
                violation_type="no_entry_violation",
                track_id=tid,
                vehicle_type=vtype,
                trigger_sign="no entry",
                start_sec=round(pts[0].t, 2),
                end_sec=round(pts[-1].t, 2),
                confidence_level="low",
                evidence_frame=ev.frame_idx,
                evidence_bbox=ev.bbox,
                reason=f"{vtype} #{tid} moved past 'no entry' sign into background (configure no_entry_polygon to verify).",
            )
        return None

    def _check_speed_limit(
        self, tid: int, vtype: str, pts: List[TrackPoint], limit_kmh: int
    ) -> Optional[SuggestedViolation]:
        H = self.cfg.homography_matrix
        assert H is not None
        world_pts = [(*_project_to_meters(H, p.bx, p.by), p.t, p) for p in pts]

        # Measure speed over ~0.5s sliding windows to smooth out frame-to-frame jitter
        window_speeds_kmh: List[Tuple[float, TrackPoint]] = []
        j = 0
        for i in range(len(world_pts)):
            while j < i and (world_pts[i][2] - world_pts[j][2]) > 0.6:
                j += 1
            dt = world_pts[i][2] - world_pts[j][2]
            if dt >= 0.3:
                dist_m = math.hypot(world_pts[i][0] - world_pts[j][0], world_pts[i][1] - world_pts[j][1])
                kmh = (dist_m / dt) * 3.6
                if kmh < 250.0:  # discard impossible tracker-jump spikes
                    window_speeds_kmh.append((kmh, world_pts[i][3]))

        if len(window_speeds_kmh) < 3:
            return None

        # Use 85th percentile as robust peak speed
        est_kmh = float(np.percentile([s for s, _ in window_speeds_kmh], 85))
        if est_kmh > limit_kmh + self.cfg.speed_tolerance_kmh:
            ev = max(window_speeds_kmh, key=lambda item: item[0])[1]
            return SuggestedViolation(
                violation_type="speed_limit_violation",
                track_id=tid,
                vehicle_type=vtype,
                trigger_sign=f"speed limit {limit_kmh}",
                start_sec=round(pts[0].t, 2),
                end_sec=round(pts[-1].t, 2),
                confidence_level="high",
                evidence_frame=ev.frame_idx,
                evidence_bbox=ev.bbox,
                reason=f"{vtype} #{tid} estimated at {est_kmh:.1f} km/h in a {limit_kmh} km/h zone.",
            )
        return None

    def _check_no_overtaking(
        self, tracks: Dict[int, List[TrackPoint]], dominant_vehicle_name, sign_active
    ) -> List[SuggestedViolation]:
        results: List[SuggestedViolation] = []
        flagged_tids = set()
        tids = list(tracks.keys())

        # Index points by frame_idx for fast pairwise overlap lookup
        by_frame = {tid: {p.frame_idx: p for p in pts} for tid, pts in tracks.items()}

        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                a, b = tids[i], tids[j]
                common_frames = sorted(set(by_frame[a]).intersection(by_frame[b]))
                if len(common_frames) < 5:
                    continue

                pa0, pa1 = by_frame[a][common_frames[0]], by_frame[a][common_frames[-1]]
                pb0, pb1 = by_frame[b][common_frames[0]], by_frame[b][common_frames[-1]]
                if not sign_active(9, pa0.t, pa1.t):
                    continue

                va = (pa1.bx - pa0.bx, pa1.by - pa0.by)
                vb = (pb1.bx - pb0.bx, pb1.by - pb0.by)
                na, nb = math.hypot(*va), math.hypot(*vb)
                if na < 1.0 or nb < 1.0:
                    continue

                # Must be moving in roughly the same direction (< 45 deg apart)
                cos_sim = (va[0] * vb[0] + va[1] * vb[1]) / (na * nb)
                if cos_sim < 0.7:
                    continue

                # Shared forward & lateral unit vectors
                fx, fy = (va[0] / na + vb[0] / nb), (va[1] / na + vb[1] / nb)
                fn = math.hypot(fx, fy) or 1.0
                ux, uy = fx / fn, fy / fn
                lx, ly = -uy, ux

                scale = max(0.5 * (pa0.scale + pb0.scale), 1.0)
                start_lead = ((pa0.bx - pb0.bx) * ux + (pa0.by - pb0.by) * uy) / scale
                end_lead = ((pa1.bx - pb1.bx) * ux + (pa1.by - pb1.by) * uy) / scale
                min_lat = min(
                    abs((by_frame[a][f].bx - by_frame[b][f].bx) * lx + (by_frame[a][f].by - by_frame[b][f].by) * ly) / scale
                    for f in common_frames
                )

                overtaker = None
                if start_lead < -0.5 and end_lead > 0.5 and min_lat < 2.5:
                    overtaker, passed = a, b
                elif start_lead > 0.5 and end_lead < -0.5 and min_lat < 2.5:
                    overtaker, passed = b, a

                if overtaker is not None and overtaker not in flagged_tids:
                    flagged_tids.add(overtaker)
                    mid_f = common_frames[len(common_frames) // 2]
                    ev = by_frame[overtaker][mid_f]
                    vtype = dominant_vehicle_name(tracks[overtaker])
                    results.append(
                        SuggestedViolation(
                            violation_type="no_overtaking_violation",
                            track_id=overtaker,
                            vehicle_type=vtype,
                            trigger_sign="no overtaking",
                            start_sec=round(pa0.t, 2),
                            end_sec=round(pa1.t, 2),
                            confidence_level="medium",
                            evidence_frame=ev.frame_idx,
                            evidence_bbox=ev.bbox,
                            reason=f"{vtype} #{overtaker} overtook vehicle #{passed} while 'no overtaking' was active.",
                        )
                    )
        return results
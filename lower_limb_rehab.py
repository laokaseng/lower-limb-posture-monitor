import argparse
import math
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp

try:
    import serial
except ImportError:
    serial = None


@dataclass
class Config:
    min_knee_angle: float = 165.0
    max_knee_angle: float = 180.0
    max_lr_angle_diff: float = 12.0
    min_visibility: float = 0.35
    send_interval: float = 0.08


def calc_angle(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """Returns angle ABC in degrees."""
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])

    dot = ba[0] * bc[0] + ba[1] * bc[1]
    norm_ba = math.hypot(ba[0], ba[1])
    norm_bc = math.hypot(bc[0], bc[1])
    if norm_ba == 0 or norm_bc == 0:
        return 0.0

    cos_val = max(-1.0, min(1.0, dot / (norm_ba * norm_bc)))
    return math.degrees(math.acos(cos_val))


def ema(prev: Optional[float], cur: Optional[float], alpha: float) -> Optional[float]:
    if cur is None:
        return prev
    if prev is None:
        return cur
    return alpha * cur + (1.0 - alpha) * prev


def build_packet(status_ok: bool, flags: int, left_strength: int, right_strength: int) -> bytes:
    payload = [0xAA, 0x55, 0x00 if status_ok else 0x01, flags & 0xFF, left_strength & 0xFF, right_strength & 0xFF]
    checksum = sum(payload) & 0xFF
    payload.append(checksum)
    return bytes(payload)


def build_text_message(status_ok: bool, flags: int, left_strength: int, right_strength: int) -> str:
    status = 0 if status_ok else 1
    # Mind+ text-friendly line protocol
    return f"S,{status},F,{flags},L,{left_strength},R,{right_strength}\n"


def clamp_strength(angle_err: float, max_err: float = 40.0) -> int:
    if angle_err <= 0:
        return 0
    return max(0, min(100, int((angle_err / max_err) * 100)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lower-limb posture recognition + serial feedback")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--serial-port", default="COM3", help="Serial port, e.g. COM3")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--disable-serial", action="store_true", help="Run recognition only, no serial output")

    parser.add_argument("--min-knee-angle", type=float, default=165.0)
    parser.add_argument("--max-knee-angle", type=float, default=180.0)
    parser.add_argument("--max-lr-angle-diff", type=float, default=12.0)
    parser.add_argument("--min-visibility", type=float, default=0.35)

    parser.add_argument("--send-interval", type=float, default=0.08, help="Serial send interval in seconds")
    parser.add_argument("--protocol", choices=["bin", "text"], default="bin", help="Serial protocol: bin (7-byte) or text (Mind+ friendly)")
    parser.add_argument("--det-conf", type=float, default=0.35, help="Pose detection confidence (0~1)")
    parser.add_argument("--track-conf", type=float, default=0.35, help="Pose tracking confidence (0~1)")
    parser.add_argument("--model-complexity", type=int, choices=[0, 1, 2], default=2, help="MediaPipe Pose model complexity")

    parser.add_argument("--angle-alpha", type=float, default=0.35, help="EMA alpha for knee angle smoothing (0~1)")
    parser.add_argument("--strength-alpha", type=float, default=0.45, help="EMA alpha for motor strength smoothing (0~1)")
    parser.add_argument("--stable-frames", type=int, default=4, help="Frames required before status/flags switch")

    parser.add_argument("--calib-duration", type=float, default=5.0, help="Calibration duration in seconds")
    parser.add_argument("--calib-tolerance", type=float, default=10.0, help="Personalized knee angle tolerance (+/- degree)")
    return parser.parse_args()


def eval_from_angles(
    left_angle: float,
    right_angle: float,
    cfg: Config,
    left_min: Optional[float] = None,
    left_max: Optional[float] = None,
    right_min: Optional[float] = None,
    right_max: Optional[float] = None,
) -> Dict[str, object]:
    left_min = cfg.min_knee_angle if left_min is None else left_min
    left_max = cfg.max_knee_angle if left_max is None else left_max
    right_min = cfg.min_knee_angle if right_min is None else right_min
    right_max = cfg.max_knee_angle if right_max is None else right_max

    flags = 0
    left_strength = 0
    right_strength = 0
    msgs = []

    if left_angle < left_min:
        flags |= 1 << 0
        left_strength = clamp_strength(left_min - left_angle)
        msgs.append(f"L bend too much ({left_angle:.1f})")
    elif left_angle > left_max:
        flags |= 1 << 1
        left_strength = clamp_strength(left_angle - left_max)
        msgs.append(f"L hyperextend ({left_angle:.1f})")

    if right_angle < right_min:
        flags |= 1 << 2
        right_strength = clamp_strength(right_min - right_angle)
        msgs.append(f"R bend too much ({right_angle:.1f})")
    elif right_angle > right_max:
        flags |= 1 << 3
        right_strength = clamp_strength(right_angle - right_max)
        msgs.append(f"R hyperextend ({right_angle:.1f})")

    angle_diff = abs(left_angle - right_angle)
    if angle_diff > cfg.max_lr_angle_diff:
        if left_angle < right_angle:
            flags |= 1 << 0
            left_strength = max(left_strength, clamp_strength(angle_diff - cfg.max_lr_angle_diff))
        else:
            flags |= 1 << 2
            right_strength = max(right_strength, clamp_strength(angle_diff - cfg.max_lr_angle_diff))
        msgs.append(f"L/R asymmetry ({angle_diff:.1f})")

    ok = flags == 0
    return {
        "ok": ok,
        "low_confidence": False,
        "left_angle": left_angle,
        "right_angle": right_angle,
        "flags": flags,
        "left_strength": left_strength,
        "right_strength": right_strength,
        "message": "OK" if ok else "; ".join(msgs),
    }


def get_leg_angles(landmarks, min_visibility: float) -> Optional[Tuple[float, float]]:
    lm = mp.solutions.pose.PoseLandmark
    points = {
        "lh": landmarks[lm.LEFT_HIP.value],
        "lk": landmarks[lm.LEFT_KNEE.value],
        "la": landmarks[lm.LEFT_ANKLE.value],
        "rh": landmarks[lm.RIGHT_HIP.value],
        "rk": landmarks[lm.RIGHT_KNEE.value],
        "ra": landmarks[lm.RIGHT_ANKLE.value],
    }

    vis_ok = all(p.visibility >= min_visibility for p in points.values())
    if not vis_ok:
        return None

    left_angle = calc_angle((points["lh"].x, points["lh"].y), (points["lk"].x, points["lk"].y), (points["la"].x, points["la"].y))
    right_angle = calc_angle((points["rh"].x, points["rh"].y), (points["rk"].x, points["rk"].y), (points["ra"].x, points["ra"].y))
    return left_angle, right_angle


def posture_eval(landmarks, cfg: Config) -> Dict[str, object]:
    angles = get_leg_angles(landmarks, cfg.min_visibility)
    if angles is None:
        return {
            "ok": False,
            "low_confidence": True,
            "left_angle": None,
            "right_angle": None,
            "flags": 1 << 4,
            "left_strength": 0,
            "right_strength": 0,
            "message": "tracking low confidence",
        }
    return eval_from_angles(angles[0], angles[1], cfg)


def draw_lower_limb_points(frame, landmarks):
    h, w = frame.shape[:2]
    lm = mp.solutions.pose.PoseLandmark

    keypoints = [
        ("LH", landmarks[lm.LEFT_HIP.value], (255, 128, 0)),
        ("LK", landmarks[lm.LEFT_KNEE.value], (0, 255, 0)),
        ("LA", landmarks[lm.LEFT_ANKLE.value], (0, 200, 255)),
        ("RH", landmarks[lm.RIGHT_HIP.value], (255, 128, 0)),
        ("RK", landmarks[lm.RIGHT_KNEE.value], (0, 255, 0)),
        ("RA", landmarks[lm.RIGHT_ANKLE.value], (0, 200, 255)),
    ]

    left_chain = [landmarks[lm.LEFT_HIP.value], landmarks[lm.LEFT_KNEE.value], landmarks[lm.LEFT_ANKLE.value]]
    right_chain = [landmarks[lm.RIGHT_HIP.value], landmarks[lm.RIGHT_KNEE.value], landmarks[lm.RIGHT_ANKLE.value]]

    for chain, color in ((left_chain, (0, 255, 0)), (right_chain, (0, 255, 255))):
        p1 = (int(chain[0].x * w), int(chain[0].y * h))
        p2 = (int(chain[1].x * w), int(chain[1].y * h))
        p3 = (int(chain[2].x * w), int(chain[2].y * h))
        cv2.line(frame, p1, p2, color, 3)
        cv2.line(frame, p2, p3, color, 3)

    for name, p, color in keypoints:
        x = int(p.x * w)
        y = int(p.y * h)
        cv2.circle(frame, (x, y), 7, color, -1)
        cv2.putText(frame, name, (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)


def open_serial(port: str, baud: int):
    if serial is None:
        raise RuntimeError("pyserial is not installed. Please install requirements first.")
    return serial.Serial(port=port, baudrate=baud, timeout=0.01)


def get_mediapipe_pose_api():
    if hasattr(mp, "solutions"):
        return mp.solutions.pose
    raise RuntimeError(
        "Current mediapipe package does not expose 'mediapipe.solutions'. "
        "Please reinstall a compatible version in py311, e.g.:\n"
        "  pip uninstall -y mediapipe\n"
        "  pip install mediapipe==0.10.11"
    )


def main():
    args = parse_args()
    cfg = Config(
        min_knee_angle=args.min_knee_angle,
        max_knee_angle=args.max_knee_angle,
        max_lr_angle_diff=args.max_lr_angle_diff,
        min_visibility=args.min_visibility,
        send_interval=args.send_interval,
    )

    ser = None
    if not args.disable_serial:
        try:
            ser = open_serial(args.serial_port, args.baud)
            print(f"[INFO] Serial opened: {args.serial_port} @ {args.baud}")
        except Exception as exc:
            print(f"[WARN] Serial disabled ({exc})")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    mp_pose = get_mediapipe_pose_api()

    last_send_t = 0.0
    smooth_left_angle = None
    smooth_right_angle = None
    smooth_left_strength = None
    smooth_right_strength = None

    stable_eval = {
        "ok": False,
        "low_confidence": True,
        "left_angle": None,
        "right_angle": None,
        "flags": 1 << 4,
        "left_strength": 0,
        "right_strength": 0,
        "message": "warming up",
    }
    pending_count = 0

    calib_active = False
    calib_start_t = 0.0
    calib_left_samples = []
    calib_right_samples = []
    calib_left_base = None
    calib_right_base = None
    calib_hint = "Press C to calibrate 5s standing pose"

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=args.model_complexity,
        smooth_landmarks=True,
        min_detection_confidence=args.det_conf,
        min_tracking_confidence=args.track_conf,
    ) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] Camera frame grab failed")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)

            candidate = {
                "ok": False,
                "low_confidence": True,
                "left_angle": None,
                "right_angle": None,
                "flags": 1 << 4,
                "left_strength": 0,
                "right_strength": 0,
                "message": "no person",
            }

            if result.pose_landmarks:
                raw_eval = posture_eval(result.pose_landmarks.landmark, cfg)
                draw_lower_limb_points(frame, result.pose_landmarks.landmark)

                if calib_active:
                    elapsed = time.time() - calib_start_t
                    angles = get_leg_angles(result.pose_landmarks.landmark, cfg.min_visibility)
                    if angles is not None:
                        calib_left_samples.append(angles[0])
                        calib_right_samples.append(angles[1])

                    if elapsed >= args.calib_duration:
                        calib_active = False
                        if len(calib_left_samples) >= 15:
                            calib_left_base = sum(calib_left_samples) / len(calib_left_samples)
                            calib_right_base = sum(calib_right_samples) / len(calib_right_samples)
                            calib_hint = "Calibration done"
                        else:
                            calib_hint = "Calibration failed: keep full legs visible and retry"

                if not raw_eval["low_confidence"]:
                    smooth_left_angle = ema(smooth_left_angle, raw_eval["left_angle"], args.angle_alpha)
                    smooth_right_angle = ema(smooth_right_angle, raw_eval["right_angle"], args.angle_alpha)

                    if calib_left_base is not None and calib_right_base is not None:
                        tol = max(1.0, args.calib_tolerance)
                        candidate = eval_from_angles(
                            smooth_left_angle,
                            smooth_right_angle,
                            cfg,
                            left_min=calib_left_base - tol,
                            left_max=calib_left_base + tol,
                            right_min=calib_right_base - tol,
                            right_max=calib_right_base + tol,
                        )
                    else:
                        candidate = eval_from_angles(smooth_left_angle, smooth_right_angle, cfg)

                    smooth_left_strength = ema(smooth_left_strength, float(candidate["left_strength"]), args.strength_alpha)
                    smooth_right_strength = ema(smooth_right_strength, float(candidate["right_strength"]), args.strength_alpha)
                    candidate["left_strength"] = int(round(smooth_left_strength or 0.0))
                    candidate["right_strength"] = int(round(smooth_right_strength or 0.0))
                else:
                    candidate = raw_eval

            same_signature = (candidate["ok"] == stable_eval["ok"] and candidate["flags"] == stable_eval["flags"])
            if same_signature:
                pending_count = 0
                stable_eval = candidate
            else:
                pending_count += 1
                if pending_count >= max(1, args.stable_frames):
                    stable_eval = candidate
                    pending_count = 0
                else:
                    stable_eval["left_angle"] = candidate["left_angle"]
                    stable_eval["right_angle"] = candidate["right_angle"]
                    stable_eval["message"] = candidate["message"]

            now = time.time()
            if now - last_send_t >= cfg.send_interval:
                if ser:
                    if args.protocol == "bin":
                        pkt = build_packet(
                            status_ok=stable_eval["ok"],
                            flags=stable_eval["flags"],
                            left_strength=stable_eval["left_strength"],
                            right_strength=stable_eval["right_strength"],
                        )
                        ser.write(pkt)
                    else:
                        msg = build_text_message(
                            status_ok=stable_eval["ok"],
                            flags=stable_eval["flags"],
                            left_strength=stable_eval["left_strength"],
                            right_strength=stable_eval["right_strength"],
                        )
                        ser.write(msg.encode("utf-8"))

                print(
                    f"status={'OK' if stable_eval['ok'] else 'BAD'} "
                    f"flags=0x{stable_eval['flags']:02X} "
                    f"L={stable_eval['left_strength']} R={stable_eval['right_strength']} "
                    f"msg={stable_eval['message']}"
                )
                last_send_t = now

            y = 28
            cv2.putText(frame, f"Posture: {'OK' if stable_eval['ok'] else 'BAD'}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 200, 0) if stable_eval['ok'] else (0, 0, 255), 2)
            y += 30

            if stable_eval["left_angle"] is not None and stable_eval["right_angle"] is not None:
                cv2.putText(frame, f"L knee: {stable_eval['left_angle']:.1f}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                y += 26
                cv2.putText(frame, f"R knee: {stable_eval['right_angle']:.1f}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                y += 26

            cv2.putText(frame, f"Flags: 0x{stable_eval['flags']:02X}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
            y += 26
            cv2.putText(frame, f"L/R strength: {stable_eval['left_strength']}/{stable_eval['right_strength']}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
            y += 26
            cv2.putText(frame, stable_eval["message"], (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 220, 255), 2)
            y += 26

            if calib_active:
                progress = min(1.0, (time.time() - calib_start_t) / max(0.1, args.calib_duration))
                cv2.putText(frame, f"Calibrating... {int(progress * 100)}% (stay still)", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                y += 24
                cv2.putText(frame, f"samples: {len(calib_left_samples)}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            else:
                if calib_left_base is not None and calib_right_base is not None:
                    cv2.putText(frame, f"Calibrated ON L:{calib_left_base:.1f} R:{calib_right_base:.1f} tol:{args.calib_tolerance:.1f}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 220, 80), 2)
                else:
                    cv2.putText(frame, calib_hint, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 2)

            cv2.imshow("Lower Limb Posture Monitor", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            if key == ord("c"):
                calib_active = True
                calib_start_t = time.time()
                calib_left_samples = []
                calib_right_samples = []
                calib_hint = "Calibrating..."
            if key == ord("r"):
                calib_active = False
                calib_left_base = None
                calib_right_base = None
                calib_hint = "Calibration reset. Press C to calibrate again."

    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()


if __name__ == "__main__":
    main()

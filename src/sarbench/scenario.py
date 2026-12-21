from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Camera:
    width_px: int
    height_px: int
    hfov_deg: float
    vfov_deg: float

    @classmethod
    def from_diagonal_fov(cls, width_px: int, height_px: int, dfov_deg: float) -> "Camera":
        diagonal_px = math.hypot(width_px, height_px)
        half_angle_tan = math.tan(math.radians(dfov_deg) / 2)
        hfov_deg = 2 * math.degrees(math.atan(half_angle_tan * width_px / diagonal_px))
        vfov_deg = 2 * math.degrees(math.atan(half_angle_tan * height_px / diagonal_px))
        return cls(width_px, height_px, hfov_deg, vfov_deg)


@dataclass(frozen=True)
class Case:
    altitude_m: float
    speed_mps: float
    overlap: float
    footprint_w_m: float
    footprint_h_m: float
    gsd_cm: float
    person_px: float
    interval_s: float
    frames_per_s: float
    area_rate_m2_s: float
    goodput_needed_mbps: dict


def evaluate(camera: Camera, altitude_m: float, speed_mps: float, overlap: float,
             person_width_m: float, frame_bytes: dict[str, float]) -> Case:
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    footprint_width_m = 2 * altitude_m * math.tan(math.radians(camera.hfov_deg) / 2)
    footprint_height_m = 2 * altitude_m * math.tan(math.radians(camera.vfov_deg) / 2)
    gsd_m = footprint_width_m / camera.width_px
    interval_s = (1 - overlap) * footprint_height_m / speed_mps
    goodput_needed = {name: round(8 * payload_bytes / interval_s / 1e6, 3) for name, payload_bytes in frame_bytes.items()}
    return Case(altitude_m, speed_mps, overlap, round(footprint_width_m, 2), round(footprint_height_m, 2), round(gsd_m * 100, 3),
                round(person_width_m / gsd_m, 1), round(interval_s, 3), round(1 / interval_s, 4),
                round(footprint_width_m * speed_mps, 1), goodput_needed)


def load_cases(config: dict) -> tuple[Camera, list[Case]]:
    camera_cfg = config["camera"]
    if "dfov_deg" in camera_cfg:
        camera = Camera.from_diagonal_fov(camera_cfg["width_px"], camera_cfg["height_px"], camera_cfg["dfov_deg"])
    else:
        camera = Camera(camera_cfg["width_px"], camera_cfg["height_px"], camera_cfg["hfov_deg"], camera_cfg["vfov_deg"])
    flight = config["flight"]
    cases = [evaluate(camera, altitude, speed, overlap, config["person_width_m"], config.get("frame_bytes", {}))
             for altitude, speed, overlap in itertools.product(flight["altitudes_m"], flight["speeds_mps"], flight["overlaps"])]
    return camera, cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/scenario.yaml"))
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args()
    import yaml

    camera, cases = load_cases(yaml.safe_load(args.config.read_text()))
    if args.json:
        print(json.dumps({"camera": asdict(camera), "cases": [asdict(case) for case in cases]}, indent=2))
        return 0
    print(f"camera {camera.width_px}x{camera.height_px}  HFOV {camera.hfov_deg:.1f}°  VFOV {camera.vfov_deg:.1f}°")
    names = list(cases[0].goodput_needed_mbps) if cases else []
    print("h(m) v(m/s) o   footprint(m)  GSD(cm) person(px) D(s)  " + "  ".join(f"B[{name}]" for name in names))
    for case in cases:
        goodput_columns = "  ".join(f"{case.goodput_needed_mbps[name]:>7.2f}" for name in names)
        print(f"{case.altitude_m:>4.0f} {case.speed_mps:>6.1f} {case.overlap:.2f} {case.footprint_w_m:>6.1f}x{case.footprint_h_m:<6.1f}"
              f" {case.gsd_cm:>6.2f} {case.person_px:>9.1f} {case.interval_s:>5.2f}  {goodput_columns}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

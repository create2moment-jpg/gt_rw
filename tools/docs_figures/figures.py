"""The figures of our documents. Every number in a picture is computed here from a named value with its source."""
from __future__ import annotations

import math
import random

from .kit import Figure

CAR = (4.5, 1.8)                                # metres, an ordinary car
SPEED = 30.0                                    # m/s, example
TURN_MS = 100                                   # one turn of the lidar (DESIGN.md, C4)
SCAN_STARTS_MS = (7, 40, -27)                   # three key frames in a row, one sample recording (DESIGN.md, C4)
FRAME_GAP_S = 0.4667
MAX_BOXES = 250                                 # finding F-98
DRIFT_M = (0.02, 0.89)                          # labelled static objects within about 5 s, sample (DESIGN.md, 3.5)
HEADING_ERROR_DEG = 0.1                         # example
DISTANCES_M = (50, 100, 200)
MAP_LIMITS_M = (0.5, 1, 2, 4)                   # topics/scores.md
F1_LIMIT_M, WORKBENCH_LIMIT_M = 1.0, 2.0
LEARNED, KEPT, LAYERS = 896, 256, 4             # GT/model.py:220-223
COMPUTE_G = (("Lidar encoder", 1446.3), ("Camera encoders", 371.2), ("Queries, decoder, head", 35.6))      # 10^9 multiply-adds per frame, DD-05 section 4
WEIGHTS_M = (("Lidar encoder", 46.8), ("Camera encoders", 41.3), ("Queries, decoder, head", 15.2))         # million weights, DD-05 section 0


def shift_m(time_ms: float, speed: float = SPEED) -> float:
    """How far the points lie ahead of the label when the beam hit ``time_ms`` after the image."""
    return speed * time_ms / 1000


def kept(objects: int, ignore: int) -> tuple[int, int]:
    """Objects and ignore regions that get a place; objects go first."""
    n = min(objects, MAX_BOXES)
    return n, min(ignore, MAX_BOXES - n)


def heading_offset_m(distance: float, degrees: float = HEADING_ERROR_DEG) -> float:
    return distance * math.tan(math.radians(degrees))


def degrees_of_one_metre(distance: float) -> float:
    return math.degrees(math.atan(1 / distance))


def lidar_point_time() -> Figure:
    f = Figure("lidar_point_time", 1200, 676, "The points of a moving car jump against its label",
               "Three key frames. The lidar turn starts 7, 40 and minus 27 milliseconds from the image time, so the points of a car at 30 m/s lie 0.2 m ahead, 1.2 m ahead and 0.8 m behind its label.")
    f.text(32, 74, f"Example: a car at {SPEED:g} m/s, hit by the beam at the start of the turn. Start times from one sample recording.", colour="soft")
    f.panel(24, 96, 420, 500, "When the lidar turns")
    f.panel(460, 96, 716, 500, "Where its points land, to scale")
    ms, zero, metre, middle = 1.8, 128, 46, 760
    f.line((zero, 152), (zero, 560), colour="label", dash="5 5")
    f.text(zero + 8, 164, "image and label time", size=15, colour="label")
    before = None
    for i, start in enumerate(SCAN_STARTS_MS):
        y = 224 + 140 * i
        x = zero + start * ms
        f.rect(x, y - 13, TURN_MS * ms, 26, fill="points", r=6, tint=0.22)
        f.circle(x, y, 8, fill="points")
        f.text(x + 14, y + 6, f"starts at {start:+d} ms", size=15, colour="points", bold=True)
        f.text(44, y - 26, f"Frame {i + 1}", size=15, bold=True)
        s = shift_m(start)
        w, h = CAR[0] * metre, CAR[1] * metre
        f.rect(middle - w / 2, y - h / 2, w, h, fill="label", stroke="label", width=2.5, r=10, tint=0.12)
        left = middle - w / 2 + s * metre
        for k in range(10):                     # what a lidar behind the car sees: its rear and one side
            f.circle(left, y - h / 2 + 6 + k * (h - 12) / 9, 3.4, fill="points")
        for k in range(1, 20):
            f.circle(left + k * (w - 6) / 19, y + h / 2 - 6, 3.4, fill="points")
        f.text(908, y + 6, f"{abs(s):.1f} m {'ahead' if s > 0 else 'behind'}", size=18, bold=True)
        if before is not None:
            f.arrow((1040, y - 116), (1040, y - 24), colour="wrong")
            f.text(1054, y - 64, f"{s - before:+.1f} m", size=18, bold=True, colour="wrong")
        before = s
    f.text(middle, 224 + 5, "label", colour="label", anchor="middle")
    f.text(60, 578, "bar: one turn, 0.1 s", size=15, colour="soft")
    f.scale_bar(middle - 100, 574, metre)
    f.arrow((middle + 20, 574), (middle + 80, 574))
    f.text(middle + 90, 579, "driving direction", size=15, colour="soft")
    f.text(32, 626, "The red jump is what the model cannot know: no input tells it when the turn started.")
    f.text(32, 654, f"Hit later in the turn, up to {shift_m(TURN_MS):g} m are added. Each row is drawn around the label; the car drives {SPEED * FRAME_GAP_S:.0f} m from row to row.", colour="soft", size=15)
    return f


def crowded_frames() -> Figure:
    f = Figure("crowded_frames", 1200, 690, f"A frame has {MAX_BOXES} places, and ignore regions come last",
               "Three frames as bars with 250 places. 180 objects and 6 ignore regions fit. With 247 objects 3 ignore regions are lost. With 270 objects 20 objects and all ignore regions are lost.")
    f.text(32, 74, "Each stroke is one box, in the order of the list. Example numbers; how often it happens is not counted yet.", colour="soft")
    x0, unit, regions = 44, 4, 6
    end = x0 + MAX_BOXES * unit
    f.rect(end, 118, 1176 - end, 312, fill="wrong", r=10, tint=0.08)
    f.line((end, 104), (end, 430), colour="wrong", width=2.5)
    f.text(end - 10, 112, f"place {MAX_BOXES}", bold=True, colour="wrong", anchor="end", size=15)
    for i, objects in enumerate((180, 247, 270)):
        y = 158 + 100 * i
        n, r = kept(objects, regions)
        f.text(x0, y - 12, f"{objects} objects, {regions} ignore regions", bold=True)
        places = [(x0 + k * unit, y) for k in range(objects + regions)]
        for part, fill in ((places[:n], "label"), (places[objects:objects + r], "ignore"), (places[n:objects] + places[objects + r:], "wrong")):
            f.strokes(part, unit - 1.2, 34, fill=fill)
        lost, gone = objects - n, regions - r
        words = " and ".join(([f"{lost} objects"] if lost else []) + ([f"all {gone} ignore regions" if gone == regions else f"{gone} ignore regions"] if gone else []))
        f.text(x0, y + 56, f"Lost: {words}" if words else "Everything has a place", colour="wrong" if words else "soft")
    f.panel(24, 446, 560, 220, "The third frame, seen from above")
    lost = set(random.Random(3).sample(range(270), 20))
    cars = [(46 + (k % 45) * 11.6, 494 + (k // 45) * 21) for k in range(270)]
    f.strokes([c for k, c in enumerate(cars) if k not in lost], 7.6, 15, fill="label", tint=0.55)
    f.strokes([c for k, c in enumerate(cars) if k in lost], 7.6, 15, fill="wrong")
    f.text(46, 644, "Lost by place in the list, not by distance", size=15, colour="soft")
    f.panel(600, 446, 576, 220, "What training does with it")
    f.circle(628, 510, 7, fill="wrong")
    f.text(646, 515, "Lost object: a correct detection there counts as")
    f.text(646, 539, "false. The model learns to stay silent.")
    f.circle(628, 584, 7, fill="ignore")
    f.text(646, 589, "Lost ignore region: detections there are")
    f.text(646, 613, "punished although nobody labelled the area.")
    return f


def parked_car_near_far() -> Figure:
    f = Figure("parked_car_near_far", 1200, 640, "A parked car must keep its place in the world",
               "Our vehicle sees the same parked car from far and later from near. The two boxes do not lie on each other. Below: the drift in the sample to scale, and the effect of a small heading error by distance.")
    f.panel(24, 70, 1152, 240, "The same car, seen twice (not to scale)")
    f.line((44, 170), (1156, 170), colour="line", width=3)
    f.line((44, 250), (1156, 250), colour="line", width=3)
    f.line((44, 210), (1156, 210), colour="line", dash="16 14")
    f.ego(110, 230)
    f.ego(790, 230)
    f.text(110, 284, "first: far away", anchor="middle", size=15)
    f.text(790, 284, "seconds later: near", anchor="middle", size=15)
    f.line((150, 224), (996, 138), colour="points", dash="4 6")
    f.line((830, 224), (1000, 158), colour="label", dash="4 6")
    f.rect(1000, 128, 100, 38, fill="label", stroke="label", r=8, tint=0.15)
    f.rect(982, 112, 100, 38, stroke="points", r=8, dash="7 5")
    f.text(1090, 104, "box from far", size=15, colour="points", anchor="middle")
    f.text(1050, 198, "box from near", size=15, colour="label", anchor="middle")
    metre = 56
    f.panel(24, 326, 568, 250, "Drift in our sample, to scale")
    w, h = CAR[0] * metre, CAR[1] * metre
    f.rect(70, 384, w, h, fill="label", stroke="label", r=12, tint=0.12)
    f.rect(70 + DRIFT_M[1] * metre, 384, w, h, stroke="points", r=12, dash="8 6", width=2.5)
    f.arrow((70 + w, 384 + h / 2), (70 + w + DRIFT_M[1] * metre, 384 + h / 2), colour="wrong")
    f.text(394, 432, f"{DRIFT_M[0]:g} to {DRIFT_M[1]:g} m", bold=True, size=18, colour="wrong")
    f.text(394, 456, "within 5 s", size=15, colour="soft")
    f.scale_bar(70, 532, metre)
    f.text(180, 537, "labelled objects that stand still", size=15, colour="soft")
    f.panel(608, 326, 568, 250, "One possible cause: our heading is off")
    for i, d in enumerate(DISTANCES_M):
        y, o = 396 + 40 * i, heading_offset_m(d)
        f.text(706, y + 6, f"{d} m", anchor="end")
        f.rect(720, y - 10, o * 300, 20, fill="wrong", r=4)
        f.text(720 + o * 300 + 12, y + 6, f"{o:.2f} m", bold=True)
    f.line((1020, 376), (1020, 494), dash="5 5")
    f.text(1030, 440, "1 m", colour="soft", size=15)
    f.text(628, 528, f"Sideways error from only {HEADING_ERROR_DEG:g} degrees, computed.", size=15, colour="soft")
    f.text(628, 552, "It grows with distance.", size=15, colour="soft")
    f.text(32, 614, "The cause is open: our own position, the calibration, or the label itself. FP-04 is the first check.")
    return f


def match_distance() -> Figure:
    f = Figure("match_distance", 1200, 610, "The same box is right for one score and wrong for another",
               "A car with rings of 0.5, 1, 2 and 4 metres around the centre of its label. A detection 0.8 m off counts for all scores in part, one 1.5 m off is a miss for evil and a hit for the workbench.")
    f.text(32, 74, "What counts is the distance between the two box centres, seen from above.", colour="soft")
    f.panel(24, 96, 540, 490, "To scale")
    cx, cy, metre = 294, 352, 48
    w, h = CAR[0] * metre, CAR[1] * metre
    f.rect(cx - w / 2, cy - h / 2, w, h, fill="label", stroke="label", r=12, tint=0.12)
    for r in MAP_LIMITS_M:
        f.circle(cx, cy, r * metre, stroke="soft", width=2, dash="5 5")
    for r in MAP_LIMITS_M[1:]:
        f.text(cx, cy - r * metre - 6, f"{r:g} m", size=14, colour="soft", anchor="middle")
    f.circle(cx, cy, 6, fill="label")
    boxes = (("A", 0.8, -35), ("B", 1.5, 40))
    for name, off, angle in boxes:
        x, y = cx + off * metre * math.cos(math.radians(angle)), cy + off * metre * math.sin(math.radians(angle))
        f.circle(x, y, 8, fill="points")
        f.text(x + 13, y + 6, name, bold=True, colour="points")
    f.circle(48, 566, 6, fill="label")
    f.text(62, 571, "centre of the label", size=14)
    f.circle(226, 566, 7, fill="points")
    f.text(240, 571, "centre of a detection", size=14)
    f.panel(580, 96, 596, 490)
    for (name, off, _), x in zip(boxes, (786, 978), strict=False):
        f.text(x, 136, f"{name}: {off:g} m off", bold=True, size=18, colour="points")
    rows = (("evil F1", f"limit {F1_LIMIT_M:g} m", (F1_LIMIT_M,)), ("Workbench", f"{WORKBENCH_LIMIT_M:g} m, can be set", (WORKBENCH_LIMIT_M,)),
            ("Project mAP", "mean of 4 limits", MAP_LIMITS_M))
    for i, (name, limit, limits) in enumerate(rows):
        y = 206 + 126 * i
        f.line((600, y - 42), (1156, y - 42), colour="line")
        f.text(600, y, name, bold=True, size=18)
        f.text(600, y + 26, limit, size=15, colour="soft")
        for (_, off, _), x in zip(boxes, (786, 978), strict=False):
            hits = [r for r in limits if off <= r]
            if len(limits) == 1:
                f.text(x, y, "hit" if hits else "miss", bold=True, size=18, colour="label" if hits else "wrong")
                if not hits:
                    f.text(x, y + 26, "and a false box", size=15, colour="wrong")
            else:
                f.text(x, y, f"hit at {len(hits)} of {len(limits)}", bold=True, size=18)
                f.text(x, y + 26, ", ".join(f"{r:g}" for r in hits) + " m", size=15, colour="soft")
    f.text(600, 560, "So a number always needs its score, limit and range.")
    return f


def evidence_by_distance() -> Figure:
    f = Figure("evidence_by_distance", 1200, 500, "Far away, the same car leaves almost no points",
               "The rear of a car at 50, 100 and 200 metres with 64, 16 and 4 lidar points. One metre is 1.15, 0.57 and 0.29 degrees wide.")
    f.text(32, 74, "Geometry only: twice the distance, a quarter of the points. The counts are an example.", colour="soft")
    width = 372
    for i, d in enumerate(DISTANCES_M):
        x = 24 + i * (width + 18)
        n = 8 // 2 ** i
        f.panel(x, 96, width, 340, f"{d} m")
        left, t, w, h = x + 81, 154, 210, 176                                         # the rear, 1.8 x 1.5 m
        f.rect(left + 5, t - 6, w - 10, 80, stroke="line", r=18, width=2.5)
        f.rect(left, t + 62, w, h - 80, fill="bg", stroke="line", r=14, width=2.5)
        f.rect(left + 16, t + h - 18, 34, 20, fill="line", r=4)
        f.rect(left + w - 50, t + h - 18, 34, 20, fill="line", r=4)
        for a in range(n):
            for b in range(n):
                f.circle(left + w * (a + 0.5) / n, t + 8 + (h - 24) * (b + 0.5) / n, 5, fill="points")
        f.text(x + width / 2, 370, f"{n * n} points", bold=True, size=20, colour="points", anchor="middle")
        f.text(x + width / 2, 402, f"1 m is {degrees_of_one_metre(d):.2f} degrees wide", anchor="middle")
    f.text(32, 472, "The limits of our scores stay the same at every distance.")
    return f


def gt_model() -> Figure:
    f = Figure("gt_model", 1200, 800, "The GT model on one page",
               "Five cameras and the lidar become seven feature maps. 896 learned and 256 remembered queries each look up one 3D point in every map, four times. The best 256 become boxes and the memory of the next frame.")
    f.text(32, 74, "One frame, from left to right. The memory below leads back into the next frame.", colour="soft")
    f.panel(24, 96, 344, 420, "1  Sensors become maps")
    f.panel(396, 96, 408, 420, "2  Each query looks things up")
    f.panel(832, 96, 344, 420, "3  Boxes come out")
    for y, name, about, maps in ((176, "4 surround cameras", "a map for each image", 4), (286, "Front camera", "a finer map", 1), (396, "Lidar, from above", "a fine and a coarse map", 2)):
        f.text(44, y, name, bold=True)
        f.text(44, y + 24, about, size=15, colour="soft")
        for i in range(maps):
            x, w = 44 + 50 * i, 40
            cells = 4 if maps != 2 else (8, 3)[i]
            f.rect(x, y + 36, w, 30, fill="points", r=4, tint=0.14)
            for c in range(1, cells):
                f.line((x + w * c / cells, y + 36), (x + w * c / cells, y + 66), colour="points", width=0.8)
    f.arrow((372, 306), (392, 306))
    # the look-up: one point, seven maps
    px, py = 600, 208
    f.circle(px, py, 11, fill="model")
    f.text(px, py - 30, "its point in the world", size=15, colour="model", bold=True, anchor="middle")
    for i in range(7):
        x = 418 + 53 * i
        lidar = i > 4
        f.line((px, py + 11), (x + 22, 288), colour="model", width=1.2, dash="4 4")
        f.rect(x, 288, 44, 38, fill="points", stroke="points", width=1.5, r=4, tint=0.14)
        f.circle(x + 22 + (i * 7 % 5 - 2) * 4, 307 + (i * 5 % 3 - 1) * 5, 4.5, fill="model")
        if i in (2, 5):
            f.text(x + (22 if not lidar else 48), 350, "lidar" if lidar else "5 cameras", size=15, colour="points", anchor="middle")
    f.text(600, 392, "add up what was found", bold=True, anchor="middle")
    f.text(600, 418, "compare with the other queries", size=15, colour="soft", anchor="middle")
    f.rect(500, 444, 200, 42, fill="model", r=21, tint=0.14)
    f.text(600, 471, f"{LAYERS} times in a row", bold=True, colour="model", anchor="middle")
    f.arrow((808, 306), (828, 306))
    # the result from above
    f.ego(892, 300, 58, 26)
    for x, y, name in ((1010, 204, "ID 7"), (1100, 300, "ID 12"), (1000, 372, "ID 3")):
        f.rect(x - 28, y - 13, 56, 26, fill="model", stroke="model", r=5, tint=0.14)
        f.arrow((x + 28, y), (x + 50, y), colour="model")
        f.text(x, y + 34, name, size=15, colour="model", bold=True, anchor="middle")
    f.text(852, 456, f"The best {KEPT}: place, size,", size=15)
    f.text(852, 480, "heading, speed, class, ID", size=15)
    # memory
    f.panel(24, 560, 1152, 212, "4  Memory")
    steps = ((826, 330, f"Keep the best {KEPT}", "with their content and ID"), (435, 330, "Move them to the new time", "own motion, object speed"),
             (44, 330, "Start the next frame", f"with {LEARNED} learned queries"))
    for x, w, name, about in steps:
        f.rect(x, 620, w, 84, fill="model", r=12, tint=0.12)
        f.text(x + w / 2, 656, name, bold=True, anchor="middle")
        f.text(x + w / 2, 682, about, size=15, colour="soft", anchor="middle")
    f.arrow((820, 662), (771, 662), colour="model")
    f.arrow((429, 662), (380, 662), colour="model")
    f.text(44, 742, "An object outside the best 256 is forgotten. Seen again, it gets a new ID.", size=15, colour="wrong")
    f.arrow((1004, 520), (1004, 614), colour="model")
    f.line((209, 614), (209, 538), (600, 538), colour="model")
    f.arrow((600, 538), (600, 520), colour="model")
    return f


def gt_compute() -> Figure:
    f = Figure("gt_compute", 1200, 372, "Most of the computing is the lidar encoder",
               "Share of the computing per frame: lidar encoder 78 percent, camera encoders 20 percent, queries, decoder and head 2 percent. Share of the weights: 45, 40 and 15 percent.")
    f.text(32, 74, "Counted from the layers in the code, not measured on a GPU.", colour="soft")
    for x, title, rows, unit in ((24, "Computing per frame", COMPUTE_G, "{:.0f} billion"), (612, "Weights", WEIGHTS_M, "{:.1f} million")):
        f.panel(x, 96, 564, 252, title)
        total = sum(v for _, v in rows)
        for i, (name, v) in enumerate(rows):
            y = 172 + 64 * i
            f.text(x + 20, y, name)
            f.text(x + 544, y, f"{100 * v / total:.0f} %  ({unit.format(v)})", size=15, colour="soft", anchor="end")
            f.rect(x + 20, y + 10, 524, 12, fill="line", r=4, tint=0.5)
            f.rect(x + 20, y + 10, 524 * v / total, 12, fill="model", r=4)
    return f


FIGURES = (lidar_point_time, crowded_frames, parked_car_near_far, match_distance, evidence_by_distance, gt_model, gt_compute)

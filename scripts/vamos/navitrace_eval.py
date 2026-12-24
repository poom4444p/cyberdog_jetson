"""Score VAMOS on NaviTrace, a public benchmark of real photos (offline).

NaviTrace (https://arxiv.org/abs/2510.26909) scores a path drawn in the image
against paths drawn by people: DTW distance + end-point error + a penalty for
crossing walls, cars, grass... 100 is the human's own path, 0 the average of
a vertical line up the middle of the image, and below 0 is possible.

NaviTrace gives the goal in words and VAMOS takes a pixel, so VAMOS gets the
end of the human's path as its goal (the ORACLE goal). The question answered
is "given the goal, how good is the path?". These numbers do NOT compare with
the public leaderboard, whose models have to find the goal themselves. They
compare with the rows below, which get the same goal:

    straight    a vertical line up the middle of the image; no goal used
    line        a straight line from the start to the goal, the paper's
                "Oracle-Goal Straight Line". The row to beat

The start is part of the benchmark's prompt: the bottom centre of the image,
[0.5, 0.95], where the robot stands; every human path begins there. VAMOS has
no input for it and draws from the first floor point some way ahead, so
`<name>` is its first path (beam 1) with the start put in front, and
`<name>_raw` the same path as answered, which loses points for the missing
stretch. `<name>_best5` picks the best of the five (start in front) by the
score itself, so it is an upper bound, not a result.

    # server first (vamos_mac). --goal_tail, as on the dog, ends every path on
    # the goal by construction: give that run its own name. /health does not
    # tell the two apart, and the server's log says if the tail fell back.
    python vlm_server.py --host 127.0.0.1 --port 8009 --model_path <model> --loc_head
    # then, with an environment that has pyarrow, scipy, scikit-image, pandas:
    python scripts/vamos/navitrace_eval.py --predict base --limit 20
    python scripts/vamos/navitrace_eval.py --score base merged_L --limit 20
    python scripts/vamos/navitrace_eval.py --draw base merged_L --limit 20

Data: the validation parquet files of huggingface.co/datasets/leggedrobotics/
navitrace (169 MB, CC-BY-4.0) in datasets/navitrace. Results go to
output/navitrace. --limit N takes the same N random samples every time, and
--predict skips samples already answered, so a pilot counts towards the full run.
"""
import argparse
import functools
import io
import json
import math
import multiprocessing
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor"))

from cyberdog.planning.checkpoint_projector import vamos_prompt  # noqa: E402
from cyberdog.sim.vamos_client import DEFAULT_URL as URL  # noqa: E402
from cyberdog.sim.vamos_client import VamosPolicy  # noqa: E402

DATA = ROOT / "datasets" / "navitrace"
OUT = ROOT / "output" / "navitrace"
EMBODIMENT = "Legged Robot"
N_POINTS = 5            # points in a VAMOS path; the straight lines get as many
START = (0.5, 0.95)     # where the robot stands, given in the benchmark's prompt
BENT = 0.05             # a human path this far (of image width) off its own chord is "bent"
LINES = ("straight", "line")


# --- geometry ---------------------------------------------------------------
def goal_loc(goal, width, height):
    """A pixel as PaliGemma location bins, as checkpoint_projector does it."""
    return tuple(min(max(int(v / size * 1024), 0), 1023)
                 for v, size in zip(goal, (width, height)))


def line(a, b, n=N_POINTS):
    return [[a[0] + (b[0] - a[0]) * k / (n - 1), a[1] + (b[1] - a[1]) * k / (n - 1)]
            for k in range(n)]


def start_px(width, height):
    return [START[0] * width, START[1] * height]


def baselines(goal, width, height):
    """The rows that need no model, for one sample."""
    start = start_px(width, height)
    return {"straight": line(start, (start[0], 0)), "line": line(start, goal)}


def trim(path):
    """The server pads a short answer by repeating its last point; undo that."""
    path = [list(p) for p in path]
    while len(path) > 2 and path[-1] == path[-2]:
        path.pop()
    return path


def bend(path, width):
    """Largest distance of a path from its own chord, as a share of image width."""
    (ax, ay), (bx, by) = path[0], path[-1]
    chord = math.dist((ax, ay), (bx, by))
    if chord < 1e-9:
        return max(math.dist(p, path[0]) for p in path) / width
    return max(abs((bx - ax) * (y - ay) - (by - ay) * (x - ax)) for x, y in path) / chord / width


# --- data -------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def index():
    """[(sample_id, file, row)] of every sample with a path for the legged robot."""
    import pyarrow.parquet as pq
    out = []
    for f in sorted(DATA.glob("validation-*.parquet")):
        rows = pq.read_table(f, columns=["sample_id", "ground_truth"]).to_pylist()
        out += [(r["sample_id"], str(f), k) for k, r in enumerate(rows)
                if r["ground_truth"].get(EMBODIMENT)]
    if not out:
        raise SystemExit(f"no validation-*.parquet in {DATA} (see the docstring)")
    return out


def pick(limit):
    items = list(index())
    random.Random(0).shuffle(items)
    return items[:limit] if limit else items


def load(items, mask=False):
    """The samples of `items`, one parquet file in memory at a time."""
    import pyarrow.parquet as pq
    cols = ["sample_id", "image", "ground_truth", "task", "metadata"]
    by_file = {}
    for _, f, k in items:
        by_file.setdefault(f, []).append(k)
    for f, ks in by_file.items():
        table = pq.read_table(f, columns=cols + (["segmentation_mask"] if mask else []))
        for k in ks:
            yield table.slice(k, 1).to_pylist()[0]


def open_image(sample):
    from PIL import Image
    return Image.open(io.BytesIO(sample["image"]["bytes"])).convert("RGB")


# --- predict ----------------------------------------------------------------
def predict(name, limit):
    import requests
    if name in LINES or name.endswith(("_raw", "_best5")):
        raise SystemExit(f"{name} is taken")
    model = requests.get(f"{URL}/health", timeout=5).json()
    path = OUT / f"{name}.json"
    doc = json.loads(path.read_text()) if path.exists() else {"server": model, "samples": {}}
    if doc["server"] != model:
        raise SystemExit(f"{path} was made with {doc['server']}, the server now has {model}")
    vamos = VamosPolicy(cam=None, is_free=None)     # asks exactly as the dog does
    todo = [i for i in pick(limit) if i[0] not in doc["samples"]]
    print(f"{name}: {len(todo)} to ask, server {model}", flush=True)
    for n, s in enumerate(load(todo), 1):
        image = open_image(s)
        w, h = image.size
        prompt = vamos_prompt({"loc": goal_loc(s["ground_truth"][EMBODIMENT][0][-1], w, h)})
        t = time.time()
        paths = vamos._request(np.array(image), prompt)
        if len(paths) != vamos.num_samples:
            raise SystemExit(f"{s['sample_id']}: {len(paths)} paths, see the server's log")
        doc["samples"][s["sample_id"]] = {"prompt": prompt, "s": round(time.time() - t, 3),
                                          "paths": paths}
        if n % 20 == 0 or n == len(todo):
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(doc))
            print(f"  {n}/{len(todo)}, median "
                  f"{statistics.median(v['s'] for v in doc['samples'].values()):.2f} s/image", flush=True)


# --- score ------------------------------------------------------------------
def score_paths(paths, truths, seg):
    """Official score of each path, the penalty mask built once per truth.

    Same arithmetic as score.score(), which rebuilds the mask for every path
    (most of its time). tests/test_navitrace_eval.py holds the two together.
    """
    from navitrace_evaluation import score as nt
    masks = [nt.create_penalty_mask(seg, t, EMBODIMENT) for t in truths]
    out = []
    for path in paths:
        # As upstream: a path resampled for one truth goes on to the next resampled.
        costs, p = [], np.array(path, float)
        for truth, mask in zip(truths, masks):
            t = np.array(truth, float)
            if len(p) != len(t):
                p, t = nt.resample_to_match_length(p, t)
            costs.append(nt.calculate_dtw(p, t) + nt.calculate_fde(p, t)
                         + nt.calculate_semantic_penalty(p, mask))
        out.append(float(nt.normalize_score(min(costs))))
    return out


def _score_file(job):
    items, answers = job
    rows = []
    for s in load(items, mask=True):
        truths = s["ground_truth"][EMBODIMENT]
        w, h = open_image(s).size
        paths = baselines(truths[0][-1], w, h)
        for name, samples in answers.items():
            for k, p in enumerate(samples[s["sample_id"]]["paths"]):
                paths[f"{name}#{k}"] = [start_px(w, h)] + trim(p)
            paths[f"{name}_raw"] = trim(samples[s["sample_id"]]["paths"][0])
        scores = dict(zip(paths, score_paths(paths.values(), truths,
                                             np.array(s["segmentation_mask"]))))
        row = {"id": s["sample_id"], "bent": bend(truths[0], w) > BENT,
               "light": s["metadata"]["lighting_conditions"],
               "scores": {k: scores[k] for k in LINES}}
        for name in answers:
            five = [v for k, v in scores.items() if k.startswith(f"{name}#")]
            row["scores"].update({name: five[0], f"{name}_raw": scores[f"{name}_raw"],
                                  f"{name}_best5": max(five)})
        rows.append(row)
    return rows


def ci(values, rounds=5000):
    """95% bootstrap interval of a mean."""
    v = np.array(values, float)
    means = v[np.random.default_rng(0).integers(0, len(v), (rounds, len(v)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def score_all(names, limit, jobs):
    items = pick(limit)
    answers = {n: json.loads((OUT / f"{n}.json").read_text())["samples"] for n in names}
    for n, a in answers.items():
        missing = sum(i[0] not in a for i in items)
        if missing:
            raise SystemExit(f"{n}: {missing} of {len(items)} samples not answered yet (--predict)")
    by_file = {}
    for i in items:
        by_file.setdefault(i[1], []).append(i)
    work = [(v, {n: {i[0]: a[i[0]] for i in v} for n, a in answers.items()})
            for v in by_file.values()]
    with multiprocessing.Pool(jobs) as pool:
        rows = [r for part in pool.imap_unordered(_score_file, work) for r in part]
    rows.sort(key=lambda r: r["id"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"scores_{len(rows)}.json").write_text(json.dumps(rows))

    groups = {"all": rows, "bent": [r for r in rows if r["bent"]],
              "straight": [r for r in rows if not r["bent"]],
              "indoor": [r for r in rows if r["light"] == "Indoor Lighting"]}
    print(f"mean score, {EMBODIMENT}, validation, oracle goal (human path = 100)")
    print(f"{'':16}" + "".join(f"{f'{g} ({len(v)})':>15}" for g, v in groups.items())
          + "    minus `line` [95% CI]    wins")
    for name in rows[0]["scores"]:
        cells = "".join(f"{statistics.mean(r['scores'][name] for r in v):15.1f}" if v
                        else f"{'-':>15}" for v in groups.values())
        d = [r["scores"][name] - r["scores"]["line"] for r in rows]
        lo, hi = ci(d)
        print(f"{name:16}{cells}    {statistics.mean(d):+6.1f} [{lo:+.1f}, {hi:+.1f}]"
              f"{sum(x > 0 for x in d):7d}/{len(d)}")


# --- draw -------------------------------------------------------------------
def draw(names, limit):
    """Contact sheets: human path green, `line` white, one colour per model."""
    from PIL import Image, ImageDraw
    colours = ["#ff3030", "#30a0ff", "#ffb000", "#d050ff"]
    answers = {n: json.loads((OUT / f"{n}.json").read_text())["samples"] for n in names}
    tiles, tw, th = [], 480, 480
    for s in load(pick(limit)):
        image = open_image(s)
        w, h = image.size
        truths = s["ground_truth"][EMBODIMENT]
        pen = ImageDraw.Draw(image)

        def stroke(path, colour, width):
            pen.line([tuple(p) for p in path], fill=colour, width=width)
            x, y = path[-1]
            pen.ellipse([x - 12, y - 12, x + 12, y + 12], outline=colour, width=4)
        stroke(baselines(truths[0][-1], w, h)["line"], "white", 4)
        for t in truths:
            stroke(t, "#20e020", 10)
        for n, c in zip(names, colours):
            stroke(trim(answers[n][s["sample_id"]]["paths"][0]), c, 7)
        image.thumbnail((tw, th - 30))
        tile = Image.new("RGB", (tw, th), "black")
        tile.paste(image, ((tw - image.width) // 2, 0))
        ImageDraw.Draw(tile).text((6, th - 24), f"{s['sample_id'][:12]}  {s['task']}"[:75], fill="white")
        tiles.append(tile)
    for k in range(0, len(tiles), 12):
        part = tiles[k:k + 12]
        sheet = Image.new("RGB", (4 * tw, math.ceil(len(part) / 4) * th))
        for j, t in enumerate(part):
            sheet.paste(t, (j % 4 * tw, j // 4 * th))
        out = OUT / f"sheet_{k // 12}.jpg"
        sheet.save(out, quality=88)
        print(out)
    print("green = human, white = line,", ", ".join(f"{c} = {n}" for n, c in zip(names, colours)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predict", metavar="NAME", help="ask the server, save as NAME")
    ap.add_argument("--score", nargs="*", metavar="NAME", help="score saved answers (none = lines only)")
    ap.add_argument("--draw", nargs="+", metavar="NAME", help="contact sheets of saved answers")
    ap.add_argument("--limit", type=int, default=0, help="only N samples (0 = all 501)")
    ap.add_argument("--jobs", type=int, default=4, help="scoring processes")
    args = ap.parse_args()
    if args.predict:
        predict(args.predict, args.limit)
    if args.score is not None:
        score_all(args.score, args.limit, args.jobs)
    if args.draw:
        draw(args.draw, args.limit)


if __name__ == "__main__":
    main()

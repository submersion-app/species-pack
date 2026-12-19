#!/usr/bin/env python3
"""Builds the diver test set: openly licensed Commons photos and frames from
Commons videos of divers (credited in testdata/people/public.csv), and
frames from the maintainer's own videos, which stay in the work folder.
Each stage caches its results in --work and resumes:

    python -I fetch_people.py photos --work build/people_work
    python -I fetch_people.py videos --work build/people_work
    python -I fetch_people.py own --work build/people_work --folder FOLDER
    python -I fetch_people.py published --work build/people_work
    python -I fetch_people.py boxes --size 384 --set public|own
    python -I fetch_people.py sheets --size 384 --set public|own
    python -I fetch_people.py measured --work build/people_work

Once testdata/people/public.csv lists a kind, `photos` and `videos` fetch
exactly what it lists (the measured set, which the committed labels
describe) and leave it as it is; only without it do they draw a set from
Commons and write it. `measured` prints the public images the measurement
counts (public.csv less excluded.csv), the input to people_engines.py.

`boxes` runs the vision tool (vision_cli/build.sh) with the diver model at a
low bar and writes the candidate boxes and blank label files; `sheets` draws
them for labelling by eye (people_labels.py).

The rules (licences, the seeded choice, which moments become frames) live
in people_testset.py, which is tested in CI. Needs ffmpeg and ffprobe on the
path. Developer-run only.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import add_people  # noqa: E402
import app_repo  # noqa: E402
import fetch_testset  # noqa: E402
import manifest as pack_manifest  # noqa: E402
import people_labels  # noqa: E402
import people_testset as rules  # noqa: E402

DEFAULT_WORK = os.path.join(app_repo.BUILD, "people_work")
TESTDATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata", "people")
PUBLIC_CSV = os.path.join(TESTDATA, "public.csv")
EXCLUDED_CSV = os.path.join(TESTDATA, "excluded.csv")

PHOTO_CATEGORIES = ("Category:Underwater photographs of divers", "Category:Underwater divers")
# Commons categories of videos of divers (December 2026): the diving
# category itself and its three diving subcategories. Its other
# subcategory, "Underwater videos", is mostly fish and is left out, so the
# frames are of dives with divers in them.
VIDEO_CATEGORIES = (
    "Category:Videos of underwater diving",
    "Category:Videos of scuba diving",
    "Category:Videos of cage diving",
    "Category:Videos of diving signals",
)
VIDEO_MIMES = ("video/webm", "application/ogg", "video/ogg")
OWN_SUFFIXES = (".mp4", ".mov", ".m4v")
MAX_ORIGINAL_BYTES = 300 * 1024 * 1024
TRANSCODE_HEIGHT = 720
MIN_PUBLIC_VIDEOS = 30


def _query(params):
    return fetch_testset._get(f"{fetch_testset.COMMONS}?{urllib.parse.urlencode({'format': 'json', **params})}")


def _members(category, kind):
    titles, cont = [], {}
    while True:
        page = _query(
            {"action": "query", "list": "categorymembers", "cmtitle": category, "cmtype": kind, "cmlimit": 500, **cont}
        )
        titles += [m["title"] for m in page["query"]["categorymembers"]]
        if "continue" not in page:
            return titles
        cont = page["continue"]
        time.sleep(0.5)


def _file_pages(category, prop, extra):
    """Every file page in `category`, with `prop` (imageinfo or videoinfo)
    read as imageinfo."""
    pages, cont = [], {}
    prefix = "ii" if prop == "imageinfo" else "vi"
    while True:
        page = _query(
            {
                "action": "query",
                "generator": "categorymembers",
                "gcmtitle": category,
                "gcmtype": "file",
                "gcmlimit": 200,
                "prop": prop,
                f"{prefix}prop": extra,
                **({"iiurlwidth": 1024} if prop == "imageinfo" else {}),
                **cont,
            }
        )
        for p in (page.get("query") or {}).get("pages", {}).values():
            if prop in p:
                p = {**p, "imageinfo": p[prop]}
            pages.append(p)
        if "continue" not in page:
            return pages
        cont = page["continue"]
        time.sleep(0.5)


def _entries(categories, prop, extra, kinds, *, subcategories):
    found = {}
    walked = list(categories)
    if subcategories:
        for category in categories:
            walked += _members(category, "subcat")
    for category in dict.fromkeys(walked):
        for p in _file_pages(category, prop, extra):
            entry = rules.commons_entry(p, kinds)
            if entry is not None:
                if prop == "videoinfo":
                    entry["derivatives"] = (p["imageinfo"][0].get("derivatives") or [])
                    entry["size"] = p["imageinfo"][0].get("size") or 0
                found[entry["id"]] = entry
        time.sleep(0.5)
    return found


def _write_public(kind, rows):
    """Replaces the rows of one kind in the public CSV, keeping the rest."""
    kept = []
    if os.path.exists(PUBLIC_CSV):
        with open(PUBLIC_CSV, newline="", encoding="utf-8") as fh:
            kept = [r for r in csv.DictReader(fh) if r["kind"] != kind]
    os.makedirs(os.path.dirname(PUBLIC_CSV), exist_ok=True)
    with open(PUBLIC_CSV + ".partial", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rules.PUBLIC_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(kept + rows, key=lambda r: (r["kind"], r["id"])))
    os.replace(PUBLIC_CSV + ".partial", PUBLIC_CSV)


def _public_row(entry, kind, ident, frame_s=""):
    return {
        "id": ident,
        "kind": kind,
        "title": entry["title"],
        "author": entry["author"],
        "licence": entry["licence"],
        "page_url": entry["page_url"],
        "file_url": entry["file_url"],
        "frame_s": frame_s,
    }


def _public_rows(kind):
    """The rows of one kind public.csv lists; none when it does not exist."""
    if not os.path.exists(PUBLIC_CSV):
        return []
    with open(PUBLIC_CSV, newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["kind"] == kind]


def fetch_each(items, fetch):
    """`fetch` called on each item, returning the items done and the
    (item, error) pairs skipped: one deleted or unreachable file never
    stops a stage."""
    done, skipped = [], []
    for item in items:
        try:
            fetch(item)
        except Exception as e:  # noqa: BLE001: one bad file never stops the fetch
            skipped.append((item, e))
            continue
        done.append(item)
    return done, skipped


def frames_by_video(rows):
    """public.csv's frame rows as {video id: [(frame id, seconds), ...]}, in
    time order. A frame's id is its video's id and its moment in ms."""
    found = {}
    for r in rows:
        if r["kind"] == "frame":
            found.setdefault(r["id"].rsplit("-", 1)[0], []).append((r["id"], float(r["frame_s"])))
    return {ident: sorted(frames, key=lambda f: f[1]) for ident, frames in found.items()}


def _report_missing(kind, skipped):
    for item, why in skipped:
        print(f"WARNING: {kind} {item} not fetched ({why}); the measurement lacks it")


def stage_photos(work):
    listed = _public_rows("photo")
    if listed:
        chosen = [{"id": r["id"], "file_url": r["file_url"]} for r in listed]
    else:
        path = os.path.join(work, "photos.json")
        chosen = fetch_testset._load(path, None)
        if chosen is None:
            found = _entries(PHOTO_CATEGORIES, "imageinfo", "url|extmetadata|mime", ("image/jpeg",), subcategories=True)
            chosen = [found[i] for i in rules.chosen(list(found), rules.PHOTO_TARGET)]
            fetch_testset._save(path, chosen)
            print(f"{len(found)} openly licensed diver photos found, {len(chosen)} chosen")

    def fetch(entry):
        fetch_testset._download(entry["file_url"], os.path.join(work, "images", f"{entry['id']}.jpg"))
        time.sleep(0.2)

    done, skipped = fetch_each(chosen, fetch)
    if listed:
        _report_missing("photo", [(e["id"], why) for e, why in skipped])
    else:
        for entry, why in skipped:
            print(f"skipped photo {entry['id']}: {why}")
        _write_public("photo", [_public_row(e, "photo", e["id"]) for e in done])
    print(f"{len(done)} photos in {os.path.join(work, 'images')}")


def _duration(path):
    """The video's length in seconds, or None when ffprobe cannot read it."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        ).stdout
        return float(json.loads(out)["format"]["duration"])
    except (subprocess.SubprocessError, OSError, KeyError, ValueError, TypeError):
        return None


def _frame(video, t, out):
    """The frame at `t` seconds as an 8-bit RGB PNG at the video's own size;
    False when ffmpeg cannot write one."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", video, "-frames:v", "1", "-pix_fmt", "rgb24", out],
            capture_output=True,
            timeout=300,
            check=True,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return os.path.exists(out) and os.path.getsize(out) > 0


def _video_source(entry):
    """The 720p transcode Commons lists, else the original when it is not
    too big, else None."""
    for d in entry.get("derivatives", []):
        if str(d.get("height")) == str(TRANSCODE_HEIGHT) and d.get("src"):
            return d["src"]
    if entry.get("size", 0) and entry["size"] <= MAX_ORIGINAL_BYTES:
        return entry["file_url"]
    return None


def _video_infos(ids):
    """Each listed video's original, size and transcodes, read from Commons
    by page id."""
    infos = {}
    for start in range(0, len(ids), 50):
        page = _query(
            {"action": "query", "pageids": "|".join(ids[start : start + 50]), "prop": "videoinfo",
             "viprop": "url|size|derivatives"}
        )
        for p in (page.get("query") or {}).get("pages", {}).values():
            info = (p.get("videoinfo") or [{}])[0]
            if info.get("url"):
                infos[str(p["pageid"])] = {
                    "file_url": info["url"], "size": info.get("size") or 0, "derivatives": info.get("derivatives") or []
                }
        time.sleep(0.5)
    return infos


def _refetch_frames(work, listed):
    """The frames public.csv lists, taken again at their moments."""
    infos = _video_infos(sorted(listed))

    def fetch(ident):
        todo = [(f, t) for f, t in listed[ident] if not os.path.exists(os.path.join(work, "images", f"{f}.png"))]
        if not todo:
            return
        source = _video_source(infos.get(ident, {}))
        if source is None:
            raise ValueError("gone from Commons, or too big with no transcode")
        local = os.path.join(work, "video_download", ident)
        fetch_testset._download(source, local)
        try:
            bad = [f for f, t in todo if not _frame(local, t, os.path.join(work, "images", f"{f}.png"))]
        finally:
            os.remove(local)
        if bad:
            raise ValueError(f"no frame written for {', '.join(bad)}")
        time.sleep(0.2)

    done, skipped = fetch_each(sorted(listed), fetch)
    _report_missing("video", skipped)
    print(f"{sum(len(listed[i]) for i in done)} frames from {len(done)} of {len(listed)} listed videos")


def stage_videos(work):
    listed = frames_by_video(_public_rows("frame"))
    if listed:
        _refetch_frames(work, listed)
        return
    path = os.path.join(work, "videos.json")
    found = fetch_testset._load(path, None)
    if found is None:
        found = _entries(
            VIDEO_CATEGORIES, "videoinfo", "url|extmetadata|mime|size|derivatives", VIDEO_MIMES, subcategories=False
        )
        fetch_testset._save(path, found)
    rows, used, skipped = [], 0, []
    for ident in rules.chosen(list(found), len(found)):
        if len(rows) >= rules.FRAME_TARGET:
            break
        entry = found[ident]
        source = _video_source(entry)
        if source is None:
            skipped.append((ident, "too big, no transcode"))
            continue
        local = os.path.join(work, "video_download", ident)
        try:
            fetch_testset._download(source, local)
        except Exception as e:  # noqa: BLE001: one bad video never stops the fetch
            skipped.append((ident, f"download failed: {e}"))
            continue
        times = rules.frame_times(_duration(local), rules.FRAME_STEP_S, rules.MAX_FRAMES_PER_VIDEO)
        got = 0
        for t in times[: rules.FRAME_TARGET - len(rows)]:
            frame_id = f"{ident}-{int(round(t * 1000))}"
            if _frame(local, t, os.path.join(work, "images", f"{frame_id}.png")):
                entry_row = _public_row(entry, "frame", frame_id, f"{t:.3f}")
                rows.append(entry_row)
                got += 1
        os.remove(local)
        if got:
            used += 1
        else:
            skipped.append((ident, "no frames"))
        time.sleep(0.2)
    _write_public("frame", rows)
    for ident, why in skipped:
        print(f"skipped video {ident}: {why}")
    print(f"{len(found)} openly licensed diver videos found, {len(rows)} frames from {used} videos")
    if used < MIN_PUBLIC_VIDEOS:
        print(f"WARNING: only {used} public videos gave frames (fewer than {MIN_PUBLIC_VIDEOS}); tell the maintainer")


def stage_own(work, folder):
    """Frames from the maintainer's videos, numbered with no source name.
    Their sources are listed only in the work folder; nothing from this
    stage reaches testdata/."""
    import shutil

    own = os.path.join(work, "own")
    # Labels name frames by number, so new frames under old labels would be
    # mislabelled without a word.
    stale = sorted(
        n for n in (os.listdir(own) if os.path.isdir(own) else []) if n.startswith(("labels-", "misses-"))
    )
    if stale:
        raise SystemExit(f"{own} has {', '.join(stale)}, which label the frames this would replace; move them first")
    out_dir = os.path.join(own, "images")
    # Frames are numbered from 0001 each run: an earlier, longer run's
    # frames would otherwise be measured too.
    shutil.rmtree(out_dir, ignore_errors=True)
    names = sorted(
        os.path.relpath(os.path.join(root, f), folder)
        for root, _, files in os.walk(folder)
        for f in files
        if f.lower().endswith(OWN_SUFFIXES) and not f.startswith(".")
    )
    sources, n, videos = [], 0, 0
    for name in rules.chosen(names, len(names)):
        if n >= rules.OWN_TARGET:
            break
        video = os.path.join(folder, name)
        got = 0
        for t in rules.own_times(_duration(video), rules.OWN_PER_VIDEO)[: rules.OWN_TARGET - n]:
            target = os.path.join(out_dir, f"{n + 1:04d}.png")
            if _frame(video, t, target):
                n += 1
                got += 1
                sources.append({"image": os.path.basename(target), "video": name, "frame_s": t})
        videos += 1 if got else 0
    fetch_testset._save(os.path.join(work, "own", "sources.json"), sources)
    print(f"{len(names)} videos found, {n} frames from {videos} videos")


# The labelling run: a low bar, the loosest suppression measured, no cap
# (spec section 3).
LABELLING = {"scoreThreshold": 0.1, "suppressIoU": 0.7, "maxBoxes": 300}
PEOPLE_BLOCK = {
    "format": "rfdetr",
    "file": "detector-people",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "classIndex": 1,
}


def _set_dir(work, which):
    return work if which == "public" else os.path.join(work, "own")


def label_paths(work, which, size):
    """The label and misses files of a set: committed for the public set,
    kept in the work folder for the maintainer's."""
    if which == "public":
        misses = "misses.csv" if size == 384 else f"misses-{size}.csv"
        return os.path.join(TESTDATA, f"labels-{size}.csv"), os.path.join(TESTDATA, misses)
    own = os.path.join(work, "own")
    return os.path.join(own, f"labels-{size}.csv"), os.path.join(own, f"misses-{size}.csv")


def run_tool(work, manifest_path, size, images, out_path):
    """The vision tool over `images` with the published pack's models and the
    diver model at `size`, each from a fresh copy (the tool compiles a
    package once and deletes it). Each line keeps its path, diver boxes,
    failures and time; the animal embeddings are dropped."""
    import shutil
    import tempfile

    published = os.path.join(work, "published")
    tool = os.path.join(work, "species_vision")
    run = tempfile.mkdtemp(dir=work, prefix="run.")
    try:
        copies = {}
        for name, source in (
            ("fish", os.path.join(published, "detector.coreml", "detector.mlpackage")),
            ("meg", os.path.join(published, "detector-megalodon.coreml", "detector.mlpackage")),
            ("cls", os.path.join(published, "classifier.coreml", "classifier.mlpackage")),
            ("people", os.path.join(work, "models", str(size), "detector-people.mlpackage")),
        ):
            copies[name] = os.path.join(run, f"{name}.mlpackage")
            shutil.copytree(source, copies[name])
        done = subprocess.run(
            [tool, "--manifest", manifest_path, "--detector", copies["fish"], "--detector", copies["meg"],
             "--classifier", copies["cls"], "--crop-fit", "centreCrop", "--people", copies["people"]],
            input="\n".join(images) + "\n", capture_output=True, text=True, check=False,
        )
        if done.returncode != 0:
            raise SystemExit(f"the vision tool failed: {done.stderr.strip()[-500:]}")
    finally:
        shutil.rmtree(run, ignore_errors=True)
    keep = ("path", "people", "peopleFailure", "error", "detectMs")
    lines = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    results = [{k: r[k] for k in keep if k in r} for r in lines]
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")
    return results


RELEASES = "https://github.com/submersion-app/species-pack/releases/download"
# The published models the vision tool runs beside the diver model.
PUBLISHED_STEMS = ("detector", "detector-megalodon", "classifier")


def stage_published(work):
    """The published pack the measurement runs on: its manifest, checked
    against the pin add_people.py measures for, and its Core ML models,
    checked against the manifest and unpacked into `<work>/published`."""
    folder = os.path.join(work, "published")
    base = f"{RELEASES}/{add_people.BASE_VERSION}"
    manifest_path = os.path.join(folder, "manifest.json")
    fetch_testset._download(f"{base}/manifest.json", manifest_path)
    if add_people._sha256(manifest_path) != add_people.BASE_MANIFEST_SHA256:
        raise SystemExit(f"{manifest_path} is not the published {add_people.BASE_VERSION} manifest")
    with open(manifest_path, encoding="utf-8") as fh:
        published = json.load(fh)
    for stem in PUBLISHED_STEMS:
        name = pack_manifest.model_zip(stem, "coreml")
        path = os.path.join(folder, name)
        fetch_testset._download(f"{base}/{name}", path)
        pack_manifest.check_file(published, name, path)
        pack_manifest.unpack_model(folder, stem, os.path.join(folder, f"{stem}.coreml"))
    print(f"published {add_people.BASE_VERSION} models in {folder}")


def listed_images(names, ids, excluded=frozenset()):
    """The image files among `names` whose id (the name less its suffix) is
    in `ids`, less the files in `excluded`, sorted: leftovers from an
    earlier run, and images left out of the measurement, are not measured."""
    return sorted(
        n for n in names if not n.startswith(".") and os.path.splitext(n)[0] in ids and n not in excluded
    )


def measured_images(work):
    """The public images the measurement counts, as absolute paths:
    public.csv's, less excluded.csv's."""
    folder = os.path.abspath(os.path.join(work, "images"))
    with open(PUBLIC_CSV, newline="", encoding="utf-8") as fh:
        ids = {r["id"] for r in csv.DictReader(fh)}
    with open(EXCLUDED_CSV, newline="", encoding="utf-8") as fh:
        excluded = {r["image"] for r in csv.DictReader(fh)}
    return [os.path.join(folder, n) for n in listed_images(os.listdir(folder), ids, excluded)]


def check_no_people_failure(results):
    """Stops when the diver model failed: the pipeline turns the model off
    for every later image, so the label files would be partial."""
    failed = [r["path"] for r in results if "peopleFailure" in r]
    if failed:
        raise SystemExit(f"the diver model failed on {len(failed)} images, first {failed[0]}; nothing written")


def stage_boxes(work, which, size):
    base = os.path.join(work, "published", "manifest.json")
    with open(base, encoding="utf-8") as fh:
        manifest = json.load(fh)
    manifest["peopleDetector"] = {"id": f"labelling-{size}", "inputSize": size, **PEOPLE_BLOCK, **LABELLING}
    manifest_path = os.path.join(work, f"labelling-{size}.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh)
    if which == "public":
        images = measured_images(work)
    else:
        folder = os.path.abspath(os.path.join(work, "own", "images"))
        images = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if not f.startswith(".")]
    out_path = os.path.join(_set_dir(work, which), f"boxes-{size}.jsonl")
    results = run_tool(work, manifest_path, size, images, out_path)
    check_no_people_failure(results)
    bad = [r["path"] for r in results if "error" in r]
    rows = people_labels.blank_rows([r for r in results if r["path"] not in bad])
    print(f"{len(results)} images, {len(rows)} candidate boxes, {len(bad)} left out (the tool could not read them)")
    for path in bad:
        print(f"  left out: {os.path.basename(path)}")
    labels, misses = label_paths(work, which, size)
    if os.path.exists(labels):
        print(f"{labels} exists; not overwritten")
        return
    people_labels.write_rows(labels, rows)
    kept = sorted(os.path.basename(r["path"]) for r in results if r["path"] not in bad)
    people_labels.write_rows(misses, [{"image": i, "misses": 0} for i in kept], people_labels.MISS_FIELDS)
    print(f"wrote {labels} and {misses}")


def _crop(image, row, margin=0.15):
    w, h = image.size
    x, y, bw, bh = row["x"] * w, row["y"] * h, row["w"] * w, row["h"] * h
    mx, my = bw * margin, bh * margin
    box = (max(0, x - mx), max(0, y - my), min(w, x + bw + mx), min(h, y + bh + my))
    return image.crop(tuple(int(round(v)) for v in box))


def stage_sheets(work, which, size, per_sheet=40, columns=5, cell=240):
    """Contact sheets: each candidate box cropped with a margin, beside the
    whole image with that box outlined, captioned `<image> #<box> <score>`
    and any label it carries."""
    import csv

    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=18)
    labels, _ = label_paths(work, which, size)
    with open(labels, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("x", "y", "w", "h", "score"):
            r[k] = float(r[k])
    folder = os.path.join(_set_dir(work, which), "images")
    out_dir = os.path.join(_set_dir(work, which), f"sheets-{size}")
    os.makedirs(out_dir, exist_ok=True)
    band = 26
    for start in range(0, len(rows), per_sheet):
        chunk = rows[start : start + per_sheet]
        lines = (len(chunk) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * (2 * cell + 12), lines * (cell + band + 8)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk):
            image = Image.open(os.path.join(folder, r["image"])).convert("RGB")
            x0, y0 = (i % columns) * (2 * cell + 12), (i // columns) * (cell + band + 8)
            caption = f"{r['image']} #{r['box']} {r['score']:.2f} {r.get('label', '')}".strip()
            draw.rectangle((x0, y0, x0 + 2 * cell + 4, y0 + band - 2), fill="black")
            draw.text((x0 + 3, y0 + 3), caption, fill="yellow", font=font)
            crop = _crop(image, r)
            crop.thumbnail((cell, cell))
            sheet.paste(crop, (x0, y0 + band))
            whole = image.copy()
            iw, ih = whole.size
            ImageDraw.Draw(whole).rectangle(
                (r["x"] * iw, r["y"] * ih, (r["x"] + r["w"]) * iw, (r["y"] + r["h"]) * ih),
                outline="red", width=max(2, iw // 150),
            )
            whole.thumbnail((cell, cell))
            sheet.paste(whole, (x0 + cell + 4, y0 + band))
        sheet.save(os.path.join(out_dir, f"sheet-{start // per_sheet:03d}.jpg"), quality=85)
    print(f"{len(rows)} boxes on {(len(rows) + per_sheet - 1) // per_sheet} sheets in {out_dir}")
    _empty_sheets(folder, out_dir, label_paths(work, which, size)[1], {r["image"] for r in rows}, font)


def _empty_sheets(folder, out_dir, misses_path, boxed, font, per_sheet=30, columns=6, cell=330):
    """The images with no candidate box at all, whole, so the people in them
    can be counted as misses."""
    import csv

    from PIL import Image, ImageDraw

    with open(misses_path, newline="", encoding="utf-8") as fh:
        empty = [r["image"] for r in csv.DictReader(fh) if r["image"] not in boxed]
    band = 26
    for start in range(0, len(empty), per_sheet):
        chunk = empty[start : start + per_sheet]
        lines = (len(chunk) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * (cell + 8), lines * (cell + band + 8)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, name in enumerate(chunk):
            x0, y0 = (i % columns) * (cell + 8), (i // columns) * (cell + band + 8)
            draw.rectangle((x0, y0, x0 + cell, y0 + band - 2), fill="black")
            draw.text((x0 + 3, y0 + 3), name, fill="yellow", font=font)
            image = Image.open(os.path.join(folder, name)).convert("RGB")
            image.thumbnail((cell, cell))
            sheet.paste(image, (x0, y0 + band))
        sheet.save(os.path.join(out_dir, f"empty-{start // per_sheet:03d}.jpg"), quality=85)
    print(f"{len(empty)} images with no box on {(len(empty) + per_sheet - 1) // per_sheet} sheets")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("published", "photos", "videos", "own", "boxes", "sheets", "measured"))
    parser.add_argument("--work", default=DEFAULT_WORK)
    parser.add_argument("--folder")
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--set", dest="which", choices=("public", "own"), default="public")
    args = parser.parse_args(argv)
    if args.stage == "published":
        stage_published(args.work)
    elif args.stage == "measured":
        print("\n".join(measured_images(args.work)))
    elif args.stage == "boxes":
        stage_boxes(args.work, args.which, args.size)
    elif args.stage == "sheets":
        stage_sheets(args.work, args.which, args.size)
    elif args.stage == "photos":
        stage_photos(args.work)
    elif args.stage == "videos":
        stage_videos(args.work)
    else:
        if not args.folder:
            parser.error("own needs --folder")
        stage_own(args.work, args.folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())

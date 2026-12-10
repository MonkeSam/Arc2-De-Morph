"""
compare_view.py - generate one comparison image (grid + labels) for each morph or bonafide entry.
"""
import logging
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

IMAGE_KEYS = ("criminal", "demorphed_criminal", "morphed", "demorphed_accomplice", "accomplice")
BONAFIDE_KEYS = ("target", "demorphed", "removed")


def _load(img):
    return img.convert("RGB") if isinstance(img, Image.Image) else Image.open(img).convert("RGB")


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_contact_sheet(
    images,
    labels=None,
    cols=4,
    cell=384,
    pad=10,
    bg=(24, 24, 24),
    out=None,
    title=None,
):
    """Build a grid of images with labels. If `out` is given, save it as a PNG."""
    imgs = [_load(i) for i in images]
    labels = labels or [str(i) for i in range(len(imgs))]
    rows = -(-len(imgs) // cols)
    label_h = 28
    top = 40 if title else 0

    sheet = Image.new(
        "RGB",
        (cols * cell + (cols + 1) * pad, top + rows * (cell + label_h) + (rows + 1) * pad),
        bg,
    )
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((pad, 10), str(title), fill=(255, 255, 255), font=_font(22))

    font = _font(16)
    for i, (im, lab) in enumerate(zip(imgs, labels)):
        r, c = divmod(i, cols)
        x0 = pad + c * (cell + pad)
        y0 = top + pad + r * (cell + label_h + pad)
        im = im.copy()
        im.thumbnail((cell, cell), Image.LANCZOS)
        sheet.paste(im, (x0 + (cell - im.width) // 2, y0))
        draw.text((x0 + 4, y0 + cell + 4), str(lab), fill=(230, 230, 230), font=font)

    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out)
    return sheet


def _slugify(raw: str) -> str:
    return re.sub(r"[^\w\-]+", "_", raw).strip("_")[:80] or "entry"


def export_sheets(
    entries,
    interp_mode,
    out_dir="comparisons",
    cols=5,
    cell=320,
    keys=IMAGE_KEYS,
):
    """Generate one numbered PNG (001_..., 002_...) for each morph entry."""
    out_dir = Path(out_dir) / interp_mode
    out_dir.mkdir(parents=True, exist_ok=True)
    created = []
    for n, entry in enumerate(entries, start=1):
        name = f"{entry['morph_stem']}_{entry['pose']}"
        slug = _slugify(name)

        if any(out_dir.glob(f"*_{slug}.png")):
            continue

        missing = [
            k for k in keys
            if not isinstance(entry[k], Image.Image) and not Path(entry[k]).is_file()
        ]
        if missing:
            msg = f"[SHEET SKIPPED] {name}: missing images {missing}"
            print(msg)
            logger.warning(msg)
            continue

        f = out_dir / f"{n:03d}_{slug}.png"
        try:
            make_contact_sheet(
                images=[entry[k] for k in keys],
                labels=[k.replace("_", " ") for k in keys],
                cols=cols,
                cell=cell,
                out=f,
                title=f"{entry['morph_stem']} | pose: {entry['pose']}",
            )
        except Exception:
            logger.exception("Sheet failed for %s", name)
            print(f"[SHEET FAILED] {name}")
            continue
        created.append(f)
    return created


def export_bonafide_sheets(
    entries,
    interp_mode,
    out_dir="comparisons/BONAFIDE",
    cols=3,
    cell=320,
    keys=BONAFIDE_KEYS,
):
    """Generate one numbered PNG (001_..., 002_...) for each bonafide self-demorphing entry."""
    out_dir = Path(out_dir) / interp_mode
    out_dir.mkdir(parents=True, exist_ok=True)
    created = []
    for n, entry in enumerate(entries, start=1):
        name = entry["pair"]
        slug = _slugify(name)

        if any(out_dir.glob(f"*_{slug}.png")):
            continue

        missing = [
            k for k in keys
            if not isinstance(entry[k], Image.Image) and not Path(entry[k]).is_file()
        ]
        if missing:
            msg = f"[SHEET SKIPPED] {name}: missing images {missing}"
            print(msg)
            logger.warning(msg)
            continue

        subj = entry["subject"]
        t_pose = entry["target_pose"]
        r_pose = entry["removed_pose"]
        custom_labels = {
            "target": f"target ({subj}-{t_pose})",
            "demorphed": "demorphed",
            "removed": f"removed ({subj}-{r_pose})",
        }

        f = out_dir / f"{n:03d}_{slug}.png"
        try:
            make_contact_sheet(
                images=[entry[k] for k in keys],
                labels=[custom_labels.get(k, k) for k in keys],
                cols=cols,
                cell=cell,
                out=f,
                title=f"Subject {subj} | target: {subj}-{t_pose} | removed: {subj}-{r_pose}",
            )
        except Exception:
            logger.exception("Sheet failed for %s", name)
            print(f"[SHEET FAILED] {name}")
            continue
        created.append(f)
    return created

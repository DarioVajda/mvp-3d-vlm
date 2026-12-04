"""Add the example video and its expected-output figure to the exported repos and refresh their README.md and
LICENSE (mvp.release.card).

  python -m mvp.release.example SRC.webm data/release/SpaceTimeVLM-2B [...]

SRC is "UE4Arch.com - Viennese apartment.webm" from Wikimedia Commons (CC BY-SA 4.0). The clip is cut to the
dining room and kitchen (82-111 s), scaled to 960 x 540 at 15 fps, and written as H.264 without audio to
<repo>/examples/room.mp4 with its attribution in <repo>/examples/README.md. The clip is cut once
(data/release/room.mp4) and reused afterwards, since re-encoding is not bit-exact and the models' answers
(card.EXAMPLE_ANSWERS, all correct: 6 chairs) were checked on that file. <repo>/examples/expected_output.jpg shows a
few of its frames, the question and that model's answer.
"""
import shutil
import sys
from fractions import Fraction
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

from mvp.release import card

T0, T1, FPS, SIZE = 82.0, 111.0, 15, (960, 540)


def cut(src, dst):
    inp = av.open(str(src))
    s = inp.streams.video[0]
    out = av.open(str(dst), "w")
    v = out.add_stream("libx264", rate=FPS)
    v.width, v.height, v.pix_fmt = *SIZE, "yuv420p"
    v.options = {"crf": "23", "preset": "slow", "movflags": "+faststart"}
    nxt, n = T0, 0
    for f in inp.decode(s):
        t = float(f.pts * s.time_base)
        if t > T1:
            break
        if t >= nxt:
            g = av.VideoFrame.from_image(f.to_image().resize(SIZE))
            g.pts, g.time_base = n, Fraction(1, FPS)
            for p in v.encode(g):
                out.mux(p)
            n, nxt = n + 1, nxt + 1 / FPS
    for p in v.encode():
        out.mux(p)
    out.close()
    return n


def frames_at(clip, seconds):
    inp = av.open(str(clip))
    s = inp.streams.video[0]
    want, got = list(seconds), []
    for f in inp.decode(s):
        if want and float(f.pts * s.time_base) >= want[0]:
            got.append(f.to_image())
            want.pop(0)
    assert not want, want
    return got


def figure(frames, size):
    """2 x 2 frames, then the question and the model's answer."""
    w, h, gap, pad = 640, 360, 6, 24
    font, bold = ImageFont.load_default(28), ImageFont.load_default(30)
    img = Image.new("RGB", (2 * w + gap, 2 * h + gap + 2 * pad + 90), "white")
    for i, f in enumerate(frames):
        img.paste(f.resize((w, h)), ((i % 2) * (w + gap), (i // 2) * (h + gap)))
    d = ImageDraw.Draw(img)
    y = 2 * h + gap + pad
    d.text((pad, y), f"Question: {card.EXAMPLE_QUESTION}", font=font, fill=(60, 60, 60))
    d.text((pad, y + 48), f"SpaceTimeVLM-{size}: {card.EXAMPLE_ANSWERS[size]}", font=bold, fill="black")
    return img


def main():
    src, folders = Path(sys.argv[1]), [Path(f) for f in sys.argv[2:]]
    clip = folders[0].parent / "room.mp4"
    if not clip.exists():
        print("frames", cut(src, clip), flush=True)
    print(clip, clip.stat().st_size, "bytes", flush=True)
    frames = frames_at(clip, card.EXAMPLE_FRAMES)
    for folder in folders:
        size = folder.name.removeprefix("SpaceTimeVLM-")
        (folder / "examples").mkdir(exist_ok=True)
        shutil.copy(clip, folder / "examples" / "room.mp4")
        (folder / "examples" / "README.md").write_text(card.EXAMPLE_README)
        figure(frames, size).save(folder / "examples" / "expected_output.jpg", quality=90)
        (folder / "LICENSE").write_text(card.LICENSE)
        (folder / "README.md").write_text(card.readme(size, *card_args(folder)))
        print(folder, "done", flush=True)


def card_args(folder):
    """base model id and the Qwen / VGGT revisions, read back from the README the build wrote."""
    text = (folder / "README.md").read_text()
    base_id = text.split("base_model:\n- ", 1)[1].split("\n", 1)[0]
    qwen = text.split(f"Base: {base_id} (revision `", 1)[1].split("`", 1)[0]
    vggt = text.split("VGGT-1B (revision `", 1)[1].split("`", 1)[0]
    return base_id, qwen, vggt


if __name__ == "__main__":
    main()

"""Synthesise drum-kit photos with Qwen-Image.

Usage:
  python3 qwen/generate.py --out qwen_out --kits 200 --seed 1
  python3 qwen/generate.py --out qwen_out --start 200 --kits 200   # resume / shard

Writes, under OUT:
  img/<id>.jpg        the generated photo (default 1024x576, 16:9)
  meta/<id>.json      the prompt and the attributes it was built from

Re-running skips ids whose img/<id>.jpg already exists, so long runs resume and
you can shard across GPUs by giving each process a different --start.

Model: Qwen/Qwen-Image via diffusers (needs a GPU; ~a few GB of weights, cached
in HF_HOME). This step only makes pixels; qwen/label.py adds the instrument
labels afterwards.
"""
import argparse
import json
import os
import random

CAMERAS = ["front of the kit at the drummer's eye level",
           "a high three-quarter angle from the drummer's right",
           "a high three-quarter angle from the drummer's left",
           "slightly above and behind, over the drummer's shoulder",
           "a low angle near the floor looking up at the kit",
           "a wide side-on view of the whole kit"]
ROOMS = ["a home practice room", "a small rehearsal studio", "a dim stage with coloured wash lighting",
         "a recording studio live room", "a garage", "a carpeted basement", "an outdoor festival stage"]
LIGHTS = ["soft daylight from a window", "warm tungsten lamps", "cool stage spotlights",
          "hard directional light with strong shadows", "flat even studio light"]
FINISHES = ["glossy black", "natural maple", "white sparkle", "red wine lacquer", "blue sparkle",
            "vintage silver sparkle", "matte grey", "amber transparent acrylic"]
SIZES = [4, 5]   # pieces (kick + snare + toms)
LENSES = ["shot on a 35mm lens", "shot on a 50mm lens", "shot on a wide 24mm lens"]


def build_prompt(rng):
    pieces = rng.choice(SIZES)
    toms = pieces - 2  # kick + snare are always present
    finish = rng.choice(FINISHES)
    room = rng.choice(ROOMS)
    light = rng.choice(LIGHTS)
    cam = rng.choice(CAMERAS)
    lens = rng.choice(LENSES)
    lefty = rng.random() < 0.15
    has_drummer = rng.random() < 0.5
    cymbals = rng.choice(["a hi-hat, a ride and one crash", "a hi-hat, a ride and two crashes",
                          "a hi-hat and one crash", "a hi-hat, a ride and a crash"])
    drummer = (" A drummer is seated at the kit holding wooden drumsticks, mid-performance."
               if has_drummer else " No person is in the frame.")
    hand = "left-handed (open-handed mirror) layout" if lefty else "standard right-handed layout"
    prompt = (
        f"A photorealistic photograph of a complete acoustic drum kit in {room}. "
        f"A {pieces}-piece kit in a {finish} finish: one kick drum with a bass pedal, "
        f"a snare drum, {toms} rack/floor toms, plus {cymbals} on stands, and hi-hat "
        f"cymbals on a stand with a foot pedal. {hand.capitalize()}. "
        f"{light.capitalize()}, {lens}, seen from {cam}.{drummer} "
        f"Sharp focus, realistic hardware and cymbal stands, no text, no logos, no watermark."
    )
    meta = dict(pieces=pieces, toms=toms, finish=finish, room=room, light=light,
                camera=cam, lens=lens, left_handed_layout=lefty, has_drummer=has_drummer,
                cymbals=cymbals, prompt=prompt)
    return prompt, meta


NEG = ("cartoon, drawing, illustration, 3d render, cgi, distorted, deformed, extra limbs, "
       "blurry, lowres, text, watermark, logo, signature, electronic drum kit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--kits", type=int, default=100, help="how many images to generate")
    ap.add_argument("--start", type=int, default=0, help="first id (for sharding / resume)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default="Qwen/Qwen-Image")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=576)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=4.0, help="true_cfg_scale for Qwen-Image")
    ap.add_argument("--dry-run", action="store_true", help="write prompts/meta only, no model, no images")
    a = ap.parse_args()

    img_dir = os.path.join(a.out, "img")
    meta_dir = os.path.join(a.out, "meta")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    pipe = None
    if not a.dry_run:
        import torch
        from diffusers import DiffusionPipeline
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"loading {a.model} on {device} ({dtype}) ...", flush=True)
        pipe = DiffusionPipeline.from_pretrained(a.model, torch_dtype=dtype)
        pipe = pipe.to(device)

    made = 0
    for i in range(a.start, a.start + a.kits):
        iid = f"q{i:05d}"
        img_path = os.path.join(img_dir, f"{iid}.jpg")
        if os.path.exists(img_path):
            continue
        rng = random.Random(f"{a.seed}:{i}")   # reproducible per id
        prompt, meta = build_prompt(rng)
        meta["id"] = iid
        with open(os.path.join(meta_dir, f"{iid}.json"), "w") as f:
            json.dump(meta, f, indent=1)
        if a.dry_run:
            made += 1
            continue
        import torch
        g = torch.Generator(device=pipe.device).manual_seed(a.seed * 100000 + i)
        out = pipe(prompt=prompt, negative_prompt=NEG, width=a.width, height=a.height,
                   num_inference_steps=a.steps, true_cfg_scale=a.cfg, generator=g)
        out.images[0].convert("RGB").save(img_path, quality=92)
        made += 1
        if made % 10 == 0:
            print(f"  {made} images ... (last {iid})", flush=True)

    if a.dry_run:
        print(f"wrote {made} prompt records into {meta_dir} (dry run, no images)")
    else:
        print(f"generated {made} new images into {img_dir}")


if __name__ == "__main__":
    main()

"""
Render bench/bench.yaml from a pairs.yaml file.

Usage:
    python bench/render_bench_yaml.py bench/pairs.yaml > bench/bench.yaml

The pairs.yaml schema is:

    defaults:
      window_size: auto    # int, or "auto" => use training-time VIDEO.WINDOW_SIZE
      chunk_size:  auto    # int, or "auto" => use training-time VIDEO.CHUNK_SIZE
      streaming:   false
      sku:         "NC_A100_v4:80G1"
      sla_tier:    "Basic"
    pairs:
      - { exp: exp_h4_encoder_temporal_pe, step: 28000 }
      - { exp: exp_h4a_low_lr,             step: 30000, streaming: true }
      # Optional per-pair overrides: window_size, chunk_size, streaming, sku,
      # sla_tier, gt_dir, ho3d_val_dir, name.

When window_size / chunk_size is "auto", bench/azure_eval.sh greps the
corresponding key out of the checkpoint's model_config.yaml on the
Azure mount at runtime — i.e. eval matches training.

The resulting bench.yaml mirrors exp_h6_v2.yaml's target/storage/environment
blocks and emits one job per pair.
"""
from __future__ import print_function

import argparse
import os
import sys
from textwrap import indent

try:
    import yaml
except ImportError:
    print("ERROR: PyYAML is required (pip install pyyaml).", file=sys.stderr)
    raise


# ---------------------------------------------------------------------------
# Template: keep target / storage / environment / code blocks identical to
# the training yaml so we share the same env + mounts on Singularity.
# ---------------------------------------------------------------------------
HEADER_TMPL = """description: "{description}"

target:
  service: Singularity
  name: msrresrchbasicvc
  resource_group: gcr-singularity
  workspace_name: azmlws2igshare

environment:
  image: amlt-sing/acpt-torch2.7.1-py3.10-cuda12.6-ubuntu22.04
  setup:
    - export OPENSSL_FIPS=0
    - export OPENSSL_CONF=/dev/null
    - pip install tensorboard gdown
    - pip install -v -e third-party/ViTPose
    - pip install git+https://github.com/facebookresearch/detectron2.git --no-build-isolation
    - pip install git+https://github.com/mattloper/chumpy.git --no-build-isolation
    - pip install -e .[all]
    - pip install pyrootutils
    - pip install webdataset
    - pip install hydra-core hydra-submitit-launcher hydra-colorlog rich
    - pip install gdown scikit-image pyrender smplx==0.1.28 timm==1.0.22 einops xtcocotools pandas
    - pip uninstall --yes opencv-python
    - pip install opencv-python-headless
    - pip install numpy==1.26.1
    - sudo apt-get -y install freeglut3-dev
    - sudo apt-get -y install libglfw3-dev libgles2-mesa-dev
    - pip install open_clip_torch tensorboard

storage:
  output:
    storage_account_name: igshare
    container_name: t-zeyihuang
    mount_dir: /mnt/output
  external:
    storage_account_name: igshare
    container_name: t-zeyihuang
    mount_dir: /mnt/t-zeyihuang

code:
  local_dir: /datadisk/t-zeyihuang/hamer_clean

jobs:
"""

JOB_TMPL = """- name: {name}
  sku: {sku}
  process_count_per_node: 1
  sla_tier: {sla_tier}
  identity: managed
  command:
  - {command}
  submit_args:
    env:
      {{
        MKL_THREADING_LAYER: GNU,
        LD_PRELOAD: /usr/lib/x86_64-linux-gnu/libstdc++.so.6,
        OPENSSL_FIPS: "0",
        OPENSSL_CONF: /dev/null
      }}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _coerce_size(v):
    """Accept ints, numeric strings, or the sentinel "auto".

    Returns either int or the literal string "auto" (passed through to
    bench/azure_eval.sh, which resolves it from MODEL_CONFIG at runtime).
    """
    if v is None:
        return "auto"
    if isinstance(v, int):
        return v
    s = str(v).strip().lower()
    if s == "auto":
        return "auto"
    try:
        return int(s)
    except ValueError:
        raise SystemExit(f"Invalid window/chunk size {v!r}: expected int or 'auto'.")


def _short_exp(exp):
    """Strip common prefixes so the job name fits in 32 chars."""
    s = exp
    for pre in ("frozen_tc_", "exp_", "hamer_clean_", "hamer_"):
        if s.startswith(pre):
            s = s[len(pre):]
            break
    # Allow only [a-z0-9_]
    s = "".join(c if c.isalnum() or c == "_" else "_" for c in s.lower())
    return s


def _step_suffix(step):
    """8000 -> '8k', 12500 -> '12500', 30000 -> '30k'."""
    if step % 1000 == 0:
        return f"{step // 1000}k"
    return str(step)


def _job_name(exp, step):
    """amlt job names: lowercase, dash/underscore-only, <= 32 chars."""
    name = f"eval_{_short_exp(exp)}_s{_step_suffix(step)}"
    # Trim if too long; amlt allows 32 chars.
    return name[:32]


def _command(exp, step, ws, cs, streaming, gt_dir, ho3d_val_dir):
    ckpt_glob = f"/mnt/output/{exp}/checkpoints/epoch=*-step={step}.ckpt"
    cfg  = f"/mnt/output/{exp}/model_config.yaml"
    ws_tag = "wauto" if ws == "auto" else f"w{ws}"
    cs_tag = "cauto" if cs == "auto" else f"c{cs}"
    out  = f"/mnt/output/bench/{exp}/step{step}_{ws_tag}{cs_tag}_s{str(streaming).lower()}"
    # Use `export` so the sub-shell that runs bench/azure_eval.sh inherits
    # the env vars. (Without `export`, the assignments are shell-local and
    # `: ${CKPT_PATH:?}` inside the script fails.)
    # CKPT_PATH is a glob — azure_eval.sh resolves epoch=*-step=N.ckpt at runtime.
    parts = [
        "export OPENSSL_FIPS=0",
        "export OPENSSL_CONF=/dev/null",
        f'export CKPT_PATH="{ckpt_glob}"',
        f'export MODEL_CONFIG="{cfg}"',
        f'export OUT_DIR="{out}"',
        f'export WINDOW_SIZE={ws}',
        f'export CHUNK_SIZE={cs}',
        f'export STREAMING={"true" if streaming else "false"}',
        f'export GT_DIR="{gt_dir}"',
        f'export HO3D_VAL_DIR="{ho3d_val_dir}"',
        "bash bench/azure_eval.sh",
    ]
    return " && ".join(parts)


# ---------------------------------------------------------------------------
# Main rendering
# ---------------------------------------------------------------------------
def render(pairs_cfg_path, description=None):
    with open(pairs_cfg_path) as f:
        cfg = yaml.safe_load(f)

    defaults = cfg.get("defaults", {}) or {}
    ws_d = _coerce_size(defaults.get("window_size", "auto"))
    cs_d = _coerce_size(defaults.get("chunk_size", "auto"))
    stream_d = bool(defaults.get("streaming", False))
    sku_d = defaults.get("sku", "NC_A100_v4:80G1")
    sla_d = defaults.get("sla_tier", "Basic")
    gt_d  = defaults.get("gt_dir", "/mnt/t-zeyihuang/data/ho3d_gt")
    ho3d_d = defaults.get("ho3d_val_dir",
                          "/mnt/t-zeyihuang/data/hamer_training_data/video_data/ho3d-val")

    pairs = cfg.get("pairs") or []
    if not pairs:
        raise SystemExit("No pairs found in {!r}.".format(pairs_cfg_path))

    if description is None:
        n_pairs = len(pairs)
        first = pairs[0]
        description = (f"Eval sweep: {n_pairs} pair(s), "
                       f"first={first['exp']} step={first['step']}, "
                       f"defaults w={ws_d} c={cs_d} streaming={stream_d}").replace('"', "'")

    out = [HEADER_TMPL.format(description=description)]

    seen_names = set()
    for pair in pairs:
        exp = pair["exp"]
        step = int(pair["step"])
        ws = _coerce_size(pair.get("window_size", ws_d))
        cs = _coerce_size(pair.get("chunk_size", cs_d))
        stream = bool(pair.get("streaming", stream_d))
        sku = pair.get("sku", sku_d)
        sla = pair.get("sla_tier", sla_d)
        gt = pair.get("gt_dir", gt_d)
        ho3d = pair.get("ho3d_val_dir", ho3d_d)
        name = pair.get("name") or _job_name(exp, step)
        # Disambiguate if the same (exp, step) is evaluated with two configs.
        base = name
        i = 2
        while name in seen_names:
            suffix = f"_v{i}"
            name = (base[:32 - len(suffix)] + suffix)
            i += 1
        if len(name) > 32:
            raise SystemExit(f"Job name {name!r} exceeds 32 chars.")
        seen_names.add(name)

        cmd = _command(exp, step, ws, cs, stream, gt, ho3d)
        out.append(JOB_TMPL.format(
            name=name,
            sku=sku,
            sla_tier=sla,
            command=cmd,
        ))

    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs_yaml")
    ap.add_argument("--description", default=None,
                    help="Optional --description string for amlt run.")
    ap.add_argument("-o", "--output", default=None,
                    help="Write to this file instead of stdout.")
    args = ap.parse_args()

    text = render(args.pairs_yaml, description=args.description)
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            f.write(text)
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()

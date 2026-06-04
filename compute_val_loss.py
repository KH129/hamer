"""Compute val loss for a list of checkpoints on the HO3D val set."""
import os
import sys
import glob
import json
import argparse
import torch
import numpy as np
from pathlib import Path


def compute_val_loss(checkpoint_path, model_config_path, max_batches=None):
    """Load a checkpoint and compute val loss on HO3D val set."""
    from hamer.models import HAMER
    from hamer.configs import get_config, dataset_config
    from hamer.datasets import HAMERDataModule
    from hamer.utils import recursive_to

    # Load model config
    model_cfg = get_config(model_config_path, update_cachedir=True)

    # Fix unresolved yacs interpolation
    import re
    model_cfg.defrost()
    data_dir = model_cfg.MANO.DATA_DIR
    for key in ['MEAN_PARAMS', 'MODEL_PATH']:
        val = getattr(model_cfg.MANO, key, '')
        if '${MANO.DATA_DIR}' in str(val):
            setattr(model_cfg.MANO, key, re.sub(r'.*\$\{MANO\.DATA_DIR\}/', data_dir, val))
    if 'PRETRAINED_WEIGHTS' in model_cfg.MODEL.BACKBONE:
        model_cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS')
    model_cfg.freeze()

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = HAMER(model_cfg)
    state_dict = checkpoint.get('state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model = model.cuda().eval()

    # Get dataset config
    dataset_cfg_name = model_cfg.get('DATASET_CONFIG', 'datasets_video_wds.yaml')
    dataset_cfg = dataset_config(dataset_cfg_name)
    dataset_cfg.defrost()

    # Fix URLs for local blob mount
    for name in dataset_cfg:
        if hasattr(dataset_cfg[name], 'URLS'):
            urls = dataset_cfg[name].URLS
            if '/mnt/t-zeyihuang/' in urls:
                dataset_cfg[name].URLS = urls.replace('/mnt/t-zeyihuang/', '/datadisk/t-zeyihuang/mercury-t-zeyihuang2/')
    dataset_cfg.freeze()

    # Create datamodule and val loader
    datamodule = HAMERDataModule(model_cfg, dataset_cfg)
    datamodule.setup()
    val_loader = datamodule.val_dataloader()

    losses = []
    loss_components = {}
    n_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = recursive_to(batch, torch.device('cuda'))
            output = model.forward_step(batch, train=False)
            # Flatten video batch (B, T, ...) → (B*T, ...) for loss computation
            flat_batch = model._flatten_video_batch(batch)
            loss = model.compute_loss(flat_batch, output, train=False)

            if not torch.isnan(loss):
                losses.append(loss.item())
                for k, v in output['losses'].items():
                    if k not in loss_components:
                        loss_components[k] = []
                    if not torch.isnan(v):
                        loss_components[k].append(v.item())

            n_batches += 1
            if max_batches and n_batches >= max_batches:
                break

    result = {
        'checkpoint': os.path.basename(checkpoint_path),
        'n_batches': n_batches,
        'val_loss_mean': float(np.mean(losses)) if losses else float('nan'),
        'val_loss_std': float(np.std(losses)) if losses else float('nan'),
        'val_loss_median': float(np.median(losses)) if losses else float('nan'),
    }
    for k, v in loss_components.items():
        result[k + '_mean'] = float(np.mean(v)) if v else float('nan')

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_dir', required=True, help='Directory with checkpoints')
    parser.add_argument('--model_config', default=None, help='Path to model_config.yaml (auto-detected from blob if omitted)')
    parser.add_argument('--output', default='val_loss_results.json')
    parser.add_argument('--max_batches', type=int, default=None, help='Limit batches per checkpoint')
    parser.add_argument('--steps', nargs='*', type=int, help='Specific steps to evaluate (default: all)')
    args = parser.parse_args()
    
    # Find checkpoints (exclude -v1 duplicates)
    ckpts = sorted([c for c in glob.glob(os.path.join(args.ckpt_dir, '*.ckpt')) if '-v1' not in c])
    
    if args.steps:
        filtered = []
        for c in ckpts:
            step_str = c.split('step=')[1].replace('.ckpt', '').split('-')[0]
            step = int(step_str)
            if step in args.steps:
                filtered.append(c)
        ckpts = filtered
    
    print(f"Found {len(ckpts)} checkpoints to evaluate")

    # Find model config
    model_config = args.model_config
    if not model_config:
        # Try to find from blob experiment dir
        ckpt_dir_name = os.path.basename(args.ckpt_dir.rstrip('/'))
        # Strip _ckpt suffix if present
        exp_name = ckpt_dir_name.replace('wds_', '').replace('_ckpt', '')
        blob_config = f'/datadisk/t-zeyihuang/mercury-t-zeyihuang2/{exp_name}/model_config.yaml'
        if os.path.exists(blob_config):
            model_config = blob_config
            print(f"Auto-detected model config: {model_config}")
        else:
            print(f"ERROR: Could not find model_config.yaml. Tried: {blob_config}")
            print("Please specify --model_config path")
            sys.exit(1)
    
    results = []
    for i, ckpt_path in enumerate(ckpts):
        step = int(ckpt_path.split('step=')[1].replace('.ckpt', '').split('-')[0])
        print(f"\n[{i+1}/{len(ckpts)}] Step {step}: {os.path.basename(ckpt_path)}")
        
        try:
            result = compute_val_loss(ckpt_path, model_config, max_batches=args.max_batches)
            result['step'] = step
            results.append(result)
            print(f"  val_loss: {result['val_loss_mean']:.4f} ± {result['val_loss_std']:.4f} (median: {result['val_loss_median']:.4f}, {result['n_batches']} batches)")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    # Sort by step
    results.sort(key=lambda x: x['step'])
    
    # Print summary table
    print("\n" + "=" * 60)
    print("Val Loss Summary")
    print("=" * 60)
    print(f"{'Step':>6s} | {'Mean':>8s} | {'Median':>8s} | {'Std':>8s}")
    print("-" * 40)
    for r in results:
        print(f"{r['step']:>6d} | {r['val_loss_mean']:>8.4f} | {r['val_loss_median']:>8.4f} | {r['val_loss_std']:>8.4f}")
    
    # Save
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {args.output}")


if __name__ == '__main__':
    main()

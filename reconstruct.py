import argparse
import json
import os

import numpy as np
import SimpleITK as sitk
import torch
from omegaconf import OmegaConf

from xsvct.data import Normalizer, SVCTDataset
from xsvct.diffusion import load_model
from xsvct.geometry import Geometry
from xsvct.guidance import ConsistencyLoss
from xsvct.metrics import evaluate
from xsvct.sampler import GuidedSampler, make_scheduler


def save_nii(x, path):
    sitk.WriteImage(sitk.GetImageFromArray(x.detach().float().cpu().numpy()), path)


def nearest_views(angles_deg, all_angles):
    diff = (torch.as_tensor(angles_deg)[:, None] - all_angles[None]).abs() % 360
    return torch.minimum(diff, 360 - diff).argmin(1)


def make_sampler(model, sched_cfg, inf, steps=None):
    return GuidedSampler(model, make_scheduler(sched_cfg, inf.scheduler), steps or inf.num_inference_steps,
                         inf.chunk_size, lr=inf.guidance.lr, adam_betas=inf.guidance.adam_betas, eta=inf.eta)


def guidance_kwargs(inf):
    return {k: v for k, v in OmegaConf.to_container(inf.guidance).items() if k not in ('lr', 'adam_betas')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--views', type=int, nargs='+', default=[4])
    parser.add_argument('--cases', default='0:1')
    parser.add_argument('--split', default='val')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default=None)
    parser.add_argument('--gpu', type=int, default=0)
    args, overrides = parser.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides))
    inf, device = cfg.inference, torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(device)
    out_dir = args.out or os.path.join(cfg.train.out_dir, 'reconstructions')
    os.makedirs(out_dir, exist_ok=True)

    geometry = Geometry(**OmegaConf.to_container(cfg.geometry))
    normalizer = Normalizer(*cfg.data.common.input_projection_min_max)
    model, sched_cfg = load_model(args.ckpt, use_ema=inf.use_ema, device=device)
    sampler, loss_kw = make_sampler(model, sched_cfg, inf), guidance_kwargs(inf)

    common = OmegaConf.to_container(cfg.data.common, resolve=True)
    common.update(input_projection_min_max=None, return_volume=True)
    data = SVCTDataset(split=args.split, **common)
    start, stop = (int(s) if s else None for s in args.cases.split(':'))
    results = {}
    for idx in range(*slice(start, stop).indices(len(data))):
        case = data[idx]
        proj, all_angles = case['projection'], case['angle_in_degrees']
        novel_angles = torch.arange(inf.n_novel) * 360. / inf.n_novel
        novel_ref = proj[nearest_views(novel_angles, all_angles)]
        for m in args.views:
            ids = nearest_views(torch.arange(m) * inf.measured_arc / m, all_angles)
            name = f"{case['casename']}_{m}v"
            guidance = ConsistencyLoss(geometry, normalizer, proj[ids], all_angles[ids], novel_angles, device, **loss_kw)
            x = sampler(novel_angles, (1, *proj.shape[1:]), guidance=guidance,
                        generator=torch.Generator(device).manual_seed(args.seed))
            novel = normalizer.inverse(x[:, 0])
            with torch.no_grad():
                volume = guidance.reconstruct(novel).flip(tuple(inf.recon_flip))
            if inf.get('recon_to_hu'):
                volume = volume / inf.recon_to_hu[0] + inf.recon_to_hu[1]
            save_nii(novel, os.path.join(out_dir, f'{name}_novel.nii.gz'))
            save_nii(volume, os.path.join(out_dir, f'{name}_recon.nii.gz'))
            res = {'nvs': evaluate(novel.cpu(), novel_ref, device)}
            if 'image' in case:
                window = tuple(inf.eval_window) if inf.get('eval_window') else None
                res['recon'] = evaluate(volume.cpu(), case['image'], device, intensity_window=window)
            results[name] = res
            print(name, json.dumps(res), flush=True)

    summary = {}
    for m in args.views:
        rows = [r for k, r in results.items() if k.endswith(f'_{m}v')]
        summary[f'{m}v'] = {task: {k: float(np.mean([r[task][k] for r in rows])) for k in rows[0][task]}
                            for task in rows[0]}
    print(json.dumps(summary, indent=2))
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump({'args': vars(args), 'cases': results, 'mean': summary}, f, indent=2)


if __name__ == '__main__':
    main()

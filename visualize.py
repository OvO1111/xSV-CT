import argparse

import matplotlib
import torch
from omegaconf import OmegaConf

from reconstruct import guidance_kwargs, make_sampler, nearest_views
from xsvct.data import Normalizer, SVCTDataset
from xsvct.diffusion import load_model
from xsvct.geometry import Geometry
from xsvct.guidance import ConsistencyLoss

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def psnr(x, ref):
    return (10 * torch.log10((ref.max() - ref.min()) ** 2 / ((x - ref) ** 2).mean())).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--case', type=int, default=0)
    parser.add_argument('--split', default='val')
    parser.add_argument('--views', type=int, default=4)
    parser.add_argument('--show', type=float, nargs='+', default=[0, 40, 90, 130, 180, 220, 270, 310])
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--out', default='overview.png')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    args, overrides = parser.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides))
    inf, dev = cfg.inference, torch.device(f'cuda:{args.gpu}')
    steps = args.steps or inf.num_inference_steps

    model, sched_cfg = load_model(args.ckpt, use_ema=inf.use_ema, device=dev)
    norm = Normalizer(*cfg.data.common.input_projection_min_max)
    common = OmegaConf.to_container(cfg.data.common, resolve=True)
    common.update(input_projection_min_max=None, max_size=args.case + 1)
    case = SVCTDataset(split=args.split, **common)[args.case]
    proj, angles = case['projection'], case['angle_in_degrees']
    shape = (1, *proj.shape[1:])
    novel = torch.arange(inf.n_novel) * 360. / inf.n_novel
    show = novel[nearest_views(torch.tensor(args.show), novel)]
    measured_ids = nearest_views(torch.arange(args.views) * inf.measured_arc / args.views, angles)
    real = norm(proj[nearest_views(show, angles)])

    sampler = make_sampler(model, sched_cfg, inf, steps)
    unguided = sampler(show, shape, generator=torch.Generator(dev).manual_seed(args.seed))[:, 0].cpu()
    guidance = ConsistencyLoss(Geometry(**OmegaConf.to_container(cfg.geometry)), norm, proj[measured_ids],
                               angles[measured_ids], novel, dev, **guidance_kwargs(inf))
    guided = sampler(novel, shape, guidance=guidance, generator=torch.Generator(dev).manual_seed(args.seed))
    guided = guided[nearest_views(show, novel), 0].cpu()

    measured_deg = {round(float(a)) for a in angles[measured_ids]}
    rows = [('real projection', real), ('unguided sample', unguided),
            (f'guided ({args.views} input views)', guided), ('|guided - real|', (guided - real).abs())]
    fig, ax = plt.subplots(len(rows), len(show), figsize=(2 * len(show), 2.15 * len(rows)), squeeze=False)
    for r, (name, imgs) in enumerate(rows):
        for k in range(len(show)):
            err = r == len(rows) - 1
            ax[r, k].imshow(imgs[k].numpy(), cmap='magma' if err else 'gray', vmin=0 if err else -1,
                            vmax=0.5 if err else 1.6)
            ax[r, k].set_xticks([]), ax[r, k].set_yticks([])
            if r == 0:
                deg = round(float(show[k]))
                ax[r, k].set_title(f'θ = {deg}°' + (' (input)' if deg in measured_deg else ''), fontsize=9)
            if k == 0:
                ax[r, k].set_ylabel(name, fontsize=9)
    fig.suptitle(f"{case['casename']} | {args.ckpt.split('/')[-1]} | {inf.scheduler} {steps} steps | PSNR vs real: "
                 f"unguided {psnr(unguided, real):.1f} dB, guided {psnr(guided, real):.1f} dB", fontsize=10)
    plt.tight_layout()
    plt.savefig(args.out, dpi=110)
    print('saved', args.out)


if __name__ == '__main__':
    main()

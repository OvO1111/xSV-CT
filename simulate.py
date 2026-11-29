import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from tqdm import tqdm

from xsvct.geometry import CTRATE, LeapProjector


def simulation_geometry(geometry):
    return replace(geometry,
                   s_detector=tuple(s * n for s, n in zip(geometry.s_detector, geometry.n_detector)),
                   s_voxel=tuple(s * n for s, n in zip(geometry.s_voxel, geometry.n_voxel)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--volumes', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--split', default='train')
    parser.add_argument('--n_views', type=int, default=360)
    parser.add_argument('--hu_range', type=float, nargs=2, default=(-1024., 2048.))
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}')
    phis = np.arange(args.n_views) * 360. / args.n_views
    projector = LeapProjector(simulation_geometry(CTRATE), phis, device)
    out = Path(args.out_dir) / args.split
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(list(Path(args.volumes).rglob('*.nii.gz')) + list(Path(args.volumes).rglob('*.npz')))
    for f in tqdm(files):
        if f.suffix == '.npz':
            vol = np.load(f)['image']
        else:
            vol = sitk.GetArrayFromImage(sitk.ReadImage(str(f)))
        vol = torch.from_numpy(vol.astype(np.float32)).to(device)
        vol = F.interpolate(vol[None, None], size=tuple(CTRATE.n_voxel), mode='trilinear')[0, 0]
        vol = vol.clamp(*args.hu_range)
        with torch.no_grad():
            proj = projector(vol - vol.min()).flip((-2, -1))
        name = f.name.split('.')[0]
        np.savez(out / f'{name}.npz', image=vol.cpu().numpy(), projection=proj.cpu().numpy(),
                 minimum=vol.min().item(), maximum=vol.max().item(), casename=np.array([str(f)]))


if __name__ == '__main__':
    main()

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def minmax(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def window(x, lo, hi):
    return (torch.as_tensor(x, dtype=torch.float32).clamp(lo, hi) - lo) / (hi - lo)


_lpips = None


def lpips_per_slice(pred, ref, device, batch=32):
    global _lpips
    try:
        import lpips
    except ImportError:
        return None
    if _lpips is None:
        _lpips = lpips.LPIPS(net='vgg', verbose=False).to(device).eval()
    vals = []
    with torch.no_grad():
        for p, r in zip(pred.split(batch), ref.split(batch)):
            p, r = (v.to(device)[:, None].repeat(1, 3, 1, 1) * 2 - 1 for v in (p, r))
            vals.append(_lpips(p, r).flatten().cpu())
    return torch.cat(vals).numpy()


def evaluate(pred, ref, device='cuda', intensity_window=None):
    if intensity_window is None:
        pred, ref = minmax(pred), minmax(ref)
    else:
        pred, ref = window(pred, *intensity_window), window(ref, *intensity_window)
    p, r = pred.numpy(), ref.numpy()
    out = {'psnr': np.mean([peak_signal_noise_ratio(a, b, data_range=1.) for a, b in zip(r, p)]),
           'ssim': np.mean([structural_similarity(a, b, data_range=1.) for a, b in zip(r, p)])}
    scores = lpips_per_slice(pred, ref, device)
    if scores is not None:
        out['lpips'] = scores.mean()
    return {k: float(np.round(v, 4)) for k, v in out.items()}


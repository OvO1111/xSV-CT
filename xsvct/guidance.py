import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Normalizer
from .geometry import Geometry, LeapProjector


def total_variation(vol):
    return sum(torch.diff(vol, dim=d).abs().mean() for d in range(vol.ndim))


def range_condition_basis(angles_rad, order):
    i = torch.arange(1, math.ceil(order / 2) + 1, device=angles_rad.device, dtype=angles_rad.dtype)
    freq = 2 * i if order % 2 == 0 else 2 * i - 1
    arg = angles_rad[:, None] * freq
    cols = [torch.cos(arg), torch.sin(arg)]
    if order % 2 == 0:
        cols.insert(0, torch.ones_like(angles_rad)[:, None])
    return torch.cat(cols, dim=1)


def rebin_to_parallel(sino, angles_rad, out_angles_rad, geometry: Geometry):
    """Fan/cone-beam views [N, rows, W] at sorted angles covering 360 deg (any spacing) -> parallel-beam views at
    out_angles_rad on W ray offsets centred at (W - 1) / 2, row by row (theta = beta - gamma, r = dso sin gamma).
    The detector is flat or curved and its central ray hits column W // 2 + offset_detector[1], as in LeapProjector.
    Linear interpolation in view angle (periodic) and detector column, differentiable in sino."""
    n, _, w = sino.shape
    du, dsd, dso = geometry.d_detector[1], geometry.dsd, geometry.dso
    centre = w // 2 + geometry.offset_detector[1]
    half = min(centre, w - 1 - centre) * du                     # detector half-width covered on both sides
    gamma_max = half / dsd if geometry.curved_detector else math.atan(half / dsd)
    r = torch.linspace(-1, 1, w, device=sino.device) * dso * math.sin(gamma_max)
    gamma = torch.asin(r / dso)
    u = dsd * gamma if geometry.curved_detector else dsd * torch.tan(gamma)
    col = (centre + u / du).clamp(0, w - 1)
    c0 = col.floor().long().clamp(max=w - 2)
    wc = col - c0
    # view angle of the fan ray that carries parallel ray (theta, r), wrapped onto the periodic angle list
    two_pi = 2 * math.pi
    a = torch.cat([angles_rad[-1:] - two_pi, angles_rad, angles_rad[:1] + two_pi])
    ext = torch.cat([sino[-1:], sino, sino[:1]])
    beta = (out_angles_rad[:, None] + gamma[None] - angles_rad[0]) % two_pi + angles_rad[0]
    i0 = (torch.searchsorted(a, beta.contiguous(), right=True) - 1).clamp(0, n)
    wa = ((beta - a[i0]) / (a[i0 + 1] - a[i0])).unsqueeze(-1)
    c, wc = c0.expand_as(i0), wc[:, None]
    # ext[i, :, c] is [n_out, W, rows]
    val0 = ext[i0, :, c] * (1 - wc) + ext[i0, :, c + 1] * wc
    val1 = ext[i0 + 1, :, c] * (1 - wc) + ext[i0 + 1, :, c + 1] * wc
    return (val0 * (1 - wa) + val1 * wa).permute(0, 2, 1)


class ConsistencyLoss(nn.Module):
    def __init__(self, geometry: Geometry, normalizer: Normalizer, measured, measured_angles, novel_angles,
                 device, lambda_geo=1e-1, lambda_phy=1., w_fidelity=1., w_coherency=1., w_tv=1e-3,
                 moment_order=20, phy_rows='random'):
        super().__init__()
        self.geometry, self.normalizer, self.device = geometry, normalizer, torch.device(device)
        self.lambda_geo, self.lambda_phy = lambda_geo, lambda_phy
        self.w_fid, self.w_coh, self.w_tv = w_fidelity, w_coherency, w_tv
        self.phy_rows = phy_rows

        measured_angles = torch.as_tensor(measured_angles, dtype=torch.float32).reshape(-1)
        novel_angles = torch.as_tensor(novel_angles, dtype=torch.float32).reshape(-1)
        self.m = len(measured_angles)
        # LEAP's FBP requires monotonically ordered angles
        combined = torch.cat([measured_angles, novel_angles])
        self.order = torch.argsort(combined)
        self.inverse_order = torch.argsort(self.order)
        self.projector = LeapProjector(geometry, combined[self.order].tolist(), device)
        self.measured = torch.as_tensor(measured, dtype=torch.float32, device=self.device)
        self.measured_norm = normalizer(self.measured)

        self.novel_rad = theta = torch.deg2rad(novel_angles).to(self.device)
        q, _ = torch.linalg.qr(range_condition_basis(theta.double(), moment_order))
        self.q = q.float()
        w = geometry.n_detector[1]
        self.r_n = torch.linspace(-1, 1, w, device=self.device) ** moment_order * (2 / (w - 1))
        if not geometry.is_parallel:
            # fan/cone: the measured views replace the generated views nearest to them, and the combined set
            # is rebinned to parallel beam at the generated angles
            meas_rad = torch.deg2rad(measured_angles).to(self.device) % (2 * math.pi)
            novel_mod = theta % (2 * math.pi)
            step = 2 * math.pi / len(theta)
            dist = (novel_mod[:, None] - meas_rad[None]).abs()
            dist = torch.minimum(dist, 2 * math.pi - dist).min(1).values
            self.keep = dist >= step / 2
            angles = torch.cat([meas_rad, novel_mod[self.keep]])
            self.phy_order = torch.argsort(angles)
            self.phy_angles = angles[self.phy_order]

    def reconstruct(self, novel):
        return self.projector.fbp(torch.cat([self.measured, novel])[self.order]).clamp(min=0)

    def geometric(self, x0):
        y = self.reconstruct(self.normalizer.inverse(x0))
        reproj = self.normalizer(self.projector(y))[self.inverse_order]
        fid = F.mse_loss(reproj[:self.m], self.measured_norm)
        coh = F.mse_loss(reproj[self.m:], x0)
        tv = total_variation(y * (2 / (self.normalizer.hi - self.normalizer.lo)))
        return self.w_fid * fid + self.w_coh * coh + self.w_tv * tv, {'fid': fid.item(), 'coh': coh.item()}

    def physics(self, x0):
        rows = slice(None)
        if self.phy_rows == 'random':
            row = torch.randint(x0.shape[1], (1,)).item()
            rows = slice(row, row + 1)
        sino = x0[:, rows]
        if not self.geometry.is_parallel:
            views = torch.cat([self.measured_norm[:, rows], sino[self.keep]])[self.phy_order]
            sino = rebin_to_parallel(views, self.phy_angles, self.novel_rad, self.geometry)
        moments = torch.einsum('nhw,w->nh', sino, self.r_n)
        resid = moments - self.q @ (self.q.T @ moments)
        return resid.pow(2).mean()

    def forward(self, x0):
        geo, logs = self.geometric(x0) if self.lambda_geo > 0 else (x0.new_zeros(()), {})
        phy = self.physics(x0) if self.lambda_phy > 0 else x0.new_zeros(())
        logs.update(geo=geo.item(), phy=phy.item())
        return self.lambda_geo * geo + self.lambda_phy * phy, logs

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch


@dataclass
class Geometry:
    mode: str                                       # 'parallel', 'fan' or 'cone'
    n_detector: Sequence[int]
    s_detector: Sequence[float]
    n_voxel: Sequence[int]
    s_voxel: Sequence[float]
    dsd: Optional[float] = None                     # fan/cone: source-detector distance
    dso: Optional[float] = None                     # fan/cone: source-isocentre distance
    offset_detector: Sequence[float] = (0., 0.)   # (row, column) offset of the central ray in pixels
    curved_detector: bool = False                   # fan/cone: detector on an arc around the source

    @property
    def d_detector(self):
        return [s / n for n, s in zip(self.n_detector, self.s_detector)]

    @property
    def d_voxel(self):
        return [s / n for n, s in zip(self.n_voxel, self.s_voxel)]

    @property
    def is_parallel(self):
        return self.mode == 'parallel'


class LeapProjector:
    def __init__(self, geometry: Geometry, angles_deg, device):
        from leaptorch import Projector
        g, self.device = geometry, torch.device(device)
        self.angles_deg = np.asarray(angles_deg, dtype=np.float32)
        self.p = Projector(forward_project=False, use_static=False, use_gpu=True,
                           gpu_device=self.device, batch_size=1)
        self.p.leapct.set_truncatedScan(True)
        beam = dict(
            numAngles=len(self.angles_deg),
            numRows=g.n_detector[0], numCols=g.n_detector[1],
            pixelHeight=g.d_detector[0], pixelWidth=g.d_detector[1],
            centerRow=g.n_detector[0] // 2 + g.offset_detector[0],
            centerCol=g.n_detector[1] // 2 + g.offset_detector[1],
            phis=self.angles_deg,
        )
        if g.is_parallel:
            self.p.set_parallelbeam(**beam)
        elif g.mode == 'fan':
            self.p.set_fanbeam(**beam, sod=g.dso, sdd=g.dsd)
        elif g.mode == 'cone':
            self.p.set_conebeam(**beam, sod=g.dso, sdd=g.dsd)
        else:
            raise NotImplementedError(f"unsupported geometry mode {g.mode!r}")
        if g.curved_detector and not g.is_parallel:
            self.p.leapct.set_curvedDetector()
        self.p.set_volume(
            numX=g.n_voxel[2], numY=g.n_voxel[1], numZ=g.n_voxel[0],
            voxelWidth=g.d_voxel[-1], voxelHeight=g.d_voxel[0],
        )

    def _apply(self, fn, x):
        import leaptorch
        # leaptorch runs on a module-global parameter set and returns its internal buffer
        leaptorch.lct.param_id = self.p.param_id
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        return fn.apply(x[None].contiguous(), self.p.proj_data, self.p.vol_data, self.p.param_id_t)[0].clone()

    def forward(self, volume):
        from leaptorch import ProjectorFunctionGPU
        return self._apply(ProjectorFunctionGPU, volume)

    def fbp(self, projections):
        from leaptorch import FBPFunctionGPU
        return self._apply(FBPFunctionGPU, projections)

    __call__ = forward


CTRATE = Geometry(mode='parallel', n_detector=(256, 256), s_detector=(2, 2),
                  n_voxel=(256, 256, 256), s_voxel=(2, 2, 2))

import os
import struct
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class Normalizer:
    def __init__(self, lo, hi):
        self.lo, self.hi = float(lo), float(hi)

    def __call__(self, x):
        return (x - self.lo) / (self.hi - self.lo) * 2 - 1

    def inverse(self, x):
        return (x + 1) / 2 * (self.hi - self.lo) + self.lo


def read_npz_views(path, views=None, key='projection'):
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(f'{key}.npy')
        stored = info.compress_type == zipfile.ZIP_STORED
    if not stored or views is None:
        arr = np.load(path)[key]
        return (arr if views is None else arr[views]), arr.shape[0]
    # uncompressed archive: read only the requested views
    with open(path, 'rb') as f:
        f.seek(info.header_offset)
        local = f.read(30)
        f.seek(info.header_offset + 30 + struct.unpack('<H', local[26:28])[0] + struct.unpack('<H', local[28:30])[0])
        version = np.lib.format.read_magic(f)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read_header(f)
        assert not fortran
        start, view_bytes = f.tell(), int(np.prod(shape[1:])) * dtype.itemsize
        out = np.empty((len(views), *shape[1:]), dtype=dtype)
        for i, v in enumerate(views):
            f.seek(start + int(v) * view_bytes)
            out[i] = np.frombuffer(f.read(view_bytes), dtype=dtype).reshape(shape[1:])
    return out, shape[0]


class SVCTDataset(Dataset):
    def __init__(self, data_dir, split='train', max_size=None, n_angles_total=360, n_angles=1,
                 fixed_angle_per_case=False, input_projection_min_max=(0.5e5, 3.5e5),
                 resize_to=None, return_volume=False,
                 return_all_views=True, seed=0):
        self.data_dir, self.split = data_dir, split
        files = sorted(f for f in os.listdir(os.path.join(data_dir, split)) if f.endswith('.npz'))
        self.files = files[:max_size]
        self.n_angles_total, self.n_angles = n_angles_total, n_angles
        self.fixed_angle_per_case = fixed_angle_per_case
        self.normalizer = Normalizer(*input_projection_min_max) if input_projection_min_max else None
        self.resize_to, self.return_volume = resize_to, return_volume
        self.return_all_views = return_all_views
        if fixed_angle_per_case:
            rng = np.random.default_rng(seed)
            self.file_angle = [rng.choice(n_angles_total, n_angles, replace=False) for _ in self.files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = os.path.join(self.data_dir, self.split, self.files[idx])
        a = self.n_angles_total
        selected = torch.as_tensor(self.file_angle[idx]) if self.fixed_angle_per_case else torch.randperm(a)[:self.n_angles]
        if self.return_all_views or self.resize_to is not None:
            proj = torch.from_numpy(read_npz_views(path)[0]).float()
            if self.resize_to is not None and tuple(proj.shape) != tuple(self.resize_to):
                proj = F.interpolate(proj[None, None], size=tuple(self.resize_to), mode='trilinear')[0, 0]
            a_stored = proj.shape[0]
            selected_proj = proj[selected]
        else:
            selected_proj, a_stored = read_npz_views(path, selected.tolist())
            selected_proj, proj = torch.from_numpy(selected_proj).float(), None
        assert a_stored == a, f"{self.files[idx]}: {a_stored} views, expected {a}"
        if self.normalizer is not None:
            selected_proj = self.normalizer(selected_proj)
            proj = None if proj is None else self.normalizer(proj)
        angles = torch.arange(a) * 360. / a
        sample = {
            'casename': self.files[idx][:-4],
            'angle_in_degrees': angles,
            'selected_projection': selected_proj[:, None],
            'selected_angle_in_degrees': angles[selected],
        }
        if proj is not None:
            sample['projection'] = proj
        if self.return_volume:
            d = np.load(path)
            if 'image' in d.files:
                sample['image'] = torch.from_numpy(d['image']).float()
        return sample

    @staticmethod
    def collate(batch):
        return {'selected_projection': torch.cat([b['selected_projection'] for b in batch]),
                'selected_angle_in_degrees': torch.cat([b['selected_angle_in_degrees'] for b in batch])}

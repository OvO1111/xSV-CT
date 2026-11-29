import argparse
import os

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.utils.data import DataLoader

from xsvct.data import SVCTDataset
from xsvct.diffusion import PoseDiffusion


def make_loader(data_cfg, split_key, seed, shuffle):
    params = OmegaConf.to_container(OmegaConf.merge(data_cfg.common, data_cfg[split_key]), resolve=True)
    dataset = SVCTDataset(seed=seed, **params)
    return DataLoader(dataset, batch_size=data_cfg.batch_size, num_workers=data_cfg.num_workers, shuffle=shuffle,
                      drop_last=shuffle, pin_memory=True, persistent_workers=data_cfg.num_workers > 0,
                      collate_fn=SVCTDataset.collate)


def checkpoint_callbacks(train_cfg):
    # PL 1.x rewrites last.ckpt every epoch under save_last=True; with last_every_n_epochs > 1 a rolling
    # 'last-epoch=N.ckpt' is kept instead, so large checkpoints are not written to slow storage every epoch.
    ckpt_dir, last_every = os.path.join(train_cfg.out_dir, 'checkpoints'), train_cfg.get('last_every_n_epochs', 1)
    callbacks = [ModelCheckpoint(dirpath=ckpt_dir, every_n_epochs=train_cfg.ckpt_every_n_epochs, save_top_k=-1,
                                 save_last=last_every == 1)]
    if last_every > 1:
        callbacks.append(ModelCheckpoint(dirpath=ckpt_dir, filename='last-{epoch}', every_n_epochs=last_every,
                                         save_top_k=1))
    return callbacks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--resume', default=None)
    args, overrides = parser.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides))
    pl.seed_everything(cfg.train.seed, workers=True)

    model = PoseDiffusion(**OmegaConf.to_container(cfg.model, resolve=True))
    gpus = [int(g) for g in str(args.gpus).split(',')]
    if 'CUDA_VISIBLE_DEVICES' not in os.environ:   # newer torch + PL 1.x DDP require the visible devices to start at 0
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, gpus))
    gpus = list(range(len(gpus)))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    ddp = dict(cfg.train.get('ddp') or {})
    hook = {'bf16': default_hooks.bf16_compress_hook, 'fp16': default_hooks.fp16_compress_hook,
            None: None}[ddp.pop('comm_hook', None)]
    strategy = DDPStrategy(ddp_comm_hook=hook, **{'find_unused_parameters': True, **ddp}) if len(gpus) > 1 else None
    os.makedirs(cfg.train.out_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(cfg.train.out_dir, 'config.yaml'))
    trainer = pl.Trainer(
        accelerator='gpu', devices=gpus, strategy=strategy,
        max_epochs=cfg.train.max_epochs, precision=cfg.train.precision,
        default_root_dir=cfg.train.out_dir, log_every_n_steps=50,
        gradient_clip_val=cfg.train.get('gradient_clip_val'),
        callbacks=checkpoint_callbacks(cfg.train) + [LearningRateMonitor()],
    )
    trainer.fit(model, make_loader(cfg.data, 'train', cfg.train.seed, True),
                make_loader(cfg.data, 'validation', cfg.train.seed, False), ckpt_path=args.resume)


if __name__ == '__main__':
    main()

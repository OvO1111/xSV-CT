import inspect
import os

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from diffusers.training_utils import EMAModel
from torchvision.utils import save_image

from .model import PoseAwareUNet
from .sampler import GuidedSampler, make_scheduler


class PoseDiffusion(pl.LightningModule):
    def __init__(self, unet: dict, scheduler: dict, optim: dict, use_ema=True, ema_decay=0.9999,
                 loss='l2', sample_every_n_epochs=10):
        super().__init__()
        self.save_hyperparameters()
        self.model = PoseAwareUNet(**unet)
        self.noise_scheduler = DDPMScheduler(**scheduler)
        self.ema = EMAModel(self.model.parameters(), decay=ema_decay, foreach=True) if use_ema else None
        self._train_weights = None

    def forward(self, x_t, t, angles_deg):
        return self.model(x_t, t, angles_deg)

    def diffusion_loss(self, batch):
        x0, angles = batch['selected_projection'], batch['selected_angle_in_degrees']
        noise = torch.randn_like(x0)
        t = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (x0.shape[0],), device=x0.device)
        pred = self.model(self.noise_scheduler.add_noise(x0, noise, t), t, angles)
        kind = self.noise_scheduler.config.prediction_type
        if kind == 'v_prediction':
            target = self.noise_scheduler.get_velocity(x0, noise, t)
        else:
            target = noise if kind == 'epsilon' else x0
        loss_fn = F.mse_loss if self.hparams.loss == 'l2' else F.l1_loss
        return loss_fn(pred.float(), target)

    def training_step(self, batch, batch_idx):
        loss = self.diffusion_loss(batch)
        self.log('train/loss', loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        self.log('val/loss', self.diffusion_loss(batch), prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        o = self.hparams.optim
        opt = torch.optim.AdamW(self.model.parameters(), lr=o['lr'], betas=tuple(o['betas']),
                                weight_decay=o['weight_decay'])
        warmup = o.get('warmup_steps', 0)
        if not warmup:
            return opt
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1., (step + 1) / warmup))
        return [opt], [{'scheduler': sched, 'interval': 'step'}]

    def on_fit_start(self):
        if self.ema is not None:
            self.ema.to(self.device)

    def on_train_batch_end(self, *args, **kwargs):
        if self.ema is not None:
            self.ema.step(self.model.parameters())

    def on_validation_epoch_start(self):
        if self.ema is not None:
            # validate with the EMA weights; the training weights are backed up on the GPU
            # (EMAModel.store copies them to the CPU tensor by tensor, which stalls every epoch)
            self._train_weights = [p.detach().clone() for p in self.model.parameters()]
            self.ema.copy_to(self.model.parameters())

    def on_validation_epoch_end(self):
        every = self.hparams.sample_every_n_epochs
        if every and self.global_rank == 0 and not self.trainer.sanity_checking \
                and (self.current_epoch + 1) % every == 0:
            self.log_samples()
        if self.ema is not None and self._train_weights is not None:
            with torch.no_grad():
                for p, w in zip(self.model.parameters(), self._train_weights):
                    p.copy_(w)
            self._train_weights = None

    def on_save_checkpoint(self, checkpoint):
        if self.ema is not None:
            checkpoint['ema'] = self.ema.state_dict()

    def on_load_checkpoint(self, checkpoint):
        if self.ema is not None and 'ema' in checkpoint:
            self.ema.load_state_dict(checkpoint['ema'])

    @torch.no_grad()
    def log_samples(self, angles=(0., 45., 90., 135., 180., 225., 270., 315.), steps=50):
        sampler = GuidedSampler(self.model, make_scheduler(self.noise_scheduler.config, 'ddim'),
                                num_inference_steps=steps, eta=0.)
        x = sampler(torch.tensor(angles), (self.model.unet.config.in_channels, *self.model.unet.config.sample_size),
                    progress=False)
        # trainer.log_dir broadcasts across ranks and would deadlock here (rank 0 only)
        log_dir = getattr(self.logger, 'log_dir', None) or self.trainer.default_root_dir
        out = os.path.join(log_dir, 'samples')
        os.makedirs(out, exist_ok=True)
        save_image((x.clamp(-1, 1) + 1) / 2, os.path.join(out, f'epoch{self.current_epoch:04d}.png'), nrow=len(angles))


def load_model(ckpt_path, use_ema=True, device='cuda'):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    accepted = inspect.signature(PoseDiffusion.__init__).parameters
    module = PoseDiffusion(**{k: v for k, v in ckpt['hyper_parameters'].items() if k in accepted})
    module.load_state_dict(ckpt['state_dict'])
    module.on_load_checkpoint(ckpt)
    if use_ema and module.ema is not None:
        module.ema.copy_to(module.model.parameters())
    return module.model.to(device).eval().requires_grad_(False), module.noise_scheduler.config

import inspect

import torch
from diffusers import DDIMScheduler, DDPMScheduler
from tqdm.auto import tqdm


def predict_x0(output, x_t, alpha_bar, prediction_type):
    if prediction_type == 'epsilon':
        return (x_t - (1 - alpha_bar).sqrt() * output) / alpha_bar.sqrt()
    if prediction_type == 'v_prediction':
        return alpha_bar.sqrt() * x_t - (1 - alpha_bar).sqrt() * output
    return output


def predict_eps(output, x_t, alpha_bar, prediction_type):
    if prediction_type == 'epsilon':
        return output
    if prediction_type == 'v_prediction':
        return alpha_bar.sqrt() * output + (1 - alpha_bar).sqrt() * x_t
    return (x_t - alpha_bar.sqrt() * output) / (1 - alpha_bar).sqrt()


def eps_to_output(eps, x_t, alpha_bar, prediction_type):
    if prediction_type == 'epsilon':
        return eps
    x0 = predict_x0(eps, x_t, alpha_bar, 'epsilon')
    if prediction_type == 'v_prediction':
        return alpha_bar.sqrt() * eps - (1 - alpha_bar).sqrt() * x0
    return x0


def make_scheduler(train_config, kind='ddpm'):
    cls = {'ddpm': DDPMScheduler, 'ddim': DDIMScheduler}[kind]
    return cls.from_config(train_config)


class GuidedSampler:
    """Guided ancestral sampling over a batch of views."""

    def __init__(self, model, scheduler, num_inference_steps=1000, chunk_size=48,
                 lr=5e-2, adam_betas=(0.5, 0.9), eta=1.0):
        self.model, self.scheduler, self.prediction_type = model, scheduler, scheduler.config.prediction_type
        self.num_inference_steps, self.chunk_size = num_inference_steps, chunk_size
        self.lr, self.adam_betas = lr, tuple(adam_betas)
        has_eta = 'eta' in inspect.signature(scheduler.step).parameters
        self.step_kwargs = {'eta': eta} if has_eta else {}

    def model_output(self, x, t, angles):
        return torch.cat([self.model(xc, t, ac) for xc, ac in
                          zip(x.split(self.chunk_size), angles.split(self.chunk_size))])

    @torch.no_grad()
    def __call__(self, angles_deg, shape, guidance=None, generator=None, progress=True):
        device = next(self.model.parameters()).device
        angles = torch.as_tensor(angles_deg, dtype=torch.float32, device=device)
        self.scheduler.set_timesteps(self.num_inference_steps, device=device)
        x = torch.randn((len(angles), *shape), generator=generator, device=device) * self.scheduler.init_noise_sigma
        alphas_cumprod = self.scheduler.alphas_cumprod.to(device)

        x_param = torch.nn.Parameter(x.clone())
        optimizer = torch.optim.Adam([x_param], lr=self.lr, betas=self.adam_betas)
        bar = tqdm(self.scheduler.timesteps, disable=not progress, desc='guided sampling')
        for i, t in enumerate(bar):
            out = self.model_output(x, t, angles)
            if guidance is not None and i > 0:
                a_t = alphas_cumprod[t]
                eps = predict_eps(out, x, a_t, self.prediction_type)
                with torch.enable_grad():
                    x_t = x.detach().requires_grad_(True)
                    x0 = predict_x0(eps, x_t, a_t, 'epsilon')
                    loss, logs = guidance(x0[:, 0])
                    x_param.grad, = torch.autograd.grad(loss, x_t)
                x_param.data.copy_(x)
                optimizer.step()
                x = x_param.detach().clone()
                # eps is held fixed across the guided update of x_t
                out = eps_to_output(eps, x, a_t, self.prediction_type)
                bar.set_postfix({k: f'{v:.2e}' for k, v in logs.items()})
            x = self.scheduler.step(out, t, x, generator=generator, **self.step_kwargs).prev_sample
        return x

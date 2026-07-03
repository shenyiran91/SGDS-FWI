import torch


class Wasserstein(torch.nn.Module):
    """W2 loss with quantile inversion: W2² = ∫₀¹ |F⁻¹(u) - G⁻¹(u)|² du"""
    def __init__(self, mode='W2', normalize='offset', norm_param=1.0):
        super().__init__()
        self.mode = mode.upper()
        self.normalize = normalize
        self.b = norm_param

    def _get_pdf(self, x):
        if self.normalize == 'offset':
            trace_min = torch.min(x, dim=-1, keepdim=True)[0]
            shift = torch.abs(trace_min) + self.b
            shifted = x + shift
            return shifted / (torch.sum(shifted, dim=-1, keepdim=True) + 1e-10)
        elif self.normalize == 'square':
            x2 = x ** 2
            return x2 / (torch.sum(x2, dim=-1, keepdim=True) + 1e-10)
        elif self.normalize == 'linear':
            shifted = x + self.b
            shifted = torch.clamp(shifted, min=0)
            return shifted / (torch.sum(shifted, dim=-1, keepdim=True) + 1e-10)
        elif self.normalize == 'exp':
            # Exponential: pdf = exp(b * x), always positive
            ex = torch.exp(self.b * x)
            return ex / (torch.sum(ex, dim=-1, keepdim=True) + 1e-10)

    def forward(self, input, target):
        p = self._get_pdf(input)
        q = self._get_pdf(target)
        P = torch.cumsum(p, dim=-1)
        Q = torch.cumsum(q, dim=-1)
        n = p.shape[-1]
        u = torch.linspace(0, 1, n, device=p.device, dtype=p.dtype)

        def diff_quantile_inv(cdf, u_grid):
            shape = cdf.shape[:-1] + u_grid.shape
            u_exp = u_grid.expand(shape)
            with torch.no_grad():
                eps_ramp = torch.linspace(0, 1e-6, cdf.shape[-1],
                                          device=cdf.device, dtype=cdf.dtype)
                cdf_safe = cdf + eps_ramp
                idx = torch.searchsorted(cdf_safe.contiguous(), u_exp.contiguous())
                idx = idx.clamp(1, cdf.shape[-1] - 1)
            cdf_lo = torch.gather(cdf, -1, idx - 1)
            cdf_hi = torch.gather(cdf, -1, idx)
            denom = (cdf_hi - cdf_lo).clamp(min=1e-8)
            alpha = (u_exp - cdf_lo) / denom
            return (idx - 1).float() + alpha

        P_inv = diff_quantile_inv(P, u)
        Q_inv = diff_quantile_inv(Q, u)
        return torch.mean((P_inv - Q_inv) ** 2)

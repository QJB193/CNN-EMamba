import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeAwareLoss(nn.Module):
    """Edge-aware SIC forecasting loss.

    Total = L1 + lambda_grad * gradient-L1 + lambda_edge * edge-weighted L1.
    """
    def __init__(self, gradient_weight=0.5, edge_weight=0.5, eps=1e-6):
        super().__init__()
        self.gradient_weight = float(gradient_weight)
        self.edge_weight = float(edge_weight)
        self.eps = eps

        sobel_x = torch.tensor(
            [[[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]]
        ).unsqueeze(0)
        sobel_y = torch.tensor(
            [[[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]]
        ).unsqueeze(0)
        self.register_buffer("sobel_x", sobel_x, persistent=False)
        self.register_buffer("sobel_y", sobel_y, persistent=False)

    def _gradient(self, x):
        if x.ndim != 4:
            raise ValueError(f"Expected (B,C,H,W), got {tuple(x.shape)}")
        c = x.shape[1]
        kx = self.sobel_x.to(dtype=x.dtype, device=x.device).repeat(c, 1, 1, 1)
        ky = self.sobel_y.to(dtype=x.dtype, device=x.device).repeat(c, 1, 1, 1)
        x_pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(x_pad, kx, groups=c)
        gy = F.conv2d(x_pad, ky, groups=c)
        mag = torch.sqrt(gx * gx + gy * gy + self.eps)
        return gx, gy, mag

    def forward(self, pred, target):
        pred = torch.nan_to_num(pred)
        target = torch.nan_to_num(target)

        base_l1 = F.l1_loss(pred, target)
        pred_gx, pred_gy, _ = self._gradient(pred)
        tgt_gx, tgt_gy, tgt_mag = self._gradient(target)
        gradient_l1 = 0.5 * (
            F.l1_loss(pred_gx, tgt_gx) + F.l1_loss(pred_gy, tgt_gy)
        )

        mean_edge = tgt_mag.mean(dim=(2, 3), keepdim=True).detach() + self.eps
        edge_map = torch.clamp(tgt_mag / mean_edge, 0.0, 4.0)
        weights = 1.0 + self.edge_weight * edge_map
        edge_weighted_l1 = (weights * torch.abs(pred - target)).mean()

        return base_l1 + self.gradient_weight * gradient_l1 + self.edge_weight * edge_weighted_l1


if __name__ == "__main__":
    pred = torch.randn(2, 4, 64, 64)
    target = torch.randn_like(pred)
    print("EdgeAwareLoss smoke test:", float(EdgeAwareLoss()(pred, target)))

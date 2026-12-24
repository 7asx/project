"""复制至 GBOC 项目根目录后运行 python check_encoder.py。使用随机输入，检查接口与梯度。"""
from pathlib import Path
import torch
import torch.nn.functional as F
from models import GBOC as gb


def main():
    torch.manual_seed(2024)
    print("Model file:", Path(gb.__file__).resolve())
    for t, b, f in ((10, 32, 2), (5, 1, 1), (10, 7, 28)):
        model = gb.GBOC_AD_Model(batch_size=32, feats=f, win_size=t,
                                hidden_dim=32, num_layers=3)
        x = torch.randn(t, b, f)
        z, recon = model(x, x[-1])
        assert z.shape == (b, 96) and recon.shape == (b, f)
        assert torch.allclose(z, model.obtain_features(x))
        # 只用模拟中心检查两个损失分支的形状和反向传播，不据此评价模型表现。
        centers = torch.randn(4, 96)
        dist = torch.cdist(z.detach(), centers)
        score, idx = dist.min(dim=1)
        loss = 0.9 * F.mse_loss(recon, x[-1]) + 0.1 * F.mse_loss(z, centers[idx])
        loss.backward()
        assert torch.isfinite(score).all() and torch.isfinite(loss)
        assert all(w.grad is not None and torch.isfinite(w.grad).all()
                   for w in model.parameters() if w.requires_grad)
        print(f"input={tuple(x.shape)}, feature={tuple(z.shape)}, "
              f"reconstruction={tuple(recon.shape)}, score={tuple(score.shape)}")
    print("PASS - encoder shapes and gradients")


if __name__ == "__main__":
    main()

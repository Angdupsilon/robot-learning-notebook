import numpy as np
import torch
import torchvision
import math
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

# ---------------- Data loader (from Day 8) ----------------
mnist = torchvision.datasets.MNIST(root="../data", train=True,
                                   transform=torchvision.transforms.ToTensor(), download=True)
dataloader = DataLoader(dataset=mnist, batch_size=64, shuffle=True)

data = next(iter(dataloader))  # data[0]: (64,1,28,28) in [0,1], data[1]: (64,) labels
print("batch:", data[0].shape, data[1].shape)





# ---------------- Model ----------------
LATENT_DIM = 2
HIDDEN = 512


class VAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, hidden=HIDDEN):
        super().__init__()
        # Encoder q(z|x): x -> (mu, log sigma^2)
        self.enc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden // 2, latent_dim)
        # Decoder p(x|z): z -> Bernoulli logits per pixel
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, hidden), nn.ReLU(),
            nn.Linear(hidden, 28 * 28),
        )

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        # z = mu + sigma * eps, eps ~ N(0, I)  -> gradients flow through mu, sigma
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z):
        return self.dec(z).view(-1, 1, 28, 28)  # logits

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(logits, x, mu, logvar):
    # Negative ELBO = reconstruction NLL + KL(q(z|x) || N(0, I)), summed over pixels/dims, averaged over batch
    recon = F.binary_cross_entropy_with_logits(logits, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    n = x.size(0)
    return (recon + kl) / n, recon / n, kl / n





# ---------------- Training ----------------
model = VAE().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
EPOCHS = 15

for epoch in range(1, EPOCHS + 1):
    model.train()
    tot = rec = kld = 0.0
    for x, _ in dataloader:
        x = x.to(device)
        logits, mu, logvar = model(x)
        loss, r, k = vae_loss(logits, x, mu, logvar)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item(); rec += r.item(); kld += k.item()
    nb = len(dataloader)
    print(f"epoch {epoch:2d} | -ELBO {tot/nb:7.2f} | recon {rec/nb:7.2f} | KL {kld/nb:5.2f}")

torch.save(model.state_dict(), "vae_mnist_2d.pt")




# ---------------- Visualization ----------------
model.eval()

# (1) Learned manifold: decode a grid of z values (the slide's figure).
# Grid points are placed at Gaussian quantiles so each cell covers equal prior probability mass.
N = 20
probs = torch.linspace(0.05, 0.95, N)
grid = torch.distributions.Normal(0, 1).icdf(probs)          # values of z along each axis
canvas = np.zeros((28 * N, 28 * N))
with torch.no_grad():
    for i, z1 in enumerate(grid.flip(0)):                    # rows: z1 (top = high)
        zs = torch.stack([z1.repeat(N), grid], dim=1).to(device)  # cols: z2
        imgs = torch.sigmoid(model.decode(zs)).cpu().numpy()
        for j in range(N):
            canvas[i * 28:(i + 1) * 28, j * 28:(j + 1) * 28] = imgs[j, 0]

plt.figure(figsize=(9, 9))
plt.imshow(canvas, cmap="gray_r")
plt.xticks(np.arange(N) * 28 + 14, [f"{v:.1f}" for v in grid], rotation=90, fontsize=7)
plt.yticks(np.arange(N) * 28 + 14, [f"{v:.1f}" for v in grid.flip(0)], fontsize=7)
plt.xlabel("vary $z_2$"); plt.ylabel("vary $z_1$")
plt.title("VAE learned manifold (decoder output over a grid of z)")
plt.tight_layout()
plt.savefig("vae_manifold.png", dpi=150)

# (2) Latent embedding: encoder means for training images, coloured by digit.
loader_eval = DataLoader(mnist, batch_size=1000, shuffle=False)
mus, labels = [], []
with torch.no_grad():
    for k, (x, y) in enumerate(loader_eval):
        mu, _ = model.encode(x.to(device))
        mus.append(mu.cpu()); labels.append(y)
        if k == 9:  # 10k points is enough to see structure
            break
mus = torch.cat(mus).numpy(); labels = torch.cat(labels).numpy()

plt.figure(figsize=(8, 7))
sc = plt.scatter(mus[:, 1], mus[:, 0], c=labels, cmap="tab10", s=3, alpha=0.7)
plt.colorbar(sc, ticks=range(10), label="digit")
plt.xlabel("$z_2$ (encoder mean)"); plt.ylabel("$z_1$ (encoder mean)")
plt.title("Latent space: q(z|x) means for 10k training digits")
plt.tight_layout()
plt.savefig("vae_latent_scatter.png", dpi=150)
plt.show()



# ===== Day 34 add-on: append directly under the existing script =====
# Reuses: model, mnist, device, LATENT_DIM, torch, np, plt from above.

# (3) Random samples from the prior: z ~ N(0, I), including the tails the quantile grid skips.
#     The manifold grid only spans the 5%-95% quantiles (|z_i| <= 1.645).
torch.manual_seed(1)
n_side = 8
z_rand = torch.randn(n_side * n_side, LATENT_DIM)
with torch.no_grad():
    samples = torch.sigmoid(model.decode(z_rand.to(device))).cpu().numpy()
outside = (z_rand.abs() > 1.645).any(dim=1)  # True if this draw lies outside the grid

fig, axes = plt.subplots(n_side, n_side, figsize=(8, 8.6))
for k, ax in enumerate(axes.flat):
    ax.imshow(samples[k, 0], cmap="gray_r")
    ax.set_xticks([]);
    ax.set_yticks([])
    if outside[k]:  # red border = sample from the tails
        for s in ax.spines.values():
            s.set_edgecolor("red");
            s.set_linewidth(2)
fig.suptitle(f"64 samples z ~ N(0, I)   red border: some |z_i| > 1.645 "
             f"(outside the manifold grid), {int(outside.sum())}/64")
plt.tight_layout()
plt.savefig("vae_prior_samples.png", dpi=150)

# (4) Interpolation between two real, encoded digits: z = (1 - t) * mu_a + t * mu_b.
#     Endpoints are "typical" digits: the example whose encoder mean is closest to its class median.
idx = torch.randperm(len(mnist))[:10000]
xs = torch.stack([mnist[i][0] for i in idx])  # (10000, 1, 28, 28)
ys = torch.tensor([mnist[i][1] for i in idx])
with torch.no_grad():
    mus = torch.cat([model.encode(xs[i:i + 1000].to(device))[0].cpu()
                     for i in range(0, len(xs), 1000)])  # encoder means, (10000, 2)


def typical(digit):
    members = torch.nonzero(ys == digit).squeeze(1)
    m = mus[members]
    return members[(m - m.median(0).values).norm(dim=1).argmin()].item()


pairs = [(1, 0), (3, 7)]  # 1 -> 0 crosses the crowded centre; 3 -> 7 crosses left to right
steps = 12
t = torch.linspace(0, 1, steps).unsqueeze(1)
gap = np.zeros((28, 6))  # white spacer between real digits and the decoded path

fig = plt.figure(figsize=(15, 4.2 * len(pairs)))
gs = fig.add_gridspec(len(pairs), 2, width_ratios=[1, 3.2])
for r, (a, b) in enumerate(pairs):
    ia, ib = typical(a), typical(b)
    path = (1 - t) * mus[ia] + t * mus[ib]  # straight line in latent space
    with torch.no_grad():
        imgs = torch.sigmoid(model.decode(path.to(device))).cpu().numpy()

    # Left: the path drawn over the latent scatter (same axes as the earlier scatter: z2 across, z1 up)
    ax = fig.add_subplot(gs[r, 0])
    ax.scatter(mus[:, 1], mus[:, 0], c=ys, cmap="tab10", s=2, alpha=0.3)
    ax.plot(path[:, 1], path[:, 0], "k.-", lw=1.5, ms=6)
    ax.set_xlabel("$z_2$");
    ax.set_ylabel("$z_1$");
    ax.set_title(f"latent path {a} → {b}")

    # Right: real a | decoded steps | real b
    strip = np.concatenate([xs[ia, 0].numpy(), gap] + [im[0] for im in imgs]
                           + [gap, xs[ib, 0].numpy()], axis=1)
    ax2 = fig.add_subplot(gs[r, 1])
    ax2.imshow(strip, cmap="gray_r");
    ax2.axis("off")
    ax2.set_title(f"real {a}  |  decoded path ({steps} steps)  |  real {b}")

plt.tight_layout()
plt.savefig("vae_interpolation.png", dpi=150)
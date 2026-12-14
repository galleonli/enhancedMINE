# Enhancing Mutual Information Neural Estimation

MINE ([Belghazi et al., 2018](https://arxiv.org/abs/1801.04062)) estimates mutual information by training a statistics network T on the Donsker-Varadhan lower bound

$$I(X;Z) \ge \mathbb{E}_{P_{XZ}}[T] - \log \mathbb{E}_{P_X \otimes P_Z}\left[e^{T}\right].$$

The `log E[e^T]` term makes training noisy: a few large values of `T` dominate the batch estimate and its gradient. This repository tests six variants of the loss on Gaussians with known MI, then uses MINE as a regularizer to reduce mode collapse in small GANs.

## Loss variants on 3-D and 4-D Gaussians

The data are 3-D and 4-D Gaussians with standard normal marginals, so the true MI is `-0.5 * log(1 - rho^2)`. The statistics network is an MLP with three hidden layers of 128 units and LeakyReLU, trained with Adam (learning rate 1e-3, decayed) and gradient clipping.

| Variant | Change to the loss |
| --- | --- |
| EMA | divides by a moving average of `E[e^T]` to reduce the bias of the batch gradient |
| Softplus | replaces the log of the marginal term with softplus |
| Clipped gradient | bounds the gradient magnitude |
| Log-sum-exp | computes the marginal term with the max subtracted to avoid overflow |
| Regularized | adds `lambda * ||e^T||^2` |
| Noise-augmented | adds Gaussian noise to the joint term |

![Deviation of the MI estimate from the true value for the six losses, 3-D Gaussian](figures/mi-deviation-3d.png)

Deviation of the estimate from the true MI during training on the 3-D Gaussian (the `modified` panel is the EMA loss). Log-sum-exp, EMA and the regularized loss settle closest to zero. Clipping and noise keep large spikes until the end. These comparisons are read from the curves; no RMSE table was computed.

## MINE as a GAN regularizer

The generator receives a code `c` with its noise and is trained on

$$\max_G\ \mathbb{E}\left[\log D(G([\epsilon, c]))\right] + \beta\, I(G([\epsilon, c]); c),$$

with a WGAN-GP critic and a separate MINE network that estimates the MI term. Weights `beta` = 0, 0.001, 0.01, 0.1 and 1 were compared on two 2-D datasets.

**Circle** (10,000 points on a radius-5 circle with N(0, 0.1²) noise, 20 epochs, batch 128). Without the MI term the samples cover the whole circle after about 8 epochs. With any nonzero `beta` they do so after about 2 epochs. At `beta = 1` the samples are still noisy at epoch 6, so 0.1 gave the best balance.

![Generated samples per epoch for each beta on the circle dataset](figures/gan-circle-samples.png)

Generated samples by epoch (rows) for `beta` = 0, 1, 0.1, 0.01 and 0.001 (columns, written `w` in the figure).

**Cross** (two intersecting lines). Without the MI term the generator needs about 40 epochs to cover the shape, and the MI estimate settles at about the same time. With `beta` = 0.1, 0.01 or 0.001 coverage is complete within 10 epochs and the MI estimate is stable from the first epoch. With `beta = 1` the output is noisy until epoch 6 and complete at epoch 7.

Convergence here is judged by inspecting the samples, so the epoch counts are approximate.

## Files

- `MINE_basic.ipynb`: MI estimation on the Gaussians and the six loss variants
- `MINE_GAN_circle.ipynb`: GAN experiments on the circle
- `MINE_GAN_cross.ipynb`: GAN experiments on the cross
- `EnhancedMINE_poster.pdf`: poster summary
- `figures/`: the two figures above

## Running

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

`requirements.txt` lists numpy, matplotlib, torch and jupyter. Start with `MINE_basic.ipynb`. Results vary with the random seed and library versions.

## License

MIT. See [LICENSE](LICENSE).

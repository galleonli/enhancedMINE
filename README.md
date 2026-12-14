# Enhancing Mutual Information Neural Estimation

Experiments with MINE ([Belghazi et al., 2018](https://arxiv.org/abs/1801.04062)), which estimates mutual information by training a statistics network T on the Donsker-Varadhan lower bound

$$I(X;Z) \ge \mathbb{E}_{P_{XZ}}[T] - \log \mathbb{E}_{P_X \otimes P_Z}\left[e^{T}\right].$$

The first notebook compares seven versions of the training loss on Gaussians with a known MI. The other two use MINE as a regularizer that pushes a GAN generator to keep its output dependent on its input noise, which is meant to reduce mode collapse.

## Loss variants on Gaussians

`MINE_basic.ipynb`. X is the first coordinate of a 3-D or 4-D Gaussian and Z is the rest. Only X and the first coordinate of Z are correlated, with ρ = 0.8, so the true MI is −½ log(1 − ρ²) = 0.511. The statistics network is an MLP with two hidden layers of 128 units, trained for 5,000 steps with batch size 256 on 100,000 samples (Adam, learning rate 1e-3, cosine decay).

Mean estimate over the last 1,000 steps:

| Loss | 3-D | 4-D |
| --- | ---: | ---: |
| original | 0.513 | 0.520 |
| moving-average correction | 0.507 | 0.507 |
| softplus in place of log | 0.512 | 0.518 |
| gradient clipping (norm 1) | 0.513 | 0.513 |
| log-sum-exp | 0.515 | 0.512 |
| L2 penalty on e^T | 0.504 | 0.514 |
| noise on joint scores | 0.514 | 0.516 |

With this much data and this batch size, all seven land within 0.01 of the true value, so the choice of loss makes little difference here. Sample size matters more. With 2,000 samples the network memorizes them, and the original loss climbs to about 1.05 on the same 3-D problem.

## MINE as a GAN regularizer

`MINE_GAN_circle.ipynb` and `MINE_GAN_cross.ipynb`. A second network estimates I(z; G(z)) from pairs (z, G(z)) and from the same pairs with z shuffled. The generator minimizes its adversarial loss minus w times that estimate. Each run starts from a fresh model. Coverage is the fraction of bins along the shape (24 angular bins for the circle, 2 × 40 bins along the cross) that hold at least 10 of 5,000 generated samples. "On shape" is the fraction of samples close to the data. Numbers are means over three seeds.

Circle (radius 0.5, 20 epochs):

| w | coverage, epoch 1 | coverage, epoch 20 | on shape, epoch 20 | epoch reaching 0.9 coverage |
| --- | ---: | ---: | ---: | --- |
| 0 | 0.72 | 0.18 | 0.90 | -, 1, - |
| 1 | 0.75 | 1.00 | 0.71 | 3, 1, 2 |
| 0.1 | 0.62 | 0.89 | 0.68 | 14, 19, 6 |
| 0.01 | 0.76 | 0.26 | 0.78 | 1, -, 5 |
| 0.001 | 0.64 | 0.40 | 0.75 | -, 14, - |

Cross (arms from −10 to 10, 10 epochs):

| w | coverage, epoch 1 | coverage, epoch 10 | on shape, epoch 10 |
| --- | ---: | ---: | ---: |
| 0 | 0.07 | 0.39 | 0.48 |
| 1 | 0.14 | 0.63 | 0.60 |
| 0.1 | 0.19 | 0.31 | 0.25 |
| 0.01 | 0.17 | 0.39 | 0.41 |
| 0.001 | 0.13 | 0.41 | 0.33 |

Without the MI term the circle GAN collapses onto one part of the ring by epoch 20. With w = 1 every angle stays covered, but the samples spread over the inside of the disk as well, so fewer of them lie on the ring. Weights of 0.01 and below behave like no regularization. On the cross no setting reaches 0.9 coverage in 10 epochs. w = 1 is again the best of the five.

## Running

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

`requirements.txt` lists numpy, matplotlib, torch and jupyter. The notebooks run on a CPU. The basic notebook takes about 6 minutes and each GAN notebook about 2.

## License

MIT. See [LICENSE](LICENSE).

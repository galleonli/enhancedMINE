# Enhancing Mutual Information Neural Estimation

Experiments with MINE ([Belghazi et al., 2018](https://arxiv.org/abs/1801.04062)), which estimates mutual information by training a statistics network T on the Donsker-Varadhan lower bound

$$I(X;Z) \ge \mathbb{E}_{P_{XZ}}[T] - \log \mathbb{E}_{P_X \otimes P_Z}\left[e^{T}\right].$$

## Notebooks

- `MINE_basic.ipynb`: trains the statistics network on 3-D and 4-D Gaussian samples with seven versions of the loss (original, moving-average correction, softplus, gradient clipping, log-sum-exp, an L2 penalty on `e^T`, and noise added to the joint scores) and plots the estimate against the analytic value.
- `MINE_GAN_circle.ipynb`: trains a GAN on points around a circle, with a MINE network alongside it and a weight on the MI term in the generator loss.
- `MINE_GAN_cross.ipynb`: the same setup on a cross-shaped dataset.

## Running

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

`requirements.txt` lists numpy, matplotlib, torch and jupyter.

## License

MIT. See [LICENSE](LICENSE).

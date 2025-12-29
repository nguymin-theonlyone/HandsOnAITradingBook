from typing import Callable, Optional
import os

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

"""
A compact Hidden Markov Model example using TensorFlow for parameter estimation
and NumPy for Viterbi / forward-backward decoding and plotting.

Features:
- State-specific linear regression on covariates (e.g., sin(X)).
- Trainable transition matrix, initial state probabilities, regression
  coefficients, intercepts, and observation noise (per-state).
- Viterbi decoding and forward-backward posterior computation in NumPy.
- Configurable parameters at the top of the file.

This module is intended as an educational example.
"""

# -----------------------
# Configurable parameters
# -----------------------
RNG_SEED = 0
N_POINTS = 200
N_STATES = 2
N_COVARIATES = 1  # number of covariates (here we use sin(X) so =1)
NOISE_SCALE = 0.5
BREAK_POINT = N_POINTS // 2  # can be changed or computed dynamically
LEARNING_RATE = 0.01
N_ITERS = 500
PRINT_FREQ = 50
SAVE_PLOT_PATH = "hmm_tensorflow.png"

# Covariate generating function (user-supplied)
cov_fn: Callable[[np.ndarray], np.ndarray] = np.sin

# True (synthetic) state-specific regression coefficients for data generation
TRUE_BETAS = np.array([[2.5], [-1.5]])  # shape (n_states, n_covariates)
TRUE_INTERCEPTS = np.array([0.0, 2.0])  # shape (n_states,)
# -----------------------

# Reproducibility
np.random.seed(RNG_SEED)
tf.random.set_seed(RNG_SEED)

# Generate sample X and covariates
X = np.linspace(0, 20, N_POINTS)
covariates = cov_fn(X).reshape(-1, N_COVARIATES)  # shape (T, n_cov)


def simulate_data(
        cov: np.ndarray,
        break_point: int,
        betas: np.ndarray,
        intercepts: np.ndarray,
        noise_scale: float,
) -> np.ndarray:
    """
    Generate synthetic piecewise data with different state-specific linear
    regression relationships on the provided covariate(s).

    Parameters
    ----------
    cov : np.ndarray
        Shape (T, n_covariates). Covariate matrix for each time step.
    break_point : int
        Index at which the regime changes (first segment = state 0, second = state 1).
        Must be between 0 and T.
    betas : np.ndarray
        Shape (n_states, n_covariates). Regression coefficients per state.
    intercepts : np.ndarray
        Shape (n_states,). Intercepts per state.
    noise_scale : float
        Standard deviation of Gaussian observation noise.

    Returns
    -------
    y : np.ndarray
        Shape (T,). Generated observations.
    """
    T = cov.shape[0]
    assert betas.shape[0] == intercepts.shape[0], "betas/intercepts must match in n_states"
    y = np.zeros(T)
    for i in range(T):
        state_index = 0 if i < break_point else 1
        mean = intercepts[state_index] + cov[i: i + 1] @ betas[state_index]
        y[i] = mean + np.random.randn() * noise_scale
    return y


y = simulate_data(covariates, BREAK_POINT, TRUE_BETAS, TRUE_INTERCEPTS, NOISE_SCALE)

# Convert to TensorFlow tensors for training
cov_tf = tf.constant(covariates, dtype=tf.float32)  # shape (T, n_cov)
y_tf = tf.constant(y.reshape(-1, 1), dtype=tf.float32)  # shape (T, 1)

# Model parameters (trainable)
n_states = N_STATES
n_covariates = N_COVARIATES

# Transition logits (unconstrained), shape (n_states, n_states)
transition_logits = tf.Variable(tf.zeros([n_states, n_states]), name="transition_logits")

# Initial state logits (unconstrained), shape (n_states,)
initial_logits = tf.Variable(tf.zeros([n_states]), name="initial_logits")

# Regression coefficients: shape (n_states, n_covariates)
betas = tf.Variable(tf.random.normal([n_states, n_covariates], stddev=0.1), name="betas")

# Intercepts: shape (n_states,)
intercepts = tf.Variable(tf.zeros([n_states]), name="intercepts")

# Observation noise in log scale: shape (n_states,)
log_scales = tf.Variable(tf.zeros([n_states]), name="log_scales")


def forward_log_likelihood(y: tf.Tensor, cov: tf.Tensor) -> tf.Tensor:
    """
    Compute the log-likelihood of the observations under the HMM using the
    forward algorithm (log-domain) with Gaussian observation densities.

    Parameters
    ----------
    y : tf.Tensor
        Observations, shape (T, 1).
    cov : tf.Tensor
        Covariate matrix, shape (T, n_covariates).

    Returns
    -------
    tf.Tensor
        Scalar tensor containing the log-likelihood log p(y | params).
    """
    T = int(y.shape[0])
    trans_probs = tf.nn.softmax(transition_logits, axis=1)  # shape (S, S), rows = from-state
    init_probs = tf.nn.softmax(initial_logits)  # shape (S,)
    scales = tf.exp(log_scales)  # shape (S,), positive scales

    # Compute means for each state at each time: (T, S)
    means = intercepts[None, :] + tf.matmul(cov, betas, transpose_b=True)

    # Observation log probabilities: (T, S)
    diff = y - means
    obs_logp = -0.5 * tf.math.log(2.0 * np.pi) - tf.math.log(scales[None, :]) - 0.5 * (diff / scales[None, :]) ** 2

    # Forward recursion in log domain
    log_alpha = tf.math.log(init_probs) + obs_logp[0]  # shape (S,)
    log_trans = tf.math.log(trans_probs)  # shape (S, S)

    for t in range(1, T):
        # log_alpha[:, None] + log_trans -> (S, S), reduce over axis=0 to sum over from-states
        log_alpha = tf.reduce_logsumexp(log_alpha[:, None] + log_trans, axis=0) + obs_logp[t]

    return tf.reduce_logsumexp(log_alpha)


# Optimizer
optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

# Training loop
print("Training HMM with TensorFlow...")
for i in range(N_ITERS):
    with tf.GradientTape() as tape:
        log_lik = forward_log_likelihood(y_tf, cov_tf)
        loss = -log_lik

    grads = tape.gradient(loss, [transition_logits, initial_logits, betas, intercepts, log_scales])
    # Replace None grads with zeros (robustness)
    grads = [
        (g if g is not None else tf.zeros_like(var))
        for g, var in zip(grads, [transition_logits, initial_logits, betas, intercepts, log_scales])
    ]
    optimizer.apply_gradients(zip(grads, [transition_logits, initial_logits, betas, intercepts, log_scales]))

    if (i % PRINT_FREQ) == 0:
        print(f"Iter {i:4d}: Loss = {loss.numpy():.6f}  LogLik = {log_lik.numpy():.6f}")

# Final parameter reporting
trans_mat = tf.nn.softmax(transition_logits, axis=1).numpy()
init_probs = tf.nn.softmax(initial_logits).numpy()
scales = tf.exp(log_scales).numpy()

print("\n=== Results ===")
print(f"Transition matrix (rows = from-state):\n{trans_mat}")
print(f"Initial probabilities: {init_probs}")
print(f"Betas (shape {betas.shape}):\n{betas.numpy()}")
print(f"Intercepts: {intercepts.numpy()}")
print(f"Scales (sigma): {scales}")


def viterbi_decode(
        y_np: np.ndarray,
        cov_np: np.ndarray,
        transition_logits_tf: tf.Variable,
        initial_logits_tf: tf.Variable,
        betas_tf: tf.Variable,
        intercepts_tf: tf.Variable,
        log_scales_tf: tf.Variable,
) -> np.ndarray:
    """
    Perform Viterbi decoding to find the single most likely state sequence.

    Parameters
    ----------
    y_np : np.ndarray
        Observations, shape (T, 1).
    cov_np : np.ndarray
        Covariates, shape (T, n_covariates).
    transition_logits_tf : tf.Variable
        Trainable transition logits (S, S).
    initial_logits_tf : tf.Variable
        Trainable initial state logits (S,).
    betas_tf : tf.Variable
        Trainable betas (S, n_covariates).
    intercepts_tf : tf.Variable
        Trainable intercepts (S,).
    log_scales_tf : tf.Variable
        Trainable log-scales (S,).

    Returns
    -------
    np.ndarray
        Most likely state sequence of shape (T,) with integer state IDs in [0, S-1].
    """
    trans_probs = tf.nn.softmax(transition_logits_tf, axis=1).numpy()
    init_probs = tf.nn.softmax(initial_logits_tf).numpy()
    scales = np.exp(log_scales_tf.numpy())

    betas_np = betas_tf.numpy()
    intercepts_np = intercepts_tf.numpy()

    # compute means: (T, S)
    means = intercepts_np[None, :] + cov_np @ betas_np.T
    diff = y_np - means
    obs_logp = -0.5 * np.log(2.0 * np.pi) - np.log(scales[None, :]) - 0.5 * (diff / scales[None, :]) ** 2

    T = y_np.shape[0]
    S = trans_probs.shape[0]

    vprob = np.full((T, S), -np.inf)
    backpointer = np.zeros((T, S), dtype=int)

    vprob[0] = np.log(init_probs) + obs_logp[0]

    for t in range(1, T):
        for s_to in range(S):
            scores = vprob[t - 1] + np.log(trans_probs[:, s_to])
            backpointer[t, s_to] = np.argmax(scores)
            vprob[t, s_to] = scores[backpointer[t, s_to]] + obs_logp[t, s_to]

    states = np.zeros(T, dtype=int)
    states[-1] = np.argmax(vprob[-1])
    for t in range(T - 2, -1, -1):
        states[t] = backpointer[t + 1, states[t + 1]]

    return states


def forward_backward_posterior(
        y_np: np.ndarray,
        cov_np: np.ndarray,
        transition_logits_tf: tf.Variable,
        initial_logits_tf: tf.Variable,
        betas_tf: tf.Variable,
        intercepts_tf: tf.Variable,
        log_scales_tf: tf.Variable,
) -> np.ndarray:
    """
    Compute posterior probabilities (gamma) for each state at each time using
    the forward-backward algorithm in log-space for numerical stability.

    Parameters
    ----------
    y_np : np.ndarray
        Observations, shape (T, 1).
    cov_np : np.ndarray
        Covariates, shape (T, n_covariates).
    transition_logits_tf : tf.Variable
        Trainable transition logits (S, S).
    initial_logits_tf : tf.Variable
        Trainable initial state logits (S,).
    betas_tf : tf.Variable
        Trainable betas (S, n_covariates).
    intercepts_tf : tf.Variable
        Trainable intercepts (S,).
    log_scales_tf : tf.Variable
        Trainable log-scales (S,).

    Returns
    -------
    np.ndarray
        Posterior state probabilities gamma, shape (T, S), rows sum to 1.
    """
    trans_probs = tf.nn.softmax(transition_logits_tf, axis=1).numpy()
    init_probs = tf.nn.softmax(initial_logits_tf).numpy()
    scales = np.exp(log_scales_tf.numpy())

    betas_np = betas_tf.numpy()
    intercepts_np = intercepts_tf.numpy()

    means = intercepts_np[None, :] + cov_np @ betas_np.T
    diff = y_np - means
    obs_logp = -0.5 * np.log(2.0 * np.pi) - np.log(scales[None, :]) - 0.5 * (diff / scales[None, :]) ** 2

    T = y_np.shape[0]
    S = trans_probs.shape[0]

    # Forward
    log_alpha = np.full((T, S), -np.inf)
    log_alpha[0] = np.log(init_probs) + obs_logp[0]
    for t in range(1, T):
        for j in range(S):
            log_alpha[t, j] = np.logaddexp.reduce(log_alpha[t - 1] + np.log(trans_probs[:, j])) + obs_logp[t, j]

    # Backward
    log_beta = np.full((T, S), -np.inf)
    log_beta[-1] = 0.0  # log(1)
    for t in range(T - 2, -1, -1):
        for i in range(S):
            log_beta[t, i] = np.logaddexp.reduce(np.log(trans_probs[i, :]) + obs_logp[t + 1] + log_beta[t + 1])

    # posterior gamma
    log_gamma = log_alpha + log_beta
    # normalize per time-step
    log_gamma -= np.logaddexp.reduce(log_gamma, axis=1, keepdims=True)
    gamma = np.exp(log_gamma)
    return gamma


# Run decoding/posterior
y_np = y.reshape(-1, 1)
cov_np = covariates
states = viterbi_decode(y_np, cov_np, transition_logits, initial_logits, betas, intercepts, log_scales)
regime_probs = forward_backward_posterior(y_np, cov_np, transition_logits, initial_logits, betas, intercepts,
                                          log_scales)

print(f"\nRegime counts: {np.bincount(states)}")
for s in range(n_states):
    if np.any(states == s):
        print(f"Regime {s} covers X range: [{X[states == s].min():.2f}, {X[states == s].max():.2f}]")

# ---------------------
# Plotting (flexible to n_states)
# ---------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# 1) Data colored by Viterbi states
cmap = plt.cm.get_cmap("viridis", n_states)
axes[0].scatter(X, y, c=states, cmap=cmap, alpha=0.8, s=30, edgecolors="k", linewidths=0.4)
axes[0].set_xlabel("X")
axes[0].set_ylabel("y")
axes[0].set_title("Observations colored by predicted regime (Viterbi)")
axes[0].grid(alpha=0.3)
cbar = plt.colorbar(axes[0].collections[0], ax=axes[0], ticks=range(n_states))
cbar.set_label("Regime")

# 2) Regime posterior probabilities
for s in range(n_states):
    axes[1].plot(X, regime_probs[:, s], label=f"P(regime {s})", linewidth=2)
axes[1].axhline(0.5, color="red", linestyle="--", linewidth=1.0, label="Decision boundary (0.5)")
axes[1].set_xlabel("X")
axes[1].set_ylabel("Probability")
axes[1].set_ylim([0.0, 1.0])
axes[1].legend()
axes[1].grid(alpha=0.3)
axes[1].set_title("Posterior probabilities for each regime")

# 3) Fitted means shown where a regime is majority
params_betas = betas.numpy()
params_intercepts = intercepts.numpy()
fitted_means = params_intercepts[None, :] + cov_np @ params_betas.T  # (T, S)

for s in range(n_states):
    mask = regime_probs[:, s] > 0.5
    if np.any(mask):
        axes[2].plot(X[mask], fitted_means[mask, s], label=f"Regime {s} fit", linewidth=3)
        axes[2].scatter(X[mask], y[mask], c=[cmap(s)] * np.sum(mask), edgecolors="k", s=25, alpha=0.6)

axes[2].set_xlabel("X")
axes[2].set_ylabel("y")
axes[2].set_title("Fitted means (shown where P(regime) > 0.5)")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()

# Save plot
plt.savefig(SAVE_PLOT_PATH, dpi=150)
print(f"\nPlot saved to {os.path.abspath(SAVE_PLOT_PATH)}")

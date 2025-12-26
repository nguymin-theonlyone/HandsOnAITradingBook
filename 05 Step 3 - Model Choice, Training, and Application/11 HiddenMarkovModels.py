import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os

# Generate Sample Data
np.random.seed(0)
n = 200
X = np.linspace(0, 20, n)
X_cov = np.sin(X)  # Use sin(X) as the covariate
state_1 = 2.5 * X_cov[:n // 2] + np.random.randn(n // 2) * 0.5
state_2 = -1.5 * X_cov[n // 2:] + 2 + np.random.randn(n // 2) * 0.5
y = np.concatenate([state_1, state_2])

# Convert to tensors
cov_tf = tf.constant(X_cov.reshape(-1, 1), dtype=tf.float32)
y_tf = tf.constant(y.reshape(-1, 1), dtype=tf.float32)

# Model Parameters
n_states = 2

# Transition matrix (unconstrained)
transition_logits = tf.Variable(tf.zeros([n_states, n_states]), name='trans')

# Initial state probabilities (unconstrained)
initial_logits = tf.Variable(tf.zeros([n_states]), name='init')

# Regression coefficients: mean = beta * sin(X) + intercept
betas = tf.Variable(tf.random.normal([n_states, 1]), name='beta')
intercepts = tf.Variable(tf.zeros([n_states]), name='intercept')

# Observation noise (log scale)
log_scales = tf.Variable(tf.zeros([n_states]), name='log_scale')


def forward_pass(y, cov):
    """Compute log likelihood using forward algorithm."""
    # Normalize to probabilities
    trans_probs = tf.nn.softmax(transition_logits, axis=1)
    init_probs = tf.nn.softmax(initial_logits)
    scales = tf.exp(log_scales)

    # Compute means for each state: mean = beta * sin(X) + intercept
    # [n_timesteps, n_states]
    means = intercepts[None, :] + tf.matmul(cov, betas, transpose_b=True)

    # Observation log probabilities: [n_timesteps, n_states]
    diff = y - means
    obs_logp = -0.5 * tf.math.log(2 * np.pi) - tf.math.log(scales[None, :]) - 0.5 * (diff / scales[None, :]) ** 2

    # Forward algorithm
    log_alpha = tf.math.log(init_probs) + obs_logp[0]

    for t in range(1, tf.shape(y)[0]):
        log_alpha = tf.reduce_logsumexp(
            log_alpha[:, None] + tf.math.log(trans_probs), axis=0
        ) + obs_logp[t]

    return tf.reduce_logsumexp(log_alpha)


# Optimizer
optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

# Training
n_iterations = 500

print("Training HMM with TensorFlow...")
for i in range(n_iterations):
    with tf.GradientTape() as tape:
        log_lik = forward_pass(y_tf, cov_tf)
        loss = -log_lik

    grads = tape.gradient(loss, [transition_logits, initial_logits, betas, intercepts, log_scales])
    optimizer.apply_gradients(zip(grads, [transition_logits, initial_logits, betas, intercepts, log_scales]))

    if i % 50 == 0:
        print(f"Iter {i:4d}: Loss = {loss.numpy():.4f}")

print("\n=== Results ===")
print(f"Transition Matrix:\n{tf.nn.softmax(transition_logits).numpy()}")
print(f"\nInitial Probabilities: {tf.nn.softmax(initial_logits).numpy()}")
print(f"\nBetas: {betas.numpy().flatten()}")
print(f"Intercepts: {intercepts.numpy()}")
print(f"Scales (sigma): {tf.exp(log_scales).numpy()}")


# Viterbi decoding
def viterbi(y, cov):
    trans_probs = tf.nn.softmax(transition_logits).numpy()
    init_probs = tf.nn.softmax(initial_logits).numpy()
    scales = tf.exp(log_scales).numpy()

    means = intercepts.numpy()[None, :] + cov @ betas.numpy().T
    diff = y - means
    obs_logp = -0.5 * np.log(2 * np.pi) - np.log(scales[None, :]) - 0.5 * (diff / scales[None, :]) ** 2

    T = len(y)
    viterbi_prob = np.zeros((T, n_states))
    backpointer = np.zeros((T, n_states), dtype=int)

    viterbi_prob[0] = np.log(init_probs) + obs_logp[0]

    for t in range(1, T):
        for s in range(n_states):
            prob = viterbi_prob[t - 1] + np.log(trans_probs[:, s])
            backpointer[t, s] = np.argmax(prob)
            viterbi_prob[t, s] = prob[backpointer[t, s]] + obs_logp[t, s]

    states = np.zeros(T, dtype=int)
    states[-1] = np.argmax(viterbi_prob[-1])
    for t in range(T - 2, -1, -1):
        states[t] = backpointer[t + 1, states[t + 1]]

    return states


# Forward-Backward algorithm to get regime probabilities
def forward_backward(y, cov):
    """Compute posterior probabilities of being in each regime at each time."""
    trans_probs = tf.nn.softmax(transition_logits).numpy()
    init_probs = tf.nn.softmax(initial_logits).numpy()
    scales = tf.exp(log_scales).numpy()

    means = intercepts.numpy()[None, :] + cov @ betas.numpy().T
    diff = y - means
    obs_logp = -0.5 * np.log(2 * np.pi) - np.log(scales[None, :]) - 0.5 * (diff / scales[None, :]) ** 2

    T = len(y)

    # Forward pass
    log_alpha = np.zeros((T, n_states))
    log_alpha[0] = np.log(init_probs) + obs_logp[0]

    for t in range(1, T):
        for s in range(n_states):
            log_alpha[t, s] = np.logaddexp.reduce(
                log_alpha[t - 1] + np.log(trans_probs[:, s])
            ) + obs_logp[t, s]

    # Backward pass
    log_beta = np.zeros((T, n_states))

    for t in range(T - 2, -1, -1):
        for s in range(n_states):
            log_beta[t, s] = np.logaddexp.reduce(
                np.log(trans_probs[s, :]) + obs_logp[t + 1] + log_beta[t + 1]
            )

    # Compute posterior probabilities (gamma)
    log_gamma = log_alpha + log_beta
    log_gamma -= np.logaddexp.reduce(log_gamma, axis=1, keepdims=True)
    gamma = np.exp(log_gamma)

    return gamma


regimes = viterbi(y.reshape(-1, 1), X_cov.reshape(-1, 1))
regime_probs = forward_backward(y.reshape(-1, 1), X_cov.reshape(-1, 1))

print(f"\nRegime counts: {np.bincount(regimes)}")
print(f"Regime 0 covers X range: [{X[regimes == 0].min():.2f}, {X[regimes == 0].max():.2f}]")
print(f"Regime 1 covers X range: [{X[regimes == 1].min():.2f}, {X[regimes == 1].max():.2f}]")

# Plot
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# Plot 1: Data with regimes
axes[0].scatter(X, y, c=regimes, cmap='viridis', alpha=0.6, s=30, edgecolors='black', linewidths=0.5)
axes[0].set_xlabel('X', fontsize=12)
axes[0].set_ylabel('y', fontsize=12)
axes[0].set_title('Observations colored by predicted regime (Viterbi decoding)', fontsize=13)
axes[0].grid(alpha=0.3)
cbar = plt.colorbar(axes[0].collections[0], ax=axes[0])
cbar.set_label('Regime', fontsize=11)
cbar.set_ticks([0, 1])

# Plot 2: Regime probabilities over X
axes[1].fill_between(X, 0, regime_probs[:, 0], color='#440154', alpha=0.6, label='P(Regime 0)')
axes[1].fill_between(X, regime_probs[:, 0], 1, color='#FDE724', alpha=0.6, label='P(Regime 1)')
axes[1].axhline(y=0.5, color='red', linestyle='--', linewidth=2, label='Decision boundary (p=0.5)')
axes[1].set_xlabel('X', fontsize=12)
axes[1].set_ylabel('Probability', fontsize=12)
axes[1].set_title('Regime probabilities at each point X', fontsize=13)
axes[1].set_ylim([0, 1])
axes[1].legend(fontsize=10)
axes[1].grid(alpha=0.3)

# Plot 3: Fitted means based on regime probability
colors = ['#440154', '#FDE724']  # viridis colormap colors

# Compute fitted means for both regimes
mean_0 = intercepts[0].numpy() + X_cov * betas[0, 0].numpy()
mean_1 = intercepts[1].numpy() + X_cov * betas[1, 0].numpy()

# Plot fitted line only where that regime is most likely (p > 0.5)
regime_0_mask = regime_probs[:, 0] > 0.5
regime_1_mask = regime_probs[:, 1] > 0.5

# Plot regime 0 fit where p(regime 0) > 0.5
if np.any(regime_0_mask):
    axes[2].plot(X[regime_0_mask], mean_0[regime_0_mask], color=colors[0],
                 linewidth=3, label=f'Regime 0 fit: y = {betas[0, 0].numpy():.2f}*sin(X) + {intercepts[0].numpy():.2f}')
    axes[2].scatter(X[regime_0_mask], y[regime_0_mask], c=colors[0], alpha=0.5, s=25, edgecolors='black',
                    linewidths=0.3)

# Plot regime 1 fit where p(regime 1) > 0.5
if np.any(regime_1_mask):
    axes[2].plot(X[regime_1_mask], mean_1[regime_1_mask], color=colors[1],
                 linewidth=3, label=f'Regime 1 fit: y = {betas[1, 0].numpy():.2f}*sin(X) + {intercepts[1].numpy():.2f}')
    axes[2].scatter(X[regime_1_mask], y[regime_1_mask], c=colors[1], alpha=0.5, s=25, edgecolors='black',
                    linewidths=0.3)

axes[2].set_xlabel('X', fontsize=12)
axes[2].set_ylabel('y', fontsize=12)
axes[2].set_title('Fitted means (shown only where P(regime) > 0.5)', fontsize=13)
axes[2].legend(fontsize=10)
axes[2].grid(alpha=0.3)

plt.tight_layout()

# save plot
current_dir = os.getcwd()
save_path = os.path.join(current_dir, 'hmm_tensorflow.png')
plt.savefig(save_path, dpi=150)
print("\nPlot saved to hmm_tensorflow.png!")
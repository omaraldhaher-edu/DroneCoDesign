"""Minimal PPO in pure JAX + optax (PureJaxRL style): the whole rollout+update is jitted.

Networks are plain parameter dicts (no flax), so checkpoints are just numpy pickles and the
policy can be evaluated anywhere (including inside the MuJoCo verifier on CPU).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax


class PPOConfig(NamedTuple):
    num_envs: int = 4096
    num_steps: int = 64            # rollout length per update
    total_steps: int = 200_000_000
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatches: int = 8
    hidden: tuple = (256, 256)
    init_log_std: float = -0.5

    @property
    def batch(self):
        return self.num_envs * self.num_steps

    @property
    def num_updates(self):
        return max(1, self.total_steps // self.batch)


# ----------------------------------------------------------------------------- networks
def _dense_init(key, n_in, n_out, scale):
    w = jax.nn.initializers.orthogonal(scale)(key, (n_in, n_out))
    return {"w": w, "b": jnp.zeros(n_out)}


def init_mlp(key, sizes, out_scale):
    keys = jax.random.split(key, len(sizes) - 1)
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        last = i == len(sizes) - 2
        layers.append(_dense_init(keys[i], a, b, out_scale if last else np.sqrt(2)))
    return layers


def mlp(layers, x):
    for layer in layers[:-1]:
        x = jnp.tanh(x @ layer["w"] + layer["b"])
    return x @ layers[-1]["w"] + layers[-1]["b"]


def init_params(key, obs_dim, act_dim, cfg: PPOConfig):
    ka, kc = jax.random.split(key)
    return {
        "actor": init_mlp(ka, (obs_dim, *cfg.hidden, act_dim), 0.01),
        "critic": init_mlp(kc, (obs_dim, *cfg.hidden, 1), 1.0),
        "log_std": jnp.full((act_dim,), cfg.init_log_std),
    }


class ObsNorm(NamedTuple):
    mean: jax.Array
    var: jax.Array
    count: jax.Array


def obs_norm_init(dim):
    return ObsNorm(jnp.zeros(dim), jnp.ones(dim), jnp.asarray(1e-4))


def obs_norm_update(n: ObsNorm, x):
    x = x.reshape(-1, x.shape[-1])
    bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
    delta = bm - n.mean
    tot = n.count + bc
    mean = n.mean + delta * bc / tot
    m2 = n.var * n.count + bv * bc + delta**2 * n.count * bc / tot
    return ObsNorm(mean, m2 / tot, tot)


def normalize(n: ObsNorm, x):
    return jnp.clip((x - n.mean) / jnp.sqrt(n.var + 1e-8), -10.0, 10.0)


def policy_mean(params, norm: ObsNorm, obs):
    """Deterministic action (used for evaluation and in the MuJoCo verifier)."""
    return mlp(params["actor"], normalize(norm, obs))


def _logp(mean, log_std, a):
    return jnp.sum(-0.5 * ((a - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), -1)


# ----------------------------------------------------------------------------- training
class Runner(NamedTuple):
    params: dict
    opt_state: optax.OptState
    norm: ObsNorm
    env_state: object
    obs: jax.Array
    key: jax.Array
    ep_return: jax.Array
    update: jax.Array


class Transition(NamedTuple):
    obs: jax.Array
    action: jax.Array
    logp: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array


def make_trainer(cfg: PPOConfig, v_reset, v_step, v_obs, obs_dim, act_dim=4):
    """Returns (tx, init(key) -> Runner, update_chunk(runner, n) -> (runner, metrics))."""
    if cfg.anneal_lr:
        total = cfg.num_updates * cfg.epochs * cfg.minibatches
        lr = optax.linear_schedule(cfg.lr, cfg.lr * 0.1, total)
    else:
        lr = cfg.lr
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr, eps=1e-5))

    def init(key):
        kp, ke, kr = jax.random.split(key, 3)
        params = init_params(kp, obs_dim, act_dim, cfg)
        env_state = v_reset(jax.random.split(ke, cfg.num_envs))
        obs = v_obs(env_state)
        norm = obs_norm_update(obs_norm_init(obs_dim), obs)
        return Runner(params, tx.init(params), norm, env_state, obs, kr,
                      jnp.zeros(cfg.num_envs), jnp.zeros((), jnp.int32))

    def _update(runner: Runner, _):
        # ---------------- rollout
        def env_step(carry, _):
            r = carry
            key, ka, ks = jax.random.split(r.key, 3)
            nobs = normalize(r.norm, r.obs)
            mean = mlp(r.params["actor"], nobs)
            value = mlp(r.params["critic"], nobs)[:, 0]
            a = mean + jnp.exp(r.params["log_std"]) * jax.random.normal(ka, mean.shape)
            logp = _logp(mean, r.params["log_std"], a)
            env_state, obs, rew, done, info = v_step(jax.random.split(ks, cfg.num_envs), r.env_state, a)
            ep_ret = r.ep_return + rew
            metrics = {
                "ep_return_sum": jnp.sum(jnp.where(done, ep_ret, 0.0)), "episodes": jnp.sum(done),
                "gate_passes": jnp.sum(info["passed"]), "crashes": jnp.sum(info["crash"]),
                "collisions": jnp.sum(info["collide"]), "wrong_gate": jnp.sum(info["wrong"]),
                "ground": jnp.sum(info["ground"]), "timeouts": jnp.sum(info["timeout"]), "stalls": jnp.sum(info["stall"]),
                "laps": jnp.sum(info["lap_done"]),
                "lap_time_sum": jnp.sum(jnp.where(info["lap_done"], info["lap_time"], 0.0)),
            }
            r = r._replace(env_state=env_state, obs=obs, key=key, ep_return=jnp.where(done, 0.0, ep_ret))
            return r, (Transition(carry.obs, a, logp, value, rew, done), metrics)

        runner, (traj, m) = jax.lax.scan(env_step, runner, None, length=cfg.num_steps)
        norm_before = runner.norm
        last_val = mlp(runner.params["critic"], normalize(norm_before, runner.obs))[:, 0]

        # ---------------- GAE
        def gae_step(carry, t):
            adv, next_val = carry
            delta = t.reward + cfg.gamma * next_val * (1 - t.done) - t.value
            adv = delta + cfg.gamma * cfg.gae_lambda * (1 - t.done) * adv
            return (adv, t.value), adv

        _, adv = jax.lax.scan(gae_step, (jnp.zeros_like(last_val), last_val), traj, reverse=True)
        targets = adv + traj.value

        # ---------------- PPO epochs
        flat = lambda x: x.reshape((cfg.batch,) + x.shape[2:])
        data = (flat(normalize(norm_before, traj.obs)), flat(traj.action), flat(traj.logp),
                flat(traj.value), flat(adv), flat(targets))

        def loss_fn(params, mb):
            obs, act, old_logp, old_v, a, tgt = mb
            mean = mlp(params["actor"], obs)
            logp = _logp(mean, params["log_std"], act)
            ratio = jnp.exp(logp - old_logp)
            a = (a - a.mean()) / (a.std() + 1e-8)
            pg = -jnp.mean(jnp.minimum(ratio * a, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * a))
            v = mlp(params["critic"], obs)[:, 0]
            v_clip = old_v + jnp.clip(v - old_v, -cfg.clip, cfg.clip)
            vf = 0.5 * jnp.mean(jnp.maximum((v - tgt) ** 2, (v_clip - tgt) ** 2))
            ent = jnp.sum(params["log_std"] + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
            approx_kl = jnp.mean((ratio - 1) - jnp.log(ratio))
            return pg + cfg.vf_coef * vf - cfg.ent_coef * ent, (pg, vf, approx_kl)

        def epoch(carry, _):
            params, opt_state, key = carry
            key, kperm = jax.random.split(key)
            perm = jax.random.permutation(kperm, cfg.batch)
            mbs = jax.tree_util.tree_map(
                lambda x: x[perm].reshape((cfg.minibatches, -1) + x.shape[1:]), data)

            def mb_step(c, mb):
                params, opt_state = c
                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, mb)
                upd, opt_state = tx.update(grads, opt_state, params)
                return (optax.apply_updates(params, upd), opt_state), aux

            (params, opt_state), aux = jax.lax.scan(mb_step, (params, opt_state), mbs)
            return (params, opt_state, key), aux

        key, kupd = jax.random.split(runner.key)
        (params, opt_state, _), aux = jax.lax.scan(epoch, (runner.params, runner.opt_state, kupd),
                                                    None, length=cfg.epochs)
        norm = obs_norm_update(norm_before, traj.obs)
        runner = runner._replace(params=params, opt_state=opt_state, norm=norm, key=key,
                                 update=runner.update + 1)
        msum = jax.tree_util.tree_map(jnp.sum, m)
        msum.update({"pg_loss": aux[0].mean(), "vf_loss": aux[1].mean(), "approx_kl": aux[2].mean(),
                     "mean_reward": traj.reward.mean(), "log_std": params["log_std"].mean()})
        return runner, msum

    def update_chunk(runner, n):
        runner, ms = jax.lax.scan(_update, runner, None, length=n)
        return runner, ms

    return tx, init, update_chunk


def to_numpy(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)

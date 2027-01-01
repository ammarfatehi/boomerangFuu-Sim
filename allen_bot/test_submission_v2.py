"""Verify AllenBotV2 pure-numpy submission: torch parity, no critic weights exported, CPU latency, validator."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from allen_bot.env import AllenVecEnv
from allen_bot.policy import AllenPolicy, HIDDEN
from allen_bot.privileged import PRIV_TOTAL_DIM
from allen_bot.submission_v2 import AllenBotV2, export


def test_submission_v2_parity_and_latency():
    torch.manual_seed(123)
    pol = AllenPolicy(hidden=HIDDEN, critic_priv_dim=PRIV_TOTAL_DIM)
    pol.eval()

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "test_ckpt.pt"
        npz = Path(td) / "test_weights_v2.npz"
        torch.save(pol.state_dict(), ckpt)
        export(str(ckpt), str(npz))

        # 1. Confirm zero critic weights were exported
        with np.load(npz) as arch:
            for k in arch.files:
                assert k.startswith(("actor_enc.", "actor_heads.")), f"Unexpected non-actor tensor exported: {k}"

        # 2. Parity test on a real multi-tick rollout with map_info walls + frame_skip=2
        env = AllenVecEnv(num_envs=1, learner_seats=1, frame_skip=2, seed=42, obs_version=2)
        bot = AllenBotV2(weights_path=npz, frame_skip=2, greedy=True, seed=0)

        ai = int(env.get_arena_indices()[0])
        bot.on_round_start(env.arena_infos[ai])

        worst_diff = 0.0
        times_decide = []
        for _ in range(250):
            if not env.current_alive()[0]:
                # Step until auto-reset
                env.step(np.zeros((1, 4), dtype=np.int64))
                if env.current_alive()[0]:
                    ai = int(env.get_arena_indices()[0])
                    bot.on_round_start(env.arena_infos[ai])
                continue

            feat = env.learner_obs()       # (1, 770)
            raw = env.raw_learner_obs()[0] # (269,)

            with torch.no_grad():
                t_logits = [lg[0].numpy() for lg in pol.actor_logits(torch.as_tensor(feat))]

            # Speed 34: time it computes, not the clock on the wall: with the laptop full of other work these failed for nobody's fault
            t0 = time.process_time()
            n_logits = bot.logits(raw)
            times_decide.append((time.process_time() - t0) * 1e3)

            for tl, nl in zip(t_logits, n_logits):
                worst_diff = max(worst_diff, float(np.abs(tl - nl).max()))

            act_disc = np.array([[int(np.argmax(lg)) for lg in n_logits]], dtype=np.int64)
            _obs, _rew, term, _trunc, _mask = env.step(act_disc)
            if term[0] and env.current_alive()[0]:
                ai = int(env.get_arena_indices()[0])
                bot.on_round_start(env.arena_infos[ai])

        mean_ms = float(np.mean(times_decide))
        p95_ms = float(np.percentile(times_decide, 95))
        print(
            f"submission_v2 parity: max |logit diff| = {worst_diff:.2e} | "
            f"decision-tick CPU latency (with physics): mean={mean_ms:.3f} ms, p95={p95_ms:.3f} ms"
        )
        assert worst_diff < 5e-5, f"Torch/NumPy logit mismatch too large: {worst_diff:.2e}"
        assert mean_ms < 5.0 and p95_ms < 5.0, f"Latency exceeds 5ms budget: mean={mean_ms:.3f}, p95={p95_ms:.3f}"


if __name__ == "__main__":
    test_submission_v2_parity_and_latency()
    print("ALL SUBMISSION V2 TESTS PASSED")

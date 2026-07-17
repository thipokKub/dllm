"""
JustGRPO: minimalist RL for diffusion language models — train dLLMs with
standard GRPO in autoregressive (left-to-right) order.

References:
  JustGRPO: https://github.com/LeapLabTHU/JustGRPO
  Paper: "The Flexibility Trap: Rethinking the Value of Arbitrary Order in
  Diffusion Language Models" (https://arxiv.org/abs/2601.15165)

Key idea
--------
JustGRPO sidesteps diffusion-specific RL machinery (combinatorial denoising
trajectories, ELBO surrogates, sampler-learner mismatch) by treating the dLLM
as an autoregressive model during RL training:

  - Rollouts: AR-order generation (MDLM sampling with ``block_size=1``, i.e.
    one token revealed per block, left to right).
  - Log-probs: exact AR conditionals via teacher forcing — for completion
    position ``t``, the model sees ``[prompt, completion[:t], MASK...MASK]``
    and the log-prob of ``completion[t]`` is read at the masked position.
  - Loss: standard clipped PPO/GRPO objective on the exact log-probs, with a
    per-token backward pass (graph is freed after each token), scaled by
    ``gain / gen_length / num_valid_samples`` as in the reference code.

The model still supports parallel/confidence decoding at inference time;
only RL training uses AR order.

Usage: see /Users/thipok.tham/Desktop/my_proj/experiments/dllm/examples/rl/justgrpo/
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from dllm.pipelines.rl.grpo.trainer import DiffuGRPOConfig, DiffuGRPOTrainer


@dataclass
class JustGRPOConfig(DiffuGRPOConfig):
    """
    Configuration for JustGRPOTrainer.

    Differences from DiffuGRPOConfig defaults (matching the JustGRPO reference):
    - ``block_size=1``: AR-order rollouts (one token per diffusion block).
    - ``steps=None``: resolved to ``max_completion_length`` so each block
      (single token) gets exactly one denoising step.
    - ``scale_rewards=True``: advantages are std-normalized (as in JustGRPO's
      ``compute_group_advantages``).
    - ``temperature=1.0``: sampling temperature for rollouts.
    - ``num_iterations=1``: on-policy updates (no stored old log-probs by
      default); ``beta=0.0``: no KL term / reference model.
    - ``gain=1.0``: global loss scale (loss is divided by ``gen_length`` and
      the number of samples with non-zero advantage, as in the reference).
    """

    block_size: int = 1
    steps: Optional[int] = None
    gain: float = 1.0
    scale_rewards: bool = True
    temperature: float = 1.0
    num_iterations: int = 1
    beta: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if self.steps is None:
            self.steps = self.max_completion_length


class JustGRPOTrainer(DiffuGRPOTrainer):
    """
    GRPO trainer that treats a masked diffusion LM as an AR model (JustGRPO).

    Inherits rollout/reward/advantage/distributed plumbing from
    DiffuGRPOTrainer (itself a TRL GRPOTrainer subclass) and overrides:

    - ``_get_per_token_logps``: exact AR log-probs via masked-future teacher
      forcing (used for old/ref log-probs when ``num_iterations > 1`` or
      ``beta > 0``; computed under ``torch.no_grad()`` by the caller).
    - ``_compute_loss``: JustGRPO's clipped loss with an exact per-token
      backward pass, so peak memory stays independent of ``gen_length``.

    Rollouts automatically run in AR order because JustGRPOConfig defaults to
    ``block_size=1`` (see MDLMSampler).

    Note: the per-token inner backward inside ``_compute_loss`` assumes a
    DDP/plain-accelerate setup (as in the JustGRPO reference). DeepSpeed ZeRO
    configs expect a single backward per micro-batch and are untested here.
    """

    # -----------------------------------------------------------------------
    # Exact AR log-prob of completion token t given [prompt, completion[:t]]
    # -----------------------------------------------------------------------

    def _ar_token_logps(
        self,
        model,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        completion_ids: torch.Tensor,
        t: int,
    ) -> torch.Tensor:
        """
        Return log p(completion[t] | prompt, completion[:t]) for each row.

        The dLLM is queried in AR mode: the completion tail is masked, so the
        logits at absolute position ``prompt_len + t`` give the conditional
        distribution of token ``t`` given the left context only.
        """
        batch_size, gen_length = completion_ids.shape
        device = completion_ids.device
        mask_id = self.processing_class.mask_token_id

        x = torch.cat(
            [
                prompt_ids,
                completion_ids[:, :t],
                torch.full(
                    (batch_size, gen_length - t),
                    mask_id,
                    device=device,
                    dtype=completion_ids.dtype,
                ),
            ],
            dim=1,
        )
        # Attend to the real prompt tokens and the whole completion canvas
        # (past tokens + future masks); exclude left-padding.
        attention_mask = torch.cat(
            [
                prompt_mask,
                torch.ones(
                    batch_size, gen_length, device=device, dtype=prompt_mask.dtype
                ),
            ],
            dim=1,
        )

        temperature = self.args.temperature or 1.0
        logits = model(x, attention_mask=attention_mask).logits
        logits = logits[:, prompt_ids.size(1) + t, :].float() / temperature
        log_prob = F.log_softmax(logits, dim=-1)
        return log_prob.gather(-1, completion_ids[:, t : t + 1]).squeeze(-1)

    # -----------------------------------------------------------------------
    # Override: per-token log probabilities (exact AR conditionals)
    # -----------------------------------------------------------------------

    def _get_per_token_logps(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        seed=None,
    ) -> torch.Tensor:
        """
        Compute exact AR per-token log-probs by teacher forcing with a masked
        future (one forward per completion position, chunked over the batch).

        ``seed`` is accepted for interface compatibility and ignored — AR
        conditionals are exact and need no random forward-process mask.
        """
        batch_size = batch_size or input_ids.size(0)
        seq_len = input_ids.size(1)
        prompt_length = seq_len - logits_to_keep

        all_logps = []
        for i in range(0, input_ids.size(0), batch_size):
            prompt_ids = input_ids[i : i + batch_size, :prompt_length]
            prompt_mask = attention_mask[i : i + batch_size, :prompt_length]
            completion_ids = input_ids[i : i + batch_size, prompt_length:]

            logps = torch.stack(
                [
                    self._ar_token_logps(
                        model, prompt_ids, prompt_mask, completion_ids, t
                    )
                    for t in range(logits_to_keep)
                ],
                dim=1,
            )
            all_logps.append(logps.to(torch.float32))

        per_token_logps = torch.cat(all_logps, dim=0)
        # Zero out post-EOS logps to prevent inf*0=nan in loss computation
        completion_mask = attention_mask[:, -logits_to_keep:]
        per_token_logps = per_token_logps * completion_mask
        return per_token_logps

    # -----------------------------------------------------------------------
    # Override: JustGRPO clipped loss with per-token backward
    # -----------------------------------------------------------------------

    def _compute_loss(self, model, inputs):
        """
        JustGRPO loss (reference: grpo.py::logprob_loss).

        For each completion position t: compute the exact AR log-prob, form the
        PPO ratio against its detached value (on-policy; clipping only takes
        effect when the policy drifts across gradient-accumulation micro-steps),
        and immediately backpropagate that token's loss so the autograd graph
        is freed — peak memory is independent of gen_length.

        The global scale is ``gain / gen_length / valid_samples`` where
        ``valid_samples`` is the cross-process mean count of samples with
        non-zero advantage, matching the reference implementation.

        The real backward happens here; a zero dummy loss is returned for the
        outer ``accelerator.backward`` call to no-op on.
        """
        mode = "train" if model.training else "eval"
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"]
        advantages = inputs["advantages"]

        batch_size, gen_length = completion_ids.shape
        device = completion_ids.device
        eps = self.args.epsilon

        valid_count = (advantages != 0).sum()
        valid_samples = self.accelerator.gather(valid_count).float().mean().item()
        scale = self.args.gain / gen_length / (valid_samples + 1e-5)

        total_loss = torch.zeros((), device=device)
        total_clipfrac = torch.zeros((), device=device)

        for t in range(gen_length):
            token_logp = self._ar_token_logps(
                model, prompt_ids, prompt_mask, completion_ids, t
            )

            ratio = (token_logp - token_logp.detach()).exp()
            clipped_ratio = ratio.clamp(1 - eps, 1 + eps)
            loss_t = -torch.min(ratio * advantages, clipped_ratio * advantages)
            loss_t = loss_t * completion_mask[:, t]

            self.accelerator.backward(loss_t.mul(scale).sum())

            total_loss += loss_t.mul(scale).sum().detach()
            is_clipped = (ratio - 1.0).abs() > eps
            total_clipfrac += (
                (is_clipped.float() * completion_mask[:, t]).sum().detach()
            )

        num_mask_tokens = completion_mask.sum().clamp(min=1)
        self._metrics[mode]["loss"].append(
            self.accelerator.gather(total_loss).mean().item()
        )
        self._metrics[mode]["clip_ratio"].append(
            (self.accelerator.gather(total_clipfrac).sum() / num_mask_tokens).item()
        )

        return torch.zeros((), device=device, requires_grad=True)

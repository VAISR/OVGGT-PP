import logging
import os
import warnings

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F
from typing import Union, Tuple, Dict, Optional

XFORMERS_AVAILABLE = False



class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,  # use F.scaled_dot_product_attention or not
        rope=None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope
        self.num_anchor_tokens = 0

        # FCRA settings. They are plain attributes (not parameters), set by
        # OVGGTpp.__init__ on the global-attention modules, so the checkpoint
        # loads unchanged with strict=True.
        self.fcra_enable = False
        self.fcra_anchor_budget_tokens = 0   # per-layer anchor-zone budget (tokens)
        self.fcra_anchor_policy = 'cov'      # 'cov' (dynamic) | 'static'
        self.fcra_temporal_pin = None        # None -> max(1, A - 4)
        self.fcra_displaced = 'drop'         # 'drop' | 'demote'
        self.fcra_recent_full = False        # recent-anchor deferral
        self.fcra_mode = 'cov'               # 'cov' | 'random' (ablation)
        self.fcra_random_seed = 0
        self._fcra_reset()

    def _reset_cache_state(self):
        self.num_anchor_tokens = 0
        self._fcra_reset()

    def _fcra_reset(self):
        """Clear the per-sequence FCRA state."""
        self.fcra_frame_counter = 0
        self.fcra_bootstrapped = False
        self.fcra_anchor_ids = None   # anchor frame ids, ascending, frame 0 first
        self.fcra_sigs = {}           # frame id -> normalized mean-key signature (fp32)
        self.fcra_tpf = None
        self.fcra_prev_imp = None     # FFN importance of the previous frame [B, tpf]
        self._fcra_layer_budget = None

    def intra_frame_prune(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        importance: torch.Tensor,
        keep_count: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Prune current frame tokens based on repr_shift importance.

        This is Stage 1 of the two-stage eviction strategy:
        - Intra-frame pruning: prune current frame tokens BEFORE storing to KV cache
        - Only affects what gets stored, not what's used for current layer attention

        Args:
            k (torch.Tensor): Current frame K [B, H, N, D]
            v (torch.Tensor): Current frame V [B, H, N, D]
            importance (torch.Tensor): Importance scores [B, N] from repr_shift
                Higher = more important = KEEP
            keep_count (int): Number of tokens to keep

        Returns:
            (pruned_k, pruned_v, kept_indices)
            pruned_k: [B, H, keep_count, D]
            pruned_v: [B, H, keep_count, D]
            kept_indices: [B, keep_count] indices of kept tokens, or None if no pruning
        """
        B, H, N, D = k.shape

        if keep_count >= N:
            return k, v, None

        # Keep at least 1 token
        keep_count = max(keep_count, 1)

        # Keep top-k by importance (higher = more important)
        _, top_indices = torch.topk(importance, k=keep_count, dim=-1)
        top_indices = top_indices.sort(dim=-1).values  # Maintain temporal order

        # Gather pruned K, V
        expanded_indices = top_indices.unsqueeze(1).unsqueeze(-1).expand(B, H, keep_count, D)
        pruned_k = torch.gather(k, 2, expanded_indices)
        pruned_v = torch.gather(v, 2, expanded_indices)

        return pruned_k, pruned_v, top_indices

    def eviction(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        cache_budget: int,
        num_anchor_tokens: int,
        importance_scores: torch.Tensor = None,
        num_new_tokens: int = 0,
        importance_weight: float = 0.5,
        window_token_count: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, float, Optional[torch.Tensor]]:
        """
        Evicts tokens from the key-value cache using hybrid scoring strategy.

        Hybrid strategy:
        - Old tokens (from past frames): use baseline (cosine diversity) weighted by (1 - importance_weight)
        - New tokens (from current frame): use repr_shift importance weighted by importance_weight

        Args:
            k (torch.Tensor): The key tensor of shape [B, H, N, D].
            v (torch.Tensor): The value tensor of shape [B, H, N, D].
            cache_budget (int): The maximum number of tokens to retain.
            num_anchor_tokens (int): The number of initial tokens to preserve.
            importance_scores (torch.Tensor): Optional [B, N_new] tensor for new tokens.
                Higher = more important = KEEP.
            num_new_tokens (int): Number of new tokens in the current frame.
            importance_weight (float): Weight for current frame importance scores (default=0.5).
                New token scores = importance_weight * normalized_importance
                Old token scores = (1 - importance_weight) * normalized_diversity

        Returns:
            A tuple of (pruned_k, pruned_v, avg_scores, kept_indices).
            kept_indices: [B, cache_budget] global indices of kept tokens, or None if no eviction.
        """
        B, H, N, D = k.shape

        if N <= cache_budget:
            return k, v, None, None

        if cache_budget <= num_anchor_tokens:
            anchor_k = k[:, :, :num_anchor_tokens, :]
            anchor_v = v[:, :, :num_anchor_tokens, :]
            anchor_indices = torch.arange(num_anchor_tokens, device=k.device).unsqueeze(0).expand(B, -1)
            return anchor_k, anchor_v, None, anchor_indices

        window_token_count = 0 if window_token_count is None else int(window_token_count)
        window_token_count = max(window_token_count, 0)
        max_tail = max(N - num_anchor_tokens, 0)
        tail_count = min(window_token_count, max(cache_budget - num_anchor_tokens, 0), max_tail)
        tail_start = N - tail_count if tail_count > 0 else N

        anchor_k = k[:, :, :num_anchor_tokens, :]
        anchor_v = v[:, :, :num_anchor_tokens, :]
        tail_k = k[:, :, tail_start:, :] if tail_count > 0 else None
        tail_v = v[:, :, tail_start:, :] if tail_count > 0 else None
        candidate_k = k[:, :, num_anchor_tokens:tail_start, :]
        candidate_v = v[:, :, num_anchor_tokens:tail_start, :]

        num_candidates = candidate_k.shape[2]
        num_to_keep_from_candidates = min(max(cache_budget - num_anchor_tokens - tail_count, 0), num_candidates)
        num_new_candidates = max(num_new_tokens - tail_count, 0)
        num_old_candidates = max(num_candidates - num_new_candidates, 0)

        # Edge case: if we can keep all candidates
        if num_to_keep_from_candidates >= num_candidates:
            return k, v, None, None
        
        # Edge case: budget is too small (occupied by anchors), keep only anchors
        if num_to_keep_from_candidates <= 0:
            anchor_indices = torch.arange(num_anchor_tokens, device=k.device).unsqueeze(0).expand(B, -1)
            if tail_count > 0:
                tail_indices = torch.arange(tail_start, N, device=k.device).unsqueeze(0).expand(B, -1)
                kept_indices = torch.cat([anchor_indices, tail_indices], dim=-1)
                final_k = torch.cat([anchor_k, tail_k], dim=2)
                final_v = torch.cat([anchor_v, tail_v], dim=2)
                return final_k, final_v, None, kept_indices
            return anchor_k, anchor_v, None, anchor_indices

        # Compute baseline scores (cosine diversity) for ALL candidates
        candidate_k_norm = F.normalize(candidate_k, p=2, dim=-1)
        mean_vector = torch.mean(candidate_k_norm, dim=2, keepdim=True)
        baseline_scores = torch.sum(candidate_k_norm * mean_vector, dim=-1)  # [B, H, N_cand]
        # Convert to diversity: lower similarity = higher diversity = keep
        baseline_diversity = 1.0 - baseline_scores  # [B, H, N_cand]
        # Average across heads for unified scoring
        baseline_diversity_avg = baseline_diversity.mean(dim=1)  # [B, N_cand]

        # Check if we can use hybrid scoring
        if importance_scores is not None and num_new_candidates > 0:
            importance_scores = importance_scores[:, :num_new_candidates]
        use_hybrid = (
            importance_scores is not None
            and importance_scores.shape[1] == num_new_candidates
            and num_new_candidates > 0
            and num_old_candidates > 0
        )

        if use_hybrid:
            # Hybrid strategy: baseline for old, repr_shift for new
            old_scores = baseline_diversity_avg[:, :num_old_candidates]  # [B, N_old]
            new_importance = importance_scores  # [B, N_new_candidates]

            # Normalize both to [0, 1] range for fair comparison
            old_min, old_max = old_scores.min(dim=-1, keepdim=True)[0], old_scores.max(dim=-1, keepdim=True)[0]
            old_normalized = (old_scores - old_min) / (old_max - old_min + 1e-8)

            new_min, new_max = new_importance.min(dim=-1, keepdim=True)[0], new_importance.max(dim=-1, keepdim=True)[0]
            new_normalized = (new_importance - new_min) / (new_max - new_min + 1e-8)

            # Apply importance_weight: current frame weighted by importance_weight, past frames by (1 - importance_weight)
            weighted_old = (1.0 - importance_weight) * old_normalized
            weighted_new = importance_weight * new_normalized

            # Combine: [B, N_cand]
            combined_scores = torch.cat([weighted_old, weighted_new], dim=-1)
            avg_scores = combined_scores.mean().item()

            # Keep tokens with HIGHEST combined score
            _, top_indices = torch.topk(combined_scores, k=num_to_keep_from_candidates, dim=-1)
            top_indices_sorted = top_indices.sort(dim=-1).values  # Maintain temporal order

            # Expand for gather across heads: [B, H, num_to_keep, D]
            expanded_indices = top_indices_sorted.unsqueeze(1).unsqueeze(-1).expand(B, H, num_to_keep_from_candidates, D)

            # Build kept_indices
            anchor_indices = torch.arange(num_anchor_tokens, device=k.device).unsqueeze(0).expand(B, -1)
            kept_candidate_indices = top_indices_sorted + num_anchor_tokens
            if tail_count > 0:
                tail_indices = torch.arange(tail_start, N, device=k.device).unsqueeze(0).expand(B, -1)
                kept_indices = torch.cat([anchor_indices, kept_candidate_indices, tail_indices], dim=-1)
            else:
                kept_indices = torch.cat([anchor_indices, kept_candidate_indices], dim=-1)
        else:
            # Fallback: pure baseline (cosine diversity)
            avg_scores = baseline_scores.mean().item()

            # Keep tokens with LOWEST similarity (most diverse)
            _, top_indices = torch.topk(-baseline_scores, k=num_to_keep_from_candidates, dim=-1)
            top_indices_sorted = top_indices.sort(dim=-1).values

            expanded_indices = top_indices_sorted.unsqueeze(-1).expand(B, H, num_to_keep_from_candidates, D)

            # Build kept_indices (use first head's indices)
            anchor_indices = torch.arange(num_anchor_tokens, device=k.device).unsqueeze(0).expand(B, -1)
            kept_candidate_indices = top_indices_sorted[:, 0, :] + num_anchor_tokens
            if tail_count > 0:
                tail_indices = torch.arange(tail_start, N, device=k.device).unsqueeze(0).expand(B, -1)
                kept_indices = torch.cat([anchor_indices, kept_candidate_indices, tail_indices], dim=-1)
            else:
                kept_indices = torch.cat([anchor_indices, kept_candidate_indices], dim=-1)

        kept_candidate_k = torch.gather(candidate_k, 2, expanded_indices)
        kept_candidate_v = torch.gather(candidate_v, 2, expanded_indices)

        if tail_count > 0:
            final_k = torch.cat([anchor_k, kept_candidate_k, tail_k], dim=2)
            final_v = torch.cat([anchor_v, kept_candidate_v, tail_v], dim=2)
        else:
            final_k = torch.cat([anchor_k, kept_candidate_k], dim=2)
            final_v = torch.cat([anchor_v, kept_candidate_v], dim=2)

        return final_k, final_v, avg_scores, kept_indices

    # ------------------------------------------------------------------ FCRA
    def _fcra_record_signature(self, k_current):
        """Record the signature of the incoming frame.

        The signature is the L2-normalized mean (over heads and tokens) of the
        post-RoPE keys of the frame, in fp32. It is computed once on arrival and
        never recomputed from the cache.
        """
        n = k_current.shape[2]
        if self.fcra_tpf is None:
            self.fcra_tpf = n
        elif self.fcra_tpf != n:
            raise RuntimeError(
                f"[FCRA] tokens per frame changed within a sequence: {self.fcra_tpf} -> {n}")
        sig = F.normalize(k_current[0].float().mean(dim=(0, 1)), dim=-1, eps=1e-8)
        self.fcra_sigs[self.fcra_frame_counter] = sig
        self.fcra_frame_counter += 1

    @staticmethod
    def _fcra_dmin(dist, members):
        """Minimum pairwise distance within `members` (row indices of `dist`)."""
        best = float('inf')
        m = len(members)
        for a in range(m):
            ra = dist[members[a]]
            for b in range(a + 1, m):
                d = ra[members[b]]
                if d < best:
                    best = d
        return best

    def _fcra_maintain(self, k, v, num_new_tokens):
        """Maintain the frame-level anchor zone; runs right before eviction().

        The anchor zone holds up to A = fcra_anchor_budget_tokens // tpf
        complete frames at the front of the cache. Frame 0 is always kept.

        Returns (k, v, num_new_effective), where num_new_effective is the number
        of trailing tokens that eviction() treats as new.
        """
        tpf = num_new_tokens
        t = self.fcra_frame_counter - 1  # current frame id
        A = max(self.fcra_anchor_budget_tokens // tpf, 1)
        if self.fcra_anchor_policy == 'cov':
            # The anchor zone and the complete recent tail must both fit in the
            # layer budget.
            lb = self._fcra_layer_budget
            tail = 1 if self.fcra_recent_full else 0
            if lb:
                A = max(min(A, lb // tpf - tail), 1)
        if not self.fcra_bootstrapped:
            N = k.shape[2]
            if N != (t + 1) * tpf or len(self.fcra_sigs) != t + 1:
                warnings.warn(f"[FCRA] unexpected cache layout at bootstrap (N={N}, t={t}, "
                              f"tpf={tpf}, sigs={len(self.fcra_sigs)}); skipping anchor selection")
                return k, v, num_new_tokens
            return self._fcra_bootstrap(k, v, tpf, t, A)
        if self.fcra_recent_full:
            return self._fcra_steady_deferred(k, v, tpf, t)
        return self._fcra_steady(k, v, tpf, t)

    def _fcra_bootstrap(self, k, v, tpf, t, A):
        """Select the initial anchor set at the first eviction event.

        No eviction has happened yet, so every frame 0..t is still complete and
        the whole prefix is available for greedy farthest-first selection.
        """
        num_frames = t + 1
        forced = [0]
        recent_full = self.fcra_recent_full
        n_select = max(A - len(forced), 0)
        # With deferral, frame t stays in the complete tail and is not a candidate.
        pool_hi = max(num_frames - 1, 1) if recent_full else num_frames
        pool = [f for f in range(pool_hi) if f not in forced]

        if self.fcra_mode == 'random':
            g = torch.Generator().manual_seed(self.fcra_random_seed * 1000003 + t)
            perm = torch.randperm(len(pool), generator=g).tolist()
            selected = sorted(pool[j] for j in perm[:n_select])
        else:
            sigs = torch.stack([self.fcra_sigs[f] for f in range(num_frames)])
            dist = (1.0 - sigs @ sigs.T).cpu().tolist()
            selected = []
            while len(selected) < n_select and pool:
                seeds = forced + selected
                best, best_d = None, float('-inf')
                for c in pool:  # ascending scan: ties keep the lowest frame id
                    dmin = min(dist[c][r] for r in seeds)
                    if dmin > best_d:
                        best_d, best = dmin, c
                selected.append(best)
                pool.remove(best)

        keep = sorted(set(forced + selected))
        rest = [f for f in range(num_frames) if f not in keep]
        order = keep + rest  # frame t (if not selected) stays last
        device = k.device
        idx = torch.cat([torch.arange(f * tpf, (f + 1) * tpf, device=device) for f in order])
        k = k.index_select(2, idx)
        v = v.index_select(2, idx)

        self.fcra_anchor_ids = keep
        self.num_anchor_tokens = len(keep) * tpf
        self.fcra_bootstrapped = True
        if recent_full:
            # Keep signatures of the anchors and of the tail frame (next candidate).
            tail_frames = [t] if t not in keep else []
            self.fcra_sigs = {f: self.fcra_sigs[f] for f in keep + tail_frames}
            # Frame t-1 is scored by SSTC right away unless it became an anchor.
            retiree = t - 1
            hybrid = tpf if (retiree >= 0 and retiree not in keep) else 0
            return k, v, tpf + hybrid
        self.fcra_sigs = {f: self.fcra_sigs[f] for f in keep}
        return k, v, (0 if t in keep else tpf)

    def _fcra_steady_deferred(self, k, v, tpf, t):
        """Steady-state update with recent-anchor deferral.

        The current frame t stays complete in the tail. The anchor candidate is
        frame t-1, which is leaving the tail. Frame 0 is never displaced.

        Cache layout on entry: [anchors | scatter pool | frame t-1 | frame t].
        Returns (k, v, num_new): the tail (tpf) plus the block of frame t-1
        (tpf) when it is not promoted, so that SSTC scores it with its own FFN
        importance.
        """
        ids = self.fcra_anchor_ids
        nA = len(ids)
        N = k.shape[2]
        prev = t - 1
        sig_prev = self.fcra_sigs.get(prev)
        if sig_prev is None or N < nA * tpf + 2 * tpf:
            warnings.warn(f"[FCRA] unexpected cache layout (N={N}, nA={nA}, prev={prev}); skipping update")
            return k, v, tpf
        if nA < 2:
            # Only frame 0 is an anchor: nothing can be displaced.
            del self.fcra_sigs[prev]
            return k, v, 2 * tpf

        mat = torch.stack([self.fcra_sigs[i] for i in ids] + [sig_prev])  # [nA+1, D]
        dist = (1.0 - mat @ mat.T).cpu().tolist()
        cur = list(range(nA))
        c_row = nA

        if self.fcra_anchor_policy == 'cov' and self.fcra_mode != 'random':
            # Dynamic anchor allocation: re-run greedy farthest-first over the
            # current anchors and the candidate. The first `pin` anchors
            # (earliest frames) are fixed seeds; whichever frame the greedy
            # leaves out is removed from the anchor zone.
            pin = self.fcra_temporal_pin
            if pin is None:
                pin = nA - 4
            pin = max(1, min(int(pin), nA - 1))
            seeds = list(range(pin))
            pool = list(range(pin, nA)) + [c_row]
            while len(seeds) < nA and pool:
                best_c, best_dm = None, float('-inf')
                for c2 in pool:  # ascending scan: ties keep the older row
                    dm = min(dist[c2][r] for r in seeds)
                    if dm > best_dm:
                        best_dm, best_c = dm, c2
                seeds.append(best_c)
                pool.remove(best_c)
            dropped = pool[0] if pool else c_row
            if dropped == c_row:
                # Candidate not selected: it is handled by SSTC.
                del self.fcra_sigs[prev]
                return k, v, 2 * tpf
            best_p = dropped
            commit = True
        else:
            best_p, best_d = None, float('-inf')
            for p in range(1, nA):  # row 0 (frame 0) is never displaced
                members = [q for q in cur if q != p] + [c_row]
                d = self._fcra_dmin(dist, members)
                if d > best_d:
                    best_d, best_p = d, p

            if self.fcra_mode == 'random':
                g = torch.Generator().manual_seed(self.fcra_random_seed * 1000003 + t)
                best_p = 1 + int(torch.randint(nA - 1, (1,), generator=g).item())
                commit = True
            else:
                # Static policy: swap only on a strict dispersion improvement.
                commit = best_d > self._fcra_dmin(dist, cur)

        if not commit:
            del self.fcra_sigs[prev]
            return k, v, 2 * tpf

        out_id = ids[best_p]
        device = k.device
        keep_rows = [q for q in range(nA) if q != best_p]
        anchor_idx = [torch.arange(q * tpf, (q + 1) * tpf, device=device) for q in keep_rows]
        prev_span = torch.arange(N - 2 * tpf, N - tpf, device=device)
        tail_span = torch.arange(N - tpf, N, device=device)
        out_span = torch.arange(best_p * tpf, (best_p + 1) * tpf, device=device)
        cand_span = torch.arange(nA * tpf, N - 2 * tpf, device=device)
        if self.fcra_displaced == 'demote':
            idx = torch.cat(anchor_idx + [prev_span, out_span, cand_span, tail_span])
        else:  # 'drop'
            idx = torch.cat(anchor_idx + [prev_span, cand_span, tail_span])
        k = k.index_select(2, idx)
        v = v.index_select(2, idx)

        self.fcra_anchor_ids = [i for i in ids if i != out_id] + [prev]  # stays ascending
        del self.fcra_sigs[out_id]
        return k, v, tpf

    def _fcra_steady(self, k, v, tpf, t):
        """Steady-state update without deferral.

        The candidate is the current frame t. It replaces an anchor only if
        the swap strictly increases the minimum pairwise distance of the anchor
        set (or at random in the random-anchor ablation).
        """
        ids = self.fcra_anchor_ids
        nA = len(ids)
        N = k.shape[2]
        sig_t = self.fcra_sigs.get(t)
        if sig_t is None or N < nA * tpf + tpf:
            warnings.warn(f"[FCRA] unexpected cache layout (N={N}, nA={nA}); skipping update")
            return k, v, tpf
        if nA < 2:
            del self.fcra_sigs[t]
            return k, v, tpf

        mat = torch.stack([self.fcra_sigs[i] for i in ids] + [sig_t])  # [nA+1, D]
        dist = (1.0 - mat @ mat.T).cpu().tolist()
        cur = list(range(nA))
        t_row = nA

        best_p, best_d = None, float('-inf')
        for p in range(1, nA):  # row 0 (frame 0) is never displaced
            members = [q for q in cur if q != p] + [t_row]
            d = self._fcra_dmin(dist, members)
            if d > best_d:
                best_d, best_p = d, p

        if self.fcra_mode == 'random':
            g = torch.Generator().manual_seed(self.fcra_random_seed * 1000003 + t)
            best_p = 1 + int(torch.randint(nA - 1, (1,), generator=g).item())
            commit = True
        else:
            commit = best_d > self._fcra_dmin(dist, cur)

        if not commit:
            del self.fcra_sigs[t]
            return k, v, tpf

        out_id = ids[best_p]
        device = k.device
        keep_rows = [q for q in range(nA) if q != best_p]
        anchor_idx = [torch.arange(q * tpf, (q + 1) * tpf, device=device) for q in keep_rows]
        t_span = torch.arange(N - tpf, N, device=device)
        out_span = torch.arange(best_p * tpf, (best_p + 1) * tpf, device=device)
        cand_span = torch.arange(nA * tpf, N - tpf, device=device)
        if self.fcra_displaced == 'demote':
            idx = torch.cat(anchor_idx + [t_span, out_span, cand_span])
        else:  # 'drop'
            idx = torch.cat(anchor_idx + [t_span, cand_span])
        k = k.index_select(2, idx)
        v = v.index_select(2, idx)

        self.fcra_anchor_ids = [i for i in ids if i != out_id] + [t]  # stays ascending
        del self.fcra_sigs[out_id]
        return k, v, 0

    def forward(self,
        x: torch.Tensor,
        pos=None,
        attn_mask=None,
        past_key_values=None,
        use_cache=False,
        cache_budget=2000,
        importance_scores=None,
        intra_frame_keep_ratio=1.0,
        defer_eviction=False,
        anchor_token_count: int = None,
        importance_weight: float = 0.5,
        window_token_count: int = 0,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple]]:
        """
        Forward pass with optional two-stage eviction support.

        Args:
            intra_frame_keep_ratio: Ratio of current frame tokens to keep (1.0 = keep all)
            defer_eviction: If True, skip inter-frame eviction here (handled by Block)

        When defer_eviction=True, returns additional info for Block to handle eviction:
            (output, (k_full, v_full, k_current, v_current, past_kv_or_none), scores)
        """
        B, N, C = x.shape
        num_new_tokens = N  # Number of new tokens from current frame
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        scores = None
        q, k = self.q_norm(q), self.k_norm(k)

        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        if use_cache and self.num_anchor_tokens == 0:
            self.num_anchor_tokens = k.shape[2]

        k_current, v_current = k.clone(), v.clone()
        past_kv_for_block = None

        if use_cache and self.fcra_enable and B == 1:
            self._fcra_record_signature(k_current)

        if use_cache:
            if past_key_values is not None:
                past_k, past_v = past_key_values
                past_kv_for_block = (past_k, past_v)
                k = torch.cat([past_k, k], dim=2)
                v = torch.cat([past_v, v], dim=2)

            kept_indices = None
            if not defer_eviction:
                if cache_budget is not None and k.shape[2] > cache_budget:
                    num_new_effective = num_new_tokens
                    deferred = self.fcra_enable and B == 1 and self.fcra_recent_full
                    if self.fcra_enable and B == 1:
                        # FCRA: update the anchor zone first. This may reorder
                        # k/v and updates self.num_anchor_tokens.
                        self._fcra_layer_budget = cache_budget
                        k, v, num_new_effective = self._fcra_maintain(k, v, num_new_tokens)
                    effective_anchor_count = anchor_token_count if anchor_token_count is not None else self.num_anchor_tokens
                    if deferred:
                        # The newest frame stays complete in the tail window. The
                        # block of the previous frame, if not promoted, is scored
                        # with its own FFN importance.
                        has_prev_block = num_new_effective > num_new_tokens
                        imp = self.fcra_prev_imp if has_prev_block else None
                        k, v, scores, kept_indices = self.eviction(
                            k, v, cache_budget, effective_anchor_count,
                            importance_scores=imp,
                            num_new_tokens=num_new_effective,
                            importance_weight=importance_weight,
                            window_token_count=num_new_tokens,
                        )
                    else:
                        k, v, scores, kept_indices = self.eviction(
                            k, v, cache_budget, effective_anchor_count,
                            importance_scores=importance_scores,
                            num_new_tokens=num_new_effective,
                            importance_weight=importance_weight,
                            window_token_count=window_token_count,
                        )
                new_kv = (k, v, kept_indices)
            else:
                # Two-stage path: return info for Block to handle eviction
                # Block will apply: 1) intra-frame pruning, 2) inter-frame eviction
                new_kv = (k, v, k_current, v_current, past_kv_for_block)

        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )

        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            # Mask
            if attn_mask is not None:
                assert attn_mask.shape[-2:] == (N, N), f"Expected mask shape [..., {N}, {N}], got {attn_mask.shape}"
                attn = attn + attn_mask

            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)

            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        if use_cache:
                return x, new_kv, scores
        return x


class MemEffAttention(Attention):
    def forward(self, x: Tensor, attn_bias=None, pos=None) -> Tensor:
        assert pos is None
        if not XFORMERS_AVAILABLE:
            if attn_bias is not None:
                raise AssertionError("xFormers is required for using nested tensors")
            return super().forward(x)

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)

        q, k, v = unbind(qkv, 2)

        x = memory_efficient_attention(q, k, v, attn_bias=attn_bias)
        x = x.reshape([B, N, C])

        x = self.proj(x)
        x = self.proj_drop(x)

        return x
"""
ShredLong: SHRED for long document unlearning with sliding windows.

Design
------
Each document is tokenized without truncation and split into non-overlapping
chunks of size L_chunk. Standard full causal attention is used — no masking.

Within each chunk:
  - ALL positions contribute to the KL loss (demoted as unlearn, unmodified as retain).
  - The first L_skip positions are excluded from P% demotion selection only
    (they have limited causal context so their probabilities are less reliable).
  - Positions L_skip: are candidates for bottom-P% demotion.

Parameters
----------
  chunk_size  (L_chunk) : window size in tokens, also the stride (e.g. 2048, 512, 128)
  skip_tokens (L_skip)  : positions excluded from demotion selection (e.g. 0, 8, 32)

Used for the MUSE results: News with chunk_size=2048, skip_tokens=0; Books with chunk_size=512,
skip_tokens=8 (see scripts/muse/run_muse.sh). The KL is the top-k form (gold token kept in the teacher's
top-k at -inf, student renormalised over the same k), so `objective` must stay "topk".
Chunks are cut from the dataset's tokenised documents; a remainder shorter than chunk_size is kept as its
own chunk when it is longer than skip_tokens.
"""

import logging
import torch
from trainer.unlearn.shred_ff import ShredFF

logger = logging.getLogger(__name__)


# ─── Chunked dataset ──────────────────────────────────────────────────────────

class ChunkedForgetDataset(torch.utils.data.Dataset):
    """
    Splits documents into non-overlapping L_chunk-token windows.

    Labels are set to the real token ids for all positions (loss on full window).
    Short remainder at end of doc is included as a padded partial window
    (padding excluded via attention_mask=0).

    Re-tokenizes from raw text without truncation if a tokenizer is provided.
    """

    def __init__(self, base_dataset, chunk_size: int = 2048, skip_tokens: int = 8,
                 tokenizer=None):
        self.chunk_size  = chunk_size
        self.skip_tokens = skip_tokens
        self.samples: list[dict] = []
        self._build(base_dataset, tokenizer)

    def _build(self, base_dataset, tokenizer):
        L = self.chunk_size
        n_docs = len(base_dataset)

        total_tokens = 0
        for orig_idx in range(n_docs):
            item = base_dataset[orig_idx]
            forget_item = item["forget"] if "forget" in item else item
            retain_item = item.get("retain") if isinstance(item, dict) else None

            if tokenizer is not None and "text" in forget_item:
                ids = tokenizer(forget_item["text"], truncation=False,
                                add_special_tokens=False)["input_ids"]
            else:
                ids = forget_item["input_ids"]
                if isinstance(ids, torch.Tensor):
                    ids = ids.tolist()

            total_tokens += len(ids)

            # Full L-token chunks
            for start in range(0, len(ids) - L + 1, L):
                chunk = ids[start : start + L]
                self.samples.append({
                    "input_ids":      torch.tensor(chunk, dtype=torch.long),
                    "labels":         torch.tensor(chunk, dtype=torch.long),
                    "attention_mask": torch.ones(L, dtype=torch.long),
                    "_retain": retain_item,
                })

            # Remainder shorter than L — include at natural length, no padding
            remainder = ids[(len(ids) // L) * L:]
            if len(remainder) > self.skip_tokens:
                chunk = torch.tensor(remainder, dtype=torch.long)
                self.samples.append({
                    "input_ids":      chunk,
                    "labels":         chunk.clone(),
                    "attention_mask": torch.ones(len(remainder), dtype=torch.long),
                    "_retain": retain_item,
                })

        logger.warning(
            f"[ShredLong] Built {len(self.samples)} chunks from {n_docs} docs "
            f"({total_tokens} total tokens, chunk_size={L}, skip_tokens={self.skip_tokens})"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        out = {
            "forget": {
                "input_ids":      s["input_ids"],
                "labels":         s["labels"],
                "attention_mask": s["attention_mask"],
            }
        }
        if s["_retain"] is not None:
            out["retain"] = s["_retain"]
        return out


# ─── Trainer ──────────────────────────────────────────────────────────────────

class ShredLong(ShredFF):
    """
    ShredLong: sliding-window document unlearning.

    Full causal attention. All positions contribute to KL loss.
    Only positions >= skip_tokens are candidates for bottom-P% demotion.
    """

    def __init__(self, chunk_size: int = 2048, skip_tokens: int = 8,
                 use_mean_threshold: bool = False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.objective != "topk":
            raise ValueError("ShredLong implements only objective='topk'")
        self.chunk_size  = chunk_size
        self.skip_tokens = skip_tokens
        self.use_mean_threshold = use_mean_threshold

    # ── Precomputation ────────────────────────────────────────────────────────

    @torch.no_grad()
    def _precompute_one(self, model, input_ids, labels, demote_pct, device):
        """
        Standard causal forward. All positions get KL targets.
        Only positions >= skip_tokens are candidates for P% demotion.
        """
        S = self.skip_tokens
        attn_mask = (input_ids != 0).long()   # mask padding
        outputs   = model(input_ids=input_ids, attention_mask=attn_mask)
        logits    = outputs.logits[0]          # (seq_len, vocab)
        probs     = torch.softmax(logits, dim=-1)
        seq_len   = input_ids.shape[1]

        # Collect demotion candidates: positions >= S with a real label
        unlearn_probs   = []
        valid_positions = []
        unlearn_tokens  = torch.full((seq_len,), -100, dtype=torch.long)
        for t in range(seq_len - 1):
            ut = labels[0, t + 1].item()
            if ut >= 0:
                unlearn_tokens[t] = ut
                if t >= S:   # only positions after skip are demotion candidates
                    unlearn_probs.append(probs[t, ut].item())
                    valid_positions.append(t)

        # topk_logits: original for all positions; demoted subset gets -inf on forget token
        demote_mask = torch.zeros(seq_len, dtype=torch.bool)
        topk_logits, topk_ids = torch.topk(logits, self.top_k, dim=-1)

        if valid_positions:
            if self.use_mean_threshold:
                mean_prob = sum(unlearn_probs) / len(unlearn_probs)
                demote_indices = [i for i, p in enumerate(unlearn_probs) if p < mean_prob]
            elif demote_pct > 0:
                n_demote = max(1, int(len(valid_positions) * demote_pct / 100))
                sorted_idx = sorted(range(len(unlearn_probs)),
                                    key=lambda i: unlearn_probs[i])
                demote_indices = sorted_idx[:n_demote]
            else:
                demote_indices = []

            for i in demote_indices:
                t  = valid_positions[i]
                ut = labels[0, t + 1].item()
                pos_in_topk = (topk_ids[t] == ut).nonzero(as_tuple=True)[0]
                if len(pos_in_topk) > 0:
                    topk_logits[t, pos_in_topk[0]] = float("-inf")
                demote_mask[t] = True

        target_log_probs = torch.log_softmax(topk_logits, dim=-1)
        return (target_log_probs.cpu(), topk_ids.cpu(),
                demote_mask.cpu(), unlearn_tokens.cpu())

    # ── Dataset replacement ───────────────────────────────────────────────────

    def _replace_with_chunked_dataset(self):
        tokenizer = getattr(self, "processing_class", None) or getattr(self, "tokenizer", None)
        chunked = ChunkedForgetDataset(
            self.train_dataset, self.chunk_size, self.skip_tokens, tokenizer=tokenizer
        )
        self.train_dataset = chunked

    # ── Training entry point ──────────────────────────────────────────────────

    def train(self, *args, **kwargs):
        if not self._precomputed:
            self._replace_with_chunked_dataset()
        return super().train(*args, **kwargs)

    # ── Loss ─────────────────────────────────────────────────────────────────

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Full causal forward. KL loss on all non-padding positions.
        Demoted positions: unlearn signal. Non-demoted: retain signal (original softmax).
        """
        forget_inputs  = inputs["forget"]
        input_ids      = forget_inputs["input_ids"]
        attention_mask = forget_inputs["attention_mask"]
        indices        = forget_inputs["_idx"]
        device         = input_ids.device
        batch_size, seq_len = input_ids.shape

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits  = outputs.logits

        losses             = []
        batch_kl_demoted   = []
        batch_kl_unmod     = []
        batch_prob_demoted = []

        for b in range(batch_size):
            idx = indices[b].item()
            target_lp, target_ids = self._targets[idx]
            target_lp  = target_lp.to(device)
            target_ids = target_ids.to(device)
            dmask      = self._demote_mask[idx].to(device)
            utokens    = self._unlearn_tokens[idx].to(device)

            t_len = min(target_lp.shape[0], logits.shape[1])

            model_topk = torch.gather(logits[b, :t_len], 1, target_ids[:t_len])
            model_lp   = torch.log_softmax(model_topk, dim=-1)
            target_p   = torch.exp(target_lp[:t_len])
            kl_tok     = torch.nan_to_num(
                target_p * (target_lp[:t_len] - model_lp), nan=0.0
            ).sum(dim=-1)

            # Loss on all non-padding positions
            kl_valid = kl_tok[:-1]
            n = kl_valid.shape[0]
            w = attention_mask[b, 1:t_len][:n].float()
            sample_loss = (kl_valid * w).sum() / (w.sum().clamp(min=1e-10))
            losses.append(sample_loss)

            with torch.no_grad():
                dm   = dmask[:t_len - 1][:n]
                ut_n = utokens[:t_len - 1][:n]
                vm   = (w > 0)
                demoted_here = dm & vm
                unmod_here   = (~dm) & vm & (ut_n >= 0)
                if demoted_here.any():
                    batch_kl_demoted.append(kl_valid[demoted_here].mean().item())
                if unmod_here.any():
                    batch_kl_unmod.append(kl_valid[unmod_here].mean().item())
                model_probs = torch.softmax(logits[b, :t_len], dim=-1)
                for tp in demoted_here.nonzero(as_tuple=True)[0]:
                    ut = ut_n[tp].item()
                    if ut >= 0:
                        batch_prob_demoted.append(model_probs[tp, ut].item())

        loss = torch.stack(losses).mean()

        # Optional retain loss
        retain_loss = None
        if self.alpha > 0 and "retain" in inputs and self._retain_targets:
            retain_inputs    = inputs["retain"]
            r_input_ids      = retain_inputs["input_ids"]
            r_attn           = retain_inputs["attention_mask"]
            r_retain_indices = retain_inputs["_retain_idx"]
            r_outputs = model(input_ids=r_input_ids, attention_mask=r_attn)
            r_logits  = r_outputs.logits
            retain_losses = []
            for rb in range(r_input_ids.shape[0]):
                ridx = r_retain_indices[rb].item()
                if ridx not in self._retain_targets:
                    continue
                r_tlp, r_tids = self._retain_targets[ridx]
                r_tlp  = r_tlp.to(device)
                r_tids = r_tids.to(device)
                r_sample_loss, _, _ = self._compute_topk_kl(
                    r_logits[rb], ridx, r_tlp, r_tids, r_attn[rb]
                )
                retain_losses.append(r_sample_loss)
            if retain_losses:
                retain_loss = torch.stack(retain_losses).mean()
                loss = loss + self.alpha * retain_loss

        self._step_count += 1
        if batch_kl_demoted:
            self._kl_demoted_sum += sum(batch_kl_demoted) / len(batch_kl_demoted)
            self._n_demoted += 1
        if batch_kl_unmod:
            self._kl_unmod_sum += sum(batch_kl_unmod) / len(batch_kl_unmod)
            self._n_unmod += 1
        if self._step_count % 10 == 0:
            avg_kl_d   = self._kl_demoted_sum / max(1, self._n_demoted)
            avg_kl_u   = self._kl_unmod_sum   / max(1, self._n_unmod)
            avg_prob_d = sum(batch_prob_demoted) / max(1, len(batch_prob_demoted))
            ret_str    = (f" retain_kl={retain_loss.item():.4f}"
                          if retain_loss is not None else "")
            logger.warning(
                f"[Step {self._step_count}] loss={loss.item():.4f}{ret_str} | "
                f"KL_demoted={avg_kl_d:.4f} KL_unmod={avg_kl_u:.4f} "
                f"ratio={avg_kl_d / max(1e-10, avg_kl_u):.1f}x | "
                f"prob_at_demoted={avg_prob_d:.4f}"
            )
            self._kl_demoted_sum = 0.0
            self._kl_unmod_sum   = 0.0
            self._n_demoted = 0
            self._n_unmod   = 0

        return (loss, outputs) if return_outputs else loss

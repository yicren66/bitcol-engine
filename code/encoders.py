"""Real pretrained multi-vector (ColBERTv2, ColSmol/ColPali) and single-vector (BGE) GPU encoders.

Implements exact ColBERTv2 (Stanford colbert-ir/colbertv2.0) query/document conventions:
  - Query: [CLS] [unused0] <query> [MASK]... padded to query_maxlen=32, 128-dim L2-normalized.
  - Doc:   [CLS] [unused1] <doc> [SEP], punctuation & PAD masked out, 128-dim L2-normalized.
"""
from __future__ import annotations

import os
import string
import time
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors
from transformers import AutoModel, AutoTokenizer, BertConfig, BertModel

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class ColBERTv2Model(nn.Module):
    """Exact ColBERTv2 architecture: BertModel + 768->128 biasless linear projection."""

    def __init__(self, repo_id: str = "colbert-ir/colbertv2.0"):
        super().__init__()
        cfg_path = hf_hub_download(repo_id, "config.json")
        st_path = hf_hub_download(repo_id, "model.safetensors")
        config = BertConfig.from_json_file(cfg_path)
        self.bert = BertModel(config)
        self.linear = nn.Linear(config.hidden_size, 128, bias=False)

        state = load_safetensors(st_path)
        missing, unexpected = self.load_state_dict(state, strict=False)
        # Allow only benign position_ids mismatch across transformers versions
        bad_missing = [k for k in missing if "position_ids" not in k]
        bad_unexp = [k for k in unexpected if "position_ids" not in k]
        if bad_missing or bad_unexp:
            raise RuntimeError(f"ColBERTv2 weight mismatch! missing={bad_missing}, unexpected={bad_unexp}")

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        proj = self.linear(out)
        return F.normalize(proj, p=2, dim=-1)


class ColBERTv2Encoder:
    """Fast GPU FP16 ColBERTv2 multi-vector encoder."""

    def __init__(
        self,
        repo_id: str = "colbert-ir/colbertv2.0",
        device: Optional[str] = None,
        query_maxlen: int = 32,
        doc_maxlen: int = 180,
    ):
        self.repo_id = repo_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.query_maxlen = query_maxlen
        self.doc_maxlen = doc_maxlen

        self.tokenizer = AutoTokenizer.from_pretrained(repo_id)
        self.model = ColBERTv2Model(repo_id).to(self.device).eval()

        # ColBERTv2 special markers: [unused0] = Q marker, [unused1] = D marker
        self.q_marker_id = self.tokenizer.convert_tokens_to_ids("[unused0]")
        self.d_marker_id = self.tokenizer.convert_tokens_to_ids("[unused1]")
        self.cls_id = self.tokenizer.cls_token_id
        self.sep_id = self.tokenizer.sep_token_id
        self.mask_id = self.tokenizer.mask_token_id
        self.pad_id = self.tokenizer.pad_token_id

        # Punctuation skip-list matching official ColBERTv2
        skip_ids = {self.pad_id}
        for sym in string.punctuation:
            tid = self.tokenizer.convert_tokens_to_ids(sym)
            if tid is not None and tid != self.tokenizer.unk_token_id:
                skip_ids.add(tid)
        self.skip_ids = skip_ids
        self.skip_lut = torch.zeros(self.tokenizer.vocab_size, dtype=torch.bool)
        for tid in skip_ids:
            if 0 <= tid < self.tokenizer.vocab_size:
                self.skip_lut[tid] = True

    @torch.inference_mode()
    def encode_queries(self, queries: List[str], batch_size: int = 128) -> np.ndarray:
        """Return float32 array of shape [num_queries, query_maxlen, 128]."""
        all_embs = np.empty((len(queries), self.query_maxlen, 128), dtype=np.float32)
        for start in range(0, len(queries), batch_size):
            batch = queries[start : start + batch_size]
            enc = self.tokenizer(
                batch,
                add_special_tokens=False,
                truncation=True,
                max_length=self.query_maxlen - 3,
            )["input_ids"]
            ids = torch.full((len(batch), self.query_maxlen), self.mask_id, dtype=torch.long)
            mask = torch.ones((len(batch), self.query_maxlen), dtype=torch.long)
            for i, toks in enumerate(enc):
                seq = [self.cls_id, self.q_marker_id] + toks + [self.sep_id]
                ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            ids = ids.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                emb = self.model(ids, mask)
            all_embs[start : start + len(batch)] = emb.float().cpu().numpy()
        return all_embs

    @torch.inference_mode()
    def encode_documents(
        self,
        docs: List[str],
        batch_size: int = 128,
        dtype: np.dtype = np.float16,
        show_progress: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Encode documents into flat packed embeddings + doc_lengths.

        Returns:
            flat_embs: [total_tokens, 128] array of dtype (float16 or float32)
            doc_lengths: [num_docs] int32 array of token counts per document (original order)
        """
        n = len(docs)
        if n == 0:
            return np.empty((0, 128), dtype=dtype), np.empty((0,), dtype=np.int32)

        # Tokenize and sort by length for minimal padding waste on GPU
        tok_lists = self.tokenizer(
            docs,
            add_special_tokens=False,
            truncation=True,
            max_length=self.doc_maxlen - 3,
        )["input_ids"]

        order = np.argsort([len(t) for t in tok_lists])
        results: List[Optional[np.ndarray]] = [None] * n
        skip_lut_dev = self.skip_lut.to(self.device)

        t0 = time.perf_counter()
        for start in range(0, n, batch_size):
            b_idx = order[start : start + batch_size]
            b_toks = [tok_lists[i] for i in b_idx]
            max_len = max(len(t) for t in b_toks) + 3
            ids = torch.full((len(b_idx), max_len), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(b_idx), max_len), dtype=torch.long)
            for row, toks in enumerate(b_toks):
                seq = [self.cls_id, self.d_marker_id] + toks + [self.sep_id]
                L = len(seq)
                ids[row, :L] = torch.tensor(seq, dtype=torch.long)
                mask[row, :L] = 1
            ids_dev = ids.to(self.device, non_blocking=True)
            mask_dev = mask.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                emb = self.model(ids_dev, mask_dev)
            keep_mask = (mask_dev == 1) & (~skip_lut_dev[ids_dev])
            emb_cpu = emb.to(torch.float16 if dtype == np.float16 else torch.float32).cpu().numpy()
            keep_cpu = keep_mask.cpu().numpy()
            for row, orig_i in enumerate(b_idx):
                kept = emb_cpu[row][keep_cpu[row]]
                if kept.shape[0] == 0:
                    kept = emb_cpu[row, :1]
                results[orig_i] = kept

            if show_progress and ((start // batch_size) % 100 == 0 or start + batch_size >= n):
                done = min(start + batch_size, n)
                dt = time.perf_counter() - t0
                print(f"  [ColBERTv2] encoded {done}/{n} docs ({done / max(dt, 1e-6):.0f} docs/s)", flush=True)

        doc_lengths = np.array([r.shape[0] for r in results], dtype=np.int32)
        flat_embs = np.concatenate(results, axis=0)
        return flat_embs, doc_lengths


class BGEDenseEncoder:
    """Single-vector dense baseline encoder (BAAI/bge-base-en-v1.5, 768-dim)."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, repo_id: str = "BAAI/bge-base-en-v1.5", device: Optional[str] = None, max_length: int = 256):
        self.repo_id = repo_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id)
        self.model = AutoModel.from_pretrained(repo_id).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, texts: List[str], is_query: bool = False, batch_size: int = 128, show_progress: bool = False) -> np.ndarray:
        if is_query:
            texts = [self.QUERY_PREFIX + t for t in texts]
        n = len(texts)
        order = np.argsort([len(t) for t in texts])
        out = np.empty((n, self.model.config.hidden_size), dtype=np.float32)
        t0 = time.perf_counter()
        for start in range(0, n, batch_size):
            b_idx = order[start : start + batch_size]
            batch = [texts[i] for i in b_idx]
            enc = self.tokenizer(
                batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            ).to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                hidden = self.model(**enc).last_hidden_state[:, 0]
                emb = F.normalize(hidden, p=2, dim=-1)
            out[b_idx] = emb.float().cpu().numpy()
            if show_progress and ((start // batch_size) % 200 == 0 or start + batch_size >= n):
                done = min(start + batch_size, n)
                dt = time.perf_counter() - t0
                print(f"  [BGE] encoded {done}/{n} ({done / max(dt, 1e-6):.0f}/s)", flush=True)
        return out


class ColSmolVisualEncoder:
    """Real ColPali-family multimodal visual PDF retriever (vidore/colSmol-256M, 128-dim patches)."""

    def __init__(self, repo_id: str = "vidore/colSmol-256M", device: Optional[str] = None):
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.repo_id = repo_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        self.processor = AutoProcessor.from_pretrained(repo_id)
        base_id = "vidore/ColSmolVLM-Instruct-256M-base"
        base_model = AutoModelForImageTextToText.from_pretrained(
            base_id, torch_dtype=self.dtype
        )
        # Load LoRA adapter (matches vidore/colSmol-256M)
        self.vlm = PeftModel.from_pretrained(base_model, repo_id).merge_and_unload().to(self.device).eval()

        # Load 1_Dense projection (576 -> 128)
        dense_path = hf_hub_download(repo_id, "1_Dense/model.safetensors")
        dense_state = load_safetensors(dense_path)
        w = dense_state["linear.weight"]
        b = dense_state.get("linear.bias", None)
        self.proj = nn.Linear(w.shape[1], w.shape[0], bias=(b is not None))
        with torch.no_grad():
            self.proj.weight.copy_(w)
            if b is not None:
                self.proj.bias.copy_(b)
        self.proj = self.proj.to(self.device, dtype=self.dtype).eval()

    @torch.inference_mode()
    def encode_single_image(self, im, max_side: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
        """Encode one PIL PDF page image with minimal RAM/VRAM footprint."""
        if not hasattr(self, "_image_token_id"):
            self._image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<image>")
            self._prompt = self.processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the image."}]}],
                add_generation_prompt=False,
            )
            # Keep image splitting lean for 8GB VRAM / low RAM (2x2+1 = 5 tiles = ~384 visual patches/page, 3x faster!)
            if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "size"):
                self.processor.image_processor.size = {"longest_edge": 1024}

        rgb = im.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side))
        inputs = self.processor(
            text=[self._prompt],
            images=[[rgb]],
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=self.dtype)
        out = self.vlm.model(**inputs, return_dict=True).last_hidden_state
        proj = F.normalize(self.proj(out), p=2, dim=-1)
        attn = inputs["attention_mask"][0].cpu().numpy().astype(bool)
        ids = inputs["input_ids"][0].cpu().numpy()
        emb = proj[0].to(torch.float16).cpu().numpy()[attn]
        mask = (ids[attn] == self._image_token_id)
        del inputs, out, proj, rgb
        return emb, mask

    @torch.inference_mode()
    def encode_queries(self, queries: List[str], batch_size: int = 16) -> List[np.ndarray]:
        """Encode text queries into variable-length 128-dim multi-vector arrays."""
        results = []
        for start in range(0, len(queries), batch_size):
            batch_q = [f"Query: {q}" + self.processor.tokenizer.eos_token * 10 for q in queries[start : start + batch_size]]
            inputs = self.processor(text=batch_q, padding=True, return_tensors="pt").to(self.device)
            out = self.vlm.model(**inputs, return_dict=True).last_hidden_state
            proj = F.normalize(self.proj(out), p=2, dim=-1)
            attn = inputs["attention_mask"].cpu().numpy().astype(bool)
            proj_np = proj.float().cpu().numpy()
            for r in range(len(batch_q)):
                results.append(proj_np[r][attn[r]])
        return results

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    latent_dim: int = 256
    hidden_dim: int = 256
    vocab_size: int = 128
    max_seq_len: int = 512
    ms_feature_dim: int = 2  # (m/z, intensity)
    superclass_num: int = 12
    class_num: int = 60
    dropout_p: float = 0.1
    modality_dropout_p: float = 0.25
    ood_threshold: float = 12.0


class HeteroTokenizer:
    """Pseudo tokenization interface for heterogeneous food-related modalities."""

    def __init__(self, vocab_size: int = 128, max_len: int = 512):
        self.vocab_size = vocab_size
        self.max_len = max_len

    def _string_to_tokens(self, text: str) -> torch.Tensor:
        encoded = [ord(c) % self.vocab_size for c in text[: self.max_len]]
        if not encoded:
            encoded = [0]
        return torch.tensor(encoded, dtype=torch.long)

    def tokenize_kg_term(self, item: str) -> torch.Tensor:
        return self._string_to_tokens(item)

    def tokenize_smiles(self, smiles: str, inchi: Optional[str] = None, inchikey: Optional[str] = None) -> torch.Tensor:
        joined = smiles + (inchi or "") + (inchikey or "")
        return self._string_to_tokens(joined)

    def tokenize_wurcs(self, wurcs: str) -> torch.Tensor:
        return self._string_to_tokens(wurcs)

    def tokenize_lipid(self, lipidmaps_id: str, smiles: Optional[str] = None) -> torch.Tensor:
        return self._string_to_tokens(lipidmaps_id + (smiles or ""))

    def tokenize_fasta(self, fasta: str) -> torch.Tensor:
        return self._string_to_tokens(fasta)

    def tokenize_formula(self, formula: str, smiles: Optional[str] = None) -> torch.Tensor:
        return self._string_to_tokens(formula + (smiles or ""))

    def tokenize_ms(self, peaks: torch.Tensor) -> torch.Tensor:
        # Expected shape [num_peaks, 2] => (mz, intensity).
        # Leaves numeric tensor untouched for set encoder.
        return peaks.float()


class SequenceEncoder(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int, nhead: int = 4, nlayers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
        x = self.embed(token_ids)
        h = self.encoder(x)
        return h.mean(dim=1)


class MSEncoder(nn.Module):
    """Set-style encoder for MS1/MS2 peaks."""

    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.peak_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(self, peaks: torch.Tensor) -> torch.Tensor:
        # peaks: [num_peaks, 2] or [batch, num_peaks, 2]
        if peaks.dim() == 2:
            peaks = peaks.unsqueeze(0)
        peak_repr = self.peak_mlp(peaks)
        pooled = peak_repr.mean(dim=1)
        return pooled


class SharedLatentProjector(nn.Module):
    """Projects all modality embeddings into a semantically aligned shared latent space."""

    def __init__(self, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, modality_features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {m: F.normalize(self.projector(feat), dim=-1) for m, feat in modality_features.items()}

    @staticmethod
    def cross_modal_contrastive_loss(latents: Dict[str, torch.Tensor], temperature: float = 0.07) -> torch.Tensor:
        """In-sample multimodal contrastive objective for available modalities."""
        if len(latents) <= 1:
            # no cross-modal pair exists
            first = next(iter(latents.values()))
            return first.new_zeros(())

        mods = list(latents.keys())
        vectors = torch.stack([latents[m] for m in mods], dim=1)  # [B, M, D]
        bsz, m_num, _ = vectors.shape
        loss = 0.0
        pairs = 0

        for i in range(m_num):
            for j in range(i + 1, m_num):
                zi, zj = vectors[:, i, :], vectors[:, j, :]
                logits = (zi @ zj.t()) / temperature
                labels = torch.arange(bsz, device=zi.device)
                loss = loss + (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) * 0.5
                pairs += 1

        return loss / max(1, pairs)


class MetabolismClassifier(nn.Module):
    """Unified hierarchical classifier: Superclass -> Class."""

    def __init__(self, latent_dim: int, superclass_num: int, class_num: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.superclass_head = nn.Linear(latent_dim, superclass_num)
        self.class_head = nn.Linear(latent_dim + superclass_num, class_num)

    def forward(self, fused_latent: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.backbone(fused_latent)
        superclass_logits = self.superclass_head(x)
        superclass_prob = F.softmax(superclass_logits, dim=-1)
        class_logits = self.class_head(torch.cat([x, superclass_prob], dim=-1))
        class_prob = F.softmax(class_logits, dim=-1)
        return {
            "superclass_logits": superclass_logits,
            "superclass_prob": superclass_prob,
            "class_logits": class_logits,
            "class_prob": class_prob,
        }


class DiscoveryHead(nn.Module):
    """OOD detection + nearest known cluster hint in shared latent space."""

    def __init__(self, latent_dim: int, class_num: int, ood_threshold: float = 12.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.class_num = class_num
        self.ood_threshold = ood_threshold
        self.register_buffer("class_means", torch.randn(class_num, latent_dim))
        self.register_buffer("precision", torch.eye(latent_dim))
        self.register_buffer("cluster_activity_scores", torch.rand(class_num))

    def mahalanobis_distance(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D], means: [C, D] => distance [B, C]
        delta = x.unsqueeze(1) - self.class_means.unsqueeze(0)
        md = torch.einsum("bcd,dd,bcd->bc", delta, self.precision, delta)
        return md

    def forward(self, fused_latent: torch.Tensor) -> Dict[str, Any]:
        distances = self.mahalanobis_distance(fused_latent)
        min_dist, nearest_cluster = distances.min(dim=-1)
        is_ood = min_dist > self.ood_threshold
        nearest_activity = self.cluster_activity_scores[nearest_cluster]

        return {
            "mahalanobis_min_distance": min_dist,
            "nearest_cluster": nearest_cluster,
            "is_ood": is_ood,
            "metabolic_activity_hint": nearest_activity,
        }


class OmniMoleculeEncoder(nn.Module):
    """Dynamic modality router with hetero-encoders and modality-dropout robustness."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = HeteroTokenizer(vocab_size=cfg.vocab_size, max_len=cfg.max_seq_len)

        self.seq_encoders = nn.ModuleDict(
            {
                "kg": SequenceEncoder(cfg.vocab_size, cfg.hidden_dim),
                "smiles": SequenceEncoder(cfg.vocab_size, cfg.hidden_dim),
                "wurcs": SequenceEncoder(cfg.vocab_size, cfg.hidden_dim),
                "lipid": SequenceEncoder(cfg.vocab_size, cfg.hidden_dim),
                "fasta": SequenceEncoder(cfg.vocab_size, cfg.hidden_dim),
                "formula": SequenceEncoder(cfg.vocab_size, cfg.hidden_dim),
            }
        )
        self.ms_encoder = MSEncoder(cfg.ms_feature_dim, cfg.hidden_dim)
        self.modality_gates = nn.ModuleDict({m: nn.Linear(cfg.hidden_dim, 1) for m in list(self.seq_encoders.keys()) + ["ms"]})

    def _drop_modalities(self, active_modalities: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if not self.training or len(active_modalities) <= 1:
            return active_modalities

        kept: Dict[str, torch.Tensor] = {}
        for m, feat in active_modalities.items():
            if torch.rand(1, device=feat.device).item() > self.cfg.modality_dropout_p:
                kept[m] = feat

        if not kept:
            # guarantee at least one modality remains
            first_key = next(iter(active_modalities.keys()))
            kept[first_key] = active_modalities[first_key]
        return kept

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        feats: Dict[str, torch.Tensor] = {}

        if inputs.get("input_kg"):
            tok = self.tokenizer.tokenize_kg_term(inputs["input_kg"]).to(device)
            feats["kg"] = self.seq_encoders["kg"](tok)
        if inputs.get("input_smiles") or inputs.get("input_inchi") or inputs.get("input_inchikey"):
            tok = self.tokenizer.tokenize_smiles(
                inputs.get("input_smiles", ""), inputs.get("input_inchi"), inputs.get("input_inchikey")
            ).to(device)
            feats["smiles"] = self.seq_encoders["smiles"](tok)
        if inputs.get("input_wurcs"):
            tok = self.tokenizer.tokenize_wurcs(inputs["input_wurcs"]).to(device)
            feats["wurcs"] = self.seq_encoders["wurcs"](tok)
        if inputs.get("input_lipid_id") or inputs.get("input_lipid_smiles"):
            tok = self.tokenizer.tokenize_lipid(inputs.get("input_lipid_id", ""), inputs.get("input_lipid_smiles")).to(device)
            feats["lipid"] = self.seq_encoders["lipid"](tok)
        if inputs.get("input_fasta"):
            tok = self.tokenizer.tokenize_fasta(inputs["input_fasta"]).to(device)
            feats["fasta"] = self.seq_encoders["fasta"](tok)
        if inputs.get("input_formula") or inputs.get("input_inorganic_smiles"):
            tok = self.tokenizer.tokenize_formula(inputs.get("input_formula", ""), inputs.get("input_inorganic_smiles")).to(device)
            feats["formula"] = self.seq_encoders["formula"](tok)
        if inputs.get("input_ms") is not None:
            ms_tensor = self.tokenizer.tokenize_ms(inputs["input_ms"]).to(device)
            feats["ms"] = self.ms_encoder(ms_tensor)

        if not feats:
            raise ValueError("At least one modality input must be provided.")

        feats = self._drop_modalities(feats)

        gate_weights: List[torch.Tensor] = []
        modality_list = list(feats.items())
        for m, feat in modality_list:
            gate_weights.append(self.modality_gates[m](feat))
        gates = F.softmax(torch.cat(gate_weights, dim=-1), dim=-1)

        fused = 0
        for i, (_, feat) in enumerate(modality_list):
            fused = fused + feat * gates[:, i : i + 1]

        return {"modality_features": feats, "fused_feature": fused}


class OmniFoodModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.encoder = OmniMoleculeEncoder(cfg)
        self.projector = SharedLatentProjector(cfg.hidden_dim, cfg.latent_dim)
        self.classifier = MetabolismClassifier(cfg.latent_dim, cfg.superclass_num, cfg.class_num)
        self.discovery = DiscoveryHead(cfg.latent_dim, cfg.class_num, cfg.ood_threshold)

    def forward(self, **inputs: Any) -> Dict[str, Any]:
        enc_out = self.encoder(inputs)
        modality_latents = self.projector(enc_out["modality_features"])
        fused_latent = F.normalize(self.projector.projector(enc_out["fused_feature"]), dim=-1)

        contrastive_loss = self.projector.cross_modal_contrastive_loss(modality_latents)
        class_out = self.classifier(fused_latent)
        discovery_out = self.discovery(fused_latent)

        return {
            "fused_latent": fused_latent,
            "modality_latents": modality_latents,
            "contrastive_loss": contrastive_loss,
            **class_out,
            **discovery_out,
        }


def demo_forward() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig()
    model = OmniFoodModel(cfg)
    model.eval()

    ms_tensor = torch.tensor(
        [
            [89.023, 0.42],
            [147.066, 0.88],
            [205.097, 0.37],
            [261.102, 0.21],
        ]
    )

    # Scenario A: MS-only prediction
    out_a = model(input_ms=ms_tensor)
    print("[A] MS-only class top1:", out_a["class_prob"].argmax(dim=-1).item(), "OOD:", bool(out_a["is_ood"].item()))

    # Scenario B: FASTA-only prediction
    out_b = model(input_fasta="MVLSPADKTNVKAAW")
    print("[B] FASTA-only superclass top1:", out_b["superclass_prob"].argmax(dim=-1).item(), "OOD:", bool(out_b["is_ood"].item()))

    # Scenario C: Joint SMILES + MS prediction
    out_c = model(input_smiles="CC(=O)O", input_ms=ms_tensor)
    print(
        "[C] SMILES+MS class top1:",
        out_c["class_prob"].argmax(dim=-1).item(),
        "ContrastiveLoss:",
        float(out_c["contrastive_loss"].item()),
        "NearestCluster:",
        out_c["nearest_cluster"].item(),
    )


if __name__ == "__main__":
    demo_forward()

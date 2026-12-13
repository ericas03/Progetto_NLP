import torch
import torch.nn as nn
from transformers import AutoModel


class BoundarySpanRepresentationExtractor(nn.Module):
    """Combina 4 segnali contestuali: [CLS] / <s> (contesto globale), embedding contestuale del token di apertura [TGT],
    media dei token interni allo span ([TGT] ... [/TGT]), embedding contestuale del token di chiusura [/TGT]
    e li proietta in uno spazio normalizzato"""

    def __init__(
        self,
        model_name: str,
        vocab_size: int,
        tgt_start_id: int,
        tgt_end_id: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.encoder.resize_token_embeddings(vocab_size)

        self.tgt_start_id = tgt_start_id
        self.tgt_end_id = tgt_end_id

        hidden_size = self.encoder.config.hidden_size
        self.out_dim = hidden_size
        self.span_proj = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_output = outputs.last_hidden_state  # [B, L, H]
        cls_repr = seq_output[:, 0, :]          # [B, H]

        batch_size = seq_output.size(0)
        start_reprs, span_means, end_reprs = [], [], []

        for i in range(batch_size):
            ids_i = input_ids[i]
            start_pos = (ids_i == self.tgt_start_id).nonzero(as_tuple=True)[0]
            end_pos = (ids_i == self.tgt_end_id).nonzero(as_tuple=True)[0]

            if len(start_pos) > 0 and len(end_pos) > 0 and end_pos[0] > start_pos[0]:
                s = start_pos[0].item()
                e = end_pos[0].item()
                start_vec = seq_output[i, s, :]
                end_vec = seq_output[i, e, :]
                if e > s + 1:
                    span_vec = seq_output[i, s + 1 : e, :].mean(dim=0)
                else:
                    span_vec = 0.5 * (start_vec + end_vec)
            else:
                valid_len = max(1, int(attention_mask[i].sum().item()))
                fallback = seq_output[i, :valid_len, :].mean(dim=0)
                start_vec, span_vec, end_vec = fallback, fallback, fallback

            start_reprs.append(start_vec)
            span_means.append(span_vec)
            end_reprs.append(end_vec)

        combined = torch.cat(
            [
                cls_repr,
                torch.stack(start_reprs, dim=0),
                torch.stack(span_means, dim=0),
                torch.stack(end_reprs, dim=0),
            ],
            dim=-1,
        )
        return self.span_proj(combined)


class SpanAwareSingleTaskModel(nn.Module):
    """Classificatore Single-Task per uno specifico subtask."""
    def __init__(
        self,
        model_name: str,
        vocab_size: int,
        tgt_start_id: int,
        tgt_end_id: int,
        num_classes: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone = BoundarySpanRepresentationExtractor(
            model_name, vocab_size, tgt_start_id, tgt_end_id, dropout=dropout
        )
        self.classifier = nn.Linear(self.backbone.out_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(input_ids, attention_mask)
        return self.classifier(feat)


class SpanAwareMultiTaskModel(nn.Module):
    """Encoder condiviso con tutti e tre i task di classificazione gerarchiche (ST1, ST2, ST3)."""
    def __init__(
        self,
        model_name: str,
        vocab_size: int,
        tgt_start_id: int,
        tgt_end_id: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone = BoundarySpanRepresentationExtractor(
            model_name, vocab_size, tgt_start_id, tgt_end_id, dropout=dropout
        )
        dim = self.backbone.out_dim
        self.head_st1 = nn.Linear(dim, 2)
        self.head_st2 = nn.Linear(dim, 2)
        self.head_st3 = nn.Linear(dim, 3)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.backbone(input_ids, attention_mask)
        return self.head_st1(feat), self.head_st2(feat), self.head_st3(feat)
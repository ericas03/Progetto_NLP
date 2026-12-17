import numpy as np
from transformers import AutoTokenizer

from data_classes.dataset import center_window_around_span, load_unified_split
from utils import load_config


def main() -> None:
    """Analizza la distribuzione delle lunghezze in token e verifica l'integrità dello span con finestra centrata."""
    cfg = load_config()
    df = load_unified_split("train")
    texts = df["text_marked"].tolist()
    start_tok = cfg["models"]["span_start_token"]
    end_tok = cfg["models"]["span_end_token"]

    models = [
        ("BERT", cfg["models"]["bert_name"]),
        ("UmBERTo", cfg["models"]["umberto_name"]),
    ]

    for label, model_name in models:
        print(f"\n--- {label} ---")

        # Carica il tokenizer e registra i token speciali che delimitano lo span target
        tok = AutoTokenizer.from_pretrained(model_name)
        tok.add_special_tokens({"additional_special_tokens": [start_tok, end_tok]})
        s_id = tok.convert_tokens_to_ids(start_tok)
        e_id = tok.convert_tokens_to_ids(end_tok)

        # Calcola la lunghezza reale di tutti i testi del train set
        lengths = np.array([len(ids) for ids in tok(texts, truncation=False)["input_ids"]])
        for q in [50, 90, 95, 99, 100]:
            print(f"  {q:3}th percentile: {np.percentile(lengths, q):4.0f} tokens")

        # Percentuale di esempi che rientrano in ciascuna soglia di max_length
        for limit in [128, 192, 256, 384, 512]:
            pct = 100.0 * (lengths <= limit).mean()
            print(f"  <= {limit:3} token: {pct:6.2f}% ({(lengths > limit).sum()} troncati)")

        # Verifica quanti span restano completamente intatti applicando la finestra centrata
        for limit in [192, 256]:
            max_words = max(120, int(limit * 0.7))
            intact = 0
            for t in texts:
                win = center_window_around_span(t, start_tok, max_words=max_words)
                ids = tok(win, truncation=True, max_length=limit)["input_ids"]
                if s_id in ids and e_id in ids and ids.index(e_id) > ids.index(s_id):
                    intact += 1
            print(
                f"Finestra centrata (max_length={limit}): "
                f"{intact}/{len(texts)} span intatti ({100.0 * intact / len(texts):.2f}%)"
            )


if __name__ == "__main__":
    main()
"""Quick script to assess level of target-family membership in generated sequences"""

import pandas as pd
import torch

from protgen.models.classifier.classifier import Classifier

CLASSIFIER_PATH = "results/checkpoints/classifier_guided/classifier_gru_r001_e200_Dr0.3_b32.pt"
SAMPLE_PATHS = [
    "results/sequences/classifier_free/conditioned_gru_h200_l2_r001_e200_b32_d0.0001_ld0.2_Dr0.3_AcyP_lambda0.csv",
    "results/sequences/classifier_free/conditioned_gru_h200_l2_r001_e200_b32_d0.0001_ld0.2_Dr0.3_AcyP_lambda0.5.csv",
    "results/sequences/classifier_free/conditioned_gru_h200_l2_r001_e200_b32_d0.0001_ld0.2_Dr0.3_AcyP_lambda1.csv",
    "results/sequences/classifier_free/conditioned_gru_h200_l2_r001_e200_b32_d0.0001_ld0.2_Dr0.3_AcyP_lambda2.csv",
    "results/sequences/guided_classifier/classifier_gru_r001_e200_Dr0.3_b32_AcyP_lambda0.csv",
    "results/sequences/guided_classifier/classifier_gru_r001_e200_Dr0.3_b32_AcyP_lambda0.5.csv",
    "results/sequences/guided_classifier/classifier_gru_r001_e200_Dr0.3_b32_AcyP_lambda1.csv",
    "results/sequences/guided_classifier/classifier_gru_r001_e200_Dr0.3_b32_AcyP_lambda2.csv"
]


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CLASSIFIER_PATH, map_location=device, weights_only=True)
    model = Classifier(
        n_in=state["vocabulary_size"],
        n_hid=state["hidden_size"],
        nb_layers=state["num_layers"],
        bias=True,
        families=len(state["families"]),
        dropout=state["dropout"],
        rnn_type=state["rnn_type"],
    ).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    vocab = state["vocabulary"]
    target = state["families"]["AcyP"]
    for samples_path in SAMPLE_PATHS:
        sequences = pd.read_csv(samples_path)["sequence"]
        matches, total = 0, 0

        with torch.no_grad():
            for sequence in sequences:
                if not sequence:
                    continue
                tokens = [vocab["<BOS>"]] + [vocab[residue] for residue in sequence]
                tokens = torch.tensor([tokens], dtype=torch.long, device=device)
                inputs = torch.nn.functional.one_hot(tokens, state["vocabulary_size"]).float()
                prediction = model(inputs)[-1].argmax().item()
                matches += int(prediction == target)
                total += 1

        fraction = matches / total if total else float("nan")
        print(samples_path)
        print(f"Non-empty sequences: {total}; empty sequences: {len(sequences) - total}")
        print(f"Predicted AcyP fraction: {fraction:.4f} ({matches}/{total})")

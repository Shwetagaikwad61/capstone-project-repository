import json
import joblib
from pathlib import Path
import pandas as pd
import torch
from torch import nn
from scipy.sparse import issparse
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score
from scripts.partB_cancel_risk import cancellation_metrics, select_cost_threshold

class CancellationMLP(nn.Module):
    def __init__(self, input_features):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        return self.layers(inputs).squeeze(-1)

def train_one_epoch(model, train_loader, loss_fn, optimizer):
    model.train()
    total_loss = 0.0

    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = loss_fn(logits, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_y)

    return total_loss / len(train_loader.dataset)

def main():
    torch.manual_seed(42)

    train = pd.read_csv("data/train.csv")
    stage2_pipeline = joblib.load("models/cancel_pipeline.joblib")
    transformed_train = stage2_pipeline[:-1].transform(train)
    input_features = transformed_train.shape[1]

    model = CancellationMLP(input_features)
    linear_count = (
        input_features * 64 + 64
        + 64 * 32 + 32
        + 32 * 1 + 1
    )
    batch_norm_count = 2 * 64 + 2 * 32
    manual_count = linear_count + batch_norm_count
    library_count = sum(parameter.numel() for parameter in model.parameters())

    assert manual_count == library_count, "Parameter counts differ"
    print(f"Network input features: {input_features}")
    print(f"Trainable parameters: manual={manual_count}, PyTorch={library_count}")
        
    torch.set_num_threads(2)

    if issparse(transformed_train):
        transformed_train = transformed_train.toarray()

    x_fit, x_val, y_fit, y_val = train_test_split(
        transformed_train,
        train["cancelled"].to_numpy(),
        test_size=0.20,
        random_state=42,
        stratify=train["cancelled"],
    )

    fit_dataset = TensorDataset(
        torch.as_tensor(x_fit, dtype=torch.float32),
        torch.as_tensor(y_fit, dtype=torch.float32),
    )
    val_inputs = torch.as_tensor(x_val, dtype=torch.float32)
    train_loader = DataLoader(
        fit_dataset,
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )

    positive_weight = float((y_fit == 0).sum() / (y_fit == 1).sum())
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, dtype=torch.float32)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"Fitting orders: {len(y_fit)}, validation orders: {len(y_val)}")
    print(f"Training batches: {len(train_loader)}, positive weight: {positive_weight:.2f}")

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, threshold=0.0
    )

    checkpoint_path = Path("models/cancel_mlp.pt")
    checkpoint_path.parent.mkdir(exist_ok=True)
    best_ap = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    report = [
        "# Part B, Stage 3 — Neural cancellation challenger",
        "",
        f"The network uses **{input_features}** features from the fitted Stage 2 "
        "preprocessor, with hidden layers of 64 and 32 units.",
        "",
        f"Trainable parameters: **{manual_count}** by formula and "
        f"**{library_count}** by PyTorch. The counts matched.",
        "",
        f"Training used {len(y_fit)} fitting orders and {len(y_val)} validation "
        f"orders, batch size 256, Adam, and positive-class weight {positive_weight:.2f}.",
        "",
        "## Training history",
        "",
        "| Epoch | Training loss | Validation AP | Learning rate used |",
        "| ---: | ---: | ---: | ---: |",
    ]

    for epoch in range(1, 61):
        learning_rate = optimizer.param_groups[0]["lr"]
        training_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)

        model.eval()
        with torch.inference_mode():
            val_logits = model(val_inputs)
            val_probabilities = torch.sigmoid(val_logits).numpy()

        val_ap = average_precision_score(y_val, val_probabilities)
        report.append(
            f"| {epoch} | {training_loss:.4f} | {val_ap:.4f} | {learning_rate:.6f} |"
        )

        if val_ap > best_ap:
            best_ap = val_ap
            best_epoch = epoch
            best_logits = val_logits.clone()
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_without_improvement += 1

        scheduler.step(val_ap)
        if epochs_without_improvement >= 8:
            stop_message = f"Early stopping at epoch {epoch} after 8 epochs without improvement."
            break
    else:
        stop_message = "Training reached the 60-epoch limit."

    restored_model = CancellationMLP(input_features)
    restored_model.load_state_dict(
        torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    )
    restored_model.eval()

    with torch.inference_mode():
        restored_logits = restored_model(val_inputs)

    torch.testing.assert_close(restored_logits, best_logits, rtol=0, atol=1e-6)

    report.extend([
        "",
        stop_message,
        f"Best validation AP: **{best_ap:.4f}** at epoch **{best_epoch}**.",
        "",
        "The reloaded checkpoint reproduced the best validation logits within `1e-6`.",
    ])
    
    with torch.inference_mode():
        restored_val_probabilities = torch.sigmoid(restored_logits).numpy()

    neural_threshold, neural_val_metrics, _ = select_cost_threshold(
        y_val, restored_val_probabilities
    )
    stage2_threshold = json.loads(
        Path("models/cancel_threshold.json").read_text(encoding="utf-8")
    )["threshold"]

    test = pd.read_csv("data/test.csv")
    y_test = test["cancelled"].to_numpy()
    transformed_test = stage2_pipeline[:-1].transform(test)
    if issparse(transformed_test):
        transformed_test = transformed_test.toarray()

    test_inputs = torch.as_tensor(transformed_test, dtype=torch.float32)
    with torch.inference_mode():
        neural_probabilities = torch.sigmoid(restored_model(test_inputs)).numpy()

    stage2_probabilities = stage2_pipeline.predict_proba(test)[:, 1]

    report.extend([
        "",
        "## Test comparison",
        "",
        "Both models were evaluated on the same test orders. The network "
        "threshold was selected by validation cost. The Stage 2 threshold "
        "was selected by training out-of-fold cost.",
        "",
        f"The neural cutoff was **{neural_threshold:.2f}**. Its validation cost "
        f"was **INR {neural_val_metrics['cost']:.2f} per 1,000 orders**.",
        "",
        "| Model | Threshold | Test AP | Precision | Recall | Cost (INR per 1,000) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])

    
    comparison = {}

    for name, probabilities, threshold in (
        ("Stage 2 weighted XGBoost", stage2_probabilities, stage2_threshold),
        ("Neural network", neural_probabilities, neural_threshold),
    ):
        test_ap = average_precision_score(y_test, probabilities)
        result = cancellation_metrics(y_test, probabilities, threshold)
        comparison[name] = {"ap": test_ap, **result}

        report.append(
            f"| {name} | {threshold:.2f} | {test_ap:.4f} | "
            f"{result['precision']:.4f} | {result['recall']:.4f} | "
            f"{result['cost']:.2f} |"
        )
        print(
            f"{name}: threshold={threshold:.2f}, AP={test_ap:.4f}, "
            f"precision={result['precision']:.4f}, recall={result['recall']:.4f}, "
            f"cost=INR {result['cost']:.2f} per 1,000 orders"
        )

    xgb_metrics = comparison["Stage 2 weighted XGBoost"]
    neural_metrics = comparison["Neural network"]

    recommendation = (
        "I recommend retaining weighted XGBoost, selected in Stage 2 using "
        "training cross-validation, with SHAP explanations for operations staff. "
        f"Its test average precision is {xgb_metrics['ap']:.4f}, compared with "
        f"{neural_metrics['ap']:.4f} for the neural network. "
        f"XGBoost precision and recall are {xgb_metrics['precision']:.2%} and "
        f"{xgb_metrics['recall']:.2%}; the network achieves "
        f"{neural_metrics['precision']:.2%} and {neural_metrics['recall']:.2%}. "
        f"Estimated operating costs are INR {xgb_metrics['cost']:,.2f} and "
        f"INR {neural_metrics['cost']:,.2f} per 1,000 test orders, respectively. "
        "Both thresholds were chosen without test labels. These test results "
        "describe the fixed models; they do not trigger further tuning. "
        "The neural network remains a challenger for further validation."
    )

    report.extend([
        "",
        "## Serving recommendation",
        "",
        recommendation,
    ])

    report_path = Path("reports/partB_neural_challenger.md")
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(stop_message)
    print(f"Best validation AP: {best_ap:.4f} at epoch {best_epoch}")
    print("Checkpoint reload passed: validation logits matched within 1e-6.")
    print("Serving recommendation generated from computed metrics.")


if __name__ == "__main__":
    main()
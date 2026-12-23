"""Tiny neural network for an educational coffee-shop example (stdlib only)."""

import csv
import math
import random
from pathlib import Path


DATA_PATH = Path(__file__).parent / "data" / "coffee_visits.csv"


def sigmoid(value):
    # Clipping prevents overflow in exp for unusually large values.
    value = max(-40.0, min(40.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def load_data(path=DATA_PATH):
    rows = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            temperature = float(row["temperature_c"]) / 35.0
            features = [temperature, float(row["weekend"]),
                        float(row["promotion"]), float(row["rain"])]
            rows.append((features, float(row["busy"])))
    return rows


class TinyNetwork:
    """A 4-input, one-hidden-layer network trained with backpropagation."""

    def __init__(self, input_size=4, hidden_size=3, seed=7):
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(input_size)
        self.hidden_weights = [[rng.uniform(-scale, scale) for _ in range(input_size)]
                               for _ in range(hidden_size)]
        self.hidden_biases = [0.0] * hidden_size
        self.output_weights = [rng.uniform(-scale, scale) for _ in range(hidden_size)]
        self.output_bias = 0.0

    def forward(self, features):
        hidden = [sigmoid(sum(w * x for w, x in zip(weights, features)) + bias)
                  for weights, bias in zip(self.hidden_weights, self.hidden_biases)]
        output = sigmoid(sum(w * h for w, h in zip(self.output_weights, hidden))
                         + self.output_bias)
        return hidden, output

    def predict_probability(self, features):
        return self.forward(features)[1]

    def train(self, rows, epochs=1800, learning_rate=0.8):
        for _ in range(epochs):
            for features, target in rows:
                hidden, output = self.forward(features)
                output_delta = output - target  # BCE + sigmoid derivative simplify.
                hidden_deltas = [output_delta * self.output_weights[i] * h * (1 - h)
                                 for i, h in enumerate(hidden)]
                for i, h in enumerate(hidden):
                    self.output_weights[i] -= learning_rate * output_delta * h
                self.output_bias -= learning_rate * output_delta
                for i, delta in enumerate(hidden_deltas):
                    for j, feature in enumerate(features):
                        self.hidden_weights[i][j] -= learning_rate * delta * feature
                    self.hidden_biases[i] -= learning_rate * delta


def main():
    rows = load_data()
    random.Random(11).shuffle(rows)
    split = int(len(rows) * 0.75)
    train_rows, evaluation_rows = rows[:split], rows[split:]

    model = TinyNetwork()
    model.train(train_rows)
    correct = sum((model.predict_probability(x) >= 0.5) == bool(y)
                  for x, y in evaluation_rows)
    print(f"Training examples: {len(train_rows)}")
    print(f"Evaluation accuracy: {correct}/{len(evaluation_rows)} "
          f"({correct / len(evaluation_rows):.0%})")
    print("\nSample predictions (illustrative only):")
    scenarios = [
        ("Warm weekend + promotion", [30 / 35, 1, 1, 0]),
        ("Rainy weekday", [14 / 35, 0, 0, 1]),
    ]
    for label, features in scenarios:
        probability = model.predict_probability(features)
        guess = "busy" if probability >= 0.5 else "quiet"
        print(f"  {label}: {probability:.0%} busy probability -> {guess}")


if __name__ == "__main__":
    main()

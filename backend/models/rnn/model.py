"""
Model D: Recurrent Neural Network (SimpleRNN) for Temporal Movement Recognition.
"""

from __future__ import annotations

import argparse
import json
import sys

import tensorflow as tf

from backend.models.temporal_base import TemporalSequenceClassifier


class RNNActivityClassifier(TemporalSequenceClassifier):
    """Stacked SimpleRNN architecture learning short-term frame-to-frame transitions."""

    model_key = "rnn"

    def build_architecture(
        self,
        sequence_length: int,
        num_features: int,
        num_classes: int,
    ) -> tf.keras.Model:
        inputs = tf.keras.Input(shape=(sequence_length, num_features), name="pose_sequence")
        x = tf.keras.layers.SimpleRNN(64, return_sequences=True, name="rnn_1")(inputs)
        x = tf.keras.layers.Dropout(0.25, name="drop_1")(x)
        x = tf.keras.layers.SimpleRNN(32, return_sequences=False, name="rnn_2")(x)
        x = tf.keras.layers.Dense(32, activation="relu", name="fc_1")(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="probabilities")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ergonomic_simple_rnn")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate SimpleRNN sequence classifier")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    clf = RNNActivityClassifier()
    print(json.dumps(clf.train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

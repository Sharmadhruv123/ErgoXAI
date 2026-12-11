"""
Model F: Gated Recurrent Unit (GRU) with Reset and Update Gates.
"""

from __future__ import annotations

import argparse
import json
import sys

import tensorflow as tf

from backend.models.temporal_base import TemporalSequenceClassifier


class GRUActivityClassifier(TemporalSequenceClassifier):
    """
    Stacked GRU architecture explicitly employing reset & update gates (`reset_after=True`)
    for direct efficiency & accuracy comparison against LSTM.
    """

    model_key = "gru"

    def build_architecture(
        self,
        sequence_length: int,
        num_features: int,
        num_classes: int,
    ) -> tf.keras.Model:
        inputs = tf.keras.Input(shape=(sequence_length, num_features), name="pose_sequence")
        # GRU reset and update gates filter noisy transient frames while retaining posture context
        x = tf.keras.layers.GRU(64, return_sequences=True, reset_after=True, name="gru_1")(inputs)
        x = tf.keras.layers.Dropout(0.25, name="drop_1")(x)
        x = tf.keras.layers.GRU(32, return_sequences=False, reset_after=True, name="gru_2")(x)
        x = tf.keras.layers.Dense(32, activation="relu", name="fc_1")(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="probabilities")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ergonomic_gru")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate GRU sequence classifier")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    clf = GRUActivityClassifier()
    print(json.dumps(clf.train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

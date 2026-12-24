# Neural Network From Scratch

A neural network that recognizes handwritten digits, written in plain NumPy. There is no PyTorch or TensorFlow: the layers, backpropagation and optimizer are all in `neural_network.py`, short enough to read in one sitting.

It runs on a CPU, and the dataset ships with scikit-learn, so there is nothing else to download.

## What it does

- Loads the scikit-learn digits dataset (1,797 images, 8x8 pixels, 10 classes).
- Splits it into 70% train, 15% validation and 15% test.
- Checks backpropagation against numerical gradients before training.
- Trains a `64 -> 64 -> 32 -> 10` network with mini-batches.
- Saves the epoch with the lowest validation loss.
- Evaluates that model on the test set and saves plots.

## What is implemented by hand

| Part | Where |
|---|---|
| Fully connected layer, forward and backward | `Linear` |
| ReLU activation | `ReLU` |
| Softmax and cross-entropy loss | `softmax`, `cross_entropy` |
| Adam optimizer with weight decay | `Adam` |
| Gradient checking | `gradient_check` |
| Training loop | `train` |

scikit-learn is only used to load and split the data. Matplotlib draws the plots.

## Usage

```bash
cd Neural_Network_From_Scratch
pip install -r requirements.txt
python neural_network.py
```

## Results

From a real run with the default settings (seed 42, Python 3.14):

```
Gradient check, largest relative error: 4.96e-09
Parameters: 6570

Epoch   1 | train loss 1.8192 | val loss 1.8446 | val accuracy 0.4963
Epoch  10 | train loss 0.1246 | val loss 0.1871 | val accuracy 0.9481
Epoch  40 | train loss 0.0108 | val loss 0.1100 | val accuracy 0.9630

Test loss: 0.0696
Test accuracy: 0.9778
```

The test set has only 270 images, so expect accuracy to move by a point or two if you change the seed.

![Loss curve](neural_network_plots/loss_curve.png)
![Sample predictions](neural_network_plots/sample_predictions.png)

## Use the trained model

Run this from the project folder:

```python
from sklearn.datasets import load_digits
from neural_network import NeuralNetwork

model = NeuralNetwork([64, 64, 32, 10])
model.load("digits_model.npz")

digits = load_digits()
print(model.predict(digits.data[:5] / 16.0))
print(digits.target[:5])
```

Inputs must be 8x8 images flattened to 64 values and scaled to the range 0 to 1, with bright strokes on a dark background.

## Output files

- `digits_model.npz`: trained weights
- `neural_network_plots/loss_curve.png`
- `neural_network_plots/confusion_matrix.png`
- `neural_network_plots/sample_predictions.png`

## Things to try

The settings are at the top of `neural_network.py`.

- Change `HIDDEN_SIZES` to `[]` and see how far a purely linear model gets.
- Raise `LEARNING_RATE` to `0.1` and watch the loss curve.
- Replace `Adam` with plain gradient descent.
- Break a `backward` method on purpose and see the gradient check catch it.
- Add a `Tanh` or `Dropout` layer.

## License

MIT, see [LICENSE](../LICENSE).

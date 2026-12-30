# Credit Approval with NEAT

A neural network that predicts whether a credit card application is approved. Instead of using backpropagation, it evolves both its weights and its structure with NEAT (NeuroEvolution of Augmenting Topologies).

## Data

[Credit Approval, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/27/credit+approval). It has 15 features with anonymized names and one target: approved (`+`) or not approved (`-`). The script downloads it automatically.

## How it works

1. **Prepare the data:** remove rows with missing values, encode categories as numbers and scale every feature from 0 to 1.
2. **Split it:** 80% for training and 20% for testing.
3. **Evolve:** start with 250 networks that have no hidden neurons. Mutation and crossover add or remove connections and neurons over 100 generations.
4. **Select:** a network's fitness is the number of training applications it classifies correctly.
5. **Evaluate:** measure the accuracy of the best network on the test data.

## Results

**Test accuracy: [ADD YOUR RESULT]**

## Limitations

- The scaler and encoders are fitted before the train/test split, so the preprocessing uses information from the test data.
- The result comes from a single split and one evolutionary run without a fixed seed, so it changes between runs.
- It has not been compared with a simpler model, such as logistic regression.

## Usage

```bash
pip install neat-python ucimlrepo pandas numpy scikit-learn
python credit_approval.py
```

## Files

- `credit_approval.py`: data preparation, evolution and evaluation.
- `config.txt`: NEAT parameters.

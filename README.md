# What does this toxin do?

Venom is a chemistry set that evolution has already tested. Several medicines came out of it: the first ACE inhibitor for blood pressure came from a pit viper, a diabetes drug from the Gila monster, and a painkiller from a cone snail.

Finding venom sequences is easy and cheap. Knowing **which ones are worth a lab experiment** is the hard part. This project trains a model to guess what a toxin does from its sequence of amino acids alone.

## The honest part first

**Read the dataset before trusting anything it produces.** It has 4,723 proteins and 17 labels, and three things are wrong with it:

- **Two labels have no examples at all.** The model has 17 outputs and can only ever learn 15.
- **Five labels have fewer than 50 examples.** One has 11. With a tenth of the data kept for testing, some are judged on two or three cases.
- **It's barely multi-label.** On average a protein carries 1.01 labels, although in biology a toxin really can be two things at once.

And **no results are committed.** The pipeline runs from end to end, but there's no trained model in the repository, so this page quotes no accuracy. There is none to quote yet.

## How a model reads a protein

A protein is a chain of amino acids, written as letters: `MKTAYIAKQR...` **ESM-2** is a language model trained on millions of such chains, the way a text model is trained on sentences. It has learned which patterns go together, so it can turn a chain into numbers that carry its meaning.

On top of that I put a small classifier. Only the last 6 of its 33 layers are retrained, and the rest stay frozen. Two reasons: it fits in about 24 GB of memory, and 650 million adjustable numbers would simply memorise 3,777 examples.

## Why predict the mechanism, not the animal

The labels say *how* a toxin acts (blocks an ion channel, cuts proteins, attacks membranes), not which animal made it. Unrelated animals arrive at the same chemistry again and again, so a model keyed to mechanism carries across to a species it never saw.

## Try it yourself

```bash
git clone https://github.com/ralegionc/venom-predictor
cd venom-predictor
pip install -r requirements.txt
python scripts/download_data.py
python scripts/preprocess.py
```

This prints the table of labels above, and you can see the problem for yourself. Training needs a graphics card. There are smaller settings in `configs` for a weaker one.

## What it can't tell you

- **A guess is a place to start, not a result.** Only an experiment can say what a toxin does.
- **A homology search is the real competitor.** Looking for the most similar known sequence is simple and strong, and this model hasn't been measured against it.
- **Random splitting flatters it.** Close relatives can land in training and testing both. Holding out whole animals would be a harder and fairer test.

## Finding your way around the code

| File | What it does |
|---|---|
| `scripts/download_data.py` | Gets the toxins from UniProt |
| `scripts/preprocess.py` | Removes duplicates, builds the labels, splits |
| `models/esm2_classifier.py` | The model |
| `training/train.py` | The training loop |
| `inference/api.py` | Serves predictions |

Start with `preprocess.py`.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) has the label list, the settings, and the fixes that made it run on Windows.

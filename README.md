# OIICS autocoding of severe injury reports with LLM-rewritten narratives

This repository holds the code for a method that assigns OIICS codes (Occupational Injury and Illness Classification System: nature of injury, part of body, event, and source) to OSHA severe injury reports. A large language model first rewrites each report's single narrative into four narratives, and a neural autocoder adapted from the one published by the U.S. Bureau of Labor Statistics (BLS) then predicts the codes.

**This is research code. It is not an official BLS tool.**

## Contents

- [At a glance](#at-a-glance)
- [Example](#example)
- [How to use it](#how-to-use-it)
- [How this was developed](#how-this-was-developed)
- [Method](#method)
- [Results](#results)
- [Benchmark: rewriting LLMs compared (as of December 2026)](#benchmark-does-the-choice-of-rewriting-llm-matter-as-of-december-2026)
- [Repository contents](#repository-contents)
- [Limitations](#limitations)
- [Relationship to the BLS autocoder, license, and acknowledgement](#relationship-to-the-bls-autocoder)

## At a glance

| Question | Answer |
|---|---|
| What goes in | A file of injury reports. Each report has an employer name, a 6-digit NAICS industry code, and one free-text narrative. To train or test the autocoder, the reports also need OIICS codes. |
| What comes out | A trained autocoder, its accuracy on held-out reports, and (with `benchmark/train_eval.py`) the predicted nature, part of body, event, and source code for each test report. |
| What is not included | **No trained model is included, so you train one yourself. There is no ready-made command yet for coding reports that have no codes.** See "Using your own records". |
| What you need | Python 3.9 or later, TensorFlow with Keras 3, Jupyter, and an OpenAI API key for the LLM step. A GPU is strongly recommended for training. |
| Rough cost | The LLM step makes one API call per report. Rewriting 7,000 reports through the providers' batch interfaces cost about $0.35 to $22, depending on the model (see the Benchmark section). Training costs nothing beyond your own computer's time. |
| Where reports are sent | Every narrative goes to the LLM provider. Training and coding run on your own computer. The OSHA reports used here are public; only send your own reports if you are allowed to share them with the provider. |
| How far to trust the codes | On 1,000 held-out OSHA reports, accuracy was 0.94 for nature of injury, 0.89 for part of body, 0.60 for event, and 0.54 for source (one training run). The method has not been validated by an agency. Have a person review the codes before official use. See Limitations. |
| Try it first | The repository includes 80 made-up reports, so you can check that everything runs without any data or API key (Step 2). |

## Example

One made-up report from `examples/synthetic/`, and what each step does with it:

| | |
|---|---|
| Narrative (input) | While running a punch press, a new hire reached into the die area to straighten a part. The press came down on the right middle finger, amputating the tip. |
| Four narratives written by the LLM | **What was the worker doing?** Operating a metal press and loading parts. **What happened?** The press cycled while the hand was in the point of operation. **What was the injury?** Amputation of the fingertip. **What harmed the worker?** Mechanical press. |
| OIICS codes for this report | Nature 1311 Amputations; part of body 4422 Fingertip(s); event 6412 Caught in running equipment or machinery during regular operation; source 3560 Presses |

The autocoder is trained to predict the four codes in the last row from the employer name, the NAICS code, and the four narratives.

## How to use it

The steps below take you from a fresh copy of the repository to a trained autocoder and its accuracy on a test set. Step 2 uses made-up example data, so you can check that everything runs before you download any data or get an API key. Run all commands from the repository root.

In short: you give the pipeline a file of injury reports, each with an employer name, a 6-digit NAICS code, one narrative, and OIICS codes. An LLM rewrites each narrative into four, the autocoder is trained on them, and you get the predicted codes and their accuracy on held-out reports.

### What you need

- Python 3.9 or later (the original runs used Python 3.9)
- TensorFlow 2 with Keras 3, below Keras 3.14 (the code uses `keras.ops`; it does not run on the TensorFlow 1.8 / Keras 2.1 versions that the original BLS code targets). Keras 3.14 changed `TimeDistributed`, and with it training fails on the second batch with an "Incompatible shapes" error, because the batches have different sequence lengths. Tested with TensorFlow 2.22 and Keras 3.13.2 on Python 3.12.
- NLTK, pandas, NumPy, scikit-learn, joblib, PyYAML, h5py
- Jupyter, to run the notebook
- The `openai` Python package and an OpenAI API key, for the LLM step only. The benchmark's batch rewriting also uses the `anthropic` package or the Google Cloud CLI, depending on the model
- A GPU is strongly recommended for training

The exact package versions of the original runs were not recorded, so `requirements.txt` gives minimum versions and no exact pins.

### Step 1: Install

```bash
git clone https://github.com/gmu-cil/oiics-llm-autocoder.git
cd oiics-llm-autocoder
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
```

The notebook downloads the NLTK `punkt_tab` tokenizer data on first run.

### Step 2: Try it on synthetic data

To check that everything runs before getting the OSHA data or an API key, use the small synthetic data set in `examples/synthetic/`. **Its 80 reports are made up**: they are generated from a few hand-written injury scenarios with fictional employers and places, and they contain no real report. The four LLM narratives come pre-written with them, so no API key is needed.

Two of the synthetic reports, with a few columns:

| ID | Final Narrative | Nature | Part of Body | Event | Source |
|---|---|---|---|---|---|
| 9000000001 | While running a punch press, a new hire reached into the die area to straighten a part. The press came down on the right middle finger, amputating the tip. | 1311 | 4422 | 6412 | 3560 |
| 9000000003 | A laborer was replacing a ceiling light while standing on a six-foot stepladder. The ladder shifted and the laborer fell about four feet, fracturing the left wrist. | 111 | 43 | 4331 | 7422 |

More examples, including the four narratives, are in `examples/synthetic/README.md`.

```bash
jupyter notebook OIICS_LLM_NN.ipynb
```

Set `DEMO = True` in the Settings cell and run all cells. The notebook then reads `examples/synthetic/`, uses a much smaller model, and trains for 2 epochs; it runs in under a minute on a laptop CPU. The accuracy it prints is meaningless; the demo only shows that the pipeline works. See `examples/synthetic/README.md` for how the data was made.

### Step 3: Get the OSHA data

The OSHA severe injury reports are published at <https://www.osha.gov/severe-injury-reports>. Download the file from that page (it comes as a ZIP archive; unzip it to get the CSV). The data is not redistributed here. OSHA revises and extends the file over time, so a new download will not be identical to the one used in the original study (which contained reports through 2025 and gave the counts listed under Method).

### Step 4: Prepare the data

```bash
python scripts/prepare_data.py --input /path/to/osha_severe_injury.csv
```

This writes `data/sir_train_valid.csv` and `data/sir_test.csv`. The test reports are taken out by the IDs in `data/test_ids.csv` before anything else is split; the script warns if some IDs are no longer in the OSHA file.

### Step 5: Rewrite the narratives with the LLM

```bash
export OPENAI_API_KEY=...   # your own key; do not store it in the repository

# try a small sample first and look at the result
python scripts/rewrite_narratives.py --input data/sir_test.csv \
    --output data/sir_test_llm.csv --limit 20

# then the full files (the 20 reports already done are skipped)
python scripts/rewrite_narratives.py --input data/sir_test.csv \
    --output data/sir_test_llm.csv
python scripts/rewrite_narratives.py --input data/sir_train_valid.csv \
    --output data/sir_train_valid_llm.csv
```

This makes one API call per report, about 79,000 calls in total, which takes many hours when run sequentially and has a cost that depends on the provider's current prices. The script can be stopped and restarted; it continues after the last report already in the output file.

To use a model from another provider, or a provider's batch interface (about half the price), use `benchmark/rewrite_batch.py`; see the Benchmark section.

### Step 6: Train and evaluate

```bash
jupyter notebook OIICS_LLM_NN.ipynb
```

Run the cells in order. The notebook reads the files from `data/`, trains the model, writes `training_log.csv` and model checkpoints to the working directory and a saved copy of the fitted vectorizers to `cac_net/data/checkpoints/`, and evaluates on the test set. As in the original run, the evaluation uses the model as it is at the end of training, not the best saved checkpoint.

### What you get

- **Accuracy on the test set** for each code type (nature, part of body, event, source, secondary source), printed at the end of the notebook.
- **A training log** (`training_log.csv`) with loss and accuracy per epoch, model checkpoints, and a saved copy of the fitted vectorizers.
- **Predicted codes per report**, if you train with `benchmark/train_eval.py` instead of the notebook: it writes a file with the reference code and the predicted code of every test report.

### Using your own records

**No trained model is included, and there is no ready-made command yet for coding reports that have no codes.**

To use the method on your own records, they need the same columns as the prepared files: `ID`, `company_name`, `naics` (6 digits), `final_narrative`, `survey_year`, and, for training or evaluation, the OIICS code columns.

This repository does not include a trained model, so you train one yourself (Step 6), on the OSHA reports or on your own coded records. The scripts score reports that already have OIICS codes; a ready-made command for coding records that have no codes yet is not included.

### Terms used

- **OIICS:** the Occupational Injury and Illness Classification System. It describes an injury with four codes: nature of injury, part of body, event, and source. This repository uses version 2.01.
- **NAICS:** the North American Industry Classification System, the federal system of industry codes. Reports carry a 6-digit NAICS code for the employer.
- **LLM:** a large language model, such as GPT, Claude, or Gemini. Here it rewrites one narrative into four.
- **Autocoder:** a program that assigns codes to text. Here it is a neural network that is first trained on reports that already have codes.
- **SOII:** the BLS Survey of Occupational Injuries and Illnesses, whose four narrative questions the BLS autocoder was built for.
- **Training, validation, and test reports:** the autocoder learns from the training reports, the validation reports are used to decide when to stop training, and accuracy is measured on the test reports, which it has never seen.
- **Epoch:** one pass of the autocoder over all training reports.
- **Seed:** the starting number for the random choices made during training. Training again with a different seed gives a somewhat different result.
- **Warm start:** continuing training from saved weights instead of starting over.
- **Bootstrap interval:** a range that shows how much an accuracy figure would move if a different sample of test reports had been drawn.
- **API key:** the password-like code an LLM provider gives you so that a program can use your account.

## How this was developed

The method was developed by George Mason University in collaboration with the Virginia Department of Labor and Industry, as part of joint work on workplace injury data.

BLS has published a neural network autocoder that assigns OIICS codes to cases from the Survey of Occupational Injuries and Illnesses (SOII). That model reads four separate narrative answers for each case: what the worker was doing, what happened, what the injury or illness was, and what object or substance caused the harm. Severe injury reports are different: each one has a single free-text narrative. When that single narrative was given to the autocoder, accuracy was low for the more detailed code types.

The team reproduced the BLS autocoder on current software, adapted it to severe injury reports, and added one step in front of it: an LLM reads the single narrative and writes the four narratives the autocoder was designed for. With that step, accuracy on a held-out test set rose for all four code types (see Results).

## Method

1. **Data.** Nationwide OSHA severe injury reports, which are public. Each report has an employer name, a NAICS industry code, one narrative, and OIICS codes assigned by OSHA. Reports dated 2015 through 2022 with a 6-digit NAICS code are used.
2. **LLM rewriting** (`scripts/rewrite_narratives.py`). For each report, an LLM is asked to answer the four SOII narrative questions from the single narrative and to answer "Not sure" when the narrative does not say:
   - `nar_activity`: What was the worker doing before the incident occurred?
   - `nar_event`: What happened?
   - `nar_nature`: What was the injury or illness?
   - `nar_source`: What object or substance directly harmed the employee?

   The response is constrained to a JSON schema with these four fields. The original study used OpenAI's `gpt-5-mini`.
3. **Neural autocoder** (`cac_net/`, `OIICS_LLM_NN.ipynb`). A reproduction of the BLS SOII autocoder, ported to Keras 3: a character-level CNN word encoder, a bidirectional LSTM over the concatenated text fields, and one attention layer and softmax output per code type. Adaptations for severe injury reports:
   - the text inputs are the employer name and the four LLM-written narratives;
   - the NAICS code is kept as an input; the occupation text fields and job category check boxes, which severe injury reports do not have, are removed;
   - the outputs are nature, part of body, event, source, and secondary source; occupation (SOC) is not predicted.
4. **Training and evaluation.** A random sample of 1,000 reports was held out as the test set. Of the remaining reports, the 60,548 from 2015-2020 were used for training and the 17,601 from 2021-2022 for validation (early stopping and learning rate reduction).

## Results

Accuracy on the 1,000-report test set:

| Code type | Single original narrative | Four LLM-written narratives |
|---|---|---|
| Nature of injury | 0.78 | 0.94 |
| Part of body | 0.57 | 0.89 |
| Event | 0.28 | 0.60 |
| Source | 0.22 | 0.54 |

The notebook in this repository is the one that produced the right-hand column. The run that produced the left-hand column is not part of this repository; the notebook has a switch (`USE_LLM_NARRATIVES = False`) that trains the same model on the single original narrative.

## Benchmark: does the choice of rewriting LLM matter? (as of December 2026)

The original study rewrote the narratives with one model, `gpt-5-mini`. This benchmark repeats the rewriting step with three other models and trains the same autocoder on each set of narratives. The autocoder is the reproduction of BLS's public 2018 LSTM autocoder described above, not the transformer-based autocoder that BLS now uses internally, which is not public.

**Setup.** Every condition uses the same reports: 5,000 training reports drawn at random from 2015-2020, 1,000 validation reports from 2021-2022, and the 1,000 test reports. A condition is one set of narratives: the single original narrative, or the four narratives written by one LLM. Each LLM got the same prompt and the same four-field JSON schema as in the original study, at its default reasoning and sampling settings. The autocoder was trained from scratch for each condition with the same script, seed and settings. A prediction counts as correct only if the full code equals the code OSHA assigned.

Accuracy on the 1,000 test reports, sorted by the mean of the four code types (best value in each column in bold):

| Narratives | Nature | Part of body | Event | Source | Mean of four |
|---|---|---|---|---|---|
| Gemini Helium | **0.886** | **0.806** | 0.347 | 0.300 | **0.585** |
| GPT-6 Luna | 0.795 | 0.790 | 0.366 | 0.300 | 0.563 |
| gpt-5-mini (original study's narratives) | 0.870 | 0.662 | **0.388** | **0.319** | 0.560 |
| Claude Sonnet 5.5 | **0.886** | 0.683 | 0.339 | 0.261 | 0.542 |
| Single original narrative | 0.383 | 0.101 | 0.105 | 0.080 | 0.167 |

**The same runs scored at the 2-digit level.** The table above counts a prediction as correct only when the whole code matches; OSHA's codes are up to four digits long (about 73% of test reports have a 4-digit event code and 81% a 4-digit source code). Other studies often report accuracy for the first two digits, the OIICS major group. Cutting both the predicted and the reference code to their first two digits gives:

| Narratives | Nature | Part of body | Event | Source | Mean of four |
|---|---|---|---|---|---|
| Gemini Helium | 0.912 | **0.875** | 0.682 | 0.462 | **0.733** |
| gpt-5-mini (original study's narratives) | 0.904 | 0.778 | **0.697** | **0.528** | 0.727 |
| GPT-6 Luna | 0.867 | 0.848 | 0.681 | 0.501 | 0.724 |
| Claude Sonnet 5.5 | **0.918** | 0.775 | **0.697** | 0.486 | 0.719 |
| Single original narrative | 0.402 | 0.241 | 0.291 | 0.177 | 0.278 |

The cautions below apply to this table as well.

**What the table supports.** With any of the four LLMs, the rewritten narratives give far higher accuracy than the single original narrative, on every code type. The table does **not** establish an order among the four LLMs, because training the same narratives again with a different random seed moves the result by about as much as the LLMs differ:

| gpt-5-mini narratives, same data | Nature | Part of body | Event | Source | Mean of four |
|---|---|---|---|---|---|
| Seed 42 (the run in the table above) | 0.870 | 0.662 | 0.388 | 0.319 | 0.560 |
| Seed 43 | 0.856 | 0.458 | 0.325 | 0.221 | 0.465 |
| Seed 44 | 0.896 | 0.657 | 0.385 | 0.304 | 0.560 |

All other conditions were trained with seed 42 only. The largest gap between LLMs, Gemini Helium's and GPT-6 Luna's lead on part of body, is smaller than the spread between seeds on that code type.

**How to read these numbers.**

- **They are not comparable with the Results table above.** That table comes from training on all 60,548 reports; this benchmark trains on 5,000. With so few reports the autocoder learns almost nothing from the single original narrative: its row is at the level of always predicting the most common code (0.354, 0.101, 0.077 and 0.058 for the four code types). The gap to the LLM rows is therefore larger here than the gain from rewriting on the full data.
- **Rare codes limit every row.** Of the 1,000 test reports, 40 have a source code that never appears in the 5,000 training reports, and 141 more have one that appears fewer than five times (event: 10 and 47).
- **Training schedule.** Each LLM condition was trained for 60 epochs, then continued from the saved weights for another 60 (a warm start: the optimizer state starts again). The single-narrative condition was stopped at 60 epochs because its validation accuracy had not moved. The model at the last epoch is scored. Accuracy on part of body was still rising at epoch 120 for most conditions, so the table is a snapshot, not a converged result.
- **Uncertainty from the test sample.** A bootstrap over the 1,000 test reports gives 95% intervals of about ±0.02 to ±0.03 around each accuracy. These intervals cover which reports happened to be in the test set; they do not cover the seed-to-seed variation shown above, which is larger.
- **The LLMs write differently.** Mean combined length of the four narratives per report: Claude Sonnet 5.5 297 characters, gpt-5-mini 282, GPT-6 Luna 234, Gemini Helium 173. The share of reports where the source narrative is "Not sure": gpt-5-mini 2%, Claude Sonnet 5.5 8%, GPT-6 Luna 9%, Gemini Helium 11%.

Validation accuracy per epoch for every condition. The red dashed line marks epoch 60, where training was continued from the saved weights:

![Validation accuracy per epoch by narrative condition](benchmark/figures/validation_accuracy.png)

Part of body, the code type on which the conditions differ most:

![Validation accuracy for part of body by narrative condition](benchmark/figures/validation_accuracy_part_of_body.png)

**Models and API cost.** Rewriting the 7,000 reports (training, validation, and test) through each provider's batch interface:

| Model | Model ID | Interface | Cost for 7,000 reports |
|---|---|---|---|
| GPT-6 Luna | `gpt-6-luna` | OpenAI Batch API | about $0.35 |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` | Anthropic Message Batches | about $8 |
| Gemini Helium | `gemini-helium` | Vertex AI batch prediction | about $22, mostly reasoning tokens |

The `gpt-5-mini` narratives are those of the original study (written in October 2025) and were not rewritten again. Models are called by alias, so a later run may reach a different model version.

**Reproduce.** `benchmark/rewrite_batch.py` rewrites a prepared file with one model, `benchmark/train_eval.py` trains one condition and writes its test predictions (`--continue-from` continues a finished run), and `benchmark/score.py` computes the accuracies and bootstrap intervals. Each script's header explains its options.

## Repository contents

| Path | What it is |
|---|---|
| `scripts/prepare_data.py` | Turns the OSHA severe injury CSV into training/validation and test files |
| `scripts/rewrite_narratives.py` | LLM step: adds the four narratives to a prepared file |
| `OIICS_LLM_NN.ipynb` | Builds, trains, and evaluates the autocoder (outputs cleared) |
| `cac_net/` | The autocoder package, adapted from the BLS code |
| `cac_net/data/code_set_complete.csv` | List of valid OIICS codes used as model outputs |
| `data/test_ids.csv` | Report IDs of the 1,000 test reports (IDs only) |
| `benchmark/` | Scripts and figures for the LLM benchmark: batch rewriting with OpenAI, Anthropic, and Vertex AI models, training one condition, scoring |
| `examples/synthetic/` | A small made-up data set (80 synthetic reports) for trying the pipeline; see "Step 2: Try it on synthetic data" |

No real report-level data is included. See "Step 3: Get the OSHA data".

## Limitations

- **Not validated by the agency.** The results are for nationwide OSHA severe injury reports. The method has not been validated by the Virginia Department of Labor and Industry, and it should not be used for official coding without review.
- **OIICS version.** BLS revised OIICS in 2023. The model was trained on reports dated before 2023 and predicts codes from the earlier version (OIICS 2.01). It does not produce codes in the revised structure, and reports from 2023 on are excluded from training and testing.
- **Accuracy is uneven.** Accuracy for event and source codes remains well below that for nature and part of body. The figures are from one training run and one test sample.
- **Dependence on a commercial LLM.** The rewriting step used a proprietary model whose behavior can change or which can be withdrawn. LLM output is not deterministic, so rewritten narratives, and therefore results, will differ somewhat between runs. The LLM can also add or drop details when it rewrites a narrative.
- **Reference codes.** The codes in the OSHA file are treated as correct. Any errors in them affect both training and the reported accuracy.
- **Changing source data.** Because OSHA updates its file, the counts and results from a new download may differ from those reported here.

## Relationship to the BLS autocoder

The `cac_net` package is adapted from the BLS SOII neural autocoder, <https://github.com/USDepartmentofLabor/soii_neural_autocoder>, described in the BLS paper [Deep neural networks for worker injury autocoding](https://www.bls.gov/iif/deep-neural-networks.pdf). The changes made here are the port to Keras 3 and the adaptations listed under Method. This repository is independent work: it is not maintained, reviewed or endorsed by BLS, and it is not an official BLS tool.

## License

The code in this repository is released under the MIT License; see `LICENSE`.

The `cac_net` package is adapted from the BLS SOII neural autocoder, which the U.S. Department of Labor published without a license file. Works of U.S. federal government employees are not subject to copyright in the United States.

No data is included. The severe injury reports are published by OSHA and are downloaded separately (see Step 3).

## Acknowledgement

This work was funded by the Virginia Department of Labor and Industry (VDOLI) through the Mason-DOLI Innovation Lab at George Mason University.

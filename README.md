# OIICS autocoding of severe injury reports with LLM-rewritten narratives

This repository holds the code for a method that assigns OIICS codes (Occupational Injury and Illness Classification System: nature of injury, part of body, event, and source) to OSHA severe injury reports. A large language model first rewrites each report's single narrative into four narratives, and a neural autocoder adapted from the one published by the U.S. Bureau of Labor Statistics (BLS) then predicts the codes.

**This is research code. It is not an official BLS tool.**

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

## Repository contents

| Path | What it is |
|---|---|
| `scripts/prepare_data.py` | Turns the OSHA severe injury CSV into training/validation and test files |
| `scripts/rewrite_narratives.py` | LLM step: adds the four narratives to a prepared file |
| `OIICS_LLM_NN.ipynb` | Builds, trains and evaluates the autocoder (outputs cleared) |
| `cac_net/` | The autocoder package, adapted from the BLS code |
| `cac_net/data/code_set_complete.csv` | List of valid OIICS codes used as model outputs |
| `data/test_ids.csv` | Report IDs of the 1,000 test reports (IDs only) |
| `examples/synthetic/` | A small made-up data set (80 synthetic reports) for trying the pipeline; see "Try it on synthetic data" |

No real report-level data is included. See "Data" below.

## Requirements

- Python 3.9 or later (the original runs used Python 3.9)
- TensorFlow 2 with Keras 3, below Keras 3.14 (the code uses `keras.ops`; it does not run on the TensorFlow 1.8 / Keras 2.1 versions that the original BLS code targets). Keras 3.14 changed `TimeDistributed`, and with it training fails on the second batch with an "Incompatible shapes" error, because the batches have different sequence lengths. Tested with TensorFlow 2.22 and Keras 3.13.2 on Python 3.12.
- NLTK, pandas, NumPy, scikit-learn, joblib, PyYAML, h5py
- Jupyter, to run the notebook
- The `openai` Python package and an OpenAI API key, for the LLM step only
- A GPU is strongly recommended for training

The exact package versions of the original runs were not recorded, so `requirements.txt` gives minimum versions and no exact pins.

## Install

```bash
git clone https://github.com/gmu-cil/oiics-llm-autocoder.git
cd oiics-llm-autocoder
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
```

The notebook downloads the NLTK `punkt_tab` tokenizer data on first run.

## Try it on synthetic data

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

Set `DEMO = True` in the Settings cell and run all cells. The notebook then reads `examples/synthetic/`, uses a much smaller model and trains for 2 epochs; it runs in under a minute on a laptop CPU. The accuracy it prints is meaningless; the demo only shows that the pipeline works. See `examples/synthetic/README.md` for how the data was made.

## Data

The OSHA severe injury reports are published at <https://www.osha.gov/severe-injury-reports>. Download the file from that page (it comes as a ZIP archive; unzip it to get the CSV). The data is not redistributed here. OSHA revises and extends the file over time, so a new download will not be identical to the one used in the original study (which contained reports through 2025 and gave the counts above).

## Run

Run all commands from the repository root.

**1. Prepare the data.**

```bash
python scripts/prepare_data.py --input /path/to/osha_severe_injury.csv
```

This writes `data/sir_train_valid.csv` and `data/sir_test.csv`. The test reports are taken out by the IDs in `data/test_ids.csv` before anything else is split; the script warns if some IDs are no longer in the OSHA file.

**2. Rewrite the narratives with the LLM.**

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

**3. Train and evaluate.**

```bash
jupyter notebook OIICS_LLM_NN.ipynb
```

Run the cells in order. The notebook reads the files from `data/`, trains the model, writes `training_log.csv` and model checkpoints to the working directory and a saved copy of the fitted vectorizers to `cac_net/data/checkpoints/`, and evaluates on the test set. As in the original run, the evaluation uses the model as it is at the end of training, not the best saved checkpoint.

To use the method on your own records, they need the same columns as the prepared files: `ID`, `company_name`, `naics` (6 digits), `final_narrative`, `survey_year`, and, for training or evaluation, the OIICS code columns.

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

No license file is included. The project this code was taken from has no license, and the upstream BLS repository does not include one either, so none has been added here.

## Acknowledgement

This work was funded by the Virginia Department of Labor and Industry (VDOLI) through the Mason-DOLI Innovation Lab at George Mason University.

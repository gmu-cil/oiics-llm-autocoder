# Synthetic example data

**Every report in this folder is made up.** None of it comes from the OSHA severe injury file or from any real incident, employer or place.

The files exist so that the pipeline can be tried end to end in a few minutes, without downloading the OSHA data and without an OpenAI API key. A model trained on them learns nothing useful: the reports are generated from 15 short templates, and the accuracy the notebook prints on them says nothing about the method. For the method's results, see the main README.

## What is here

| File | Rows | What it is |
|---|---|---|
| `synthetic_severe_injury.csv` | 80 | Made-up reports in the column layout of the OSHA severe injury file (`ID`, `EventDate`, `Employer`, `Primary NAICS`, `Final Narrative`, the OIICS codes and titles, and so on) |
| `sir_train_valid.csv` | 64 | Output of `scripts/prepare_data.py` on the file above: 45 reports from 2015-2020 (training) and 19 from 2021-2022 (validation) |
| `sir_test.csv` | 16 | Output of `scripts/prepare_data.py`: a random test sample |
| `sir_train_valid_llm.csv` | 64 | `sir_train_valid.csv` plus the four narrative columns |
| `sir_test_llm.csv` | 16 | `sir_test.csv` plus the four narrative columns |
| `make_synthetic_data.py` | | The script that wrote all of the above |

How the data was made:

- The reports come from hand-written injury scenarios (a finger caught in a press, a fall from a stepladder, heat exhaustion, and so on), with randomly chosen fictional employers, towns and street names. The report IDs are in the 9000000001-9000000080 range, which marks them as synthetic.
- The OIICS codes and their titles are real codes from the OIICS 2.01 classification, all taken from `cac_net/data/code_set_complete.csv`, so that the model's output layers accept them. NAICS codes are real industry codes that fit each scenario.
- The four narratives (`nar_activity`, `nar_event`, `nar_nature`, `nar_source`) in the `*_llm.csv` files are a stand-in for the output of `scripts/rewrite_narratives.py`. They were written from the same templates as the single narrative, not by an LLM. About one report in ten has "Not sure" as its activity, the answer the LLM prompt asks for when the narrative does not say.
- The test set is a random sample (`prepare_data.py --resample-test 16`). The published test IDs in `data/test_ids.csv` refer to real reports and do not apply here.

## Run the demo

From the repository root, after installing the requirements (see the main README):

```bash
jupyter notebook OIICS_LLM_NN.ipynb
```

In the Settings cell, set `DEMO = True`, then run all cells. The notebook reads the files in this folder instead of `data/`, uses a much smaller model and trains for 2 epochs. It ran in under a minute on a laptop CPU. `USE_LLM_NARRATIVES = False` also works in demo mode; it trains on `final_narrative` alone, as in the baseline.

To rebuild the files (for example after changing the scenarios):

```bash
python examples/synthetic/make_synthetic_data.py
```

The script runs `scripts/prepare_data.py` itself, so this also tries out step 1 of the pipeline.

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

## What the data looks like

Three of the 80 synthetic reports, with a few of the columns of `synthetic_severe_injury.csv` (all made up):

| ID | EventDate | Employer | Primary NAICS | Final Narrative | Nature | Part of Body | Event | Source |
|---|---|---|---|---|---|---|---|---|
| 9000000001 | 3/18/2019 | Brambleton Landscaping Corp. | 332999 | While running a punch press, a new hire reached into the die area to straighten a part. The press came down on the right middle finger, amputating the tip. | 1311 | 4422 | 6412 | 3560 |
| 9000000003 | 9/7/2020 | Velmont Metal Works Co. | 238220 | A laborer was replacing a ceiling light while standing on a six-foot stepladder. The ladder shifted and the laborer fell about four feet, fracturing the left wrist. | 111 | 43 | 4331 | 7422 |
| 9000000008 | 10/27/2015 | Larkmoor Roofing Co. | 561730 | An employee was spreading mulch outdoors on a hot afternoon. The employee became dizzy and confused and was taken to the hospital for heat exhaustion. | 1725 | 6 | 531 | 9262 |

The codes are OIICS 2.01 codes. For the first report: 1311 Amputations, 4422 Fingertip(s), 6412 Caught in running equipment or machinery during regular operation, 3560 Presses. The file also has the code titles, the employer's address, hospitalization and amputation flags, and the other OSHA columns. Employer names do not always match the industry code, since both are drawn at random.

The same three reports in the `*_llm.csv` files, with the four narratives that stand in for the LLM step:

| ID | nar_activity | nar_event | nar_nature | nar_source |
|---|---|---|---|---|
| 9000000001 | Operating a metal press and loading parts. | The press cycled while the hand was in the point of operation. | Amputation of the fingertip. | Mechanical press. |
| 9000000003 | Working from a stepladder. | Fell from the stepladder to the floor below. | Fractured wrist. | Stepladder. |
| 9000000008 | Not sure | Became ill from working in the heat. | Heat exhaustion. | Environmental heat. |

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

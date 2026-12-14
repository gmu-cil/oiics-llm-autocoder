#!/usr/bin/env python
"""
Prepare OSHA severe injury reports for the OIICS autocoder.

Input: the severe injury report CSV that OSHA publishes at
https://www.osha.gov/severe-injury-reports (download it yourself; the file
is not redistributed in this repository).

Output (written to --out-dir, default ./data):
    sir_train_valid.csv   reports used for training (2015-2020) and
                          validation (2021-2022)
    sir_test.csv          the 1,000 held-out test reports

Steps, the same as in the original study:
    1. rename the OSHA columns to the names the autocoder expects and add
       survey_year from EventDate;
    2. keep reports dated 2015-2022 (coded with OIICS v2.01) that have a
       6-digit NAICS code;
    3. hold out the test reports listed in data/test_ids.csv (the report IDs
       of the original 1,000-report random sample), before any split by year.

Example:
    python scripts/prepare_data.py --input ~/Downloads/severeinjury.csv
"""
import argparse
import os
import sys

import pandas as pd

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT_DIR = os.path.join(REPO_DIR, 'data')
DEFAULT_TEST_IDS = os.path.join(REPO_DIR, 'data', 'test_ids.csv')
CODE_SET = os.path.join(REPO_DIR, 'cac_net', 'data', 'code_set_complete.csv')

RENAME = {'Employer': 'company_name',
          'Primary NAICS': 'naics',
          'Final Narrative': 'final_narrative',
          'Nature': 'nature_code',
          'Part of Body': 'part_code',
          'Event': 'event_code',
          'Source': 'source_code',
          'Secondary Source': 'sec_source_code'}
STR_COLUMNS = ['ID', 'UPA', 'Primary NAICS', 'Nature', 'Part of Body',
               'Event', 'Source', 'Secondary Source']
STRIP_COLUMNS = ['company_name', 'naics', 'final_narrative', 'nature_code',
                 'part_code', 'event_code', 'source_code', 'sec_source_code']
# code_type used in the code set file for each label column
CODE_TYPES = {'nature_code': 'natu', 'part_code': 'part', 'event_code': 'even',
              'source_code': 'sour', 'sec_source_code': 'sour'}
FIRST_YEAR = 2015  # first year of the OSHA severe injury reports
LAST_YEAR = 2022  # reports from 2023 on use the revised OIICS (v3)


def read_osha_csv(path):
    dtype = {col: str for col in STR_COLUMNS}
    try:
        return pd.read_csv(path, dtype=dtype)
    except UnicodeDecodeError:
        return pd.read_csv(path, dtype=dtype, encoding='cp1252')


def clean(df):
    missing = [col for col in list(RENAME) + ['ID', 'EventDate'] if col not in df.columns]
    if missing:
        sys.exit('The input file is missing expected OSHA columns: %s' % missing)
    df['survey_year'] = pd.to_datetime(df['EventDate'], format='%m/%d/%Y').dt.year
    df = df.rename(columns=RENAME)
    for col in STRIP_COLUMNS:
        df[col] = df[col].fillna('').astype(str).str.strip()
    df['ID'] = df['ID'].astype(str).str.strip()
    n_all = len(df)
    df = df[(df['survey_year'] >= FIRST_YEAR) & (df['survey_year'] <= LAST_YEAR)]
    n_years = len(df)
    df = df[df['naics'].str.len() == 6]
    print('%d reports read; %d dated %d-%d; %d of those with a 6-digit NAICS code'
          % (n_all, n_years, FIRST_YEAR, LAST_YEAR, len(df)))
    return df.reset_index(drop=True)


def drop_unknown_codes(df):
    """ The model can only be trained on codes in the code set shipped with
        this repository. A newer OSHA file may contain a few codes that the
        original file did not; those reports are dropped and counted. """
    code_set = pd.read_csv(CODE_SET, dtype={'code': str})
    keep = pd.Series(True, index=df.index)
    for col, code_type in CODE_TYPES.items():
        valid = set(code_set.loc[code_set['code_type'] == code_type, 'code'])
        if col == 'sec_source_code':
            valid.add('')
        keep &= df[col].isin(valid)
    n_dropped = int((~keep).sum())
    if n_dropped:
        print('%d reports dropped because an OIICS code is not in %s'
              % (n_dropped, os.path.relpath(CODE_SET, REPO_DIR)))
    return df[keep].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True,
                        help='path to the severe injury report CSV downloaded from OSHA')
    parser.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    parser.add_argument('--test-ids', default=DEFAULT_TEST_IDS,
                        help='CSV with an ID column listing the held-out test reports')
    parser.add_argument('--resample-test', type=int, metavar='N', default=None,
                        help='ignore --test-ids and hold out a new random sample of N '
                             'reports (random_state=42). Results will then not be '
                             'comparable with the published test set.')
    args = parser.parse_args()

    df = drop_unknown_codes(clean(read_osha_csv(args.input)))

    if args.resample_test:
        test = df.sample(args.resample_test, random_state=42)
        is_test = df.index.isin(test.index)
    else:
        test_ids = pd.read_csv(args.test_ids, dtype=str)['ID'].str.strip()
        is_test = df['ID'].isin(set(test_ids))
        found = df.loc[is_test, 'ID'].nunique()
        if found < test_ids.nunique():
            print('WARNING: only %d of the %d test IDs were found in the input file. '
                  'OSHA revises the file over time; the test set will be smaller '
                  'than the published one.' % (found, test_ids.nunique()))

    test = df[is_test].reset_index(drop=True)
    train_valid = df[~is_test].reset_index(drop=True)
    n_train = int((train_valid['survey_year'] <= 2020).sum())
    n_valid = int((train_valid['survey_year'] >= 2021).sum())
    print('%d training reports (2015-2020), %d validation reports (2021-%d), %d test reports'
          % (n_train, n_valid, LAST_YEAR, len(test)))

    os.makedirs(args.out_dir, exist_ok=True)
    train_valid_path = os.path.join(args.out_dir, 'sir_train_valid.csv')
    test_path = os.path.join(args.out_dir, 'sir_test.csv')
    train_valid.to_csv(train_valid_path, index=False)
    test.to_csv(test_path, index=False)
    print('wrote %s\nwrote %s' % (train_valid_path, test_path))


if __name__ == '__main__':
    main()

#!/usr/bin/env python
"""
Rewrite each severe injury narrative into four narratives with an LLM.

OSHA severe injury reports carry one free-text field (final_narrative). The
BLS autocoder expects the four narrative questions of the Survey of
Occupational Injuries and Illnesses. This script asks an LLM to answer those
four questions from the single narrative and adds the answers as columns:

    nar_activity   What was the worker doing before the incident occurred?
    nar_event      What happened?
    nar_nature     What was the injury or illness?
    nar_source     What object or substance directly harmed the employee?

The prompt, the JSON response schema and the default model are the ones used
in the original study.

The script makes one API call per report (about 79,000 calls for the full
data set), so try it on a small sample first:

    export OPENAI_API_KEY=...            # never put the key in a file here
    python scripts/rewrite_narratives.py --input data/sir_test.csv \
        --output data/sir_test_llm.csv --limit 20

It is resumable: reports are processed in input order, each result is written
as soon as it arrives, and a restart continues after the last report already
in the output file.
"""
import argparse
import csv
import json
import os
import sys
import time

import pandas as pd

NAR_FIELDS = ['nar_activity', 'nar_event', 'nar_nature', 'nar_source']
DEFAULT_MODEL = 'gpt-5-mini'

# Kept exactly as used in the original study, including its line endings.
PROMPT_TEMPLATE = '''
    We collected the severe injury reports from Occupational Safety and Health Administration (OSHA). \\
    Based on the final narrative: {final_narrative} from the severe injury record, extract the following narratives as an expert working at OSHA.\\
    If not sure, please specify "Not sure".\\
    1. nar_activity: A narrative answering “What was the worker doing before the incident occurred?” \\
    2. nar_event: A narrative answering “What happened?” \\
    3. nar_nature: A narrative answering “What was the injury or illness?” \\
    4. nar_source: A narrative answering “What object or substance directly harmed the employee?”\\
    '''

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "narratives_response",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "nar_activity": {"type": "string"},
                "nar_event": {"type": "string"},
                "nar_nature": {"type": "string"},
                "nar_source": {"type": "string"}
            },
            "required": ["nar_activity", "nar_event", "nar_nature", "nar_source"],
            "additionalProperties": False,
        },
    },
}


def build_prompt(final_narrative):
    return PROMPT_TEMPLATE.replace('{final_narrative}', str(final_narrative))


def get_narratives(client, final_narrative, model, max_retries=5):
    """ Returns a dict with the four narratives. Retries with backoff on API
        errors and on responses that are not the expected JSON. """
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user",
                           "content": [{"type": "text",
                                        "text": build_prompt(final_narrative)}]}],
                response_format=RESPONSE_FORMAT,
                max_completion_tokens=5000)
            content = json.loads(response.choices[0].message.content)
            return {field: content[field] for field in NAR_FIELDS}
        except Exception as e:
            wait = 2 ** attempt
            print('attempt %d failed (%s: %s); retrying in %ds'
                  % (attempt + 1, type(e).__name__, e, wait), file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError('no valid response after %d attempts' % max_retries)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True,
                        help='CSV from prepare_data.py (needs ID and final_narrative columns)')
    parser.add_argument('--output', required=True,
                        help='CSV to write; the input columns plus the four narratives')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--limit', type=int, default=None,
                        help='only process the next N reports not yet in the output')
    args = parser.parse_args()

    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        sys.exit('Set the OPENAI_API_KEY environment variable first.')
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    df = pd.read_csv(args.input, dtype=str, na_filter=False)
    fieldnames = list(df.columns) + NAR_FIELDS

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    has_output = os.path.exists(args.output) and os.path.getsize(args.output) > 0
    n_done = 0
    if has_output:
        done_ids = list(pd.read_csv(args.output, dtype=str, na_filter=False)['ID'])
        n_done = len(done_ids)
        if done_ids != list(df['ID'].iloc[:n_done]):
            sys.exit('%s does not match the start of %s; use a different --output'
                     % (args.output, args.input))
        print('%d reports already in %s; continuing after them' % (n_done, args.output))
    todo = df.iloc[n_done:]
    if args.limit:
        todo = todo.head(args.limit)
    print('%d reports to process with %s' % (len(todo), args.model))

    write_header = not has_output
    with open(args.output, 'a', newline='', encoding='utf-8') as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for n, row in enumerate(todo.to_dict(orient='records'), start=1):
            row.update(get_narratives(client, row['final_narrative'], args.model))
            writer.writerow(row)
            f_out.flush()
            if n % 100 == 0:
                print('%d / %d done' % (n, len(todo)))
    print('finished; output in %s' % args.output)


if __name__ == '__main__':
    main()

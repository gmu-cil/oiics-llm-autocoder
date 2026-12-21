#!/usr/bin/env python
"""
Rewrite severe injury narratives with different LLMs, for the model benchmark.

Every model gets the same prompt and the same four-field JSON schema as the
original study (both imported from scripts/rewrite_narratives.py) and runs at
its default sampling and reasoning settings. Requests go through each
provider's batch interface, which costs about half the standard price:

    openai      OpenAI Batch API            needs OPENAI_API_KEY
    anthropic   Anthropic Message Batches   needs ANTHROPIC_API_KEY
    vertex      Vertex AI batch prediction  needs the gcloud CLI, logged in,
                                            plus --project and --bucket

Reports that come back missing or malformed from the batch are then requested
directly. The batch id is stored in a state file next to the
output, so the command can be stopped and run again: it picks up the same
batch instead of submitting a new one.

Example:
    python benchmark/rewrite_batch.py --provider anthropic \
        --model claude-sonnet-5-5 --input data/sir_test.csv \
        --output data/bench/test_claude-sonnet-5-5.csv

The output has the input columns plus the four narratives, in input order. A
<output>.usage.json file records token counts.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from rewrite_narratives import NAR_FIELDS, RESPONSE_FORMAT, build_prompt  # noqa: E402

MAX_OUTPUT_TOKENS = 5000  # as in the original study
JSON_SCHEMA = RESPONSE_FORMAT['json_schema']['schema']
VERTEX_SCHEMA = {'type': 'OBJECT',
                 'properties': {f: {'type': 'STRING'} for f in NAR_FIELDS},
                 'required': NAR_FIELDS, 'propertyOrdering': NAR_FIELDS}


def parse(text):
    """ The four narratives from a JSON response, or None if it is not valid. """
    try:
        content = json.loads(text)
        out = {f: content[f] for f in NAR_FIELDS}
    except Exception:
        return None
    return out if all(isinstance(v, str) for v in out.values()) else None


USAGE_LOCK = threading.Lock()


def add_usage(usage, n_in, n_out, n_reasoning=0):
    with USAGE_LOCK:
        usage['input_tokens'] += n_in or 0
        usage['output_tokens'] += n_out or 0
        usage['reasoning_tokens'] += n_reasoning or 0


def retrying(fn, tries=5):
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:
            print('attempt %d failed (%s: %s)' % (attempt + 1, type(e).__name__, str(e)[:200]),
                  file=sys.stderr)
            time.sleep(2 ** attempt)
    return None


# ------------------------------------------------------------------ OpenAI ---

def openai_body(prompt, model):
    return {'model': model,
            'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}],
            'response_format': RESPONSE_FORMAT,
            'max_completion_tokens': MAX_OUTPUT_TOKENS}


def openai_usage(usage, u):
    details = u.get('completion_tokens_details') or {}
    add_usage(usage, u.get('prompt_tokens'), u.get('completion_tokens'),
              details.get('reasoning_tokens'))


def openai_batch(prompts, model, state, save_state, usage, poll):
    from openai import OpenAI
    client = OpenAI()
    if 'batch_id' not in state:
        path = state['path'] + '.requests.jsonl'
        with open(path, 'w', encoding='utf-8') as f:
            for cid, prompt in prompts.items():
                f.write(json.dumps({'custom_id': cid, 'method': 'POST',
                                    'url': '/v1/chat/completions',
                                    'body': openai_body(prompt, model)}) + '\n')
        with open(path, 'rb') as f:
            upload = client.files.create(file=f, purpose='batch')
        batch = client.batches.create(input_file_id=upload.id,
                                      endpoint='/v1/chat/completions',
                                      completion_window='24h')
        os.remove(path)
        state['batch_id'] = batch.id
        save_state()
        print('submitted batch %s (%d requests)' % (batch.id, len(prompts)))
    while True:
        batch = client.batches.retrieve(state['batch_id'])
        if batch.status in ('completed', 'failed', 'expired', 'cancelled'):
            break
        if state.get('give_up_at') and time.time() > state['give_up_at']:
            print('batch not finished in time; cancelling it and collecting what is done')
            client.batches.cancel(state['batch_id'])
            state.pop('give_up_at')
        print('batch %s: %s' % (batch.status, batch.request_counts))
        time.sleep(poll)
    results = {}
    if batch.output_file_id:
        for line in client.files.content(batch.output_file_id).text.splitlines():
            item = json.loads(line)
            body = (item.get('response') or {}).get('body') or {}
            if body.get('choices'):
                openai_usage(usage, body.get('usage') or {})
                results[item['custom_id']] = parse(body['choices'][0]['message'].get('content'))
    return results


def openai_direct(prompt, model, usage):
    from openai import OpenAI
    response = OpenAI().chat.completions.create(**openai_body(prompt, model))
    openai_usage(usage, response.usage.model_dump())
    return parse(response.choices[0].message.content)


# --------------------------------------------------------------- Anthropic ---

def anthropic_params(prompt, model):
    return {'model': model, 'max_tokens': MAX_OUTPUT_TOKENS,
            'messages': [{'role': 'user', 'content': prompt}],
            'output_config': {'format': {'type': 'json_schema', 'schema': JSON_SCHEMA}}}


def anthropic_result(message, usage):
    add_usage(usage, message.usage.input_tokens, message.usage.output_tokens)
    if message.stop_reason != 'end_turn':
        return None
    return parse(next((b.text for b in message.content if b.type == 'text'), ''))


def anthropic_batch(prompts, model, state, save_state, usage, poll):
    import anthropic
    client = anthropic.Anthropic()
    if 'batch_id' not in state:
        batch = client.messages.batches.create(
            requests=[{'custom_id': cid, 'params': anthropic_params(prompt, model)}
                      for cid, prompt in prompts.items()])
        state['batch_id'] = batch.id
        save_state()
        print('submitted batch %s (%d requests)' % (batch.id, len(prompts)))
    while True:
        batch = client.messages.batches.retrieve(state['batch_id'])
        if batch.processing_status == 'ended':
            break
        print('batch %s: %s' % (batch.processing_status, batch.request_counts))
        time.sleep(poll)
    results = {}
    for item in client.messages.batches.results(state['batch_id']):
        if item.result.type == 'succeeded':
            results[item.custom_id] = anthropic_result(item.result.message, usage)
    return results


def anthropic_direct(prompt, model, usage):
    import anthropic
    message = anthropic.Anthropic().messages.create(**anthropic_params(prompt, model))
    return anthropic_result(message, usage)


# ------------------------------------------------------------------ Vertex ---

def gcloud(*args):
    return subprocess.run(['gcloud'] + list(args), check=True,
                          capture_output=True, text=True).stdout.strip()


def vertex_request(prompt):
    return {'contents': [{'role': 'user', 'parts': [{'text': prompt}]}],
            'generationConfig': {'responseMimeType': 'application/json',
                                 'responseSchema': VERTEX_SCHEMA,
                                 'maxOutputTokens': MAX_OUTPUT_TOKENS}}


def vertex_result(response, usage):
    u = response.get('usageMetadata') or {}
    add_usage(usage, u.get('promptTokenCount'),
              (u.get('candidatesTokenCount') or 0) + (u.get('thoughtsTokenCount') or 0),
              u.get('thoughtsTokenCount'))
    try:
        parts = response['candidates'][0]['content']['parts']
    except (KeyError, IndexError):
        return None
    return parse(''.join(p.get('text', '') for p in parts if not p.get('thought')))


def vertex_batch(prompts, model, state, save_state, usage, poll, project, bucket, location):
    import requests
    api = 'https://aiplatform.googleapis.com/v1/projects/%s/locations/%s' % (project, location)
    headers = lambda: {'Authorization': 'Bearer ' + gcloud('auth', 'print-access-token')}
    if 'job' not in state:
        prefix = 'gs://%s/oiics_bench/%s_%d' % (bucket, os.path.basename(state['path']),
                                                int(time.time()))
        local = state['path'] + '.requests.jsonl'
        with open(local, 'w', encoding='utf-8') as f:
            for cid, prompt in prompts.items():
                f.write(json.dumps({'key': cid, 'request': vertex_request(prompt)}) + '\n')
        gcloud('storage', 'cp', local, prefix + '/input.jsonl')
        os.remove(local)
        job = requests.post(api + '/batchPredictionJobs', headers=headers(), json={
            'displayName': 'oiics-bench',
            'model': 'publishers/google/models/' + model,
            'inputConfig': {'instancesFormat': 'jsonl',
                            'gcsSource': {'uris': [prefix + '/input.jsonl']}},
            'outputConfig': {'predictionsFormat': 'jsonl',
                             'gcsDestination': {'outputUriPrefix': prefix + '/output'}}})
        if job.status_code != 200:
            sys.exit('batch job not accepted: %s' % job.text[:500])
        state['job'] = job.json()['name']
        state['prefix'] = prefix
        save_state()
        print('submitted %s (%d requests)' % (state['job'], len(prompts)))
    done = ('JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED',
            'JOB_STATE_EXPIRED', 'JOB_STATE_PARTIALLY_SUCCEEDED')
    host = api.split('/v1/')[0]
    while True:
        job = requests.get('%s/v1/%s' % (host, state['job']), headers=headers()).json()
        if job.get('state') in done:
            break
        print('job %s' % job.get('state'))
        time.sleep(poll)
    print('job ended: %s %s' % (job.get('state'), job.get('error', '')))
    by_prompt = {prompt: cid for cid, prompt in prompts.items()}
    results = {}
    listing = subprocess.run(['gcloud', 'storage', 'ls', state['prefix'] + '/output/**'],
                             capture_output=True, text=True).stdout.split()
    for uri in listing:
        if not uri.endswith('.jsonl'):
            continue
        for line in gcloud('storage', 'cat', uri).splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            cid = item.get('key')
            if cid is None:  # fall back to matching on the echoed prompt
                try:
                    cid = by_prompt.get(item['request']['contents'][0]['parts'][0]['text'])
                except (KeyError, IndexError):
                    cid = None
            if cid is not None and item.get('response'):
                results[cid] = vertex_result(item['response'], usage)
    # the request and result files hold report narratives; do not leave them
    # behind (kept only when most results could not be read, for inspection)
    if len(results) >= 0.9 * len(prompts):
        subprocess.run(['gcloud', 'storage', 'rm', '-r', state['prefix']], capture_output=True)
    else:
        print('only %d results read; batch files kept at %s' % (len(results), state['prefix']))
    return results


def vertex_direct(prompt, model, usage, project, location):
    import requests
    url = ('https://aiplatform.googleapis.com/v1/projects/%s/locations/%s/publishers/google/'
           'models/%s:generateContent' % (project, location, model))
    response = requests.post(url, json=vertex_request(prompt), timeout=300, headers={
        'Authorization': 'Bearer ' + gcloud('auth', 'print-access-token')})
    response.raise_for_status()
    return vertex_result(response.json(), usage)


# -------------------------------------------------------------------- main ---

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--provider', required=True, choices=['openai', 'anthropic', 'vertex'])
    parser.add_argument('--model', required=True)
    parser.add_argument('--input', required=True, help='CSV with a final_narrative column')
    parser.add_argument('--output', required=True)
    parser.add_argument('--project', help='Google Cloud project id (vertex)')
    parser.add_argument('--bucket', help='Cloud Storage bucket for batch files (vertex)')
    parser.add_argument('--location', default='global', help='Vertex AI location')
    parser.add_argument('--poll', type=int, default=60, help='seconds between status checks')
    parser.add_argument('--max-wait-hours', type=float, default=None,
                        help='openai only: cancel the batch after this long and request '
                             'the unfinished reports directly')
    parser.add_argument('--workers', type=int, default=8,
                        help='direct requests made at the same time')
    parser.add_argument('--limit', type=int, default=None, help='only the first N reports')
    args = parser.parse_args()
    if args.provider == 'vertex' and not (args.project and args.bucket):
        sys.exit('--project and --bucket are required for the vertex provider')

    df = pd.read_csv(args.input, dtype=str, na_filter=False)
    if args.limit:
        df = df.head(args.limit)
    prompts = {'r%d' % i: build_prompt(text) for i, text in enumerate(df['final_narrative'])}

    state_path = args.output + '.state.json'
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    if state and (state.get('model') != args.model or state.get('n') != len(prompts)):
        sys.exit('%s belongs to a different run; remove it or change --output' % state_path)
    state.update({'path': args.output, 'model': args.model, 'n': len(prompts)})
    if args.max_wait_hours and 'batch_id' not in state:
        state['give_up_at'] = time.time() + args.max_wait_hours * 3600

    def save_state():
        os.makedirs(os.path.dirname(os.path.abspath(state_path)), exist_ok=True)
        json.dump(state, open(state_path, 'w'))

    usage = {'input_tokens': 0, 'output_tokens': 0, 'reasoning_tokens': 0}
    if args.provider == 'openai':
        results = openai_batch(prompts, args.model, state, save_state, usage, args.poll)
        direct = lambda p: openai_direct(p, args.model, usage)
    elif args.provider == 'anthropic':
        results = anthropic_batch(prompts, args.model, state, save_state, usage, args.poll)
        direct = lambda p: anthropic_direct(p, args.model, usage)
    else:
        results = vertex_batch(prompts, args.model, state, save_state, usage, args.poll,
                               args.project, args.bucket, args.location)
        direct = lambda p: vertex_direct(p, args.model, usage, args.project, args.location)
    batch_usage = dict(usage)

    missing = [cid for cid in prompts if not results.get(cid)]
    print('%d of %d reports came back from the batch; requesting %d directly'
          % (len(prompts) - len(missing), len(prompts), len(missing)))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for cid, result in zip(missing, pool.map(
                lambda cid: retrying(lambda: direct(prompts[cid])), missing)):
            results[cid] = result
    failed = [cid for cid in prompts if not results.get(cid)]

    for field in NAR_FIELDS:
        df[field] = [(results.get('r%d' % i) or {}).get(field, '') for i in range(len(df))]
    df.to_csv(args.output, index=False)
    json.dump({'provider': args.provider, 'model': args.model, 'reports': len(prompts),
               'from_batch': len(prompts) - len(missing), 'requested_directly': len(missing),
               'failed': len(failed), 'batch_tokens': batch_usage,
               'direct_tokens': {k: usage[k] - batch_usage[k] for k in usage}},
              open(args.output + '.usage.json', 'w'), indent=1)
    os.remove(state_path) if os.path.exists(state_path) else None
    print('wrote %s (%d reports, %d without a valid response)'
          % (args.output, len(df), len(failed)))


if __name__ == '__main__':
    main()

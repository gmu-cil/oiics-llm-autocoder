#!/usr/bin/env python
"""
Build the small SYNTHETIC data set in examples/synthetic/.

Everything this script writes is made up. The reports are generated from the
hand-written injury scenarios below, with fictional employers, towns,
addresses and report IDs. No record of the real OSHA file is copied,
edited or paraphrased. Only the layout follows the real file: the same
column names and value formats, and OIICS codes taken from the public code
list in cac_net/data/code_set_complete.csv.

The data is only meant to let the pipeline run end to end in a few minutes
on a laptop. A model trained on it learns nothing useful, and its accuracy
says nothing about the method.

Outputs (in examples/synthetic/):
    synthetic_severe_injury.csv   80 reports in the layout of the OSHA file
    sir_train_valid.csv           written by scripts/prepare_data.py
    sir_test.csv                  written by scripts/prepare_data.py
    sir_train_valid_llm.csv       the same reports plus four narratives
    sir_test_llm.csv              the same reports plus four narratives

The four narratives in the *_llm.csv files stand in for the output of
scripts/rewrite_narratives.py, so the demo needs no API key. They are
written from the same templates as the single narrative, not by an LLM.

Run from the repository root:
    python examples/synthetic/make_synthetic_data.py
"""
import os
import random
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(os.path.dirname(HERE))
RAW_FILE = os.path.join(HERE, 'synthetic_severe_injury.csv')
CODE_SET = os.path.join(REPO_DIR, 'cac_net', 'data', 'code_set_complete.csv')

N_REPORTS = 80
N_TEST = 16
SEED = 2026

COLUMNS = ['ID', 'UPA', 'EventDate', 'Employer', 'Address1', 'Address2', 'City',
           'State', 'Zip', 'Latitude', 'Longitude', 'Primary NAICS',
           'Hospitalized', 'Amputation', 'Inspection', 'Final Narrative',
           'Nature', 'NatureTitle', 'Part of Body', 'Part of Body Title',
           'Event', 'EventTitle', 'Source', 'SourceTitle', 'Secondary Source',
           'Secondary Source Title', 'FederalState']
NAR_FIELDS = ['nar_activity', 'nar_event', 'nar_nature', 'nar_source']

# OIICS v2.01 titles for the codes used below (public classification text).
NATURE_TITLES = {
    '111': 'Fractures', '132': 'Cuts, lacerations', '160': 'Intracranial injuries, unspecified',
    '1311': 'Amputations', '1520': 'Heat (thermal) burns, unspecified',
    '1725': 'Heat exhaustion, prostration', '1971': 'Crushing injuries'}
PART_TITLES = {
    '4422': 'Fingertip(s)', '4429': 'Finger(s), fingernail(s), n.e.c.',
    '4420': 'Finger(s), fingernail(s), unspecified', '43': 'Wrist(s)',
    '899': 'Multiple body parts, n.e.c.', '341': 'Hip(s)', '52': 'Ankle(s)',
    '530': 'Foot (feet), unspecified', '6': 'BODY SYSTEMS', '423': 'Forearm(s)', '111': 'Brain',
    '532': 'Toes(s), toenail(s)', '440': 'Hand(s), unspecified', '513': 'Lower leg(s)'}
EVENT_TITLES = {
    '6412': 'Caught in running equipment or machinery during regular operation',
    '6411': 'Caught in running equipment or machinery during maintenance, cleaning',
    '4331': 'Other fall to lower level less than 6 feet',
    '4332': 'Other fall to lower level 6 to 10 feet',
    '422': 'Fall on same level due to slipping',
    '4213': 'Fall on same level due to tripping over an object',
    '2443': 'Pedestrian struck by vehicle backing up in nonroadway area',
    '531': 'Exposure to environmental heat', '533': 'Contact with hot objects or substances',
    '6239': 'Struck by falling object or equipment, n.e.c.',
    '6311': 'Struck against moving part of machinery or equipment',
    '642': 'Compressed or pinched by shifting objects or equipment',
    '6252': 'Injured by slipping or swinging object held by injured worker'}
SOURCE_TITLES = {
    '3560': 'Presses, except printing, unspecified', '3421': 'Conveyors-belt',
    '7422': 'Step ladders', '6540': 'Roofs, unspecified', '6629': 'Floor, n.e.c.',
    '2114': 'Boxes, crates, cartons', '8621': 'Forklift, order picker, platform truck-powered',
    '9262': 'Heat-environmental', '5221': 'Fats, oils, cooking greases',
    '3326': 'Ranges, cooking ovens, grills, toasters, food warmers',
    '4133': 'Beams-unattached metal', '3573': 'Table saws', '3711': 'Food slicers',
    '8623': 'Pallet jack-powered', '7242': 'Hand grinders-powered',
    '6340': 'Scaffolds-staging, unspecified', '740': 'Ladders, unspecified'}

# Hand-written scenarios. Each has codes (nature, part, event, source,
# secondary source or ''), a few NAICS codes for the kind of workplace, one or
# two wordings of the single narrative, and the four narratives an LLM would
# be expected to extract. {w} is the worker, {s} a side (left/right).
SCENARIOS = [
    dict(codes=('1311', '4422', '6412', '3560', ''), naics=['332119', '336370', '332999'],
         final=['{W} was feeding sheet metal blanks into a mechanical press when the ram cycled and caught the tip of the {s} index finger. The fingertip was amputated.',
                'While running a punch press, {w} reached into the die area to straighten a part. The press came down on the {s} middle finger, amputating the tip.'],
         nar=('Operating a metal press and loading parts.', 'The press cycled while the hand was in the point of operation.',
              'Amputation of the fingertip.', 'Mechanical press.')),
    dict(codes=('1311', '4429', '6411', '3421', ''), naics=['311612', '493110', '322211'],
         final=['{W} was cleaning product residue from a belt conveyor that had not been locked out. The {s} hand was pulled into the tail pulley and two fingers were amputated.',
                'During a cleaning shift, {w} tried to clear a jam on a running belt conveyor. A finger on the {s} hand was caught at the pinch point and partially amputated.'],
         nar=('Cleaning or clearing a jam on a conveyor.', 'Hand was drawn into a pinch point of the running conveyor.',
              'Finger amputation.', 'Belt conveyor.')),
    dict(codes=('111', '43', '4331', '7422', ''), naics=['238220', '238160', '561720'],
         final=['{W} was replacing a ceiling light while standing on a six-foot stepladder. The ladder shifted and {w2} fell about four feet, fracturing the {s} wrist.',
                'While painting a hallway, {w} stepped down from the second rung of a stepladder, lost balance and fell to the floor, breaking the {s} wrist.'],
         nar=('Working from a stepladder.', 'Fell from the stepladder to the floor below.',
              'Fractured wrist.', 'Stepladder.')),
    dict(codes=('111', '899', '4332', '6540', '740'), naics=['238160', '236118'],
         final=['{W} was carrying shingles near the edge of a residential roof and slipped on loose granules. {W2} fell about eight feet to the ground and fractured several ribs and the {s} arm.',
                'A roofer stepped off the end of a ladder onto a low-slope roof, lost footing and fell roughly nine feet, suffering fractures to the pelvis and {s} leg.'],
         nar=('Working on a roof.', 'Slipped and fell from the roof to the ground.',
              'Multiple fractures.', 'Roof.')),
    dict(codes=('111', '341', '422', '6629', ''), naics=['445110', '722511', '623110'],
         final=['Carrying a tray of clean dishes back to the line, {w} stepped on standing water near the dish machine, slipped and landed hard on the {s} hip, which was fractured.',
                'While restocking shelves, {w} slipped on spilled liquid in the aisle, fell onto the {s} side and broke a hip.'],
         nar=('Carrying items across the work area.', 'Slipped on a wet floor and fell.',
              'Hip fracture.', 'Wet floor.')),
    dict(codes=('111', '52', '4213', '2114', ''), naics=['493110', '455219', '424490'],
         final=['{W} was pulling an order in the warehouse and tripped over an empty carton left in the aisle, fracturing the {s} ankle.',
                'Carrying a box to the loading dock, {w} tripped over a stack of flattened boxes and fell, breaking the {s} ankle.'],
         nar=('Walking in a warehouse aisle while handling boxes.', 'Tripped over a box on the floor and fell.',
              'Ankle fracture.', 'Box or carton on the floor.')),
    dict(codes=('111', '530', '2443', '8621', ''), naics=['493110', '424410', '484110'],
         final=['{W} was walking across the loading dock when a forklift backing out of a trailer ran over the {s} foot, fracturing several bones.',
                'A forklift operator reversed without seeing {w}, who was standing behind the truck. The rear wheel rolled over the {s} foot and broke it.'],
         nar=('Walking or standing on the dock near a forklift.', 'A backing forklift ran over the foot.',
              'Fractured foot.', 'Forklift.')),
    dict(codes=('1725', '6', '531', '9262', ''), naics=['238910', '561730', '111219'],
         final=['{W} was spreading mulch outdoors on a hot afternoon. {W2} became dizzy and confused and was taken to the hospital for heat exhaustion.',
                'After several hours of digging a trench in high heat, {w} collapsed and was hospitalized for heat exhaustion.'],
         nar=('Doing manual work outdoors in hot weather.', 'Became ill from working in the heat.',
              'Heat exhaustion.', 'Environmental heat.')),
    dict(codes=('1520', '423', '533', '5221', '3326'), naics=['722513', '311919', '722511'],
         final=['{W} was draining a fryer to change the oil when the hose came loose and hot oil splashed onto the {s} forearm, causing burns.',
                'While moving a pot of hot cooking oil off the stove, {w} slipped and spilled oil on the {s} forearm, which was burned.'],
         nar=('Changing or moving hot cooking oil.', 'Hot oil spilled onto the arm.',
              'Thermal burns.', 'Hot cooking oil.')),
    dict(codes=('160', '111', '6239', '4133', ''), naics=['238120', '423510', '332312'],
         final=['{W} was guiding a load of steel beams being lifted overhead when one slid out of the rigging and struck {w2} on the head. {W2} was hospitalized with a head injury.',
                'A short steel beam fell from a storage rack and struck {w} on the head, causing a brain injury.'],
         nar=('Working near steel beams being lifted or stored.', 'A falling steel beam struck the head.',
              'Head and brain injury.', 'Steel beam.')),
    dict(codes=('1311', '4420', '6311', '3573', ''), naics=['321918', '337110', '238350'],
         final=['{W} was ripping a board on a table saw without the blade guard. The {s} hand slipped into the blade and a finger was amputated.',
                'While cutting trim on a table saw, {w} pushed the piece by hand, contacted the blade and amputated part of the {s} thumb.'],
         nar=('Cutting wood on a table saw.', 'Hand contacted the moving saw blade.',
              'Finger amputation.', 'Table saw.')),
    dict(codes=('132', '4422', '6412', '3711', ''), naics=['445240', '311612', '722511'],
         final=['{W} was slicing deli meat when the {s} hand slid off the product and into the slicer blade, cutting the fingertip deeply.',
                'Using a meat slicer, {w} reached past the guard and lacerated the tip of the {s} ring finger.'],
         nar=('Slicing food on a slicer.', 'Hand contacted the slicer blade.',
              'Laceration of the fingertip.', 'Food slicer.')),
    dict(codes=('111', '532', '642', '8623', ''), naics=['424410', '493110', '445110'],
         final=['{W} was moving a loaded pallet with a powered pallet jack and the load shifted, pinning the {s} foot against the rack and breaking two toes.',
                'While backing a powered pallet jack into a trailer, {w} caught the {s} foot between the jack and the wall, fracturing a toe.'],
         nar=('Operating a powered pallet jack.', 'Foot was pinched by the pallet jack.',
              'Fractured toes.', 'Powered pallet jack.')),
    dict(codes=('132', '440', '6252', '7242', ''), naics=['332710', '811310', '238120'],
         final=['{W} was grinding a weld with a handheld grinder when the disc caught and the grinder kicked back into the {s} hand, causing a deep cut.',
                'The grinder that {w} was using to smooth a steel edge jumped and the guard-less disc cut the back of the {s} hand.'],
         nar=('Grinding metal with a hand grinder.', 'The grinder kicked back into the hand.',
              'Laceration of the hand.', 'Powered hand grinder.')),
    dict(codes=('111', '513', '4332', '6340', ''), naics=['238140', '236220', '238170'],
         final=['{W} was laying block from a scaffold about seven feet high when a plank shifted and {w2} fell, fracturing the {s} lower leg.',
                'A worker on a mobile scaffold stepped backward off the work platform and fell about eight feet, breaking the {s} shin.'],
         nar=('Working on a scaffold.', 'Fell from the scaffold to the ground.',
              'Fractured lower leg.', 'Scaffold.')),
]

WORKERS = [('an employee', 'the employee'), ('a laborer', 'the laborer'),
           ('a temporary worker', 'the worker'), ('a machine operator', 'the operator'),
           ('a crew member', 'the crew member'), ('a new hire', 'the employee')]

# Fictional employers, towns and streets.
NAME_A = ['Pinecrest', 'Larkmoor', 'Quillfield', 'Brambleton', 'Harrowgate', 'Ostrander',
          'Velmont', 'Kestrel Bay', 'Thistlewood', 'Corvane', 'Duskwater', 'Marlowe Creek']
NAME_B = ['Fabrication', 'Foods', 'Builders', 'Logistics', 'Roofing', 'Market', 'Woodworks',
          'Landscaping', 'Distribution', 'Metal Works', 'Kitchen', 'Contracting']
NAME_C = ['LLC', 'Inc.', 'Co.', 'Group', 'Corp.']
TOWNS = ['QUELLMOOR', 'GLENHOLLOW', 'REDFERN', 'ASHCOMBE', 'WILLOWMERE', 'STONEBRIDGE FALLS',
         'BRIARWICK', 'FENMORE']
STATES = ['TEXAS', 'FLORIDA', 'OHIO', 'GEORGIA', 'ILLINOIS', 'PENNSYLVANIA', 'MISSOURI',
          'ALABAMA', 'NEW JERSEY', 'WISCONSIN']
STREETS = ['Example Way', 'Sample Road', 'Placeholder Ave', 'Demo Street', 'Synthetic Blvd']


def fill(template, worker, side):
    w, w2 = worker
    text = template.replace('{W}', w[0].upper() + w[1:]).replace('{w}', w)
    text = text.replace('{W2}', w2[0].upper() + w2[1:]).replace('{w2}', w2)
    return text.replace('{s}', side)


def check_codes():
    code_set = pd.read_csv(CODE_SET, dtype={'code': str})
    valid = {t: set(code_set.loc[code_set['code_type'] == t, 'code']) for t in code_set['code_type'].unique()}
    for sc in SCENARIOS:
        nature, part, event, source, sec = sc['codes']
        assert nature in valid['natu'] and part in valid['part'] and event in valid['even'], sc['codes']
        assert source in valid['sour'] and (sec == '' or sec in valid['sour']), sc['codes']


def make_reports():
    rng = random.Random(SEED)
    # 2015-2020 for training, 2021-2022 for validation, roughly 70/30
    years = [rng.randint(2015, 2020) for _ in range(56)] + [rng.randint(2021, 2022) for _ in range(24)]
    rng.shuffle(years)
    rows, nars = [], []
    for i in range(N_REPORTS):
        sc = SCENARIOS[i % len(SCENARIOS)]
        worker = rng.choice(WORKERS)
        side = rng.choice(['left', 'right'])
        nature, part, event, source, sec = sc['codes']
        report_id = str(9000000001 + i)  # 10 digits, the 9000... range marks them as synthetic
        year = years[i]
        hosp = '0.00' if nature == '1311' and rng.random() < 0.6 else '1.00'
        amp = '1.00' if nature == '1311' else '0.00'
        rows.append({
            'ID': report_id,
            'UPA': str(rng.randint(9000000, 9999999)),
            'EventDate': '%d/%d/%d' % (rng.randint(1, 12), rng.randint(1, 28), year),
            'Employer': '%s %s %s' % (rng.choice(NAME_A), rng.choice(NAME_B), rng.choice(NAME_C)),
            'Address1': '%d %s' % (rng.randint(100, 9900), rng.choice(STREETS)),
            'Address2': '',
            'City': rng.choice(TOWNS),
            'State': rng.choice(STATES),
            'Zip': '%05d' % rng.randint(10000, 99999),
            'Latitude': '%.2f' % rng.uniform(30.0, 45.0),
            'Longitude': '%.2f' % rng.uniform(-100.0, -75.0),
            'Primary NAICS': rng.choice(sc['naics']),
            'Hospitalized': hosp,
            'Amputation': amp,
            'Inspection': str(rng.randint(9000000, 9999999)) if rng.random() < 0.35 else '',
            'Final Narrative': fill(rng.choice(sc['final']), worker, side),
            'Nature': nature, 'NatureTitle': NATURE_TITLES[nature],
            'Part of Body': part, 'Part of Body Title': PART_TITLES[part],
            'Event': event, 'EventTitle': EVENT_TITLES[event],
            'Source': source, 'SourceTitle': SOURCE_TITLES[source],
            'Secondary Source': sec, 'Secondary Source Title': SOURCE_TITLES.get(sec, ''),
            'FederalState': '1',
        })
        activity, event_text, nature_text, source_text = sc['nar']
        if rng.random() < 0.1:
            activity = 'Not sure'  # the LLM answers "Not sure" when the narrative does not say
        nars.append({'ID': report_id, 'nar_activity': activity, 'nar_event': event_text,
                     'nar_nature': nature_text, 'nar_source': source_text})
    return pd.DataFrame(rows, columns=COLUMNS), pd.DataFrame(nars)


def main():
    check_codes()
    reports, narratives = make_reports()
    reports.to_csv(RAW_FILE, index=False)
    print('wrote %s (%d synthetic reports)' % (os.path.relpath(RAW_FILE, REPO_DIR), len(reports)))

    # Step 1 of the pipeline, unchanged: the test set is a random sample here,
    # because the published test IDs refer to real reports.
    subprocess.run([sys.executable, os.path.join(REPO_DIR, 'scripts', 'prepare_data.py'),
                    '--input', RAW_FILE, '--out-dir', HERE,
                    '--resample-test', str(N_TEST)], check=True)

    # Stand-in for step 2 (scripts/rewrite_narratives.py): add the four
    # pre-written narratives in the same column layout as that script.
    for name in ['sir_train_valid', 'sir_test']:
        prepared = pd.read_csv(os.path.join(HERE, name + '.csv'), dtype=str, na_filter=False)
        with_nar = prepared.merge(narratives, on='ID', how='left', validate='one_to_one')
        assert with_nar[NAR_FIELDS].notna().all().all()
        out = os.path.join(HERE, name + '_llm.csv')
        with_nar.to_csv(out, index=False)
        print('wrote %s (%d reports)' % (os.path.relpath(out, REPO_DIR), len(with_nar)))


if __name__ == '__main__':
    main()

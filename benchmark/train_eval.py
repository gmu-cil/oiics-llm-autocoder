#!/usr/bin/env python
"""
Train the autocoder on one set of narratives and predict the test reports.

Used for the model benchmark: the same script, seed and hyperparameters are
run once per condition (the single original narrative, or the four narratives
written by one LLM). The model, optimizer and batch size are those of
OIICS_LLM_NN.ipynb. What differs from the notebook:

  - Each test report is predicted exactly once (the notebook's evaluation
    draws batches from a looping generator), and the predicted codes are
    written to a file for benchmark/score.py.
  - Validation uses every validation report, the same ones each epoch.
  - The benchmark trains on 5,000 reports, so an epoch has 12 times fewer
    steps than in the full-data study, and validation loss stops falling
    long before accuracy stops rising. The notebook's callbacks (halve the
    learning rate and stop early on validation loss) then end training while
    the model still predicts little more than the most common code. Here
    every condition trains for the same fixed number of epochs at a constant
    learning rate, and the model at the end of training is scored.
  - A run can be continued (--continue-from): the weights of the earlier
    run are loaded and training goes on from the next epoch into a new
    folder. This is a warm start: the Adam optimizer state starts fresh.
    --plateau-patience then stops a run that has stopped improving.

Run from the repository root, with a fixed hash seed so that label order is
the same in every run:

    PYTHONHASHSEED=0 python benchmark/train_eval.py --narratives llm \
        --train data/bench/train_x.csv --valid data/bench/valid_x.csv \
        --test data/bench/test_x.csv --out-dir runs/x
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

LABELS = ['nature_code', 'part_code', 'event_code', 'source_code', 'sec_source_code']
INPUT_FIELDS = ['all_tokens', 'field_indicators', 'naics']

max_sequence_length = 500
max_word_seq = None
max_char_seq = 15
batch_size = 64
field_hidden = 1024
filter_mult = 25


def read_rows(path):
    return pd.read_csv(path, dtype=str, na_filter=False).to_dict(orient='records')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train', required=True)
    parser.add_argument('--valid', required=True)
    parser.add_argument('--test', required=True)
    parser.add_argument('--narratives', required=True, choices=['original', 'llm'])
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--id-column', default='UPA',
                        help='column that identifies a report in the test file')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=60,
                        help='every condition trains for exactly this many epochs')
    parser.add_argument('--continue-from', metavar='RUN_DIR', default=None,
                        help='warm start: load final.weights.h5 from an earlier run of the '
                             'same condition and seed and go on from the epoch after its '
                             'last one, up to --epochs. The optimizer state is not carried '
                             'over. Results go to --out-dir; RUN_DIR is not changed.')
    parser.add_argument('--plateau-patience', type=int, default=0,
                        help='stop when none of the five validation accuracies has beaten '
                             'its best for this many epochs in a row (0 = never stop early)')
    parser.add_argument('--small', action='store_true',
                        help='tiny model, for checking that the script runs')
    args = parser.parse_args()
    global batch_size, field_hidden, filter_mult
    if args.small:
        batch_size, field_hidden, filter_mult = 8, 64, 4

    random.seed(args.seed)
    np.random.seed(args.seed)
    import keras
    keras.utils.set_random_seed(args.seed)
    from keras.models import Model
    from keras.layers import Dense, Dropout, LSTM, Input, BatchNormalization
    from keras.layers import concatenate, add
    from tensorflow.keras.layers import Bidirectional, TimeDistributed
    from keras.optimizers import Adam
    from keras.callbacks import CSVLogger, ModelCheckpoint
    from cac_net.utils import valid_codes
    from cac_net.custom_layers import dynamic_attention, naics_res_encoder, cnn_word_encoder
    from cac_net.metrics import macro_f1
    from cac_net.preprocessing import CharTokenizer, NAICSVectorizer, Labeler, MetaVectorizer
    from cac_net.batch_preprocessing import (WordCharVectorizer, generate_meta,
                                             FieldVectorizer, pretokenize_rows)
    from cac_net.masking import mask_from_embedded_seq, masked_seq
    import nltk
    nltk.download('punkt_tab', quiet=True)

    nar_fields = (['final_narrative'] if args.narratives == 'original'
                  else ['nar_activity', 'nar_event', 'nar_nature', 'nar_source'])
    text_fields = ['company_name'] + nar_fields
    os.makedirs(args.out_dir, exist_ok=True)

    data = {}
    for name, path in [('train', args.train), ('valid', args.valid), ('test', args.test)]:
        rows = read_rows(path)
        n_read = len(rows)
        data[name] = pretokenize_rows(rows, fields=text_fields, max_length=max_sequence_length,
                                      field_start_token='_', field_end_token=None,
                                      field_suffix_fn=lambda n, f: '%s_' % n)
        if len(data[name]) != n_read:
            sys.exit('%s reports were dropped for length; conditions would not be comparable' % name)
    n_train, n_valid, n_test = (len(data[k]) for k in ('train', 'valid', 'test'))
    print('train %d, valid %d, test %d' % (n_train, n_valid, n_test))

    # ---- vectorizers and model: as in OIICS_LLM_NN.ipynb ----
    vect_ins_outs = []
    all_tokens = [row['all_tokens'] for row in data['train'] + data['valid']]
    wc_vectorizer = WordCharVectorizer(max_word_seq=max_word_seq, max_char_seq=max_char_seq,
                                       char_tokenizer=CharTokenizer(add_borders=True),
                                       n_char_field_indicators=len(text_fields))
    wc_vectorizer.fit(all_tokens)
    n_char_features = len(wc_vectorizer.char_tokenizer.character_map)
    vect_ins_outs.append((wc_vectorizer, 'all_tokens', 'all_tokens'))
    vect_ins_outs.append((FieldVectorizer(fields=text_fields), None, 'field_indicators'))
    naics_vectorizer = NAICSVectorizer()
    naics_vectorizer.fit([row['naics'] for row in data['train'] + data['valid']])
    vect_ins_outs.append((naics_vectorizer, 'naics', 'naics'))
    n_classes, labelers = {}, {}
    for label in LABELS:
        labelers[label] = Labeler()
        labelers[label].fit(valid_codes(label))
        n_classes[label] = len(valid_codes(label))
        vect_ins_outs.append((labelers[label], label, label))
    meta_vectorizer = MetaVectorizer(vect_ins_outs)

    train_generator = generate_meta(rows=data['train'], meta_vectorizer=meta_vectorizer,
                                    input_fields=INPUT_FIELDS, output_fields=LABELS,
                                    batch_size=batch_size,
                                    max_sequence_length=max_sequence_length)

    def batches(rows):
        """ Every row exactly once, shortest first; the last batch may be smaller. """
        rows = sorted(rows, key=lambda r: r['tokens_total_len'])
        return [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]

    # Validation uses all validation reports, the same ones every epoch. (The
    # package's generator leaves out the reports that do not fill a batch and
    # reshuffles each epoch, which makes val_loss jump for no reason.)
    valid_batches = []
    for chunk in batches(data['valid']):
        vectors = meta_vectorizer.transform(chunk)
        valid_batches.append(({f: vectors[f] for f in INPUT_FIELDS},
                              {f: vectors[f] for f in LABELS}))

    def valid_generator():
        while True:
            for batch in valid_batches:
                yield batch

    word_encoder = cnn_word_encoder(max_char_seq=max_char_seq, max_char_index=n_char_features + 1,
                                    char_embed_dim=15, ngrams=range(1, 8),
                                    filter_mult=filter_mult,
                                    convolution_kwargs={'activation': 'relu'})
    text_encoder = Bidirectional(LSTM(field_hidden, dropout=0.5, recurrent_dropout=0.5,
                                      return_sequences=True, name='text_BiLSTM'))
    text_input = Input(shape=(None, max_char_seq), dtype='float32', name='all_tokens')
    encoded_words = TimeDistributed(word_encoder, name='encoded_joint_text')(text_input)
    field_input = Input(shape=(None, len(text_fields)), dtype='float32', name='field_indicators')
    encoded_fields = TimeDistributed(Dense(int(encoded_words.shape[-1])),
                                     name='field_indicator_embedding')(field_input)
    encoded_word_fields = add([encoded_words, encoded_fields])
    mask = mask_from_embedded_seq(text_input)
    field_embedding = text_encoder(masked_seq(encoded_word_fields, mask))
    masked_field_embedding = masked_seq(field_embedding, mask)
    naics_input = Input(shape=(60,), dtype='float32', name='naics')
    naics_embedding = naics_res_encoder(input_layer=naics_input, n_layers=3)
    outputs = []
    for label in LABELS:
        hidden_units = masked_field_embedding.shape[-1]
        dropped_texts = Dropout(0.5, noise_shape=(batch_size, 1, hidden_units))(masked_field_embedding)
        attended_texts = dynamic_attention(input_layer=dropped_texts, prefix=label, mask=mask)
        merged_inputs = concatenate([attended_texts, naics_embedding],
                                    name='all_features_%s' % label)
        merged_hidden = merged_inputs.shape[-1]
        dropout_1 = Dropout(0.5, name='%s_hw1_dropout' % label)(merged_inputs)
        d1 = Dense(units=merged_hidden, activation='relu', name='%s_hw1' % label)(dropout_1)
        r1 = add([BatchNormalization()(d1), dropout_1])
        dropout_2 = Dropout(0.5, name='%s_hw2_dropout' % label)(r1)
        d2 = Dense(units=merged_hidden, activation='relu', name='%s_hw2' % label)(dropout_2)
        r2 = add([BatchNormalization()(d2), dropout_2])
        dropout_3 = Dropout(0.5, name='%s_softmax_dropout' % label)(r2)
        outputs.append(Dense(n_classes[label], activation='softmax', name=label)(dropout_3))
    model = Model(inputs=[text_input, field_input, naics_input], outputs=outputs)
    model.compile(optimizer=Adam(clipnorm=1., learning_rate=.0004),
                  loss='categorical_crossentropy',
                  metrics={name: ['accuracy', macro_f1] for name in model.output_names})

    # ---- predict every test report exactly once ----
    def predict_test():
        predictions = []
        for chunk in batches(data['test']):
            padded = chunk + [chunk[-1]] * (batch_size - len(chunk))
            vectors = meta_vectorizer.transform(padded)
            probs = model.predict_on_batch({f: vectors[f] for f in INPUT_FIELDS})
            codes = {label: labelers[label].inverse_transform(np.asarray(p))
                     for label, p in zip(LABELS, probs)}
            for i, row in enumerate(chunk):
                out = {args.id_column: row[args.id_column]}
                for label in LABELS:
                    out[label] = row[label]
                    out['pred_' + label] = codes[label][i]
                predictions.append(out)
        pred = pd.DataFrame(predictions)
        assert len(pred) == n_test and pred[args.id_column].is_unique
        return pred

    def accuracy(pred):
        return {label: float((pred[label] == pred['pred_' + label]).mean()) for label in LABELS}

    initial_epoch, best_so_far, reproduction = 0, {}, None
    if args.continue_from:
        previous_log = pd.read_csv(os.path.join(args.continue_from, 'training_log.csv'))
        initial_epoch = len(previous_log)
        best_so_far = {label: float(previous_log['val_%s_accuracy' % label].max())
                       for label in LABELS}
        model.load_weights(os.path.join(args.continue_from, 'final.weights.h5'))

    class PlateauStop(keras.callbacks.Callback):
        """ Stops when no validation accuracy has beaten its best (including the
            epochs of the run continued from) for `patience` epochs in a row. """
        def __init__(self, patience, best):
            super().__init__()
            self.patience, self.best, self.wait = patience, dict(best), 0
        def on_epoch_end(self, epoch, logs=None):
            improved = False
            for label in LABELS:
                value = logs['val_%s_accuracy' % label]
                if value > self.best.get(label, -1.0):
                    self.best[label], improved = value, True
            self.wait = 0 if improved else self.wait + 1
            if self.patience and self.wait >= self.patience:
                print('no validation accuracy improved for %d epochs; stopping' % self.wait)
                self.model.stop_training = True

    class MeanValAccuracy(keras.callbacks.Callback):
        """ Adds the mean validation accuracy of the four main code types to the logs. """
        def on_epoch_end(self, epoch, logs=None):
            logs['val_mean_accuracy'] = float(np.mean(
                [logs['val_%s_accuracy' % label] for label in LABELS[:4]]))

    best_path = os.path.join(args.out_dir, 'best.weights.h5')
    if args.continue_from:
        # The loaded weights must give back the test predictions of the run
        # continued from; otherwise the vocabulary or label order differs.
        previous = pd.read_csv(os.path.join(args.continue_from, 'test_predictions.csv'),
                               dtype=str, na_filter=False).set_index(args.id_column)
        now = predict_test().set_index(args.id_column).loc[previous.index]
        reproduction = {label: float((now['pred_' + label] == previous['pred_' + label]).mean())
                        for label in LABELS}
        print('share of test predictions reproduced from %s: %s'
              % (args.continue_from, json.dumps(reproduction)))
        json.dump(reproduction, open(os.path.join(args.out_dir, 'reproduction.json'), 'w'), indent=1)
        if min(reproduction.values()) < 0.95:
            sys.exit('the loaded weights do not reproduce the earlier predictions; not continuing')

    if initial_epoch >= args.epochs:
        sys.exit('the run continued from already has %d epochs; nothing to train' % initial_epoch)

    history = model.fit(
        train_generator, steps_per_epoch=math.floor(n_train / batch_size),
        validation_data=valid_generator(), validation_steps=len(valid_batches),
        epochs=args.epochs, initial_epoch=initial_epoch, verbose=2,
        callbacks=[MeanValAccuracy(), PlateauStop(args.plateau_patience, best_so_far),
                   ModelCheckpoint(best_path, monitor='val_mean_accuracy', mode='max',
                                   save_best_only=True, save_weights_only=True),
                   CSVLogger(os.path.join(args.out_dir, 'training_log.csv'))])
    model.save_weights(os.path.join(args.out_dir, 'final.weights.h5'))

    # The model at the end of training is the one scored, as in the original
    # notebook. Predictions of the epoch with the best mean validation accuracy
    # are saved as well, as a check.
    pred = predict_test()
    pred.to_csv(os.path.join(args.out_dir, 'test_predictions.csv'), index=False)
    model.load_weights(best_path)
    best_pred = predict_test()
    best_pred.to_csv(os.path.join(args.out_dir, 'test_predictions_best_val_epoch.csv'), index=False)
    val_acc = history.history['val_mean_accuracy']
    summary = {'narratives': args.narratives, 'seed': args.seed, 'n_train': n_train,
               'n_valid': n_valid, 'n_test': n_test,
               'continued_from': args.continue_from, 'first_epoch': initial_epoch + 1,
               'last_epoch': initial_epoch + len(val_acc),
               'epochs_run': len(val_acc), 'plateau_patience': args.plateau_patience,
               'reproduction_of_previous_predictions': reproduction,
               'best_val_epoch': initial_epoch + int(np.argmax(val_acc)) + 1,
               'accuracy': accuracy(pred), 'accuracy_best_val_epoch': accuracy(best_pred)}
    json.dump(summary, open(os.path.join(args.out_dir, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()

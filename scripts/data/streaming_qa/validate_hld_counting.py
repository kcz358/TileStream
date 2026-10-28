#!/usr/bin/env python3
"""Validate exported rewrite bounds, QA grouping, answers and HLD pairs."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from common import message_text
from rewrite_hld_counting import SCHEMA, number_for, options_for, video_ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--counting-version', default='counting')
    parser.add_argument('--hld-version', default='hld')
    parser.add_argument('--manifest-name', default='datasets.yaml')
    parser.add_argument('--report-name', default='artifact_validation.json')
    args = parser.parse_args()
    root = args.output
    summary = json.loads((root / args.counting_version / 'summary.json').read_text())
    changes = [json.loads(line) for line in Path(summary['provenance_path']).read_text().splitlines()]
    frequency = {d['output_id']: d for d in changes if d['kind'] == 'frequency'}
    quantities = defaultdict(list)
    for change in changes:
        if change['kind'] == 'quantity':
            quantities[change['row_id']].append(change)
    stats = Counter()
    found_frequency, found_quantity = set(), set()
    seen = set()
    original_datasets = json.loads((root / 'provenance/datasets.json').read_text())
    for dataset in summary['replacements']:
        original_quantity_media = {}
        for batch in pq.ParquetFile(original_datasets[dataset['index']]['path']).iter_batches(columns=['id', 'duration', 'messages']):
            for row in batch.to_pylist():
                if row['id'] in quantities:
                    original_quantity_media[row['id']] = dict(duration=row['duration'], ref=video_ref(json.loads(row['messages'])))
        parquet = pq.ParquetFile(dataset['path'])
        assert parquet.schema_arrow.equals(SCHEMA), dataset['path']
        stats['replacement_rows'] += parquet.metadata.num_rows
        for batch in parquet.iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                identity = (dataset['index'], row['id'])
                assert identity not in seen, identity
                seen.add(identity)
                change = frequency.get(row['id'])
                quantity = quantities.get(row['id'])
                if not change and not quantity:
                    continue
                messages = json.loads(row['messages'])
                texts = [m for m in messages if m.get('time') is not None and message_text(m)]
                if change:
                    found_frequency.add(row['id'])
                    ref = video_ref(messages)
                    end = ref['video_end'] - ref['video_start']
                    assert end == change['clip_end'] == row['duration']
                    assert end <= change['original_end'] + 1e-6
                    assert all(0 <= m['time'] < math.ceil(end) for m in texts)
                    users = [m for m in texts if m['role'] == 'user']
                    answers = [m for m in texts if m['role'] == 'assistant']
                    assert all(message_text(m) == change['question'] for m in users)
                    assert not options_for(change['question'])[1]
                    assert [(m['time'], message_text(m)) for m in answers] == [(a['time'], a['text']) for a in change['kept_answers']]
                    assert all(a is None or b is None or a <= b for a, b in zip(change['counts'], change['counts'][1:]))
                    assert end <= change['kept_answers'][-1]['time'] + 5
                    if change['first_decrease_time'] is not None:
                        assert end <= math.floor(change['first_decrease_time'])
                        stats['decreasing_qa_truncated'] += 1
                    stats['frequency_qa_validated'] += 1
                if quantity:
                    found_quantity.add(row['id'])
                    original_media = original_quantity_media[row['id']]
                    assert original_media['duration'] == row['duration']
                    assert original_media['ref'] == video_ref(messages)
                    for change in quantity:
                        assert any(m['role'] == 'user' and message_text(m) == change['question'] for m in texts)
                        assert not options_for(change['question'])[1]
                        for answer in change['answers']:
                            assert any(m['role'] == 'assistant' and m['time'] == answer['time'] and message_text(m) == answer['text'] for m in texts)
                        stats['quantity_qa_validated'] += 1
                        counts = [number_for(a['text']) for a in change['answers']]
                        if any(a is not None and b is not None and a > b for a, b in zip(counts, counts[1:])):
                            stats['quantity_decreasing_trajectories_preserved'] += 1
                ref = video_ref(messages)
                path = Path(dataset['data_folder']) / ref['url']
                assert path.is_file(), path
    assert found_frequency == set(frequency)
    assert found_quantity == set(quantities)
    pairs = defaultdict(dict)
    hld_summary = json.loads((root / args.hld_version / 'summary.json').read_text())
    parquet = pq.ParquetFile(hld_summary['path'])
    assert parquet.schema_arrow.equals(SCHEMA)
    hld_provenance = {d['source_id']: d for d in map(json.loads, Path(hld_summary['provenance_path']).read_text().splitlines())}
    for batch in parquet.iter_batches(batch_size=2048):
        for row in batch.to_pylist():
            source, kind = row['id'].rsplit('-hld-', 1)
            assert kind not in pairs[source]
            messages = json.loads(row['messages'])
            ref = video_ref(messages)
            turns = [m for m in messages if m.get('time') is not None]
            assert [m['role'] for m in turns] == ['user', 'assistant']
            question, answer = map(message_text, turns)
            end = row['duration']
            assert ref['video_start'] == 0 and ref['video_end'] == end
            assert turns[0]['time'] == turns[1]['time'] == math.ceil(end) - 1
            choices = list(re.finditer(r'^([A-E])\. (.+)$', question, re.M))
            options = {match[1]: match[2] for match in choices}
            assert len(options) == 5
            assert list(options.values()).count('Unable to answer') == 1
            pairs[source][kind] = dict(question=question, answer=answer, end=end, options=options)
            assert (Path('/sn-post/kckczhang/data/finevideo') / ref['url']).is_file()
    for source, pair in pairs.items():
        assert set(pair) == {'negative', 'positive'}
        negative, positive = pair['negative'], pair['positive']
        assert negative['question'] == positive['question']
        assert negative['answer'] != positive['answer']
        assert negative['options'][negative['answer']] == 'Unable to answer'
        assert positive['options'][positive['answer']] != 'Unable to answer'
        evidence = hld_provenance[source]['support']
        assert negative['end'] < min(e['start'] for e in evidence)
        assert positive['end'] >= max(e['end'] for e in evidence)
        assert positive['end'] <= hld_provenance[source].get('media_duration', float('inf'))
    stats['hld_pairs_validated'] = len(pairs)
    stats['hld_rows_validated'] = parquet.metadata.num_rows
    assert stats['hld_rows_validated'] == 2 * len(pairs)
    manifest = yaml.safe_load((root / args.manifest_name).read_text())['datasets']
    original = json.loads((root / 'provenance/datasets.json').read_text())
    old_paths = {original[d['index']]['path'] for d in summary['replacements']}
    assert not old_paths.intersection(d['path'] for d in manifest)
    assert all(Path(d['path']).is_file() for d in manifest)
    report = dict(status='passed', checks=dict(stats), manifest_entries=len(manifest))
    with (root / 'review' / args.report_name).open('x') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

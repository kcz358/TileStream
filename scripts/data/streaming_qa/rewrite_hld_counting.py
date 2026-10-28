#!/usr/bin/env python3
"""Build versioned HLD pairs and counting replacements from source QA groups."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import string
import subprocess
import threading
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ijson
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from common import TextClient, message_text
from finevideo import load_video, seconds
from build_streamo_qa import parse_times


STREAMO = Path('/sn-post/kckczhang/.cache/huggingface/hub/datasets--maifoundations--Streamo-Instruct-465K/snapshots/bdb5891947b53d11be3f81dc29c1b04da6b4d986/qa')
JOYAI = Path('/sn-post/kckczhang/.cache/huggingface/hub/datasets--jdopensource--JoyAI-VL-Interaction/snapshots/6cf9b8383e0fcfeecfe8c12d44499b01b931c98e/chat')
FINEVIDEO = Path('/sn-post/kckczhang/data/finevideo')
FINE_CHECKPOINTS = Path('/sn-post/kckczhang/aero-realtime/work/finevideo_qa_100/checkpoints')
MARKER = re.compile(r'(?<![A-Za-z0-9])(?:\(([A-Z])\)|([A-Z])[.)、:])\s*')
DIRECTIVE = re.compile(r'(?:\n|(?<=[.。])\s*)(?:Please\b|Respond\b|Answer\b|Only\b|If\b|Update\b|Refresh\b|请|直接|仅|只需|只用|若|如果)', re.I)
NUMBERS = dict(zip('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(), range(21)))
NUMBERS.update(once=1, twice=2, first=1, second=2, third=3)
ZH_DIGITS = dict(zip('零一二两三四五六七八九', [0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9]))
SCHEMA = pa.schema([
    ('id', pa.string()), ('realtime', pa.bool_()), ('duration', pa.float64()),
    ('user_audio', pa.list_(pa.struct([('path', pa.string()), ('start_time', pa.float64())]))),
    ('messages', pa.string()),
])


def dump_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def key_for(index, row_id, group):
    return hashlib.sha256(f'{index}:{row_id}:{group}'.encode()).hexdigest()[:24]


def options_for(question):
    value = unicodedata.normalize('NFKC', question).replace('\\n', '\n')
    matches = list(MARKER.finditer(value))
    labels = [m[1] or m[2] for m in matches]
    if len(labels) < 2 or labels != [chr(65 + i) for i in range(len(labels))]:
        return value, {}
    choices = {}
    for i, match in enumerate(matches):
        text = value[match.end():matches[i + 1].start() if i + 1 < len(matches) else len(value)].strip()
        directive = DIRECTIVE.search(text)
        if directive:
            text = text[:directive.start()].strip()
        choices[labels[i]] = text
    stem = value[:matches[0].start()].strip()
    stem = re.sub(r'(?:选项|options|choices)\s*[:：]?\s*$', '', stem, flags=re.I).strip()
    chinese_question = re.search(r'问题\s*[:：]\s*', stem)
    if chinese_question:
        stem = stem[chinese_question.end():].strip()
    stem = re.sub(r'^.*?(?:then\s+(?:choose|select)\s+[^.]*[.:]\s*|Question\s*:\s*)', '', stem, flags=re.I)
    return stem, choices


def decode_answer(answer, options):
    value = unicodedata.normalize('NFKC', answer).strip()
    label = re.match(r'^(?:\(([A-Z])\)|([A-Z])(?:[.)、:。]|\s|$))\s*', value)
    if label:
        selected = label[1] or label[2]
        if selected not in options:
            raise ValueError(f'answer label {selected} missing from options')
        return options[selected]
    return answer.strip()


def clean_joyai_supplements(args):
    plan = json.loads(args.cleanup_plan.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {name: args.output / Path(path).name for name, path in plan['inputs'].items()}
    for path in outputs.values():
        if path.exists():
            raise FileExistsError(path)
    changes, summary = [], {}
    for name, source in plan['inputs'].items():
        parquet = pq.ParquetFile(source)
        excluded = set(plan['filter_ids'].get(name, []))
        selected = set(plan['rewrite_ids'].get(name, []))
        removed, rewritten, retained = set(), set(), []
        for batch in parquet.iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                row_id = row['id']
                if row_id in excluded:
                    messages = json.loads(row['messages'])
                    questions = [m for m in messages if m['role'] == 'user' and any(c.get('type') == 'text' for c in m.get('content', []))]
                    if len(questions) != 1:
                        raise ValueError(f'Conflict row contains other QA: {row_id}')
                    removed.add(row_id)
                    continue
                if row_id in selected:
                    messages = json.loads(row['messages'])
                    questions = [m for m in messages if m['role'] == 'user' and any(c.get('type') == 'text' for c in m.get('content', []))]
                    answers = [m for m in messages if m['role'] == 'assistant']
                    if len(questions) != 1 or len(answers) != 1:
                        raise ValueError(f'Expected one counting QA: {row_id}')
                    original_question = message_text(questions[0])
                    original_answer = message_text(answers[0])
                    stem, choices = options_for(original_question)
                    if not choices:
                        raise ValueError(f'Counting choices missing: {row_id}')
                    question = re.split(r'(?:句子|问题)\s*[:：]', stem)[-1].strip()
                    if '?' in question:
                        question = question[:question.rfind('?') + 1]
                    else:
                        question = re.sub(r'(?:请|只|仅)[^\n]*(?:选项|选项内容)[^\n]*$', '', question).strip()
                    choices = {label: re.split(r'\n\s*(?:只给出最佳选项|最佳选项\s*[:：])', content)[0].strip() for label, content in choices.items()}
                    answer = decode_answer(original_answer, choices)
                    if not question or not answer or options_for(question)[1] or re.search(r'选项|最佳选项|[A-Z][.)]', question + answer):
                        raise ValueError(f'Unresolved choice formatting: {row_id}')
                    for message, value in [(questions[0], question), (answers[0], answer)]:
                        text_items = [c for c in message['content'] if c.get('type') == 'text']
                        if len(text_items) != 1:
                            raise ValueError(f'Expected one text item: {row_id}')
                        text_items[0]['text'] = value
                    row['messages'] = json.dumps(messages, ensure_ascii=False)
                    rewritten.add(row_id)
                    changes.append(dict(id=row_id, question_before=original_question, question_after=question,
                                        answer_before=original_answer, answer_after=answer))
                retained.append(row)
        if removed != excluded or rewritten != selected:
            raise ValueError(f'Cleanup IDs missing from {source}')
        expected = pa.Table.from_pylist(retained, schema=parquet.schema_arrow)
        with outputs[name].open('xb') as handle:
            pq.write_table(expected, handle, compression='zstd')
        verified = pq.read_table(outputs[name])
        if not verified.equals(expected) or verified.num_rows != parquet.metadata.num_rows - len(excluded):
            raise ValueError(f'Cleanup parquet validation failed: {outputs[name]}')
        original = {r['id']: r for batch in parquet.iter_batches(batch_size=2048) for r in batch.to_pylist()}
        for row in verified.to_pylist():
            old = original[row['id']]
            if row['id'] not in rewritten:
                if row != old:
                    raise ValueError(f'Unselected QA changed: {row["id"]}')
                continue
            if any(row[k] != old[k] for k in row if k != 'messages'):
                raise ValueError(f'Non-text fields changed: {row["id"]}')
            before, after = json.loads(old['messages']), json.loads(row['messages'])
            for messages in [before, after]:
                for message in messages:
                    if message['role'] in ('user', 'assistant') and message.get('time') is not None:
                        for content in message.get('content', []):
                            if content.get('type') == 'text':
                                content['text'] = None
            if before != after:
                raise ValueError(f'Media, timestamps or context changed: {row["id"]}')
        summary[name] = dict(source_rows=parquet.metadata.num_rows, output_rows=verified.num_rows,
                             filtered_qa=len(removed), rewritten_qa=len(rewritten), path=str(outputs[name]))
        print('[JoyAI cleanup]', name, summary[name], flush=True)
    dump_new(args.cleanup_plan.parent / 'rewrite_changes.json', changes)
    dump_new(args.cleanup_plan.parent / 'cleanup_summary.json', summary)


def number_for(text):
    value = unicodedata.normalize('NFKC', text).lower().strip()
    if re.search(r'\d\s*(?:/|[-–]|to)\s*\d|between|at least|more than|about|approximately|多次|若干|几次|左右', value):
        return None
    values = [int(x) for x in re.findall(r'(?<![\w.])\d+(?!\w|\.\d)', value)]
    words = re.findall(r'\b(?:' + '|'.join(NUMBERS) + r')\b', value)
    values.extend(NUMBERS[x] for x in words)
    for token in re.findall(r'[零一二两三四五六七八九十百]+', value):
        if '百' in token:
            return None
        if '十' in token:
            left, right = token.split('十', 1)
            values.append((ZH_DIGITS.get(left, 1) * 10) + ZH_DIGITS.get(right, 0))
        elif len(token) == 1:
            values.append(ZH_DIGITS[token])
    return values[0] if len(values) == 1 else None


def source_location(row_id):
    if row_id.startswith('streamo-qa-'):
        stem, index = row_id[len('streamo-qa-'):].rsplit('-', 1)
        return STREAMO / (stem + '.json'), int(index)
    if row_id.startswith('joyai-chat_'):
        stem, index = row_id[len('joyai-chat_'):].rsplit('-', 1)
        return JOYAI / (stem + '.json'), int(index)
    return None


def item_turns(item, role):
    times = parse_times(item.get('time'))
    if not times and role == 'assistant':
        for field in ('end_time', 'st_time'):
            if item.get(field) not in (None, ''):
                times = parse_times(item[field])
                if times:
                    break
    return [dict(role=role, time=t, text=str(item['content'])) for t in times if item.get('content')]


def source_groups(source):
    questions, responses = source.get('question') or [], source.get('response') or []
    groups = []
    if len(questions) == 1:
        responses = [x for entry in responses for x in (entry if isinstance(entry, list) else [entry])]
        grouped = [responses]
    elif len(questions) == len(responses):
        grouped = [entry if isinstance(entry, list) else [entry] for entry in responses]
    else:
        raise ValueError('source has ambiguous question/response grouping')
    for i, (question, answers) in enumerate(zip(questions, grouped)):
        qturns = item_turns(question, 'user')
        aturns = [turn for answer in answers for turn in item_turns(answer, 'assistant')]
        groups.append(dict(index=i, question=question['content'], questions=qturns, answers=sorted(aturns, key=lambda t: t['time'])))
    return groups


def fine_groups(checkpoint):
    groups = []
    for turn in checkpoint['turns']:
        if turn['role'] == 'user':
            groups.append(dict(index=len(groups), question=turn['text'], questions=[turn], answers=[]))
        elif groups:
            groups[-1]['answers'].append(turn)
    return groups


def read_sources(selections):
    wanted = defaultdict(dict)
    records = {}
    for index, row_id in selections:
        location = source_location(row_id)
        if location:
            path, ordinal = location
            wanted[path][ordinal] = (index, row_id)
        elif index == 7:
            records[(index, row_id)] = fine_groups(json.loads((FINE_CHECKPOINTS / (row_id + '.json')).read_text()))
        else:
            raise ValueError(f'missing source association: {index} {row_id}')
    for path, ids in wanted.items():
        with path.open('rb') as handle:
            for ordinal, source in enumerate(ijson.items(handle, 'item', use_float=True)):
                if ordinal in ids:
                    records[ids[ordinal]] = source_groups(source)
                if ordinal >= max(ids):
                    break
        print(f'[sources] {path.name}: {len(ids)} requested', flush=True)
    if len(records) != len(selections):
        raise ValueError('not all source groups found')
    return records


def plan(args):
    audit = json.loads((args.audit / 'audit_results.json').read_text())
    inventory = json.loads((args.audit / 'action_scope_revision/reviewed_choice_scope_inventory.json').read_text())
    open_records = json.loads((args.audit / 'action_scope_revision/frequency_questions.json').read_text())
    choices = [(kind, r) for name, kind in [('frequency_choice_qa', 'frequency'), ('quantity_choice_qa', 'quantity')] for r in inventory[name]]
    candidates = choices + [('open_candidate', r) for r in open_records if not r['options'] and not r['exclusion']]
    selections = {(r['dataset_index'], r['row_id']) for _, r in candidates}
    sources = read_sources(selections)
    jobs, seen = [], set()
    for kind, record in candidates:
        index, row_id = record['dataset_index'], record['row_id']
        groups = sources[(index, row_id)]
        matches = [g for g in groups if g['question'] == record['question']]
        if len(matches) > 1:
            matches = [g for g in matches if any(t['time'] == record['question_time'] for t in g['questions'])]
        if len(matches) != 1:
            raise ValueError(f'cannot match original question: {row_id}')
        group = matches[0]
        key = key_for(index, row_id, group['index'])
        if key in seen:
            continue
        seen.add(key)
        stem, options = options_for(group['question'])
        answers = [{**t, 'text': decode_answer(t['text'], options) if options else t['text']} for t in group['answers']]
        jobs.append(dict(key=key, dataset_index=index, row_id=row_id, group=group['index'], kind=kind, stem=stem, options=options, answers=answers, questions=group['questions'], dialogue=groups))
    with (args.output / 'provenance/counting_plan.jsonl').open('x') as handle:
        for job in jobs:
            handle.write(json.dumps(job, ensure_ascii=False) + '\n')
    dump_new(args.output / 'provenance/datasets.json', [dict(index=d['index'], path=d['path'], data_folder=d['data_folder']) for d in audit['datasets']])
    hld = []
    for batch in pq.ParquetFile(audit['datasets'][7]['path']).iter_batches(columns=['id'], batch_size=4096):
        hld.extend(row['id'] for row in batch.to_pylist() if row['id'].endswith('-B'))
    dump_new(args.output / 'provenance/hld_pool.json', hld)
    dump_new(args.output / 'provenance/plan_summary.json', dict(counting=dict(Counter(j['kind'] for j in jobs)), hld_pool=len(hld)))
    print('[plan]', dict(Counter(j['kind'] for j in jobs)), 'HLD', len(hld), flush=True)


def hld_context(row_id):
    checkpoint = json.loads((FINE_CHECKPOINTS / (row_id + '.json')).read_text())
    if checkpoint.get('errors'):
        raise ValueError('original QA validation errors')
    video = load_video(FINEVIDEO, checkpoint['video_id'])
    by_id = {e['id']: e for e in video['events']}
    answer = next(t for t in checkpoint['turns'] if t['role'] == 'assistant')
    refs = answer.get('evidence_ids') or []
    if not refs or any(e not in by_id for e in refs):
        raise ValueError('missing supporting evidence IDs')
    support = [by_id[e] for e in refs]
    onset = min(e['start'] for e in support)
    negative_end = math.floor(onset) - 1
    positive_end = min(video['duration'], math.ceil(max(answer['time'], *(e['end'] for e in support))) + 1)
    if negative_end < 3 or positive_end <= negative_end:
        raise ValueError('insufficient safe video prefix')
    if positive_end < max(e['end'] for e in support):
        raise ValueError('supporting interval extends past source video duration')
    if any(t['role'] == 'assistant' and t['time'] > answer['time'] and t['time'] < positive_end for t in checkpoint['turns']):
        raise ValueError('positive prefix includes a changed answer')
    metadata = json.loads(Path(video['metadata_path']).read_text())
    transcript = []
    for item in metadata.get('timecoded_text_to_speech') or []:
        if not isinstance(item, dict):
            continue
        try:
            start = seconds(item['start'])
        except (KeyError, ValueError, TypeError):
            continue
        if start < positive_end:
            transcript.append(dict(start=start, end=seconds(item['end']), text=item['text']))
    return dict(id=row_id, source_question=checkpoint['turns'][0]['text'], source_answer=answer['text'], target=checkpoint['target_event'], support=support, negative_end=negative_end, positive_end=positive_end, duration=video['duration'], events=[e for e in video['events'] if e['start'] < positive_end], transcript=transcript)


HLD_SYSTEM = '''Create grounded video multiple-choice QA pairs. Return valid JSON only.
For each source, rewrite its wait-for-event instruction as one direct question asked at the end of a video prefix. The SAME question must be unanswerable from the negative prefix, but answerable from the positive prefix. Preserve the source answer's meaning and use only cited supporting events.
Examine ALL earlier activity annotations and speech for an already-visible answer, repeated event, ambiguous referent, future prediction, or question wording that reveals the hidden answer. Reject such cases. Also reject a source answer whose specific fact is not supported by the cited events or speech within the positive prefix. Absence so far does not make a future outcome question answerable. Do not invent visual facts. Do not mention timestamps, annotation IDs, selected events, waiting, or video prefixes in the question. If needed, resolve references from earlier context without disclosing the answer. Distractors must be distinct, plausible, mutually exclusive, incorrect after the positive prefix, and contain no refusal option.
Return {"items":[{"id":"source ID","accept":true,"question":"...","correct_answer":"...","distractors":["...","...","..."],"pre_event_answerable":false,"reason":"brief evidence rationale"}]}.
If uncertain, return accept:false and a reason. The caller adds Unable to answer as a fifth option.'''

COUNT_SYSTEM = '''Review cumulative action/event counting questions in video training data. Return valid JSON only.
Accept only questions requesting the observed number/frequency/ordinal of completed actions or occurrences. Occurrences include appearances of text/logos, spoken mentions, scene transitions, score changes, and camera close-ups. A quote inside a genuine occurrence-count question is eligible; a quote inside a question asking its meaning is not. Reject current people/object quantities, explanations of why, recommended/future counts, formulas, and questions asking the content of a single numbered label. A displayed exercise count with completed-repetition wording is eligible. Multiple/several are valid single-answer count responses with count null. A later decreasing count is not a rejection reason; return each original count so the caller can truncate it.
For accepted questions make a standalone open-ended question from the original dialogue context. Resolve pronouns using preceding questions and answers without leaking the requested count or changing its scope. Preserve the original language. Remove choices and instructions to answer with letters. Do not add a new counting origin; counts refer to the original clip history. Keep update requests if present.
For each answer report its explicit primary count as an integer, or null if not determinable (multiple/several, ranges, conflicting counts). Ordinals describing components of an explanation must not override the primary count. Never change the original answer text or invent a count.
Return {"items":[{"id":"key","accept":true,"question":"...","counts":[2,null],"reason":"..."}]}. counts has exactly one entry per provided answer. Reject unresolved referents or non-count answers.'''

HLD_REVIEW_SYSTEM = '''Audit proposed video QA pairs strictly against source annotations and timed speech. Return JSON only.
For each source, decide whether the candidate question has exactly one substantive correct answer in the positive prefix and is genuinely unanswerable in the negative prefix. An annotation is not evidence for unstated details: fighting does not establish close-quarters combat, a glance does not establish speaking, an action does not establish its outcome. Reject unsupported specificity. Check ALL earlier events and all speech starting before negative_end for leaked answers. For positive evidence, speech contributes only up to positive_end; never use the later portion of an utterance that crosses the boundary to justify an answer. Reject repeated/ambiguous targets, contradictions, questions disclosing the answer, future predictions, synonymous/overlapping distractors, and questions whose answer can already be determined from absence before an event. Preserve valid cases.
Return {"items":[{"id":"source ID","accept":true,"reason":"brief grounding and negative-prefix rationale"}]}. No rewrites or extra fields.'''


def generate(args):
    jobs = [json.loads(line) for line in (args.output / 'provenance/counting_plan.jsonl').read_text().splitlines()]
    if args.target in ('hld', 'hld_review'):
        ids = json.loads((args.output / 'provenance/hld_pool.json').read_text())
        if args.target == 'hld_review':
            ids = [i for i in ids if (args.output / 'generation/hld' / (i + '.json')).exists() and json.loads((args.output / 'generation/hld' / (i + '.json')).read_text())['accept']]
        folder = args.output / 'generation' / args.target
        pending = [i for i in ids if not (folder / (i + '.json')).exists()]
    else:
        if args.target == 'counting_review':
            jobs = [j for j in jobs if j['kind'] != 'quantity' and not json.loads((args.output / 'generation/counting' / (j['key'] + '.json')).read_text())['accept']]
        folder = args.output / 'generation' / args.target
        # Choice frequency questions also need references resolved before splitting.
        pending = [j for j in jobs if j['kind'] != 'quantity' and not (folder / (j['key'] + '.json')).exists()]
    folder.mkdir(parents=True, exist_ok=True)
    if args.limit:
        pending = pending[:args.limit]
    client = TextClient(base_url=args.base_url, model=args.model, api_key=os.environ['CODEBUDDY_API_KEY'], timeout=180, retries=3, max_tokens=8192, stream=True, max_connections=args.workers + 4)
    lock, stats = threading.Lock(), Counter()
    log = args.output / 'generation' / f'{args.target}_run_{args.run_tag}.jsonl'
    handle = log.open('x')

    def work(batch):
        valid, context = [], []
        for job in batch:
            identity = job if isinstance(job, str) else job['key']
            try:
                item = hld_context(job) if args.target in ('hld', 'hld_review') else dict(id=job['key'], question=job['stem'], answers=[t['text'] for t in job['answers']], dialogue=[dict(question=g['question'], answers=[t['text'] for t in g['answers']]) for g in job['dialogue'][:job['group'] + 1]])
                if args.target == 'hld_review':
                    item['candidate'] = json.loads((args.output / 'generation/hld' / (job + '.json')).read_text())
                valid.append((identity, job))
                context.append(item)
            except Exception as exc:
                dump_new(folder / (identity + '.json'), dict(id=identity, accept=False, reason=f'source validation: {exc}'))
                with lock:
                    stats['source_rejected'] += 1
        if not valid:
            return
        error = None
        for attempt in range(3):
            try:
                system = {'hld': HLD_SYSTEM, 'hld_review': HLD_REVIEW_SYSTEM, 'counting': COUNT_SYSTEM, 'counting_review': COUNT_SYSTEM}[args.target]
                result = client.chat_json(system, json.dumps(dict(sources=context), ensure_ascii=False), temperature=0.1)
                items = result.get('items') if isinstance(result, dict) else None
                if not isinstance(items, list) or {x.get('id') for x in items} != {i for i, _ in valid} or len(items) != len(valid):
                    raise ValueError('generation missing or duplicated IDs')
                by_id = {x['id']: x for x in items}
                for identity, job in valid:
                    item = by_id[identity]
                    if not isinstance(item.get('accept'), bool):
                        raise ValueError('accept must be boolean')
                    if item['accept'] and args.target != 'hld_review':
                        if not isinstance(item.get('question'), str) or not item['question'].strip():
                            raise ValueError('missing standalone question')
                        if args.target == 'hld':
                            values = [item.get('correct_answer')] + item.get('distractors', [])
                            if len(values) != 4 or any(not isinstance(v, str) or not v.strip() for v in values) or len({v.lower().strip() for v in values}) != 4 or item.get('pre_event_answerable') is not False:
                                raise ValueError('invalid HLD answers/evidence decision')
                        else:
                            counts = item.get('counts')
                            if not isinstance(counts, list) or len(counts) != len(job['answers']) or any(c is not None and (type(c) is not int or c < 0) for c in counts):
                                raise ValueError('invalid cumulative counts')
                for identity, job in valid:
                    item = by_id[identity]
                    if args.target == 'hld':
                        source = next(x for x in context if x['id'] == identity)
                        item.update(negative_end=source['negative_end'], positive_end=source['positive_end'], support=source['support'], target=source['target'])
                    checkpoint_path = folder / (identity + '.json')
                    if checkpoint_path.exists():
                        with lock:
                            stats['already_completed'] += 1
                        continue
                    dump_new(checkpoint_path, item)
                    with lock:
                        stats['accepted' if item['accept'] else 'rejected'] += 1
                return
            except Exception as exc:
                error = f'{type(exc).__name__}: {str(exc)[:500]}'
        with lock:
            stats['failed'] += len(valid)
            handle.write(json.dumps(dict(ids=[i for i, _ in valid], error=error), ensure_ascii=False) + '\n')
            handle.flush()

    try:
        batches = [pending[i:i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, batch) for batch in batches]
            for i, future in enumerate(as_completed(futures), 1):
                future.result()
                if i % 10 == 0 or i == len(futures):
                    print(f'[generate {args.target}] batches {i}/{len(futures)} {dict(stats)}', flush=True)
        dump_new(args.output / 'generation' / f'{args.target}_summary_{args.run_tag}.json', dict(stats=stats, usage=client.snapshot_usage(), requested=len(pending), model=args.model))
    finally:
        handle.close()
        client.close()


def video_ref(messages):
    return next(item['video_url'] for message in messages for item in message.get('content', []) if item.get('type') == 'video_url')


def probe_end(ref, data_folder, cache):
    path = str(Path(data_folder) / ref['url'])
    if path not in cache:
        result = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', path], check=True, capture_output=True, text=True)
        cache[path] = float(json.loads(result.stdout)['format']['duration'])
    return min(float(ref['video_end']), cache[path]) if ref.get('video_end') is not None else cache[path]


def new_row(original, suffix, turns, end=None):
    row = dict(original, id=original['id'] + suffix)
    messages = json.loads(original['messages'])
    prefix = [copy.deepcopy(m) for m in messages if m['role'] == 'system' or any(i.get('type') == 'video_url' for i in m.get('content', []) if isinstance(i, dict))]
    if end is not None:
        ref = video_ref(prefix)
        start = float(ref.get('video_start', 0))
        ref.update(video_start=start, video_end=start + end)
        row['duration'] = end
        if row.get('user_audio'):
            raise ValueError('external user audio needs explicit clipping')
    for turn in sorted(turns, key=lambda t: t['time']):
        prefix.append(dict(role=turn['role'], time=turn['time'], content=[dict(type='text', text=turn['text'])]))
    row['messages'] = json.dumps(prefix, ensure_ascii=False)
    return row


def export_counting(args):
    datasets = json.loads((args.output / 'provenance/datasets.json').read_text())
    jobs = [json.loads(line) for line in (args.output / 'provenance/counting_plan.jsonl').read_text().splitlines()]
    overrides_path = args.output / 'review/counting_scope_overrides.json'
    overrides = json.loads(overrides_path.read_text()) if overrides_path.exists() else {}
    by_dataset = defaultdict(lambda: defaultdict(list))
    review = []
    for job in jobs:
        if job['kind'] != 'quantity':
            path = args.output / 'generation/counting' / (job['key'] + '.json')
            if not path.exists():
                raise ValueError(f'counting generation incomplete: {job["key"]}')
            decision = json.loads(path.read_text())
            review_path = args.output / 'generation/counting_review' / (job['key'] + '.json')
            if review_path.exists():
                decision = json.loads(review_path.read_text())
            override = overrides.get(job['row_id'])
            if override and not job['options']:
                review.append(dict(key=job['key'], row_id=job['row_id'], reason=override, action='keep source question unchanged'))
                continue
            if not decision['accept']:
                if job['options']:
                    job['kind'] = 'quantity'
                    job['review_reason'] = decision['reason']
                else:
                    review.append(dict(key=job['key'], row_id=job['row_id'], reason=decision['reason'], action='keep source question unchanged'))
                    continue
            else:
                job['stem'] = decision['question']
                job['counts'] = decision['counts']
        by_dataset[job['dataset_index']][job['row_id']].append(job)
    version = args.counting_version
    provenance_path = args.output / 'provenance' / f'{version}_changes.jsonl'
    provenance = provenance_path.open('x')
    replacements, totals, media_cache = [], Counter(), {}
    for dataset in datasets:
        index = dataset['index']
        wanted = by_dataset.get(index)
        if not wanted:
            continue
        output = args.output / version / Path(dataset['path']).name
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(output)
        stats, buffer, seen = Counter(), [], set()
        with pq.ParquetWriter(output, SCHEMA, compression='zstd') as writer:
            for batch in pq.ParquetFile(dataset['path']).iter_batches(batch_size=1024):
                for original in batch.to_pylist():
                    stats['source_rows'] += 1
                    selected = wanted.get(original['id'])
                    if not selected:
                        buffer.append(original)
                    else:
                        seen.add(original['id'])
                        stats['changed_source_rows'] += 1
                        groups = copy.deepcopy(selected[0]['dialogue'])
                        selected_by_group = {j['group']: j for j in selected}
                        original_messages = json.loads(original['messages'])
                        original_turns = [dict(role=m['role'], time=m['time'], text=message_text(m)) for m in original_messages if m['role'] in ('user', 'assistant') and m['time'] is not None]
                        available = defaultdict(list)
                        for position, turn in enumerate(original_turns):
                            available[(turn['role'], turn['time'], turn['text'])].append(position)
                        positions = {}
                        for group in groups:
                            found = []
                            for turn in group['questions'] + group['answers']:
                                candidates = available[(turn['role'], turn['time'], turn['text'])]
                                if candidates:
                                    found.append(candidates.pop(0))
                            positions[group['index']] = found
                        residual, split_rows = copy.deepcopy(original_turns), []
                        for group in groups:
                            job = selected_by_group.get(group['index'])
                            if not job:
                                continue
                            indices = positions[group['index']]
                            if len(indices) != len(group['questions']) + len(group['answers']):
                                raise ValueError(f'selected source turns absent from parquet: {original["id"]}')
                            stats['choice_qa_opened' if job['options'] else 'open_frequency_qa'] += 1
                            answers = job['answers']
                            if job['kind'] == 'quantity':
                                question = job['stem']
                                if re.search(r'update|refresh|changes?|更新|变化', group['question'], re.I):
                                    question += '\n数量发生变化时更新回答。' if re.search('[\u4e00-\u9fff]', question) else '\nUpdate your answer when the count changes.'
                                decoded = iter(answers)
                                for position in indices:
                                    residual[position]['text'] = question if residual[position]['role'] == 'user' else next(decoded)['text']
                                stats['quantity_qa_preserved'] += 1
                                provenance.write(json.dumps(dict(dataset_index=index, row_id=original['id'], group=group['index'], kind='quantity', original_question=group['question'], question=question, answers=answers, action='remove choices; preserve update trajectory', review_reason=job.get('review_reason')), ensure_ascii=False) + '\n')
                                continue
                            for position in indices:
                                residual[position] = None
                            if not answers:
                                review.append(dict(row_id=original['id'], group=group['index'], reason='no source answer', action='excluded cumulative QA'))
                                continue
                            counts = job['counts']
                            for answer, count in zip(answers, counts):
                                explicit = number_for(answer['text'])
                                if explicit is not None and count is not None and explicit != count:
                                    raise ValueError(f'count disagrees with explicit answer: {original["id"]}')
                            drop = None
                            last_count = None
                            for i, count in enumerate(counts):
                                if count is not None:
                                    if last_count is not None and count < last_count:
                                        drop = i
                                        break
                                    last_count = count
                            kept = answers[:drop] if drop is not None else answers
                            kept_counts = counts[:drop] if drop is not None else counts
                            if len(answers) > 1 and any(c is None for c in counts):
                                review.append(dict(row_id=original['id'], group=group['index'], reason='unknown count in multi-answer cumulative trajectory', action='excluded cumulative QA', answers=answers))
                                stats['ambiguous_frequency_excluded'] += 1
                                continue
                            ref = video_ref(json.loads(original['messages']))
                            original_end = probe_end(ref, dataset['data_folder'], media_cache) - float(ref.get('video_start', 0))
                            end = min(kept[-1]['time'] + 5, original_end)
                            if drop is not None:
                                end = min(end, math.floor(answers[drop]['time']))
                                stats['decreasing_qa_truncated'] += 1
                            # Text is emitted after the whole one-second media window.
                            if math.floor(kept[-1]['time']) >= math.ceil(end):
                                review.append(dict(row_id=original['id'], group=group['index'], reason='last retained answer shares excluded media window', action='excluded cumulative QA'))
                                stats['boundary_frequency_excluded'] += 1
                                continue
                            qturns = [{**t, 'text': job['stem']} for t in group['questions']]
                            if any(t['time'] > kept[0]['time'] for t in qturns):
                                review.append(dict(row_id=original['id'], group=group['index'], reason='question asked after its first answer', action='excluded cumulative QA'))
                                stats['timing_frequency_excluded'] += 1
                                continue
                            output_id = f'-count-q{group["index"]}'
                            split_rows.append(new_row(original, output_id, qturns + kept, end))
                            stats['frequency_qa_emitted'] += 1
                            stats['frequency_multiturn_split'] += len(groups) > 1
                            provenance.write(json.dumps(dict(dataset_index=index, row_id=original['id'], output_id=original['id'] + output_id, group=group['index'], kind='frequency', original_question=group['question'], question=job['stem'], original_answers=answers, kept_answers=kept, counts=kept_counts, first_decrease_time=answers[drop]['time'] if drop is not None else None, clip_end=end, original_end=original_end), ensure_ascii=False) + '\n')
                        residual = [t for t in residual if t is not None]
                        if any(t['role'] == 'user' for t in residual) and any(t['role'] == 'assistant' for t in residual):
                            buffer.append(new_row(original, '', residual))
                        buffer.extend(split_rows)
                    if len(buffer) >= 1024:
                        stats['output_rows'] += len(buffer)
                        writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                        buffer.clear()
            if buffer:
                stats['output_rows'] += len(buffer)
                writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
        if seen != set(wanted):
            raise ValueError(f'selected source IDs not found in dataset {index}')
        replacements.append(dict(index=index, path=str(output), data_folder=dataset['data_folder'], stats=dict(stats)))
        totals.update(stats)
        print('[counting export]', index, dict(stats), flush=True)
    provenance.close()
    dump_new(args.output / 'review' / f'{version}_exclusions.json', review)
    dump_new(args.output / version / 'summary.json', dict(totals=totals, replacements=replacements, provenance_path=str(provenance_path)))


def export_hld(args):
    import av

    ids = json.loads((args.output / 'provenance/hld_pool.json').read_text())
    output = args.output / args.hld_version / 'finevideo_hld_pairs.parquet'
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    stats, labels, buffer = Counter(), Counter(), []
    provenance_path = args.output / 'provenance' / f'{args.hld_version}_pairs.jsonl'
    provenance = provenance_path.open('x')
    with pq.ParquetWriter(output, SCHEMA, compression='zstd') as writer:
        for row_id in ids:
            path = args.output / 'generation/hld' / (row_id + '.json')
            if not path.exists():
                raise ValueError(f'HLD generation incomplete: {row_id}')
            item = json.loads(path.read_text())
            stats['source_pool'] += 1
            if not item['accept']:
                stats['rejected_sources'] += 1
                continue
            review_path = args.output / 'generation/hld_review' / (row_id + '.json')
            if not review_path.exists():
                raise ValueError(f'HLD review incomplete: {row_id}')
            if not json.loads(review_path.read_text())['accept']:
                stats['review_rejected_sources'] += 1
                continue
            if item['positive_end'] < max(e['end'] for e in item['support']):
                stats['source_boundary_excluded'] += 1
                continue
            media_path = FINEVIDEO / 'videos' / (row_id[:-2] + '.mp4')
            with av.open(str(media_path)) as container:
                media_duration = float(container.duration) / float(av.time_base)
            positive_end = min(item['positive_end'], media_duration)
            if positive_end < max(e['end'] for e in item['support']):
                stats['actual_media_boundary_excluded'] += 1
                continue
            if positive_end != item['positive_end']:
                stats['positive_end_capped_to_media'] += 1
            options = [item['correct_answer'], *item['distractors'], 'Unable to answer']
            random.Random(row_id + ':20261025').shuffle(options)
            question = item['question'].strip() + '\n' + '\n'.join(f'{chr(65 + i)}. {v}' for i, v in enumerate(options)) + '\nAnswer with the letter of the correct option.'
            positive_label = chr(65 + options.index(item['correct_answer']))
            negative_label = chr(65 + options.index('Unable to answer'))
            labels[negative_label] += 1
            original = dict(id=row_id, realtime=True, duration=None, user_audio=None, messages=json.dumps([dict(role='system', time=None, content=[dict(type='text', text='You are a helpful assistant.')]), dict(role='user', time=None, content=[dict(type='video_url', video_url=dict(url=f'videos/{row_id[:-2]}.mp4'))])]))
            for kind, end, label in [('negative', item['negative_end'], negative_label), ('positive', positive_end, positive_label)]:
                time = max(0, math.ceil(end) - 1)
                turns = [dict(role='user', time=time, text=question), dict(role='assistant', time=time, text=label)]
                buffer.append(new_row(original, '-hld-' + kind, turns, end))
            provenance.write(json.dumps(dict(source_id=row_id, question=question, positive_answer=positive_label, negative_answer=negative_label, negative_end=item['negative_end'], positive_end=positive_end, media_duration=media_duration, support=item['support'], reason=item['reason']), ensure_ascii=False) + '\n')
            stats['accepted_pairs'] += 1
            if len(buffer) >= 1024:
                writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
    provenance.close()
    stats['output_rows'] = stats['accepted_pairs'] * 2
    dump_new(args.output / args.hld_version / 'summary.json', dict(stats=stats, refusal_label_distribution=labels, path=str(output), provenance_path=str(provenance_path), data_folder=str(FINEVIDEO), grounding='source activity annotations, supporting evidence IDs and timecoded speech; not frame-level visual verification'))
    print('[HLD export]', dict(stats), flush=True)


def hld_check_windows(first, last, count, rng):
    if not 1 <= count <= last - first + 1:
        raise ValueError('Insufficient distinct response windows')
    if count == 1:
        return [last]
    width = last - first
    return [
        rng.randrange(first + i * width // (count - 1), first + (i + 1) * width // (count - 1))
        for i in range(count - 1)
    ] + [last]


def export_hld_stream(args):
    output = args.output / 'hld_stream/finevideo_hld_stream.parquet'
    work = args.work_dir
    if output.exists():
        raise FileExistsError(output)
    work.mkdir(parents=True, exist_ok=True)
    staged = work / output.name
    report_path = work / 'stream_summary.json'
    provenance_path = work / 'stream_provenance.jsonl'
    excluded_path = work / 'stream_exclusions.jsonl'
    for path in (staged, report_path, provenance_path, excluded_path):
        if path.exists():
            raise FileExistsError(path)
    templates = json.loads(args.templates.read_text())['templates']
    if len({t['id'] for t in templates}) != len(templates) or len({t['text'] for t in templates}) != len(templates):
        raise ValueError('Duplicate template IDs or text')
    for template in templates:
        text = template['text']
        fields = sorted(name for _, name, _, _ in string.Formatter().parse(text) if name)
        if fields != ['check_times', 'question'] or not text.startswith('{question}\n') or not all(v in text for v in ('Yes', 'No')):
            raise ValueError(f'Invalid template: {template["id"]}')
    summary = json.loads((args.output / args.hld_version / 'summary.json').read_text())
    pairs = [json.loads(line) for line in Path(summary['provenance_path']).read_text().splitlines()]
    source = pq.read_table(summary['path'])
    source_rows = {r['id']: r for r in source.to_pylist()}
    random.Random('hld-stream-20261026').shuffle(pairs)
    stats, turn_counts, template_counts = Counter(), Counter(), Counter()
    rows, provenance, excluded = [], [], []
    for pair in pairs:
        source_id = pair['source_id']
        positive = source_rows[source_id + '-hld-positive']
        negative = source_rows[source_id + '-hld-negative']
        if positive['duration'] != pair['positive_end'] or negative['duration'] != pair['negative_end']:
            raise ValueError(f'Source bounds differ from provenance: {source_id}')
        no_last = math.floor(pair['negative_end']) - 1
        yes_first = math.ceil(pair['positive_end']) - 1
        last_full = math.floor(pair['media_duration']) - 1
        if last_full - yes_first + 1 < 2:
            excluded.append(dict(source_id=source_id, reason='Fewer than two positive response windows before media end'))
            continue
        rng = random.Random(source_id + ':hld-stream-20261026')
        count = 3 + sum(pair['negative_end'] >= bound for bound in (10, 20, 40, 80, 160, 320))
        yes_count = 2 if count == 3 else count // 2
        if count >= 5 and count % 2:
            yes_count += rng.randrange(2)
        yes_count = min(yes_count, last_full - yes_first + 1)
        yes_last = min(last_full, yes_first + rng.randint(max(3, yes_count - 1), 8))
        no_windows = hld_check_windows(0, no_last, count - yes_count, rng)
        yes_windows = [yes_first] + hld_check_windows(yes_first + 1, yes_last, yes_count - 1, rng)
        windows = no_windows + yes_windows
        end = float(windows[-1] + 1)
        question, separator, _ = pair['question'].partition('\nA. ')
        if not separator or not question.strip():
            raise ValueError(f'Missing original question: {source_id}')
        template = templates[len(rows) % len(templates)]
        check_times = ', '.join(str(second + 1) for second in windows)
        prompt = template['text'].format(question=question, check_times=check_times)
        turns = [dict(role='user', time=0.0, text=prompt)]
        turns += [dict(role='assistant', time=float(second), text='No') for second in no_windows]
        turns += [dict(role='assistant', time=float(second), text='Yes') for second in yes_windows]
        original = dict(positive, id=source_id)
        row = new_row(original, '-hld-stream', turns, end)
        rows.append(row)
        provenance.append(dict(
            output_id=row['id'], source_id=source_id, template_id=template['id'], question=question,
            negative_end=pair['negative_end'], positive_end=pair['positive_end'],
            media_duration=pair['media_duration'], clip_end=end,
            check_times=[second + 1 for second in windows],
            no_windows=no_windows, yes_windows=yes_windows,
        ))
        stats['No'] += len(no_windows)
        stats['Yes'] += len(yes_windows)
        turn_counts[count] += 1
        template_counts[template['id']] += 1
    if not rows:
        raise ValueError('No eligible HLD trajectories')
    table = pa.Table.from_pylist(rows, schema=source.schema)
    with staged.open('xb') as handle:
        pq.write_table(table, handle, compression='zstd')
    checked = pq.read_table(staged)
    if not checked.equals(table):
        raise ValueError('Parquet readback differs')
    seen = set()
    for row, record in zip(checked.to_pylist(), provenance):
        messages = json.loads(row['messages'])
        questions = [m for m in messages if m['role'] == 'user' and message_text(m)]
        answers = [m for m in messages if m['role'] == 'assistant']
        if row['id'] in seen or len(questions) != 1 or questions[0]['time'] != 0:
            raise ValueError(f'Invalid question layout: {row["id"]}')
        seen.add(row['id'])
        expected = [(s, 'No') for s in record['no_windows']] + [(s, 'Yes') for s in record['yes_windows']]
        if [(m['time'], message_text(m)) for m in answers] != expected or not 3 <= len(answers) <= 9:
            raise ValueError(f'Invalid answer trajectory: {row["id"]}')
        if any(s + 1 > record['negative_end'] for s in record['no_windows']):
            raise ValueError(f'Negative answer exceeds original boundary: {row["id"]}')
        if any(s + 1 < record['positive_end'] for s in record['yes_windows']):
            raise ValueError(f'Positive answer precedes original boundary: {row["id"]}')
        ref = video_ref(messages)
        if ref['video_start'] != 0 or ref['video_end'] != row['duration'] or row['duration'] > record['media_duration']:
            raise ValueError(f'Invalid media bounds: {row["id"]}')
        if not (Path(summary['data_folder']) / ref['url']).is_file():
            raise FileNotFoundError(ref['url'])
    for path, records in ((provenance_path, provenance), (excluded_path, excluded)):
        with path.open('x') as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as handle:
        pq.write_table(checked, handle, compression='zstd')
    if not pq.read_table(output).equals(checked):
        raise ValueError('Published parquet differs from validated data')
    report = dict(
        source_pairs=len(pairs), output_rows=len(rows), excluded_rows=len(excluded),
        assistant_turns=sum(stats.values()), answers=dict(stats), turns_per_row=dict(turn_counts),
        templates=len(templates), template_usage=dict(template_counts),
        unique_prompts=len({message_text(next(m for m in json.loads(r['messages']) if m['role'] == 'user' and message_text(m))) for r in rows}),
        path=str(output), data_folder=summary['data_folder'], templates_path=str(args.templates),
        provenance_path=str(provenance_path), source_path=summary['path'],
        grounding='Existing HLD questions and negative/positive boundaries; no regenerated questions or visual reannotation',
        timing='Prompt checkpoint s+1 corresponds to the response after stream window [s,s+1)',
        validation='Parquet readback, original bounds, 3-9 answers, one question at zero, monotone No/Yes, media paths',
    )
    dump_new(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def manifest(args):
    datasets = json.loads((args.output / 'provenance/datasets.json').read_text())
    summary = json.loads((args.output / args.counting_version / 'summary.json').read_text())
    replacements = {d['index']: d['path'] for d in summary['replacements']}
    entries = [dict(path=replacements.get(d['index'], d['path']), data_folder=d['data_folder'], data_type='parquet') for d in datasets]
    hld = json.loads((args.output / args.hld_version / 'summary.json').read_text())
    entries.append(dict(path=hld['path'], data_folder=hld['data_folder'], data_type='parquet'))
    with (args.output / args.manifest_name).open('x') as handle:
        yaml.safe_dump(dict(datasets=entries), handle, allow_unicode=True, sort_keys=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['plan', 'generate', 'counting', 'hld', 'hld-stream', 'manifest', 'joyai-supplements'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, default=Path('results/training_distribution_audit_20261025_172736'))
    parser.add_argument('--target', choices=['hld', 'hld_review', 'counting', 'counting_review'], default='hld')
    parser.add_argument('--base-url', default='https://copilot.tencent.com/v2')
    parser.add_argument('--model', default='deepseek-v4.1-flash')
    parser.add_argument('--workers', type=int, default=48)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--run-tag', default='main')
    parser.add_argument('--counting-version', default='counting')
    parser.add_argument('--hld-version', default='hld')
    parser.add_argument('--manifest-name', default='datasets.yaml')
    parser.add_argument('--cleanup-plan', type=Path)
    parser.add_argument('--templates', type=Path)
    parser.add_argument('--work-dir', type=Path)
    args = parser.parse_args()
    if args.mode == 'hld-stream':
        if args.templates is None or args.work_dir is None:
            parser.error('--templates and --work-dir are required for hld-stream')
        export_hld_stream(args)
        return
    if args.mode == 'joyai-supplements':
        if args.cleanup_plan is None:
            parser.error('--cleanup-plan is required for joyai-supplements')
        clean_joyai_supplements(args)
        return
    for folder in ['hld', 'counting', 'provenance', 'generation', 'review']:
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    {'plan': plan, 'generate': generate, 'counting': export_counting, 'hld': export_hld, 'manifest': manifest}[args.mode](args)


if __name__ == '__main__':
    main()

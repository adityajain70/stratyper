import ast
from collections import Counter
import contextlib
import importlib
import json
from pathlib import Path
import random
import sys
import types

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from discovery_sampling import character_pattern, select_values, discovery_values_to_text
from evaluate_sampling import metrics, requests, prepare, report, hash_json
from run_sampling_experiment import reserve_run, fingerprint, validate_cache_columns


@pytest.mark.parametrize('value,pattern', [('09X163','99A999'), ('100001','999999'),
    ('Queens','Aaaaaa'), ('Éé٣²-中🙂 e\u0301','Aa99-中🙂 a\u0301')])
def test_signatures(value, pattern):
    assert character_pattern(value) == pattern


@pytest.mark.parametrize('method', ['pattern','controlled_length','controlled_random'])
def test_budget_and_order(method):
    values = ['A123','a123','1234','a123','x','yy','z-8']
    for k in (0,1,3,10):
        actual = select_values(values, k, random.Random(5), method)
        assert actual == select_values(reversed(values), k, random.Random(5), method)
        assert len(actual) == len(set(actual)) == min(k,len(set(values)))
        assert set(actual) <= set(values)
    assert select_values([], 10, random.Random(1), method) == []
    with pytest.raises(ValueError): select_values(values, -1, random.Random(1), method)


def test_exhausted_strata_and_equal_length_concepts():
    values = ['000001','000002','000003','000004','ABCDEF']
    assert set(select_values(values, 5, random.Random(3))) == set(values)
    chosen = select_values(values, 2, random.Random(3))
    assert 'ABCDEF' in chosen and len(chosen) == 2
    # M > k: top distinct-population strata win; rare concepts can be missed.
    assert 'ABCDEF' not in select_values(values, 1, random.Random(3))


def load_prompt_and_llm(monkeypatch):
    # Execute the REAL original sampler with minimal globals; avoid loading
    # embedding models/SDKs, but retain baseline behavior for compatibility checks.
    tree = ast.parse((ROOT/'src/utils.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'sample_values_to_text')
    ns = dict(pd=pd, Counter=Counter, choice=random.choice, sample=random.sample)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'utils.py', 'exec'), ns)
    utils = types.ModuleType('utils')
    utils.sample_values_to_text = ns['sample_values_to_text']
    utils.df_to_text = lambda *args, **kwargs: 'table'
    utils.extract_dict_from_response = json.loads
    utils.log_llm_call = lambda **kwargs: None
    utils.suppress_output = contextlib.nullcontext
    utils.get_client = lambda api: (_ for _ in ()).throw(AssertionError('Network is forbidden'))
    monkeypatch.setitem(sys.modules, 'utils', utils)
    monkeypatch.setitem(sys.modules, 'tqdm', types.SimpleNamespace(tqdm=lambda x: x))
    for mod in ('prompts','llm_inference'):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    return importlib.import_module('prompts'), importlib.import_module('llm_inference')


def test_pooled_nulls_typed_values_and_legacy_default(monkeypatch):
    prompts, _ = load_prompt_and_llm(monkeypatch)
    dfs = [pd.DataFrame({'c':['A11','A12',None]}),pd.DataFrame({'d':['111','112','a11']})]
    index = {v:{'existing'} for v in ('A11','111','a11')}
    for pooled in (True,False):
        _, text = prompts.cluster_type_annotation_prompt(dfs,['c','d'],num_samples=2,
            inverted_index=index, semantic_types=['existing'], whole_cluster_samples=pooled,
            discovery_sampler='pattern', column_ids=[('a','c'),('b','d')])
        samples = [line.removeprefix('Sample Values: ').split(' | ') for line in text.splitlines()
                   if line.startswith('Sample Values: ')]
        assert len(samples) == (1 if pooled else 2)
        assert all(len(s) == 2 and len(set(s)) == 2 for s in samples)
        assert 'Possible Semantic Types: existing' in text
        assert 'None' not in ''.join(v for s in samples for v in s)
    random.seed(4)
    original = prompts.cluster_type_annotation_prompt(dfs,['c','d'],inverted_index=index)
    random.seed(4)
    explicit = prompts.cluster_type_annotation_prompt(dfs,['c','d'],inverted_index=index,discovery_sampler='baseline')
    assert original == explicit


def test_mocked_discovery_pipeline(tmp_path,monkeypatch):
    _, llm = load_prompt_and_llm(monkeypatch)
    pd.DataFrame({'code':['09X163','100001','abc123'], 'other':['a','b','c']}).to_csv(tmp_path/'a.csv',index=False)
    captured = []
    def create(**kwargs):
        captured.append(kwargs)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"answer":["school code"]}'))],
            usage=types.SimpleNamespace(prompt_tokens=20,completion_tokens=5,model_dump=lambda:{"prompt_tokens":20,"completion_tokens":5}))
    monkeypatch.setattr(llm, 'get_client',lambda api:types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))))
    result = llm.retrieve_seed_types(str(tmp_path),None,[[('a.csv','code')]],num_samples=2,
        discovery_sampler='pattern', discovery_seed=4)
    assert result[3] == {'a.csv':{'code':['school code']}}
    assert len(captured) == 1
    prompt = captured[0]['messages'][0]['content']  # existing baseline message shape
    assert len(prompt.split('Sample Values: ')[1].splitlines()[0].split(' | ')) == 2
    assert result[-2:] == (20,5)


def test_all_discovery_paths_forward_override():
    tree = ast.parse((ROOT/'src/stratyper.py').read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
             and n.func.id in ('retrieve_seed_types','cluster_type_annotation')]
    assert len(calls) == 3
    for call in calls:
        assert {'discovery_sampler','discovery_seed'} <= {kw.arg for kw in call.keywords}
    # Refinement/CCTA/judge functions never accept or receive the override.
    for path in ('stratyper.py','llm_inference.py'):
        for call in ast.walk(ast.parse((ROOT/'src'/path).read_text())):
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id in ('closed_cta_single','judge_column_type'):
                assert 'discovery_sampler' not in {kw.arg for kw in call.keywords}


def test_cache_guard(tmp_path):
    out = tmp_path/'run'
    reserve_run(out, {'config':{'sampler':'pattern'}})
    reserve_run(out, {'config':{'sampler':'pattern'}})
    with pytest.raises(ValueError): reserve_run(out, {'config':{'sampler':'controlled_length'}})
    legacy=tmp_path/'legacy'; legacy.mkdir(); (legacy/'all_annotations.pickle').touch()
    with pytest.raises(ValueError): reserve_run(legacy,{})


def test_missing_and_empty_judgments():
    m=metrics([['good','unknown'],[]],[['correct',None],[]])
    assert m['coverage'] == .5 and m['precision_micro_lower'] == .5
    assert m['precision_micro_upper'] == 1 and m['unresolved_judgments'] == 1
    assert metrics([[]],[[]])['precision_micro_lower'] is None
    assert metrics([],[])['coverage'] is None


def test_shared_evidence_and_label_cache_keys(tmp_path):
    import pickle
    pd.DataFrame({'a':['NY','LA'], 'n':[1,2]}).to_csv(tmp_path/'table.csv',index=False)
    a=tmp_path/'a.pickle'; b=tmp_path/'b.pickle'
    a.write_bytes(pickle.dumps({'table.csv':{'a':['City','City']}}))
    b.write_bytes(pickle.dumps({'table.csv':{'a':['Place']}}))
    bundle_path=tmp_path/'bundle.json'
    prepare(types.SimpleNamespace(dataset=str(tmp_path),annotations=[f'A={a}',f'B={b}'],seed=42,
        samples=20,context_rows=1,bundle=str(bundle_path)))
    bundle=json.loads(bundle_path.read_text())
    assert len(bundle['columns']) == 2 and bundle['methods']['A'] == [['City'],[]]
    req=list(requests(bundle,'judge'))
    assert len(req)==2 and req[0][0]!=req[1][0]
    assert all('methods' not in json.dumps(r[3]) for r in req)
    assert req[0][0] != list(requests(bundle,'other-judge'))[0][0]
    changed=json.loads(json.dumps(bundle));changed['columns'][0]['evidence']['values']=['X']
    assert req[0][0] != list(requests(changed,'judge'))[0][0]
    report(types.SimpleNamespace(judgments=str(tmp_path/'missing.jsonl'),model='judge',output=str(tmp_path/'report.json')),bundle)
    results=json.loads((tmp_path/'report.json').read_text())['metrics']
    assert results['A']['all']['eligible_columns']==results['B']['all']['eligible_columns']==2
    assert results['A']['all']['unresolved_judgments']==1


@pytest.mark.parametrize('row_mode', ['off', 'representative'])
def test_cascade_and_cli_cache_guard(tmp_path, monkeypatch, row_mode):
    import os
    import pickle
    from constants import NAN_VALUES
    from discovery_sampling import SAMPLERS
    _, llm = load_prompt_and_llm(monkeypatch)
    pd.DataFrame({'a':['A12','123'], 'b':['A12','123'],
                  'c':['x12','456'], 'd':['x12','456']}).to_csv(tmp_path/'t.csv',index=False)
    captured=[]
    def create(**kwargs):
        captured.append(kwargs)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"answer":["code"]}'))],
            usage=types.SimpleNamespace(prompt_tokens=20,completion_tokens=5,model_dump=lambda:{"prompt_tokens":20,"completion_tokens":5}))
    monkeypatch.setattr(llm,'get_client',lambda api:types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))))
    tree=ast.parse((ROOT/'src/stratyper.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
    ns=dict(os=os,pd=pd,np=__import__('numpy'),pickle=pickle,json=json,SAMPLERS=SAMPLERS,
            context_options=__import__('discovery_context').context_options,
            NAN_VALUES=NAN_VALUES,is_numeric_dtype=pd.api.types.is_numeric_dtype,
            retrieve_seed_types=llm.retrieve_seed_types,cluster_type_annotation=llm.cluster_type_annotation,
            suppress_output=contextlib.nullcontext,tqdm=lambda x:x)
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'stratyper.py','exec'),ns)
    kwargs=dict(dataset_path=str(tmp_path),respath=str(tmp_path/'run'),metadata_path=None,
                other_annotations_paths=None,thresholds={'name_clusters':[.99,.9],'value_clusters':[.99,.9]},
                number_of_samples_ctd=2,number_of_samples_ccta=10,number_of_rows_ccta=3,number_of_rows_judge=10,
                min_cluster_size=2,sampling_type='length',providers={'ctd':'mock'},models={'ctd':'mock'},
                temperatures={'ctd':.3},context='most_frequent_5',discovery_sampler='pattern',
                discovery_row_context={'mode':row_mode})
    s=ns['Stratyper'](**kwargs)
    s.clusters_combined={(.99,.99):[[('t.csv','a'),('t.csv','b')]],
                         (.9,.9):[[('t.csv','a'),('t.csv','b')],[('t.csv','c'),('t.csv','d')]]}
    s.column_type_discovery()
    assert len(captured)==2  # initial discovery AND cascade discovery
    assert all(('Row context (data' in c['messages'][0]['content']) == (row_mode != 'off') for c in captured)
    assert set(s.annotations['stage_1']['t.csv'])=={'a','b','c','d'}
    ns['Stratyper'](**kwargs)  # same settings may resume
    with pytest.raises(ValueError):
        ns['Stratyper'](**dict(kwargs,discovery_row_context={'mode':'off' if row_mode!='off' else 'representative'}))
    with pytest.raises(ValueError): ns['Stratyper'](**dict(kwargs,discovery_sampler='controlled_length'))
    legacy=tmp_path/'legacy';legacy.mkdir();(legacy/'annotations_stage_1.pickle').touch()
    with pytest.raises(ValueError): ns['Stratyper'](**dict(kwargs,respath=str(legacy)))


def test_fingerprint_invalidates_data_config_and_source(tmp_path):
    import pickle
    tables=tmp_path/'tables'; tables.mkdir(); (tables/'t.csv').write_text('c\na\n')
    cache=tmp_path/'cache';cache.mkdir()
    for kind in ('name','value','num_value'):
        (cache/f'column_{kind}_embeddings_._model.pickle').write_bytes(pickle.dumps({}))
    config=dict(dataset_path=str(tables),embedding_path=str(cache),models={'embedding_model':'./model'},discovery_sampler='pattern')
    before=fingerprint(config)
    # Snapshot config independently so callers cannot mutate a recorded identity.
    before=json.loads(json.dumps(before))
    assert before != fingerprint(dict(config, discovery_sampler='controlled_length'))
    (tables/'t.csv').write_text('c\nb\n')
    assert before!=fingerprint(config)
    with pytest.raises(ValueError): validate_cache_columns(config)


def test_judge_cap_and_malformed_response_stays_unresolved(tmp_path, monkeypatch):
    from evaluate_sampling import judge, load_judgments
    bundle={'dataset_hash':'fixed','columns':[{'id':['t.csv','c'],'evidence':{'values':['A1']}}],
            'methods':{'A':[['code','identifier']]}}
    calls=[]
    def create(**kwargs):
        calls.append(kwargs)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='not JSON'))],
                                     usage=types.SimpleNamespace(model_dump=lambda:{'prompt_tokens':5}))
    def client(**kwargs):
        assert kwargs['max_retries']==0
        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules,'openai',types.SimpleNamespace(OpenAI=client))
    path=tmp_path/'judgments.jsonl'
    args=types.SimpleNamespace(judgments=str(path),model='judge',execute=False,max_calls=None)
    judge(args,bundle)
    assert not calls and not path.exists()  # default is a truly offline count
    args.execute=True;args.max_calls=1
    with pytest.raises(RuntimeError): judge(args,bundle)
    assert len(calls)==1
    assert list(load_judgments(path).values())[0]['judgment'] is None
    assert len(path.read_text().splitlines())==1

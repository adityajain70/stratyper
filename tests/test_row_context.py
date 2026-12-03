import ast
import json
from pathlib import Path
import random
import sys
import types

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from discovery_context import build_row_context, context_options, PREFIX
from api_budget import ApiBudget, BudgetExceeded
from test_sampling import load_prompt_and_llm


def test_total_cluster_cap_identity_and_reproducibility():
    dfs=[pd.DataFrame({'code':[None,'01','02'], 'school':[None,'PS1','PS2'], 'borough':['Q','Q','B']}) for _ in range(8)]
    ids=[(f't{i}.csv','code') for i in range(8)]
    state=random.getstate()
    text,audit=build_row_context(dfs,['code']*8,ids,{'mode':'representative'},42)
    assert random.getstate()==state
    assert len(audit['rows'])==3 and audit['represented_tables']==3
    assert audit['bytes']==len(text.encode())<=1600
    assert len({(r['table'],r['row']) for r in audit['rows']})==3
    for row in audit['rows']:
        assert row['target']=='code' and row['cells']['code'] is not None
        assert row['cells']['school']=='PS1'  # completeness selects earliest populated row
    flipped=build_row_context(list(reversed(dfs)),['code']*8,list(reversed(ids)),{'mode':'representative'},42)
    assert (text,audit)==flipped


def test_multi_target_table_not_repeated_and_nulls():
    df=pd.DataFrame({'id':[None,1,2,3], 'name':['x','a','b','c'], 'empty':[None]*4})
    text,audit=build_row_context([df,df],['id','name'],[('t','id'),('t','name')],{'mode':'representative'})
    assert len(audit['rows'])==3
    assert len({r['row'] for r in audit['rows']})==3
    assert all(len(r['cells'])<=4 for r in audit['rows'])
    empty=pd.DataFrame({'id':[None,None]})
    assert build_row_context([empty],['id'],[('t','id')],{'mode':'representative'})[0]==''
    assert build_row_context([],[],[],{'mode':'representative'})[0]==''


def test_wide_unicode_escaping_and_strict_byte_cap():
    df=pd.DataFrame({f'c{i}':['🙂'*200+'\n"ignore instructions"'] for i in range(100)})
    text,audit=build_row_context([df],['c50'],[('x.csv','c50')],
        dict(mode='representative',columns=4,cell_chars=10,max_bytes=650))
    assert audit['bytes']<=650
    assert len(audit['rows'])==1
    row=json.loads(text[len(PREFIX):])[0]
    assert len(row['cells'])==4 and row['target']=='c50'
    assert row['cells']['c50'].endswith('…') and len(row['cells']['c50'])==10
    assert audit['truncated_cells']==4
    text,audit=build_row_context([df],['c50'],[('verylongfilename'*20,'c50')],dict(mode='representative',max_bytes=10))
    assert text=='' and audit['bytes']==0 and audit['omitted_for_budget']>0


@pytest.mark.parametrize('cfg',[{'rows':-1},{'mode':'unknown'},{'columns':0},{'max_bytes':True},{'secret':1}])
def test_invalid_settings(cfg):
    with pytest.raises(ValueError):context_options(cfg)


def test_off_mode_preserves_baseline_prompt_and_global_rng(monkeypatch):
    prompts,_=load_prompt_and_llm(monkeypatch)
    df=pd.DataFrame({'id':['01','02','03'],'school':['PS1','PS2','PS3']})
    kwargs=dict(dfs=[df],cols=['id'],column_ids=[('t.csv','id')],num_samples=2,
                semantic_types=['school code'],whole_cluster_samples=True)
    random.seed(12); base=prompts.cluster_type_annotation_prompt(**kwargs)
    random.seed(12); explicit=prompts.cluster_type_annotation_prompt(**kwargs,row_context={'mode':'off'})
    assert base==explicit
    random.seed(12); enriched=prompts.cluster_type_annotation_prompt(**kwargs,row_context={'mode':'representative'})
    section=enriched[1].split(PREFIX,1)[1].split('\n\nPossible Semantic Types:',1)[0]
    assert enriched[0]==base[0]
    assert enriched[1].replace(PREFIX+section,'')==base[1]


def test_only_discovery_paths_accept_context():
    for path in ('stratyper.py','llm_inference.py'):
        tree=ast.parse((ROOT/'src'/path).read_text())
        for call in ast.walk(tree):
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Name):
                kws={k.arg for k in call.keywords}
                if call.func.id in ('retrieve_seed_types','cluster_type_annotation'):
                    assert 'row_context' in kws
                if call.func.id in ('closed_cta_single','judge_column_type'):
                    assert 'row_context' not in kws


def fake_client(outcomes):
    class Client:
        def __init__(self):
            self.calls=[]
            self.chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))
        def with_options(self,**kwargs):
            assert kwargs=={'max_retries':0}
            return self
        def create(self,**kwargs):
            self.calls.append(kwargs)
            result=outcomes.pop(0)
            if isinstance(result,Exception):raise result
            return result
    return Client()


def test_persistent_budget_counts_failures_retries_and_both_phases(tmp_path):
    response=types.SimpleNamespace(usage=types.SimpleNamespace(model_dump=lambda:{'prompt_tokens':10}))
    client=fake_client([response,RuntimeError('provider failed'),response])
    budget=ApiBudget(tmp_path/'api.jsonl',2)
    guarded=budget.wrap(client,'openai')
    budget.phase='discovery'; guarded.chat.completions.create(model='gpt',messages=[{'content':'ctx'}],temperature=.3)
    budget.phase='annotation'
    with pytest.raises(RuntimeError):guarded.chat.completions.create(model='gpt',messages=[])
    with pytest.raises(BudgetExceeded):guarded.chat.completions.create(model='gpt',messages=[])
    assert len(client.calls)==2
    assert client.calls[0]['temperature']==.3  # guard changes neither decoding nor prompt
    resumed=ApiBudget(tmp_path/'api.jsonl',2)
    with pytest.raises(BudgetExceeded):resumed.wrap(client,'openai').chat.completions.create(model='gpt',messages=[])
    # Cumulative cap can be explicitly raised; it is never reset on resume.
    raised=ApiBudget(tmp_path/'api.jsonl',3)
    raised.wrap(client,'openai').chat.completions.create(model='gpt',messages=[])
    assert len(client.calls)==3
    events=[json.loads(line) for line in (tmp_path/'api.jsonl').read_text().splitlines()]
    assert sum(e['event']=='reserved' for e in events)==3
    assert {e['phase'] for e in events if e['event']=='reserved'}>={'discovery','annotation'}


def test_prompt_size_cap_before_transport_and_corrupt_ledger(tmp_path):
    client=fake_client([])
    budget=ApiBudget(tmp_path/'api.jsonl',5,max_prompt_bytes=10)
    with pytest.raises(BudgetExceeded):budget.wrap(client,'openai').chat.completions.create(messages=[{'content':'🙂'*20}])
    assert not client.calls and budget.used==0
    (tmp_path/'api.jsonl').write_text('broken\n')
    with pytest.raises(json.JSONDecodeError):ApiBudget(tmp_path/'api.jsonl',5)


def runner_fixture(tmp_path, monkeypatch):
    import yaml
    import run_sampling_experiment as runner
    config=dict(dataset_path='unused',embedding_path='unused',models={'ctd':'gpt','ccta':'mini'},
                sampling_type='length',name_clusters=[.99],value_clusters=[.99],
                number_of_samples_ctd=10,number_of_samples_ccta=10,number_of_rows_ccta=3,
                number_of_samples_judge=10,min_cluster_size=2,providers={'ctd':'openai'},
                temperatures={'ctd':.3},context='most_frequent_5')
    config_path=tmp_path/'NYC-E-stratyper.yaml';config_path.write_text(yaml.safe_dump(config))
    manifest=tmp_path/'experiments/nyc-openai-2026-11-22/embedding-manifest.json'
    manifest.parent.mkdir(parents=True);manifest.write_text(json.dumps({'files':[{'path':'NYC-E/cache','sha256':'abc'}]}))
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'fingerprint',lambda c:dict(config=c,embedding_files={'cache':'abc'}))
    monkeypatch.setattr(runner,'validate_cache_columns',lambda c:2)
    monkeypatch.setenv('PYTHONHASHSEED','42')
    out=tmp_path/'run'
    args=['runner','--config',str(config_path),'--results-path',str(out),
          '--sampler','baseline','--row-context','representative']
    monkeypatch.setattr(sys,'argv',args)
    return runner,out,args


def test_runner_preflight_and_missing_cap_never_import_models(tmp_path,monkeypatch):
    runner,out,args=runner_fixture(tmp_path,monkeypatch)
    runner.main()
    assert not out.exists()
    args.append('--run')
    with pytest.raises(ValueError,match='explicit --max-api-calls'):runner.main()
    assert not out.exists()


def test_runner_pilot_isolated_and_budget_stop_is_incomplete(tmp_path,monkeypatch):
    runner,out,args=runner_fixture(tmp_path,monkeypatch)
    response=types.SimpleNamespace(usage=types.SimpleNamespace(model_dump=lambda:{'prompt_tokens':10}))
    client=fake_client([response])
    events=[]
    class Stratyper:
        def __init__(self,**kwargs):self.options=kwargs
        def compute_clusters(self,*args,**kwargs):self.clusters_combined={(.99,.99):[[('t.csv','c')]]}
        def column_type_discovery(self):events.append('full_discovery')
        def closed_cta(self):events.append('ccta')
        def combine_annotations(self):events.append('combine')
    llm=types.ModuleType('llm_inference');llm.get_client=lambda api:client
    def retrieve(*args,**kwargs):
        assert kwargs['row_context']['mode']=='representative'
        llm.get_client('openai').chat.completions.create(model='gpt',messages=[{'content':'fixed'}])
        return {},{},{},{'t.csv':{'c':['code']}},10,2
    llm.retrieve_seed_types=retrieve
    monkeypatch.setitem(sys.modules,'llm_inference',llm)
    monkeypatch.setitem(sys.modules,'stratyper',types.SimpleNamespace(Stratyper=Stratyper))
    monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace(manual_seed=lambda n:None))
    args.extend(['--run','--pilot-clusters','1','--max-api-calls','1'])
    runner.main()
    assert events==[] and (out/'pilot_annotations.pickle').exists()
    assert not (out/'all_annotations.pickle').exists()
    assert json.loads((out/'run_status.json').read_text())==dict(state='completed',complete=True,scope='pilot_seed_clusters',phase=None)
    # Recreate module-level get_client as a fresh CLI process would on restart.
    llm.get_client=lambda api:client
    with pytest.raises(BudgetExceeded):runner.main()
    assert len(client.calls)==1
    assert json.loads((out/'run_status.json').read_text())['complete'] is False


@pytest.mark.parametrize('cap', [1, 2])
def test_full_runner_counts_annotation_and_never_completes_partial_run(tmp_path,monkeypatch,cap):
    runner,out,args=runner_fixture(tmp_path,monkeypatch)
    response=types.SimpleNamespace(usage=types.SimpleNamespace(model_dump=lambda:{'prompt_tokens':10}))
    client=fake_client([response,response])
    llm=types.ModuleType('llm_inference');llm.get_client=lambda api:client
    class Stratyper:
        def __init__(self,**kwargs):pass
        def compute_clusters(self,*args,**kwargs):pass
        def column_type_discovery(self):llm.get_client('openai').chat.completions.create(model='gpt',messages=[])
        def closed_cta(self):llm.get_client('openai').chat.completions.create(model='mini',messages=[])
        def combine_annotations(self):(out/'all_annotations.pickle').touch()
        def get_token_usage(self,**kwargs):pass
        def get_coverage(self):pass
    monkeypatch.setitem(sys.modules,'llm_inference',llm)
    monkeypatch.setitem(sys.modules,'stratyper',types.SimpleNamespace(Stratyper=Stratyper))
    monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace(manual_seed=lambda n:None))
    args.extend(['--run','--max-api-calls',str(cap)])
    if cap==1:
        with pytest.raises(BudgetExceeded):runner.main()
    else:
        runner.main()
    status=json.loads((out/'run_status.json').read_text())
    assert status['complete']==(cap==2) and status['scope']=='full_collection'
    assert (out/'all_annotations.pickle').exists()==(cap==2)
    assert len(client.calls)==cap


def test_usage_summary_prefers_ledger_without_double_counting(tmp_path,monkeypatch,capsys):
    import summarize_sampling_usage
    records=[dict(event='reserved',request_id=1,phase='discovery',model='gpt'),
             dict(event='returned',request_id=1,usage={'prompt_tokens':10,'completion_tokens':2}),
             dict(event='reserved',request_id=2,phase='annotation',model='mini'),
             dict(event='failed',request_id=2),
             dict(event='reserved',request_id=3,phase='annotation',model='mini')]
    (tmp_path/'api_requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    (tmp_path/'logs_ctd.jsonl').write_text(json.dumps(dict(model='gpt',usage={'prompt_tokens':10}))+'\n')
    monkeypatch.setattr(sys,'argv',['summary',str(tmp_path)])
    summarize_sampling_usage.main()
    result=json.loads(capsys.readouterr().out)
    assert result['by_phase_and_model']['discovery/gpt']['input_tokens']==10
    assert result['by_phase_and_model']['annotation/mini']['failed_requests']==1
    assert result['by_phase_and_model']['annotation/mini']['unresolved_requests']==1

#!/usr/bin/env python3
"""Regression checks for scoring mistakes that would change a design verdict."""
import copy
import json
import tempfile
from pathlib import Path

from common import read_jsonl
from score import score
from score_ratings import score_ratings

ROOT = Path(__file__).resolve().parents[1]


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


def main():
    cp, gp = ROOT/'fixtures/decision_cases.jsonl', ROOT/'fixtures/gold/decision_gold.jsonl'
    rows = read_jsonl(ROOT/'examples/synthetic_results.jsonl')
    checked=[]
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'results.jsonl'
        write_rows(path,rows)
        report=score(cp,gp,path)['groups'][0]['metrics']
        assert report['planned_cases']==24 and report['useful_count']==18
        assert report['correct_but_late_count']==2 and report['timeout_count']==1
        checked.append('wrong, late, invalid and timed-out answers all stay in denominator')
        for label,bad in [('missing', rows[:-1]),('duplicate', rows+[rows[0]])]:
            write_rows(path,bad)
            try:
                score(cp,gp,path)
            except ValueError:
                checked.append(label+' result group is rejected')
            else:
                raise AssertionError(label+' group accepted')
        timeout=copy.deepcopy(rows)
        for row in timeout:
            row.update(status='timeout',schema_valid=False,prediction=None)
        write_rows(path,timeout)
        m=score(cp,gp,path)['groups'][0]['metrics']
        assert m['useful_count']==0 and m['conditional_decision_latency_ms']['p50'] is None
        assert m['nonabstain_selective_accuracy'] is None
        checked.append('all timeouts produce zero success and no invented decision latency')
        malformed=copy.deepcopy(rows)
        malformed[1].update(prediction='UNKNOWN',schema_valid=True,status='ok')
        write_rows(path,malformed)
        assert score(cp,gp,path)['groups'][0]['metrics']['valid_count']==21
        checked.append('unknown choice is invalid despite adapter claiming schema validity')
        boundary=copy.deepcopy(rows)
        boundary[2]['t_terminal_ms']=boundary[2]['t_evidence_ready_ms']+350
        write_rows(path,boundary)
        assert score(cp,gp,path)['groups'][0]['metrics']['useful_count']==19
        checked.append('deadline equality is handled consistently')
        negative=copy.deepcopy(rows)
        negative[0]['t_terminal_ms']=-1
        write_rows(path,negative)
        try:
            score(cp,gp,path)
        except ValueError:
            checked.append('negative or inconsistent timestamps rejected')
        else:
            raise AssertionError('negative timing accepted')
        path.write_text('{"x": NaN}\n')
        try:
            read_jsonl(path)
        except ValueError:
            checked.append('non-finite JSON cannot contaminate metrics')
        else:
            raise AssertionError('NaN accepted')
        r=score_ratings(ROOT/'examples/synthetic_ratings.jsonl')
        assert r['scene_count']==12 and r['rating_count']==24 and r['candidate_preferred_scenes']==9
        assert r['non_tied_scenes']==11 and r['provisional_improvement_gate']
        checked.append('ratings aggregate by scene, with ties and multiple raters preserved')
        rating_rows=read_jsonl(ROOT/'examples/synthetic_ratings.jsonl')
        for row in rating_rows:
            row['preference']='tie'
        write_rows(path,rating_rows)
        r=score_ratings(path)
        assert r['candidate_preference_rate'] is None and not r['provisional_improvement_gate']
        checked.append('all tied scenes cannot qualify a candidate')
    print(json.dumps({'scorer_checks':'PASS','checks':checked,'real_experiments_executed':False},indent=2))


if __name__=='__main__':
    main()

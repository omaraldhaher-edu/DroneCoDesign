"""Portable experiment bundles, audited against raw requests, results and traces."""

import argparse
from dataclasses import replace
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

from .benchmark import number_label
from .catalog import SyntheticCatalog, BuildError, build_vehicle
from .evaluation import validate_response
from .optimize import write_json
from .runtime import runtime_provenance
from .search import DesignSpace, OptimizationRun

REQUIRED_FILES=frozenset(('sweep.json','catalog_sources.json','cells.csv','trials.jsonl.gz','searches.jsonl.gz'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _settings(values, mode):
    if mode=='joint':
        from .inner import InnerSettings
        return InnerSettings.from_flat(values)
    from .adapters.mujoco import RaceSettings
    return RaceSettings.from_dict(values)


def _rollouts(result, request):
    diagnostics=result.diagnostics
    if 'inner_trials' in diagnostics:
        trace=json.loads(diagnostics['inner_trials'])
        if result.status=='ok' and len(trace)!=_settings(request.inner_loop_settings,'joint').rollout_budget:
            raise ValueError('joint trace does not match its requested cap')
        if all('executed' in row for row in trace):
            if any(type(row['executed']) is not bool for row in trace):
                raise ValueError('invalid executed rollout marker')
            count=sum(row['executed'] for row in trace)
        else:
            if any(row['outcome']['failure_code']=='ROLLOUT_TIMEOUT' and row['outcome']['sim_time_s']==0 for row in trace):
                raise ValueError('historical timeout trace has ambiguous rollout debit')
            count=len(trace)
    else:
        count=len(json.loads(diagnostics.get('rollouts','[]')))
    if 'physics_rollouts' in diagnostics and json.loads(diagnostics['physics_rollouts'])!=count:
        raise ValueError('result rollout debit disagrees with its trace')
    return count


def _audit_source(source):
    from .adapters.mujoco import race_mission
    from .payload_gap import summarize_cell, FIXED_HARDWARE
    from .flight_study import _trial_summary
    from .tracks import gap_environment_id
    source=Path(source).resolve()
    report=json.loads((source/'sweep.json').read_text())
    if report.get('execution_state')!='complete' or report.get('failed_cells'):
        raise ValueError('only a complete sweep without failed workers can be archived')
    expected_keys={(p,g) for p in report['payloads_kg'] for g in report['gaps_m']}
    actual_keys=[(c['payload_mass_kg'],c['gap_width_m']) for c in report['cells']]
    if len(set(actual_keys))!=len(actual_keys) or set(actual_keys)!=expected_keys:
        raise ValueError('cell coverage is not the exact unique payload/gap grid')
    catalog=SyntheticCatalog.from_dict(report['catalog'])
    space=DesignSpace(catalog)
    expected_designs={space.candidate(i).to_json() for i in range(space.size)}
    mode=report.get('inner_mode','fixed')
    expected_settings=_settings(report['inner_loop_settings'],mode)
    rebuilt=[]
    runs=[]
    for cell in report['cells']:
        payload,gap=cell['payload_mass_kg'],cell['gap_width_m']
        mission=replace(race_mission(max_cost_usd=report['cost_budget_usd'],environment_id=gap_environment_id(gap),
                                    payload_mass_kg=payload),max_mass_kg=report['max_mass_kg'])
        path=Path(cell['run_path']).resolve()
        if not path.is_relative_to(source):
            raise ValueError('raw run path is outside the source sweep')
        run=OptimizationRun.from_json(path.read_text())
        if (not run.enumeration_complete or run.search_space_size!=space.size or run.cache_hits
                or len(run.trials)!=space.size or {t.candidate.to_json() for t in run.trials}!=expected_designs):
            raise ValueError('run lacks exact unique cold-cache catalog coverage')
        rollouts=0
        for trial in run.trials:
            if len(trial.requests)!=len(trial.results):
                raise ValueError('request/result lengths disagree')
            try:
                expected_vehicle=build_vehicle(trial.candidate,mission,catalog)
            except BuildError as exc:
                if trial.vehicle is not None or trial.requests or trial.results or trial.build_failure_code!=exc.code:
                    raise ValueError('build failure disagrees with labeled mission/design') from exc
                continue
            if trial.vehicle!=expected_vehicle or len(trial.requests)!=1 or trial.cache_hits:
                raise ValueError('vehicle/request identity disagrees with labeled cell')
            for request,result in zip(trial.requests,trial.results):
                actual_mission=request.mission.to_dict()
                expected_mission=mission.to_dict()
                actual_length=actual_mission.pop('path_length_m')
                expected_length=expected_mission.pop('path_length_m')
                if (actual_mission!=expected_mission or not math.isclose(actual_length,expected_length,abs_tol=1e-9)
                        or request.vehicle!=expected_vehicle or request.vehicle.components!=trial.candidate
                        or request.backend!=report['backend'] or request.fidelity!=report['fidelity'] or request.seed!=0
                        or _settings(request.inner_loop_settings,mode)!=expected_settings):
                    raise ValueError('request mission/backend/settings disagree with labeled cell')
                validate_response(request,result)
                rollouts+=_rollouts(result,request)
        canonical=summarize_cell(run,payload,gap,physics_rollouts=rollouts,tolerance_s=report['near_optimal_tolerance_s'])
        for key,value in canonical.items():
            if key in cell and cell[key]!=value:
                raise ValueError(f'cell summary/{key} disagrees with raw trials')
        baseline=_trial_summary(next(t for t in run.trials if t.candidate==FIXED_HARDWARE))
        if 'fixed_hardware' in cell and cell['fixed_hardware']!=baseline:
            raise ValueError('fixed-hardware summary disagrees with raw evaluation')
        canonical.update({'fixed_hardware':baseline,'run_path':str(path),
                          'baseline_policy':'Same full-cap evaluation from the exhaustive run; no extra tuning',
                          'proof_scope':'Completed bounded joint search outputs, not global continuous optimality' if mode=='joint'
                          else 'Finite fixed-controller reference grid'})
        rebuilt.append(canonical)
        runs.append((canonical,run))
    if (sum(c['backend_evaluations'] for c in rebuilt)!=report['backend_evaluations']
            or sum(c['physics_rollouts'] for c in rebuilt)!=report['physics_rollouts']):
        raise ValueError('aggregate request/rollout debit disagrees with raw trials')
    report['cells']=rebuilt
    if mode=='joint':
        report['scope']='Complete hardware enumeration under bounded joint local search; global continuous feasibility/optimality unproven'
    return report,runs


def _check_comparison(current,previous):
    for key in ('cost_budget_usd','max_mass_kg','catalog'):
        if current[key]!=previous[key]:
            raise ValueError(f'comparison has different mission budget/model: {key}')
    current_keys={(c['payload_mass_kg'],c['gap_width_m']) for c in current['cells']}
    old_keys={(c['payload_mass_kg'],c['gap_width_m']) for c in previous['cells']}
    if not current_keys<=old_keys:
        raise ValueError('comparison does not cover every requested cell')


def _gzip_rows(path,rows):
    with path.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as handle:
            for row in rows:
                handle.write((json.dumps(row,sort_keys=True,allow_nan=False)+'\n').encode())


def archive_sweep(source: Path, output: Path, *, previous: Path | None=None, make_plots=True):
    source,output=Path(source).resolve(),Path(output)
    report,runs=_audit_source(source)
    if output.exists():
        raise ValueError(f'output directory already exists: {output}')
    old=None
    if previous is not None:
        old,_=_audit_source(previous)
        _check_comparison(report,old)
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=f'.{output.name}.',dir=output.parent))
    try:
        shutil.copyfile(source/'catalog_sources.json',stage/'catalog_sources.json')
        def trial_rows():
            for cell,run in runs:
                key={'payload_mass_kg':cell['payload_mass_kg'],'gap_width_m':cell['gap_width_m']}
                for trial in run.trials:
                    yield {**key,'trial':trial.to_dict()}
        _gzip_rows(stage/'trials.jsonl.gz',trial_rows())
        def search_rows():
            for cell,run in runs:
                values=run.to_dict()
                values.pop('trials')
                yield {'payload_mass_kg':cell['payload_mass_kg'],'gap_width_m':cell['gap_width_m'],'search':values}
        _gzip_rows(stage/'searches.jsonl.gz',search_rows())
        replays=0
        for cell,run in runs:
            cell.pop('run_path')
            cell.update({'raw_trials':'trials.jsonl.gz','best_flight':None})
            if run.best:
                from .replay import save_winner,load_flight
                label=f"payload_{number_label(cell['payload_mass_kg'])}_gap_{number_label(cell['gap_width_m'])}"
                folder=stage/'winners'/label
                folder.mkdir(parents=True)
                path=save_winner(run.best,folder)
                load_flight(path)
                cell['best_flight']=str(path.relative_to(stage))
                replays+=1
        report.update({'replay_validation_rollouts':replays,'billing_complete':True,'failed_cells':[]})
        write_json(stage/'sweep.json',report)
        from .payload_gap import _write_cells,plot_sweep
        _write_cells(stage,report['cells'])
        if old is not None:
            for cell in old['cells']:
                cell.pop('run_path',None)
                cell.pop('best_flight',None)
            write_json(stage/'previous_sweep.json',old)
        if make_plots:
            plot_sweep(report,stage)
            if old is not None:
                _plot_comparison(report,old,stage)
        manifest={'format':'task2drone-evidence-v1','candidate_trials':sum(len(run.trials) for _,run in runs),
                  'cells':len(runs),'backend_evaluations':report['backend_evaluations'],'physics_rollouts':report['physics_rollouts'],
                  'replay_validation_rollouts':replays,'archive_provenance':runtime_provenance(),
                  'execution_provenance':report.get('execution_provenance'),
                  'execution_provenance_note':('Recorded at run start; source-file change flag is in sweep.json' if report.get('execution_provenance')
                                               else 'Historical run did not record generating code fingerprint; archive-time fingerprint is not generating provenance'),
                  'files':{str(path.relative_to(stage)):{'sha256':_sha(path),'bytes':path.stat().st_size}
                           for path in sorted(stage.rglob('*')) if path.is_file()}}
        write_json(stage/'manifest.json',manifest)
        verify_archive(stage)
        if output.exists():
            raise ValueError('archive destination appeared during export')
        stage.rename(output)
        return manifest
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise


def verify_archive(output):
    output=Path(output).resolve()
    manifest=json.loads((output/'manifest.json').read_text())
    if manifest.get('format')!='task2drone-evidence-v1':
        raise ValueError('archive integrity: unsupported format')
    files=manifest.get('files',{})
    actual={str(path.relative_to(output)) for path in output.rglob('*') if path.is_file() and path!=output/'manifest.json'}
    if not REQUIRED_FILES<=files.keys() or set(files)!=actual:
        raise ValueError('archive integrity: missing or unexpected inventory')
    for name,entry in files.items():
        relative=Path(name)
        path=output/relative
        if (relative.is_absolute() or '..' in relative.parts or path.is_symlink()
                or not path.resolve().is_relative_to(output) or not path.is_file()
                or type(entry.get('bytes')) is not int or path.stat().st_size!=entry['bytes'] or _sha(path)!=entry.get('sha256')):
            raise ValueError(f'archive integrity/hash/size failure: {name}')
    return manifest


def _mode_label(report):
    mode=report.get('inner_mode','fixed')
    settings=_settings(report['inner_loop_settings'],mode)
    return f'Joint ({settings.rollout_budget} proposals/build)' if mode=='joint' else f'Fixed gains ({len(settings.paces)} paces/build)'


def _plot_comparison(current,previous,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    old={(c['payload_mass_kg'],c['gap_width_m']):c for c in previous['cells']}
    pairs=[(old[(c['payload_mass_kg'],c['gap_width_m'])],c) for c in current['cells']
           if c['best'] and old[(c['payload_mass_kg'],c['gap_width_m'])]['best']]
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    if pairs:
        x=[a['best']['time_s'] for a,b in pairs]
        y=[b['best']['time_s'] for a,b in pairs]
        points=axes[0].scatter(x,y,c=[b['payload_mass_kg'] for a,b in pairs],cmap='viridis')
        axes[0].plot([0,max(x)],[0,max(x)],'--',color='gray')
        fig.colorbar(points,ax=axes[0],label='Payload (kg)')
    axes[0].set(xlabel=_mode_label(previous)+' best lap (s)',ylabel=_mode_label(current)+' best lap (s)',
                title=f'Behavior comparison: {len(pairs)}/{len(current["cells"])} cells feasible in both')
    baseline=[c for c in current['cells'] if c['best'] and c['fixed_hardware']['time_s'] is not None]
    if baseline:
        x=[c['fixed_hardware']['time_s'] for c in baseline]
        y=[c['best']['time_s'] for c in baseline]
        points=axes[1].scatter(x,y,c=[c['payload_mass_kg'] for c in baseline],cmap='viridis')
        axes[1].plot([0,max(x)],[0,max(x)],'--',color='gray')
        fig.colorbar(points,ax=axes[1],label='Payload (kg)')
    axes[1].set(xlabel='Fixed hardware, same inner protocol (s)',ylabel='Co-designed, same inner protocol (s)',
                title=f'Hardware comparison: {len(baseline)}/{len(current["cells"])} cells feasible in both')
    for ax in axes:
        ax.grid(alpha=.25)
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(output/f'comparison.{ext}',dpi=160)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--previous',type=Path)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    try:
        if args.verify:
            manifest=verify_archive(args.source)
        else:
            if args.output is None:
                parser.error('output is required unless --verify is used')
            manifest=archive_sweep(args.source,args.output,previous=args.previous)
        print(json.dumps({key:manifest[key] for key in ('cells','candidate_trials','backend_evaluations','physics_rollouts')},indent=2))
    except (ValueError,OSError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()

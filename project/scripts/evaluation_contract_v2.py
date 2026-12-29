"""Strict, protocol-derived report and bootstrap matrices; no model execution."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MatrixSpec:
    folds: tuple
    neural: tuple
    seeds: tuple
    baselines: tuple
    baseline_seed: int
    repeats: int = 1000
    def __post_init__(self):
        for values in (self.folds,self.neural,self.seeds,self.baselines):
            if not values or len(set(values))!=len(values):raise ValueError('Empty or duplicate matrix axis')
        if set(self.neural)&set(self.baselines) or type(self.baseline_seed) is not int or any(type(s) is not int for s in self.seeds) or type(self.repeats) is not int or self.repeats<1:raise ValueError('Invalid matrix specification')
    def models(self):
        return {(m,s) for m in self.neural for s in self.seeds}|{(m,self.baseline_seed) for m in self.baselines}
    def expected(self):return {(f,m,s) for f in self.folds for m,s in self.models()}


def validate_reports(reports,spec):
    actual=set()
    for r in reports:
        if type(r.get('seed')) is not int:raise ValueError('Invalid report seed')
        key=(r.get('fold'),r.get('model'),r['seed'])
        if key in actual:raise ValueError('Duplicate report')
        if r.get('complete') is not True or any(r.get(k) is not False for k in ('test_used_to_select','Qwen_used','GPU_used','formal_graph_accepted')):raise ValueError('Incomplete or unauthorized report scope')
        actual.add(key)
    if actual!=spec.expected():raise ValueError('Missing or unexpected fold/model/seed')
    return {'reports':len(actual),'neural_runs':sum(m in spec.neural for _,m,_ in actual),'baseline_reports':sum(m in spec.baselines for _,m,_ in actual)}


def validate_bootstrap_part(part,arrays,spec,identity,fold,scope,block):
    expected={'identity':identity,'fold':fold,'scope':scope,'block':block,'repeats':spec.repeats}
    if part.get('complete') is not True or part.get('key')!=expected or fold not in spec.folds or scope not in {'all500','additional400'} or block not in {5,20,60}:raise ValueError('Bootstrap part identity/axes changed')
    keys={f'{m}:{s}' for m,s in spec.models()}
    if set(arrays)!=keys or set(part.get('models',{}))!=keys:raise ValueError('Missing or extra bootstrap model/seed')
    for a in arrays.values():
        a=np.asarray(a)
        if a.shape!=(spec.repeats,) or not np.issubdtype(a.dtype,np.number) or np.isinf(a).any() or ((a[np.isfinite(a)]<0)|(a[np.isfinite(a)]>1)).any():raise ValueError('Invalid AP replicate count/value')
    return len(arrays)


def validate_groups(groups,spec):
    expected={(f,m) for f in spec.folds for m in spec.neural};seen=set()
    for g in groups:
        key=(g.get('fold'),g.get('model'))
        if key in seen or g.get('complete') is not True or tuple(g.get('seeds',()))!=spec.seeds:raise ValueError('Group duplicate/completion/seed mismatch')
        epoch=g.get('selected_epoch');epochs=g.get('epochs_completed')
        if type(epoch) is not int or type(epochs) is not int or not 1<=epoch<=epochs:raise ValueError('Invalid selected epoch')
        history=g.get('seed_history',{})
        if set(history)!={str(s) for s in spec.seeds} or any(len(history[str(s)])!=epochs for s in spec.seeds):raise ValueError('Incomplete common-epoch history')
        seen.add(key)
    if seen!=expected:raise ValueError('Incomplete final group matrix')
    return len(seen)


def feature_contract():
    result=[]
    def add(name,unit,window=None):result.append({'index':len(result),'name':name,'pre_normalization_unit':unit,'window_market_sessions':window})
    for streams in [('stock_return','stock_close','stock_log_volume','stock_log_amount'),('market_proxy_return','market_coverage'),('industry_return',)]:
        for stat in ('last','lag5','lag20','valid_fraction','mean5','std5','mean20','std20','mean60','std60'):
            for stream in streams:add(stream+'_'+stat,'dimensionless train-input summary')
    for stream in ('stock','market_proxy','industry'):
        for window in (1,5,10,20,60):
            for stat in ('mean','std','downside_rms','min','max','negative_fraction','compound','valid_fraction','daily_loss5_fraction'):add(f'{stream}_{stat}_{window}','return fraction or coverage fraction',window)
    for flow in ('log_close','log_volume','log_amount','log_implied_amount_volume_ratio'):
        for window in (5,10,20,60):
            for stat in ('relative_z','slope','std','valid_fraction'):add(f'{flow}_{stat}_{window}','dimensionless log-relative/coverage; original field units retained',window)
    for other in ('market_proxy','industry'):
        for window in (5,20,60):
            for stat in ('beta','correlation','residual_std','relative_compound'):add(f'stock_{other}_{stat}_{window}','dimensionless or past return fraction, not the target residual',window)
    for window in (5,20,60):
        for stat,unit in [('skew','dimensionless'),('excess_kurtosis','dimensionless'),('observed_wealth_drawdown','fraction, not realizable trading drawdown'),('longest_negative_run','observed market-session count'),('q10','daily return fraction'),('valid_fraction','coverage fraction')]:add(f'stock_tail_{stat}_{window}',unit,window)
    if len(result)!=311 or len({r['name'] for r in result})!=311:raise AssertionError('Feature layout drift')
    return result

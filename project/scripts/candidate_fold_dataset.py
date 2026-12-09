"""Read-only shared-cache adapter for the explicitly authorized CPU pilot."""
from pathlib import Path
from datetime import date
import json
import numpy as np
import torch

from build_candidate_fold_cache import SCHEMA, DTYPE, ROLES
from validation_io import sha256


class CandidateFoldDataset:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        m = self.manifest
        if m.get('schema') != SCHEMA or m.get('scope') != 'full_active_2021_fold_OBSERVED_UNVERIFIED_inputs' or m.get('formal_financial_training_allowed') is not False:
            raise ValueError('Only the explicit unverified shared candidate cache is supported')
        state = json.loads((self.root/'checkpoint.json').read_text())
        if state.get('complete') is not True or state['manifest_sha256'] != sha256(self.root/'manifest.json'):
            raise ValueError('Incomplete/changed fold cache')
        for name,h in m['files_sha256'].items():
            if Path(name).name != name or sha256(self.root/name) != h: raise ValueError('Cache array SHA mismatch')
        for name,hkey in [('transforms.json','transforms_sha256'),('pilot_cohort.json','pilot_cohort_sha256')]:
            if sha256(self.root/name) != m[hkey]: raise ValueError('Transform/cohort identity mismatch')
        self.a = {name[:-4]:np.load(self.root/name,mmap_mode='r',allow_pickle=False) for name in m['files_sha256']}
        self.members = self.a['members']; self.days = np.asarray(m['dates']); self.codes = np.asarray(m['stock_codes'])
        self.day_ordinals = np.asarray([date.fromisoformat(d).toordinal() for d in self.days])
        cohort = set(json.loads((self.root/'pilot_cohort.json').read_text())['stocks'])
        self.cohort = np.isin(self.codes, list(cohort))
        if self.members.dtype != DTYPE or self.a['stock'].shape != (len(self.codes),len(self.days),4):
            raise ValueError('Unexpected candidate cache shapes/dtypes')
        if (self.members['stock']<0).any() or (self.members['stock']>=len(self.codes)).any() or (self.members['day']<0).any() or (self.members['day']>=len(self.days)).any():
            raise ValueError('Member lookup outside shared arrays')
        if not np.isin(self.members['label'],[-1,0,1,2,3]).all() or not np.isin(self.members['split'],range(4)).all():
            raise ValueError('Invalid target or split in cache')
        for role in ROLES:
            if int((self.members['split']==ROLES.index(role)).sum()) != m['member_counts'][role]: raise ValueError('Full fold count mismatch')

    def indices(self, role, *, pilot=True, known=False):
        selected = self.members['split']==ROLES.index(role)
        if pilot: selected &= self.cohort[self.members['stock']]
        if known: selected &= self.members['label']>=0
        return np.flatnonzero(selected)

    def batch(self, indices):
        records = self.members[indices]; si,day = records['stock'],records['day']
        history = day[:,None] + np.arange(-59,1)[None,:]
        padding = history>=0; h = np.maximum(history,0)
        seq = np.asarray(self.a['stock'][si[:,None],h]); sm = np.asarray(self.a['stock_mask'][si[:,None],h]) & padding[...,None]
        seq = np.where(sm,seq,0)
        unique_days, market_index = np.unique(day,return_inverse=True)
        mh = unique_days[:,None]+np.arange(-59,1); mp=mh>=0; mh=np.maximum(mh,0)
        market_seq=np.asarray(self.a['market'][mh]); mm=np.asarray(self.a['market_mask'][mh]) & mp[...,None]
        market_seq=np.where(mm,market_seq,0)
        sector_ids=np.asarray(self.a['sector_mapping'][si,day])
        for name in ('mapping_source','mapping_available','mapping_effective'):
            dates=np.asarray(self.a[name][si,day]); active=sector_ids>0
            if ((dates[active]<=0)|(dates[active]>self.day_ordinals[day][active])).any(): raise ValueError('Future/unknown sector mapping provenance')
        pairs,sector_index=np.unique(np.column_stack((sector_ids,day)),axis=0,return_inverse=True)
        sh=pairs[:,1,None]+np.arange(-59,1); sp=sh>=0; sh=np.maximum(sh,0)
        sector_seq=np.asarray(self.a['sector'][pairs[:,0,None],sh]); sim=np.asarray(self.a['sector_mask'][pairs[:,0,None],sh]) & sp[...,None]
        sector_seq=np.where(sim,sector_seq,0)
        arrays={'seq':seq,'seq_mask':sm,'market_seq':market_seq,'market_mask':mm,'market_index':market_index.astype('int64'),
                'sector_seq':sector_seq,'sector_mask':sim,'sector_index':sector_index.astype('int64')}
        if any(not np.isfinite(a).all() for a in (seq,market_seq,sector_seq)): raise ValueError('Nonfinite normalized input')
        return arrays

    def torch_batch(self, indices):
        return {k:torch.from_numpy(np.ascontiguousarray(a)) for k,a in self.batch(indices).items()}

    def table(self, indices):
        b=self.batch(indices)
        data=[b['seq'].reshape(len(indices),-1),b['market_seq'][b['market_index']].reshape(len(indices),-1),
              b['sector_seq'][b['sector_index']].reshape(len(indices),-1)]
        masks=[b['seq_mask'].reshape(len(indices),-1),b['market_mask'][b['market_index']].reshape(len(indices),-1),
               b['sector_mask'][b['sector_index']].reshape(len(indices),-1)]
        return np.concatenate([*data,*masks],axis=1).astype('float32')

    def materialize_table(self, indices, output):
        table=np.lib.format.open_memmap(output,mode='w+',dtype='float32',shape=(len(indices),840))
        for start in range(0,len(indices),1024): table[start:start+1024]=self.table(indices[start:start+1024])
        table.flush(); return table

"""Immutable checkpoint generations; publish one atomic pointer last."""
import hashlib
import json
import os
from pathlib import Path
import re
import uuid


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def atomic_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    try:
        with tmp.open('x',encoding='utf-8') as stream:
            json.dump(value,stream,ensure_ascii=False,allow_nan=False);stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()


class CheckpointStore:
    def __init__(self,root,identity):
        self.root=Path(root);self.identity=identity;self.pointer=self.root/'current.json'
    def publish(self,writer,metadata=None,fault=None):
        old_pointer=json.loads(self.pointer.read_text()) if self.pointer.exists() else None
        if old_pointer:self.load()
        self.root.mkdir(parents=True,exist_ok=True);generation=uuid.uuid4().hex;data=self.root/(generation+'.bin');meta=self.root/(generation+'.json')
        writer(data)
        with data.open('rb') as stream:os.fsync(stream.fileno())
        if fault:fault('after_data')
        doc={'schema':'checkpoint-generation-v2','generation':generation,'identity':self.identity,'data_sha256':digest(data),'metadata':metadata or {}}
        atomic_json(meta,doc)
        if fault:fault('after_metadata')
        pointer={'generation':generation,'metadata_sha256':digest(meta),'previous_generation':old_pointer['generation'] if old_pointer else None}
        if fault:fault('before_pointer')
        atomic_json(self.pointer,pointer)
        obsolete=old_pointer.get('previous_generation') if old_pointer else None
        if isinstance(obsolete,str) and re.fullmatch('[0-9a-f]{32}',obsolete) and obsolete not in {generation,pointer['previous_generation']}:
            previous_meta=self.root/(obsolete+'.json');previous_data=self.root/(obsolete+'.bin')
            try:
                old=json.loads(previous_meta.read_text())
                if old.get('identity')==self.identity and old.get('generation')==obsolete and digest(previous_data)==old['data_sha256']:
                    previous_data.unlink();previous_meta.unlink()
            except (FileNotFoundError,ValueError):pass
        return doc
    def publish_bytes(self,value,metadata=None,fault=None):
        def writer(path):
            with path.open('xb') as stream:stream.write(value);stream.flush();os.fsync(stream.fileno())
        return self.publish(writer,metadata,fault)
    def load(self):
        if not self.pointer.exists():return None
        p=json.loads(self.pointer.read_text());generation=p.get('generation','')
        if not re.fullmatch('[0-9a-f]{32}',generation):raise ValueError('Unsafe checkpoint generation')
        meta=self.root/(generation+'.json');data=self.root/(generation+'.bin')
        if digest(meta)!=p['metadata_sha256']:raise ValueError('Checkpoint metadata changed')
        doc=json.loads(meta.read_text())
        if doc['schema']!='checkpoint-generation-v2' or doc['generation']!=generation or doc['identity']!=self.identity or digest(data)!=doc['data_sha256']:raise ValueError('Checkpoint identity/data changed')
        return data,doc

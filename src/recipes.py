"""Portable configurations only. A future group store implements RecipeStore; no network here."""
from typing import Protocol
import hashlib,json

class RecipeStore(Protocol):
    def put(self,recipe:dict)->str: ...
    def get(self,key:str)->dict: ...

def normalise(raw,catalog,versions):
    if not isinstance(raw,dict) or raw.get('schema')!='flagos.recipe/1':
        raise ValueError('不支持的实验配置版本')
    k=raw.get('op')
    if not isinstance(k,str) or k not in catalog:raise ValueError('此版本还不能执行该算子')
    cfg=catalog[k]
    if raw.get('library')!=cfg['library'] or raw.get('revision') not in (versions[cfg['library']],'default-head'):
        raise ValueError('算子库或版本不匹配')
    dtype=raw.get('dtype')
    if dtype not in cfg['dtypes']+['all']:raise ValueError('精度不可用')
    shape=raw.get('shape')
    if shape!='all' and (not isinstance(shape,list) or not all(type(i) is int for i in shape) or shape not in cfg['shapes']):
        raise ValueError('输入规模不可用')
    return dict(schema='flagos.recipe/1',op=k,library=cfg['library'],revision=raw['revision'],dtype=dtype,shape=shape)

class LocalRecipes:
    def __init__(self,root,catalog,versions):
        self.root=root
        self.catalog=catalog
        self.versions=versions

    def clean(self,obj):
        return normalise(obj,self.catalog,self.versions)

    def put(self,recipe):
        data=json.dumps(self.clean(recipe),sort_keys=True).encode()
        key=hashlib.sha256(data).hexdigest()
        self.root.mkdir(parents=True,exist_ok=True)
        path=self.root/(key+'.json')
        if not path.exists():
            import tempfile,os
            with tempfile.NamedTemporaryFile(dir=self.root,delete=False) as tmp:
                tmp.write(data)
            os.replace(tmp.name,path)
        return key

    def get(self,key):
        if len(key)!=64 or any(c not in '0123456789abcdef' for c in key):raise ValueError('invalid id')
        data=(self.root/(key+'.json')).read_bytes()
        if hashlib.sha256(data).hexdigest()!=key:raise ValueError('配置已损坏')
        return self.clean(json.loads(data))

"""Generate a read-only snapshot from local Git objects. Does not checkout, execute or fetch."""
import argparse,json,re,subprocess,os
from pathlib import Path
import discovery as d, environments as env

def git_at(folder,*args):
    return subprocess.check_output(['git','--no-lazy-fetch','-C',str(folder),*args],timeout=24,env=dict(os.environ,GIT_TERMINAL_PROMPT='0')).decode('utf8','replace')

def local_tree(folder):
    ref=git_at(folder,'rev-parse','HEAD').strip()
    if not d.SHA.fullmatch(ref):raise ValueError('bad commit')
    paths={}
    for entry in git_at(folder,'ls-tree','-rz',ref).split('\0'):
        if '\t' not in entry:continue
        info,path=entry.split('\t',1)
        mode,kind,ident=info.split()
        if kind=='blob' and mode in ('100644','100755') and d.SHA.fullmatch(ident):paths[path]=ident
    return dict(ref=ref,when=0,pushed='',branch='',ops=d.index_paths(paths),examples=d.example_files(paths))

def snapshot(archive,source,org):
    seed=d.manifest(archive,env.GEMS)
    seed['repositories']=org
    seed['trees']={}
    for folder in sorted(source.iterdir()):
        name=folder.name
        if name not in org or name=='FlagGems' or not (folder/'.git').is_dir():continue
        remote=git_at(folder,'config','--get','remote.origin.url').strip()
        if remote.removesuffix('.git').lower()!='https://github.com/'+d.ORG+'/'+name.lower():continue
        tree=local_tree(folder)
        seed['trees'][name]=tree
        print(name,len(tree['ops']))
    return seed

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('source',type=Path)
    parser.add_argument('--inventory',type=Path)
    args=parser.parse_args()
    org=d.listed(json.loads(args.inventory.read_text(encoding='utf8'))) if args.inventory else d.read_json(Path('seed.json'),{})['repositories']
    data=snapshot(args.archive,args.source,org)
    if len(data['trees'])<1:raise ValueError('No official checkouts. Not replacing the seed.')
    d.save_json(Path('seed.json'),data)

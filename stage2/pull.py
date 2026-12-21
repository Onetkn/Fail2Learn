"""Workstation-only mirror. A GPU receives no GitHub access. Authenticate a known SSH host."""
import argparse,getpass,hashlib,json,os,shlex,socket,time
from datetime import datetime,timezone
from pathlib import Path
import paramiko
from stage2.data import ROOT,read,sha
from stage2.archive import EXPORT,verify

def expected():
    p=read(ROOT/'plan.json')
    return ({f'jobs-{a}-{s}.json' for a in p['jobs'] for s in p['seeds']} |
            {f'{suite}-{m}.json' for suite in ['dev','sealed'] for m in p['models']} | {'stage2-compute.json'})
def say(*s):print(datetime.now(timezone.utc).isoformat(),*s,flush=True)
def pull(args,password):
    root=shlex.quote(args.path)
    EXPORT.mkdir(parents=True,exist_ok=True)
    index=expected()
    seen=set()
    def stream(cmd):
        i,o,e=ssh.exec_command('cd '+root+' && '+cmd,timeout=150)
        i.close()
        return o
    def text(cmd):
        out=stream(cmd)
        value=out.read().decode()
        if out.channel.recv_exit_status()!=0:raise OSError('remote read failed')
        return value
    def transfer(meta):
        name=meta['name']
        f=EXPORT/name
        tmp=f.with_suffix('.download')
        if not f.is_file():
            offset=tmp.stat().st_size if tmp.exists() else 0
            if offset<meta['bytes']:
                out=stream('tail -c +'+str(offset+1)+' stage2/exports/'+name)
                with tmp.open('ab') as local:
                    while True:
                        buf=out.read(256*1024)
                        if not buf:break
                        local.write(buf)
                if out.channel.recv_exit_status()!=0 or tmp.stat().st_size!=meta['bytes']:raise OSError('short read')
            if sha(tmp)!=meta['sha256']:raise ValueError('transfer checksum '+name)
            tmp.replace(f)
        verify(f,meta,True)
    while True:
        ssh=paramiko.SSHClient()
        ssh.load_system_host_keys()
        if args.known_hosts:ssh.load_host_keys(args.known_hosts)
        try:
            ssh.connect(args.host,port=args.port,username=args.user,password=password,timeout=60,
                        auth_timeout=60,banner_timeout=60,look_for_keys=False,allow_agent=False)
            ssh.get_transport().set_keepalive(15)
            while True:
                names=set(text("find stage2/exports -maxdepth 1 -name '*.json' -printf '%f\\n' 2>/dev/null || true").splitlines())
                for n in sorted(index.intersection(names)-seen):
                    raw=text('cat stage2/exports/'+n)
                    item=json.loads(raw)
                    if item['name']!=n[:-5]+'.zip':raise ValueError('archive name mismatch')
                    folder=n.split('-')[0]
                    if folder=='stage2':folder='compute'
                    for p in item['files']:
                        if '..' in p or '\\' in p or not p.startswith('stage2/'+folder+'/'):raise ValueError(p)
                    say('pull',n,item['bytes'])
                    transfer(item)
                    tmp=EXPORT/(n+'.tmp')
                    tmp.write_bytes(raw.encode())
                    tmp.replace(EXPORT/n)
                    seen.add(n)
                    say('checked',n,len(seen),'/',len(index))
                if seen==index:
                    raw=text('if test -s stage2/complete.json; then cat stage2/complete.json; fi')
                    if raw:
                        done=json.loads(raw)
                        assert done['plan']==sha(ROOT/'plan.json')
                        if done['archives']!={n:sha(EXPORT/n) for n in sorted(index)}:raise ValueError('inventory mismatch')
                        (ROOT/'complete.json').write_bytes(raw.encode())
                        say('All archives verified locally',len(index))
                        if args.shutdown:
                            usage=text('nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits').strip().splitlines()
                            if len(usage)!=1 or int(usage[0])>50:raise RuntimeError('GPU in use. Shutdown skipped')
                            say('GPU memory MiB',usage,'calling shutdown')
                            out=stream('sync && date -u && /usr/bin/shutdown')
                            try:
                                print(out.read().decode(),flush=True)
                                say('shutdown command exit',out.channel.recv_exit_status())
                            except (EOFError,OSError,paramiko.SSHException):
                                say('connection closed during shutdown')
                        return
                time.sleep(12 if seen else 25)
        except paramiko.AuthenticationException:raise
        except (EOFError,OSError,paramiko.SSHException) as e:
            say('Reconnecting',type(e).__name__)
            time.sleep(8)
        finally:ssh.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--host',required=True)
    p.add_argument('--port',type=int,default=22)
    p.add_argument('--user',default='root')
    p.add_argument('--known-hosts')
    p.add_argument('--path',default='/root/autodl-tmp/Fail2Learn')
    p.add_argument('--shutdown',action='store_true',help='Only with explicit authorization on a dedicated AutoDL instance')
    args=p.parse_args()
    pull(args,getpass.getpass('SSH password: '))

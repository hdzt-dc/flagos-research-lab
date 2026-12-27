def values(r):
    shape=f"{r['columns']:,}" if r['rows']==1 else f"{r['rows']} × {r['columns']}"
    speed=r['speedup']
    return ('FP'+r['dtype'][-2:],shape,
            f"{r['pytorch_ms']*1000:.3f}",f"{r.get('flaggems_ms',r.get('flagblas_ms'))*1000:.3f}",
            f"{speed:.3f}×", '接近' if abs(speed-1)<=0.02 else '更快' if speed>1 else '更慢',
            f"{r['max_absolute_error']:.2g}",'通过' if r['correct'] else '失败')

def table(op,rows):
    name='FlagGems' if op!='axpy' else 'FlagBLAS'
    lines=[f"\n{name} / {op.upper()}    耗时单位：微秒    加速比 = PyTorch 耗时 / 库耗时",
           f"精度    输入规模          PyTorch   {name}     加速比   表现   最大误差  校验"]
    for r in rows:
        a,b,c,d,e,f,g,h=values(r)
        lines.append(f'{a:6} {b:<14} {c:>10} {d:>10} {e:>9}   {f}   {g:>8}  {h}')
    return '\n'.join(lines+['加速比在 0.98–1.02 之间标为接近，仅用于快速浏览。'])

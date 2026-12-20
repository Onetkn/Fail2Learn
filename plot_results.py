"""Render a stand-alone, print-ready confidence-interval figure from paired estimates."""
from decimal import Decimal, ROUND_HALF_UP
import csv
from pathlib import Path
from xml.sax.saxutils import escape


def number(x):
    n = Decimal(str(round(x, 8))).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
    return f'{n:+.2f}' if n!=0 else '0.00'


def render():
    d = Path('results/final')
    with (d/'comparisons.csv').open(encoding='utf-8') as f:
        values={(r['split'],r['contrast']):r for r in csv.DictReader(f) if r['metric']=='pair_acc'}
    rows=[
        ('test','E4-binary@mean','E1  末值二值','主对比 · 三种子'),
        ('test','E4-trace_scalar@mean','E2  轨迹标量','三种子'),
        ('test','E4-step@42','E3  不屏蔽后续步骤','种子 42'),
        ('test','E4-step_shuffle@42','E5  列内打乱','种子 42'),
        ('test','E4-trace_numeric@42','E2  仅数字加权','种子 42'),
        ('test','E4-sft@42','SFT  监督学习','种子 42'),
        ('long','E4-binary@mean','E1  末值二值','长循环 · 三种子'),
        ('long','E4-trace_scalar@mean','E2  轨迹标量','长循环 · 三种子')]
    ink,muted,teal,line = '#172f36','#51676e','#04695f','#d6dfdd'
    output=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="604" viewBox="0 0 1060 604" role="img">',
            '<title>成对末值准确率，E4 减各对照，单位为百分点</title>',
            '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>',
            '<rect width="1060" height="604" fill="#fafbf9"/>']
    def label(x,y,content,size=16,color=ink,bold=False,anchor='start'):
        weight='600' if bold else '400'
        output.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(content)}</text>')
    def rule(x,y,X,Y,color,w=1):
        output.append(f'<line x1="{x}" x2="{X}" y1="{y}" y2="{Y}" stroke="{color}" stroke-width="{w}"/>')
    label(28,43,'E4 相对各对照的成对末值准确率差',25,bold=True)
    label(28,73,'常规测试 256 对  /  长循环 128 对',16,muted)
    label(1030,43,'百分点  ·  配对 95% 区间',17,muted,anchor='end')
    label(28,114,'对照方法',15,muted)
    label(218,114,'评测范围',15,muted)
    label(840,114,'差值',15,muted,anchor='end')
    label(1030,114,'95% 区间',15,muted,anchor='end')
    def scale(x):
        return 555+29*x
    for n in range(-6,7,2):
        x=scale(n)
        label(x,114,str(n) if n<=0 else f'+{n}',14,muted,anchor='middle')
        rule(x,128,x,534,muted if n==0 else line,1.4 if n==0 else 1)
    rule(28,127,1030,127,line)
    rule(28,424,1030,424,line)
    for i,(split,method,title,scope) in enumerate(rows):
        y = 154 + 49*i + (10 if i>=6 else 0)
        r = values[split,method]
        v,lo,hi=[float(r[k]) for k in ('delta_pp','lo_pp','hi_pp')]
        key = i in (0,6)
        color=teal if key else muted
        label(28,y+6,title,17,ink,key)
        label(218,y+5,scope,14,color,key)
        rule(scale(lo),y,scale(hi),y,color,2.5)
        for e in (lo,hi):
            rule(scale(e),y-6,scale(e),y+6,color,1.8)
        output.append(f'<circle cx="{scale(v)}" cy="{y}" r="6" fill="{color}"/>')
        label(840,y+6,number(v),17,color,True,'end')
        label(1030,y+6,'['+number(lo)+', '+number(hi)+']',16,ink,False,'end')
    rule(28,535,1030,535,line)
    label(28,564,'零线右侧表示 E4 准确率更高。上方六行为常规测试，下方两行为长循环测试。',15,muted)
    label(28,586,'逐对保留方法和种子的对应关系，重采样 10,000 次。区间只描述题目抽样波动。',15,muted)
    output.append('</svg>')
    (d/'effects.svg').write_bytes(('\n'.join(output)+'\n').encode('utf-8'))


if __name__=='__main__':
    render()

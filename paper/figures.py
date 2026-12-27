"""Deterministic, font-embedded vector diagrams. Coordinates in points."""
import sys,json
from pathlib import Path
P=Path(__file__).resolve().parent
base=next((v for v in P.parents if (v/'tmp/paper13-lib').is_dir()),P)
sys.path[:0]=[str(base/'tmp/paper13-lib'),str(base/'tmp/phase2-lib')]
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import matplotlib
fonts=Path(matplotlib.get_data_path())/'fonts/ttf'
for f,name in [('R','DejaVuSans'),('B','DejaVuSans-Bold')]:
    pdfmetrics.registerFont(TTFont(f,str(fonts/(name+'.ttf'))))
ink='#132938';teal='#006A66';rust='#A74317';ghost='#CDD5DD';blue='#294D8B';light='#E1F3F1'
def canvas(name,w,h):
    c=Canvas(str(P/(name+'.pdf')),pagesize=(w,h),invariant=True)
    c.setTitle(name);c.setAuthor('Anonymous');return c
def line(x,y,x2,y2,col=ghost,l=.6):
    c.setStrokeColor(HexColor(col));c.setLineWidth(l);c.line(x,y,x2,y2)
def label(x,y,t,sz=8.1,col=ink,b=False,align='left'):
    f='B' if b else 'R'
    w=pdfmetrics.stringWidth(str(t),f,sz)
    if align=='right':x-=w
    if align=='center':x-=w/2
    assert -.2<=x and x+w<=c._pagesize[0]+.2,(x,w,t)
    c.setFillColor(HexColor(col));c.setFont(f,sz);c.drawString(x,y,str(t))
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,y,w,h,stroke=0,fill=1)
def center(x,y,t,sz=8.1,col=ink,b=False):label(x,y,t,sz,col,b,'center')
# The two-frame example shares the same decoder in both rows.
data=json.loads((P/'delays.json').read_text('utf8'))
c=canvas('preview',238,193)
label(0,183,'A',9,ink,True)
label(14,183,'Two frames, one slot, one final read',8.6,ink,True)
for h,x in [('Delay',2),('Keep',73),('Outcome',130),('Win',236)]:
    label(x,167,h,7.8,ink,False,'right' if h=='Win' else 'left')
for y,col,words in [(149,teal,('0 or 1','Move','Read sign','100%')),(131,rust,('2 or more','Either','Hit or guess','75%'))]:
    box(0,y-4,60,15,light if col==teal else '#FBEFE7')
    for x,w in zip([3,73,130,236],words):label(x,y,w,8.1,col,True if x==236 else False,'right' if x==236 else 'left')
    for x in (62,118):
        line(x,y+2,x+7,y+2,col,1)
        line(x+4,y+4,x+7,y+2,col,1)
        line(x+4,y,x+7,y+2,col,1)
line(0,120,238,120)
label(0,107,'B',9,ink,True)
label(14,107,'Grid game    /    optimal success (%)',8.6,ink,True)
def xp(i):return 20+19.8*i
def yp(p):return 25+(p-40)*1.74
for v in (40,50,60,70,80):
    line(18,yp(v),224,yp(v))
    label(14,yp(v)-2.7,v,7.8,ink,False,'right')
for i in range(11):
    center(xp(i),14,i,7.7)
center(119,1,'Preview delay (command intervals)',8.1)
for key,col in [('deferred',teal),('immediate',rust)]:
    pts=[(xp(i),yp(100*a)) for i,a in enumerate(data[key]['rates'])]
    if key=='immediate':c.setDash(3,2)
    for (x,y),(xx,yy) in zip(pts,pts[1:]):line(x,y,xx,yy,col,1.3)
    c.setDash()
    for x,y in pts:
        if key=='immediate':box(x-1.6,y-1.6,3.2,3.2,col)
        else:
            c.setFillColor(HexColor(col));c.circle(x,y,2,fill=1,stroke=0)
label(46,85,'73.74',7.8,teal,True)
label(65,58,'57.31',7.8,teal,True)
line(132,88,148,88,teal,1.3)
label(153,85,'Deferred reads',8.1,teal,True)
c.setDash(3,2)
line(132,75,148,75,rust,1.3)
label(153,72,'Immediate reads',8.1,rust,True)
c.save()
c=canvas('columns',238,115)
label(0,105,'Arrival',8.1,ink,True)
for t in range(1,11):center(46+18*t,105,t,8.2)
for a,d in enumerate([5,6,7]):
    y=85-26*a
    label(1,y-3,'d = '+str(d),8.7,ink,True)
    for t in range(1,11):
        j=(t-1)%d+1
        x=46+18*t
        if j<=4:
            color=[teal,blue,rust,'#71508D'][j-1]
            box(x-8,y-8,16,16,color)
            center(x,y-3,'ABCD'[j-1],8.8,'#ffffff',True)
        else:
            box(x-8,y-8,16,16,'#EDF0F3')
            center(x,y-3,'–',8.2)
label(1,6,'Slots A–D stop sampling after their first move.',8.4)
c.save()

from fractions import Fraction as F
clocks=json.loads((P/'curves.json').read_text('utf8'))
c=canvas('spacing',238,119)
label(0,109,'Block lengths',8.0,ink,True)
center(156,109,'Success lost (percentage points)',8,ink,True)
for j in range(5):
    center(85+34*j,94,str(j)+'→'+str(j+1),8,ink,True)
for s,y in zip(('122122','131131','511111','111115'),(78,59,34,15)):
    v=list(map(F,clocks[s]))
    drops=[100*(x-z) for x,z in zip(v,v[1:])]
    label(0,y,', '.join(s),8,ink,True)
    for j,loss in enumerate(drops[:5]):
        peak=loss==max(drops)
        x=85+34*j
        box(x-16,y-5,32,16,teal if peak else ('#e6eeeb' if loss else '#f4f4f0'))
        center(x,y,f'{float(loss):.2f}',8.3,'#ffffff' if peak else ink,peak)
line(0,49,237,49)
c.save()

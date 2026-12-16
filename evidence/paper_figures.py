"""Rebuild print PDFs and editable vector art for the WWW paper and supplement."""
import sys
import math
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle, FancyBboxPatch, PathPatch
from matplotlib.path import Path as Curve
from matplotlib import font_manager
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parent/"figures"
EDIT = OUT/"editable"
EDIT.mkdir(parents=True, exist_ok=True)
font = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans")
            if f in {e.name for e in font_manager.fontManager.ttflist})
mpl.rcParams.update({"font.family":font,"pdf.fonttype":42,"svg.fonttype":"none",
                     "svg.hashsalt":"cdr-www","lines.solid_capstyle":"round"})
INK="#142F47"
MUTED="#455E72"
TEAL="#00796F"
BLUE="#225CA6"
RUST="#B64B2E"
PURPLE="#734495"
LINE="#CAD8E1"
LIGHT="#F2F6FA"
WHITE="#FFFFFF"
DIRECTIONS=[("comedy","drama"),("drama","comedy"),("books","movies"),("movies","books")]
COLORS=[BLUE,"#C65D24",TEAL,PURPLE]
NAMES=[f"{s.title()} → {t.title()}" for s,t in DIRECTIONS]
NET=["DGCDR","DCD-XRec-reproduction"]
LABEL=["DGCDR","DCD-XRec"]
METHODS=["SCIF","GSGCF-RU","IFRU","UnlearnRec","Obliviate","RecEraser","UltraRE"]
ORDER=["Original","Retrain"]+METHODS[-2:]+METHODS[:-2]
def reference(m):
    return m+" retrain" if m in METHODS[-2:] else "Retrain"
data=pd.read_csv(HERE/"per_seed.csv")
assert len(data)==1680
groups={}
for b,backbone in enumerate(NET):
    for j,(source,target) in enumerate(DIRECTIONS):
        part=data[(data.source==source)&(data.target==target)&(data.k==100)&(data.backbone==backbone)]
        for m in ORDER+["RecEraser retrain","UltraRE retrain","Independent retrain"]:
            r=part[part.method==m].sort_values("seed")
            assert r.seed.tolist()==[17,29,43,71,103]
            groups[b,j,m]=r
def canvas(w,h):
    global ax,fig
    fig=plt.figure(figsize=(w/72,h/72))
    ax=fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0))
    ax.set_axis_off()
    ax.set_gid("Artwork")
def save(stem):
    fig.savefig(OUT/(stem+".pdf"),metadata={"CreationDate":None})
    fig.savefig(EDIT/(stem+".svg"),metadata={"Date":None})
    plt.close(fig)
def text(x,y,s,size=8,c=INK,bold=False,side="left"):
    ax.text(x,y,s,fontsize=size,color=c,ha=side,va="center",fontweight="bold" if bold else "normal",
            clip_on=False,zorder=5)
def line(pts,c=LINE,lw=.7,dash=None):
    ax.plot(*zip(*pts),color=c,lw=lw,ls=dash or "-",solid_joinstyle="round",zorder=2,clip_on=False)
def box(x,y,w,h,c,rad=0,stroke="none",lw=.65):
    opt=dict(facecolor=c,edgecolor=stroke,lw=lw,clip_on=False,zorder=1)
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={rad}",**opt)
                 if rad else Rectangle((x,y),w,h,**opt))
def poly(pts,c,stroke="none",lw=.7):
    ax.add_patch(Polygon(pts,closed=True,facecolor=c,edgecolor=stroke,lw=lw,joinstyle="round",zorder=3,clip_on=False))
def dot(x,y,r,c,stroke="none",lw=.65):
    ax.add_patch(Circle((x,y),r,facecolor=c,edgecolor=stroke,lw=lw,zorder=3,clip_on=False))
def marker(x,y,c,i,r=2):
    if i==0: dot(x,y,r,c,WHITE,.4)
    elif i==1: poly([(x-r,y-r),(x+r,y-r),(x+r,y+r),(x-r,y+r)],c,WHITE,.4)
    elif i==2: poly([(x,y-r*1.3),(x-r*1.2,y+r),(x+r*1.2,y+r)],c,WHITE,.4)
    else: poly([(x,y-r*1.3),(x-r*1.2,y),(x,y+r*1.3),(x+r*1.2,y)],c,WHITE,.4)
def down(x,y):
    poly([(x-2.55,y-3.7),(x+2.55,y-3.7),(x,y)],MUTED)
def book(x,y):
    # Two curved pages and contrasting spine.
    for side in [-1,1]:
        pts=[(x,y-6),(x+4*side,y-9),(x+10*side,y-8),(x+10*side,y+6),
             (x+4*side,y+5),(x,y+8),(x,y-6)]
        ax.add_patch(PathPatch(Curve(pts,[1,3,3,2,3,3,2]),facecolor=RUST,edgecolor=WHITE,lw=.65,zorder=3))
        for h in [-4,-1,2]:
            ax.plot([x+2*side,x+5*side,x+8*side],[y+h,y+h-1,y+h-1.1],lw=.65,c=WHITE,zorder=4)
def film(x,y,c=TEAL):
    box(x-10,y-4,20,13,c,1.7)
    poly([(x-10,y-4),(x-10.8,y-8),(x+8.7,y-11.7),(x+9.5,y-7.7)],c)
    for u in [-7,-2,3]:
        line([(x+u,y-4.9-(u+9)*.19),(x+u+2,y-8.5-(u+9)*.19)],WHITE,1.4)
    poly([(x-2,y-.8),(x+3.3,y+2.5),(x-2,y+5.8)],WHITE)
def network(x,y,c,new):
    pts=[(x-8,y-5),(x-8,y+5),(x,y-7),(x,y+7),(x+8,y)]
    for u,v in [(0,2),(1,3),(0,3),(2,4),(3,4),(1,2)]:
        if not new and u==0: continue
        line([pts[u],pts[v]],c,.9)
    for i,(a,b) in enumerate(pts):
        if not new and i==0:
            line([(a-2,b-2),(a+2,b+2)],RUST,1.4)
            line([(a+2,b-2),(a-2,b+2)],RUST,1.4)
        else: dot(a,b,2.55,c,WHITE,.55)
def workflow():
    canvas(240,139)
    # Domain histories converge at one deletion request before two parallel procedures.
    for l,shade,c,head,sub,icon in [
        (0,"#FCEFE8",RUST,"Books","Delete my ratings",book),
        (124,"#E1F4EF",TEAL,"Movies","Keep my ratings",film)]:
        box(l,0,116,37,shade,4)
        icon(l+17,19)
        text(l+34,12.5,head,10.6,c,True)
        text(l+34,25.3,sub,8.25,INK)
    for x in [58,182]:
        line([(x,37.5),(x,44.5),(120,44.5),(120,49.5),(x,49.5),(x,55)],MUTED,.85)
        down(x,57.4)
    dot(120,47,4.9,INK,WHITE,.75)
    dot(120,47,1.45,WHITE)
    for left,c,h,sub,new in [(0,BLUE,"Unlearn","Edit the trained model",False),
                             (124,PURPLE,"Retrain","Fit on retained data",True)]:
        box(left+.5,58,115,34,WHITE,3.6,"#B6C9D8",.8)
        network(left+16,75,c,new)
        text(left+32,69.5,h,9.7,c,True)
        text(left+32,81.7,sub,7.85)
        line([(left+58,92.6),(left+58,99)],MUTED,.85)
        down(left+58,101.8)
    box(0,102.5,240,36.5,INK,4)
    # Two ranked lists of the same items in different orders.
    for i,order in enumerate([[0,1,2],[1,0,2]]):
        for n,k in enumerate(order):
            x,y=10+i*19,111+n*7.4
            box(x,y,[14,11,8][k],4.1,["#62D7C8","#FCB68F","#B1C8FD"][k],1)
    text(52,115,"Compare movie recommendations",9.7,WHITE,True)
    text(52,127.3,"Recall   ·   NDCG   ·   Overlap   ·   Time   ·   MIA",7.7,"#D5E7F2")
    save("workflow")
workflow()

def legend(x,y,name,c,shape):
    marker(x,y,c,shape,3)
    text(x+6,y,name,8.3,INK,True)

def membership():
    canvas(510,209)
    legend(5,6,"DGCDR",BLUE,0)
    legend(62,6,"DCD-XRec",RUST,3)
    line([(146,6),(165,6)],MUTED,1.25)
    dot(155.5,6,2.7,MUTED,WHITE)
    text(170,6,"Mean ± 1 SD",8.4)
    line([(245,6),(263,6)],MUTED,.9,(0,(2,2)))
    text(268,6,"Chance (0.50)",8.4)
    text(508,6,"Membership AUROC   /   top 100",8.4,MUTED,True,"right")
    ys=[44,60,80,96,116,132,148,164,180]
    for i,y in enumerate(ys):
        if i in [1,3,5,8]:
            box(0,y-7.8,510,15.6,"#E3EEF7" if i==1 else "#F5F8FA",1)
        text(3,y,ORDER[i],8.6,INK,i==1)
    for y in [70,106]:
        line([(0,y),(510,y)],LINE,.6)
    for j,name in enumerate(NAMES):
        left=68+j*111
        box(left-1,17,108,16,"#E4EEF9" if j<2 else "#E0F3EF",2)
        text(left+53,25,name,8.9,BLUE if j<2 else TEAL,True,"center")
        x=lambda val:left+5+(val-.28)/.46*96
        for a in [.3,.4,.5,.6,.7]:
            v=x(a)
            line([(v,36),(v,188)],MUTED if a==.5 else LINE,.85 if a==.5 else .44,(0,(2,2)) if a==.5 else None)
            text(v,197,f"{a:.1f}",7.75,INK if a==.5 else MUTED,a==.5,"center")
        for i,m in enumerate(ORDER):
            for b,c in enumerate([BLUE,RUST]):
                val=groups[b,j,m].auc
                lo,hi=val.mean()-val.std(),val.mean()+val.std()
                assert .28<lo<=hi<.74
                y=ys[i]+(2*b-1)*3.1
                line([(x(lo),y),(x(hi),y)],c,1.2)
                marker(x(val.mean()),y,c,3*b,2.7)
membership()
save("mia")

def agreement():
    canvas(510,165)
    methods=["Original","Independent retrain"]+METHODS
    labels=["Original","2nd run"]+METHODS
    x0=138
    pitch=41.2
    cmap=mpl.colors.LinearSegmentedColormap.from_list('overlap',["#F5F8FB","#DDECEF","#98D6CE","#257F80","#0E4159"])
    def tint(v):return cmap((v-.4)/.6)
    text(1,6,"Shared items in the top 100",9.4,INK,True)
    for i in range(7):
        c=tint(.4+i*.1)
        box(274+i*33.5,0,33.1,12,c)
        text(290.5+i*33.5,6,f"{40+10*i}%",7.45,WHITE if i>=4 else INK,True,"center")
    for x,w,t in [(x0,2,"Reference models"),(x0+2*pitch,5,"Joint updates"),(x0+7*pitch,2,"Ensembles")]:
        text(x+w*pitch/2,22,t,8.2,MUTED,True,"center")
        line([(x+1,28),(x+w*pitch-1,28)],"#9CB3C2",.7)
    for i,n in enumerate(labels):
        text(x0+pitch*(i+.5),35,n,7.45,INK,True,"center")
    text(1,35,"Source → Target",8,INK,True)
    text(89,35,"Backbone",8,INK,True)
    for j,name in enumerate(NAMES):
        top=42+j*30.8
        text(1,top+14.2,name,8.35,BLUE if j<2 else TEAL,True)
        for b,net in enumerate(LABEL):
            y=top+b*14.6
            text(89,y+7,net,7.95,MUTED)
            for i,m in enumerate(methods):
                val=groups[b,j,m].fidelity.mean()
                assert .4<=val<=1
                x=x0+pitch*i
                box(x,y,pitch-1,13.7,tint(val),1.15)
                text(x+(pitch-1)/2,y+6.85,f"{val*100:.1f}",8.3,WHITE if val>=.795 else INK,True,"center")
        if j<3: line([(0,top+29.6),(135,top+29.6)],LINE,.6)
agreement()
save("overlap")

def tradeoff():
    canvas(242,233)
    legend(6,6,"DGCDR",BLUE,0)
    legend(67,6,"DCD-XRec",RUST,3)
    dot(150,6,3,WHITE,MUTED,1.1)
    text(157,6,"Ensemble",8.1,MUTED)
    X=lambda v:34+(v+.085)/.17*200
    Y=lambda v:195-(v+.017)/.044*161
    text(3,23,"Change in Recall@100",8.5,INK,True)
    for i in [-.01,0,.01,.02]:
        line([(34,Y(i)),(234,Y(i))],MUTED if not i else LINE,.75 if not i else .5)
        text(30,Y(i),f"{i:+.2f}" if i else "0",7.7,MUTED,False,"right")
    for i in [-.08,-.04,0,.04,.08]:
        line([(X(i),34),(X(i),195)],MUTED if not i else LINE,.75 if not i else .5)
        text(X(i),204,f"{i:+.2f}" if i else "0",7.7,MUTED,False,"center")
    text(134,222,"Change in membership AUROC",8.6,INK,True,"center")
    for b,c in enumerate([BLUE,RUST]):
        for j in range(4):
            for m in METHODS:
                g,base=groups[b,j,m],groups[b,j,reference(m)]
                u=g.auc.mean()-base.auc.mean()
                v=g.requester_recall.mean()-base.requester_recall.mean()
                assert -.085<u<.085 and -.017<v<.027
                x,y=X(u),Y(v)
                if m not in METHODS[-2:]: marker(x,y,c,3*b,2.8)
                elif b==0: dot(x,y,3,WHITE,c,1)
                else: poly([(x-3.4,y),(x,y-3.4),(x+3.4,y),(x,y+3.4)],"none",c,1)
                if (b,j,m)==(0,0,"Obliviate"):
                    line([(x,y),(x+9,42),(151,42)],c,.7)
                    text(155,42,"Obliviate",8,c,True)
                if (b,j,m)==(1,2,"GSGCF-RU"):
                    line([(x,y),(x-5,y-24),(181,y-24)],c,.7)
                    text(180,y-31,"GSGCF-RU",7.9,c,True)
                if (b,j,m)==(1,3,"UnlearnRec"):
                    line([(x,y),(x+14,y),(x+20,y+7)],c,.7)
                    text(x+22,y+7,"UnlearnRec",7.9,c,True)
tradeoff()
save("tradeoff")

def timing():
    canvas(242,233)
    for j,name in enumerate(NAMES):
        legend(5+j%2*123,6+j//2*13,name,COLORS[j],j)
    ys=[53,71,91,109,129,147,165,183,201]
    for i,m in enumerate(ORDER):
        if i in (1,3,5,8):box(0,ys[i]-8.5,242,17,LIGHT)
        text(1,ys[i],m,8,INK,i==1)
    for y in [81,119]:
        line([(0,y),(241,y)],LINE,.6)
    for b,n in enumerate(LABEL):
        left=55+96*b
        X=lambda s:left+3+80*(math.log10(s)+1.23)/3.94
        text(left+43,35,n,9,INK,True,"center")
        for v in [.1,1,10,100]:
            line([(X(v),43),(X(v),211)],"#BACBD5",.48)
            text(X(v),218,str(v),7.6,MUTED,False,"center")
        for i,m in enumerate(ORDER):
            for j,c in enumerate(COLORS):
                g=groups[b,j,m]
                t=g.prep_seconds if m=="Original" else g.seconds
                assert .06<t.min()<=t.max()<510
                y=ys[i]+(j-1.5)*4.15
                line([(X(t.min()),y),(X(t.max()),y)],c,1)
                marker(X(t.median()),y,c,j,2.1)
    text(146,229,"Seconds (log scale)",8.2,INK,True,"center")
timing()
save("time")

# Additional vector plate for the editable collection. The paper uses unscaled
# overlap percentages, while this plate preserves the five-axis comparison.
def profiles():
    canvas(510,266)
    for j,name in enumerate(NAMES):
        legend(6+j*129,7,name,COLORS[j],j)
    for i,m in enumerate(METHODS):
        x=64+68*i
        text(x,33,m,8.7,INK,True,"center")
        for b in range(2):
            y=85+91*b
            angles=np.arange(5)*2*np.pi/5
            def ring(values,r=29):
                return [(x+v*r*math.sin(a),y-v*r*math.cos(a)) for a,v in zip(angles,values)]
            for r in [.5,1,1.1]:
                points=ring([r]*5)
                line(points+points[:1],"#B8CAD7" if r==1 else "#D5E0E8",.55)
            for (a,c),t in zip(ring([1.1]*5),"RNOSF"):
                line([(x,y),(a,c)],LINE,.5)
                if i==0:text(x+(a-x)*1.22,y+(c-y)*1.22,t,7,INK,True,"center")
            if i==0:
                ax.text(5,y,LABEL[b],fontsize=8.6,rotation=90,color=INK,ha="center",va="center",fontweight="bold")
            base=ring([1,1,1,0,1])
            line(base+base[:1],INK,.9,(0,(1,1.4)))
            for j,col in enumerate(COLORS):
                g,h=groups[b,j,m],groups[b,j,reference(m)]
                vals=[min(g.requester_recall.mean()/h.requester_recall.mean(),1.1),
                      min(g.requester_ndcg.mean()/h.requester_ndcg.mean(),1.1),
                      g.fidelity.mean(),np.clip(np.log10(g.speedup.median())/3,0,1),
                      np.clip(1-2*abs(g.auc.mean()-h.auc.mean()),0,1)]
                pts=ring(vals)
                line(pts+pts[:1],col,1.1,None if j%2==0 else (0,(2,1.4)))
                for a,c in pts: marker(a,c,col,j,1.5)
    line([(0,217),(510,217)],LINE)
    text(2,229,"R   Recall ratio        N   NDCG ratio        O   List overlap        S   Speedup        F   Audit agreement",8.9,INK,True)
    text(2,244,"R and N compare top-100 utility with full retraining (cap 1.1). S = log10(median speedup) / 3.",8.6,MUTED)
    text(2,257,"F = 1 − 2 × |mean AUROC difference|. S and F are clipped to [0, 1]. The dotted line shows full retraining.",8.6,MUTED)
profiles()
save("spider")

# The overview follows a request through the paired benchmark, from left to right.
def forget_request():
    """An illustrative Douban request and its retained graph, in fixed coordinates."""
    canvas(510,144)
    orange="#BE451E"
    dim="#8098AD"
    def avatar(x,y,selected):
        c=orange if selected else INK
        dot(x,y,9.1 if selected else 7.6, "#FFE6D8" if selected else "#E8EFF5",c if selected else WHITE,1)
        dot(x,y-2.6,2.55,c)
        poly([(x-4.6,y+4.6),(x-4.5,y+2.6),(x-2.3,y+.85),(x+2.3,y+.85),(x+4.5,y+2.6),(x+4.6,y+4.6)],c)
    def book(x,y):
        poly([(x-5.5,y-6.6),(x+5.5,y-6.6),(x+5.5,y+6.6),(x-5.5,y+6.6)],BLUE)
        poly([(x-4.2,y+4),(x+5.6,y+4),(x+5.6,y+5.6),(x-4.2,y+5.6)],"#DCEEFF")
        poly([(x-4,y-6.6),(x-3.2,y-6.6),(x-3.2,y+4),(x-4,y+4)],"#B6DBFF")
        poly([(x-1.9,y-4.5),(x+3.4,y-4.5),(x+3.4,y-3.3),(x-1.9,y-3.3)],WHITE)
    def movie(x,y):
        poly([(x-7,y-5.6),(x+7,y-5.6),(x+7,y+5.6),(x-7,y+5.6)],TEAL)
        poly([(x-2,y-3.1),(x-2,y+3.1),(x+3.1,y)],WHITE)
        for dx in (-5.5,5.5):
            for dy in (-3.6,0,3.6):
                dot(x+dx,y+dy,.74,WHITE)
    def cross(x,y):
        dot(x,y,4.15,WHITE)
        for a in (-1,1):
            poly([(x-2.9,y+a*1.8),(x-1.8,y+a*2.9),(x+2.9,y-a*1.8),(x+1.8,y-a*2.9)],orange)
    def header(x,w,i,txt):
        box(x,0,w,19,INK,3)
        box(x,15,w,4,INK)
        dot(x+11,9.5,6.25,WHITE)
        text(x+11,9.6,str(i),8.25,INK,True,"center")
        text(x+22,9.7,txt,9.6,WHITE,True)
    header(0,148,1,"Forget request")
    header(184,148,2,"Retained graph")
    header(344,166,3,"Target evaluation")
    items=(43,63,83,103)
    users=(47,73,99)
    s_edges={(0,0),(0,1),(1,1),(1,2),(2,2),(2,3)}
    t_edges={(0,0),(0,1),(1,0),(1,3),(2,2),(2,3)}
    for offset in (0,184):
        b,u,m=offset+21,offset+74,offset+127
        for x,msg,c in [(b,"Books",BLUE),(u,"Users",INK),(m,"Movies",TEAL)]:
            text(x,28,msg,8.5,c,True,"center")
        for i,j in sorted(s_edges):
            if i==1:
                if offset:continue
                line([(b,items[j]),(u,users[i])],orange,1.65,(0,(2.3,1.65)))
                cross(b+19,items[j]+(users[i]-items[j])*19/53)
            else:line([(b,items[j]),(u,users[i])],dim,1.05)
        for i,j in sorted(t_edges):
            line([(u,users[i]),(m,items[j])],TEAL if i==1 else dim,1.85 if i==1 else 1.05)
        for y in items:
            book(b,y)
            movie(m,y)
        for i,y in enumerate(users):avatar(u,y,i==1)
    # The central arrow denotes a data edit, not a connection between users.
    text(166,47,"Delete",8.4,orange,True,"center")
    text(166,57,"book ratings",8.1,orange,True,"center")
    poly([(145,70.6),(178,70.6),(178,66),(188,73),(178,80),(178,75.4),(145,75.4)],orange)
    text(166,90,"Keep",8.4,TEAL,True,"center")
    text(166,100,"movie ratings",8.1,TEAL,True,"center")
    line([(0,116),(332,116)],LINE,.9)
    avatar(12,131,True)
    text(25,131,"Requester",8.35,INK,True)
    line([(79,131),(101,131)],orange,1.7,(0,(2.3,1.65)))
    cross(90,131)
    text(106,131,"Forget",8.35,orange,True)
    line([(149,131),(169,131)],TEAL,1.85)
    text(175,131,"Retain",8.35,TEAL,True)
    line([(216,131),(236,131)],dim,1.05)
    text(242,131,"Other users’ ratings",8.35,INK)
    line([(338,23),(338,143)],LINE,.85)
    for i,(heading,sub,c) in enumerate([
        ("Update both models","DGCDR and DCD-XRec",BLUE),
        ("Compare with retraining","5 joint and 2 partitioned methods",PURPLE),
        ("Rank unseen movies","Recall, NDCG and list overlap",TEAL),
        ("Audit source membership","Attack AUROC on movie scores",INK)]):
        y=34.7+30.1*i
        x=358
        if i:line([(345,y-15),(509,y-15)],LINE)
        text(374,y-5,heading,8.9,c,True)
        text(374,y+6,sub,8.15,INK)
        if i==0:
            for a in (-1,1):
                for b in (-1,0,1):
                    line([(x-8,y+5*a),(x,y+7*b),(x+8,y+5*a)],c,.75)
                for d in (-1,1):dot(x+8*d,y+5*a,2.25,c,WHITE,.45)
            for b in (-1,0,1):dot(x,y+7*b,2.25,c,WHITE,.45)
        if i==1:
            for a in (-1,1):
                line([(x-9*a,y-3.5*a),(x+7*a,y-3.5*a)],c,1.6)
                poly([(x+4*a,y-7*a),(x+10*a,y-3.5*a),(x+4*a,y)],c)
        if i==2:
            for j,w in enumerate((16,12,8)):
                box(x-6,y-7+5.5*j,w,3.1,c,1)
                dot(x-9.4,y-5.45+5.5*j,1.28,c)
        if i==3:
            poly([(x,y-9),(x-8,y-6),(x-7,y+2),(x-4.5,y+6),(x,y+9),
                  (x+4.5,y+6),(x+7,y+2),(x+8,y-6)],"#EBF2FA",c,1.25)
            dot(x-1,y-1,3,WHITE,c,1.15)
            poly([(x+1,y+1.9),(x+2,y+.9),(x+5,y+4),(x+4,y+5)],c)
    save("forget-request")
forget_request()

def benchmark():
    canvas(510,144)
    from matplotlib.patches import Ellipse,Arc
    def ellipse(x,y,w,h,c,stroke="none"):
        ax.add_patch(Ellipse((x,y),w,h,facecolor=c,edgecolor=stroke,lw=.6,zorder=3))
    def arrow(x,y,x2,c):
        line([(x,y),(x2-2,y)],c,1.15)
        poly([(x2-3.6,y-2.6),(x2,y),(x2-3.6,y+2.6)],c)
    def db(x,y,c):
        for k in [5,0,-5]:
            ellipse(x,y+k+2,14,5,c,WHITE)
            poly([(x-7,y+k-2),(x+7,y+k-2),(x+7,y+k+2),(x-7,y+k+2)],c)
            ellipse(x,y+k-2,14,4.5,c,WHITE)
    def model(x,y,c):
        for z in [-1,1]:
            for r in [-1,0,1]:
                line([(x-9,y+z*5),(x,y+r*8)],c,.7)
                line([(x,y+r*8),(x+9,y+z*5)],c,.7)
        for k in [-1,1]:
            for j in [-1,1]:dot(x+9*k,y+5*j,2.3,c,WHITE,.5)
        for j in [-1,0,1]:dot(x,y+j*8,2.4,c,WHITE,.5)
    def person(x,y,c):
        dot(x,y-2.6,2.65,c)
        poly([(x-4.5,y+5.4),(x-4.5,y+2.4),(x-2.7,y+.8),(x+2.7,y+.8),(x+4.5,y+2.4),(x+4.5,y+5.4)],c)
    for x,w,n,title in [(0,152,1,"Select the request"),(166,182,2,"Unlearn and retrain"),(362,148,3,"Evaluate the target")]:
        box(x+.45,.45,w-.9,143,WHITE,3.4,"#96AEBF",.8)
        box(x,0,w,20,INK,3.3)
        box(x,16,w,4,INK)
        dot(x+11,10,6.45,WHITE)
        text(x+11,10,str(n),8,INK,True,"center")
        text(x+22,10.2,title,9.7,WHITE,True)
    for x in [152,348]:
        poly([(x+1.5,72),(x+7,72),(x+7,68),(x+13,76),(x+7,84),
              (x+7,80),(x+1.5,80)],BLUE)
    # A dashed edge is removed only for the selected user on the source side.
    for x,t,c in [(23,"Source",RUST),(76,"Users",INK),(129,"Target",TEAL)]:
        text(x,30,t,8.5,c,True,"center")
    for u,items in [(45,[43,60]),(64,[60,79]),(83,[43,79])]:
        for item in items:
            line([(27,item),(69,u)],RUST if u==64 else "#9EB4C5",1.15 if u==64 else .82,
                 (0,(2,2)) if u==64 else None)
    for u,I in [(45,[43,60]),(64,[43,79]),(83,[60,79])]:
        for it in I: line([(83,u),(125,it)],TEAL if u==64 else "#9EB4C5",1.35 if u==64 else .82)
    for y in [43,60,79]:
        box(18,y-4.5,9,9,"#F6D3C1",1.5,RUST,.85)
        box(125,y-4.5,9,9,"#BBE5DA",1.5,TEAL,.85)
    for y in (45,64,83):
        if y==64:dot(76,y,8.15,"#FBE2D4")
        person(76,y,RUST if y==64 else INK)
    for y in [62,71.5]:
        dot(48,y,3.65,WHITE)
        for a in [-1,1]:
            poly([(45.5,y+a*1.9),(46.4,y+a*2.8),(50.6,y-a*1.9),(49.7,y-a*2.8)],RUST)
    text(26,92,"Delete",7.6,RUST,True,"center")
    text(76,95,"Requester",7.6,RUST,True,"center")
    text(130,92,"Keep",7.6,TEAL,True,"center")
    line([(7,102),(145,102)],LINE)
    for i,(a,b) in enumerate([("Comedy","Drama"),("Books","Movies")]):
        y=112+13*i
        text(55,y,a,8.35,INK,True,"right")
        arrow(65,y-1.6,87,BLUE)
        line([(65,y+1.7),(87,y+1.7)],BLUE,.95)
        poly([(68.5,y-.5),(65,y+1.7),(68.5,y+4)],BLUE)
        text(97,y,b,8.35,INK,True)
    text(76,136,"5% of eligible users per draw",7.65,MUTED,False,"center")
    # Center column: three distinct procedures, each with the same requester cohort.
    text(257,30,"DGCDR   /   DCD-XRec",8.6,INK,True,"center")
    line([(173,39),(341,39)],LINE)
    for y,c,head,sub in [(56,BLUE,"Joint update","Edit embeddings  ·  5 methods"),
                         (90,PURPLE,"Partitioned update","Retrain shards  ·  2 methods"),
                         (124,TEAL,"Retraining reference","Fit on the retained data")]:
        text(232,y-5,head,8.85,c,True)
        text(232,y+6,sub,7.7,INK)
        if y<124:line([(173,y+17),(341,y+17)],LINE)
    model(185,56,"#7D94A9")
    arrow(199,56,205,BLUE)
    model(218,56,BLUE)
    db(182,90,PURPLE)
    for y in [83.5,96.5]:
        line([(191,90),(198,y),(205,y)],PURPLE,.9)
        for k in [-1,1]:
            line([(205,y+3*k),(214,y),(222,y+3*k)],PURPLE,.8)
            for x in [205,222]:dot(x,y+3*k,1.9,PURPLE)
        dot(214,y,2.3,PURPLE)
    db(183,124,TEAL)
    arrow(194,124,204,TEAL)
    model(217,124,TEAL)
    for i,(head,sub) in enumerate([("Ranking utility","Recall and NDCG"),
                                    ("List agreement","Top-100 overlap"),
                                    ("Source membership","Attack AUROC"),
                                    ("Computation","Time and speedup")]):
        x,y=380,36.5+30*i
        if i:line([(369,y-15),(503,y-15)],LINE)
        text(397,y-5,head,8.95,INK,True)
        text(397,y+5.6,sub,8.1,MUTED)
        if i==0:
            for k,w in enumerate([16,12,8]):
                box(x-6,y-7+5.5*k,w,3.15,BLUE,1)
                dot(x-9.4,y-5.45+5.5*k,1.28,BLUE)
        elif i==1:
            for dx,c in [(-4,BLUE),(4,TEAL)]:dot(x+dx,y,6.3,"none",c,1.4)
            poly([(x,y-5),(x-1.9,y-2.6),(x-2.4,y),(x-1.9,y+2.6),(x,y+5),
                  (x+1.9,y+2.6),(x+2.4,y),(x+1.9,y-2.6)],TEAL)
        elif i==2:
            poly([(x,y-9),(x-8,y-6),(x-7,y+2),(x-4.5,y+6),(x,y+9),
                  (x+4.5,y+6),(x+7,y+2),(x+8,y-6)],"#EBF2FA",BLUE,1.25)
            dot(x-1,y-1,3,WHITE,BLUE,1.15)
            poly([(x+1,y+1.9),(x+2,y+.9),(x+5,y+4),(x+4,y+5)],BLUE)
        else:
            dot(x,y+1,7.6,"none",BLUE,1.3)
            box(x-2.8,y-10,5.6,2,BLUE,.7)
            line([(x,y-10),(x,y-7)],BLUE,1)
            line([(x,y-4),(x,y+1),(x+3.8,y+3.5)],BLUE,1.3)
            dot(x,y+1,1.1,BLUE)
    save("benchmark")
benchmark()

def stability():
    """Change in top-100 overlap with the same retrained reference, on the 0-1 scale."""
    canvas(240,99)
    scale=620
    text(1,6,"Deleted → retained",7.45,INK,True)
    for b,n in enumerate(LABEL):
        left=73+b*86
        x0=left+23
        text(left+38,6,n,8.3,INK,True,"center")
        for val in (0,0.03,0.06):
            x=x0+val*scale
            line([(x,15),(x,80)],MUTED if val==0 else LINE,.8 if val==0 else .45)
            text(x,87,"0" if val==0 else f"{val:.2f}",7.0,MUTED,False,"center")
        for j,(s,t) in enumerate(DIRECTIONS):
            y=22+16.6*j
            if b==0: text(1,y,NAMES[j],7.85,INK)
            value=groups[b,j,"Original"].fidelity.mean()-groups[b,j,"Independent retrain"].fidelity.mean()
            x=x0+value*scale
            c=TEAL if value>0 else RUST
            box(min(x,x0),y-3.35,abs(x-x0),6.7,c)
            text(x+2.2 if value>0 else x-2.2,y,f"{value:+.3f}".replace("-","−"),7.0,c,True,"left" if value>0 else "right")
    line([(0,13),(239,13)],LINE,.65)
    line([(0,47),(239,47)],LINE,.55)
    text(157,96,"Overlap difference",7.4,MUTED,True,"center")
    save("stability")
stability()

# Normalize SVG font attributes and make a named group for each plate. Explicit
# left edges keep labels in place in vector editors that ignore text anchors.
import re
import xml.etree.ElementTree as ET
from matplotlib.textpath import TextToPath
measure=TextToPath()
def clean(stem):
    f=EDIT/(stem+".svg")
    root=ET.parse(f).getroot()
    for el in list(root):
        if not el.tag.endswith("}g"):root.remove(el)
    for el in root.iter():
        el.tag=el.tag.split("}")[-1]
        if el.tag=="g" and el.get("id","").startswith("patch_1") and el.get("id")=="patch_1":
            el.set("id","White background")
        if "id" in el.attrib: el.set("id",stem+"-"+el.get("id"))
        for rule in el.attrib.pop("style","").split(";"):
            if not rule.strip():continue
            key,val=map(str.strip,rule.split(":",1))
            if key=="font":
                weight="bold" if "700 " in val else "normal"
                size=float(re.search(r"([0-9.]+)px",val)[1])
                el.set("font-family",font)
                el.set("font-size",str(size))
                el.set("font-weight",weight)
            else:el.set(key,val)
        if el.tag=="text":
            if el.get("transform","").startswith("rotate(-0 "):
                el.attrib.pop("transform")
            anchor=el.attrib.pop("text-anchor","start")
            offset={"start":0,"middle":.5,"end":1}[anchor]
            if offset:
                fp=font_manager.FontProperties(family=font,size=float(el.get("font-size")),weight=el.get("font-weight"))
                width=measure.get_text_width_height_descent(el.text,fp,ismath=False)[0]
                el.set("x",str(float(el.get("x","0"))-offset*width))
    root.set("xmlns","http://www.w3.org/2000/svg")
    root.set("stroke-linejoin","round")
    root.set("stroke-linecap","butt")
    width,height=map(float,root.get("viewBox").split()[2:])
    root.set("width",str(int(width*4)))
    root.set("height",str(int(height*4)))
    f.write_text(ET.tostring(root, encoding="unicode"))
    return root[0]
def design_sheet():
    root=ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg","width":"2224","height":"2500",
                           "viewBox":"0 0 1112 1250","stroke-linejoin":"round"})
    def title(parent,x,y,msg,sz,color=INK,bold=True):
        ET.SubElement(parent,"text",{"x":str(x),"y":str(y),"font-family":font,
                      "font-weight":"bold" if bold else "normal","font-size":str(sz),"fill":color}).text=msg
    ET.SubElement(root,"rect",{"width":"1112","height":"1250","fill":WHITE})
    title(root,32,32,"WWW 2027    /    RESOURCE TRACK                                                MOVIELENS 10M    +    DOUBAN",12,TEAL)
    title(root,30,76,"A Benchmark for Cross-Domain Recommendation Unlearning",32)
    for k,(stem,label,x,y,scale) in enumerate([
        ("workflow","One request, two models",32,144,1.88),
        ("spider","Method profiles",570,144,1),
        ("mia","Can target scores reveal source membership?",32,480,1),
        ("overlap","How many items match after retraining?",570,480,1),
        ("tradeoff","Utility and membership differences",32,770,1.87),
        ("time","Computation time by direction",570,770,1.87)]):
        block=ET.SubElement(root,"g",{"id":f"{k+1:02d} {label}","transform":f"translate({x} {y})"})
        ET.SubElement(block,"path",{"d":"M0 -43H510","stroke":LINE,"stroke-width":"1"})
        title(block,0,-17,f"{k+1:02d}",16,TEAL)
        title(block,32,-17,label,17)
        art=clean(stem)
        art.set("transform",f"scale({scale})")
        block.append(art)
    title(root,570,665,"Cells show mean percentages across five draws. Each ensemble uses its retrained counterpart.",11,MUTED,False)
    title(root,570,682,"The second run uses the same retained data and a new training seed.",11,MUTED,False)
    title(root,32,1227,"Each point compares an update with full retraining. Open symbols denote ensembles.",10.6,MUTED,False)
    title(root,570,1227,"Markers show medians. Lines span the fastest and slowest of five draws.",10.6,MUTED,False)
    (EDIT/"WWW-Figures.svg").write_text(ET.tostring(root,encoding="unicode"))
design_sheet()

def benchmark_sheet():
    root=ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg","width":"2224","height":"1540",
                           "viewBox":"0 0 1112 770","stroke-linejoin":"round"})
    def label(x,y,msg,size=16,c=INK,weight="normal"):
        ET.SubElement(root,"text",{"font-family":font,"x":str(x),"y":str(y),"font-size":str(size),
                                  "font-weight":weight,"fill":c}).text=msg
    def mount(name,stem,transform):
        group=ET.SubElement(root,"g",{"id":name,"transform":transform})
        group.append(clean(stem))
    ET.SubElement(root,"rect",{"width":"1112","height":"770","fill":WHITE})
    label(46,37,"WWW 2027   /   RESOURCE TRACK",14,TEAL,"bold")
    label(45,79,"A Benchmark for Cross-Domain Recommendation Unlearning",31,INK,"bold")
    label(46,119,"01    Benchmark protocol",20,INK,"bold")
    mount("01 Benchmark protocol","benchmark","translate(46 138) scale(2)")
    label(46,456,"Each draw uses the same requesters across methods and backbones. Only their source ratings are deleted.",16,MUTED)
    ET.SubElement(root,"path",{"d":"M46 480H1066","stroke":LINE,"stroke-width":"1.5"})
    label(46,517,"02    Does a closer match to retraining imply more forgetting?",20,INK,"bold")
    mount("02 Comparison with independent retraining","stability","translate(46 543) scale(2)")
    label(583,562,"The original model is closer in six of eight settings.",18,TEAL,"bold")
    label(583,597,"For each setting, measure the fraction of top-100 items",16)
    label(583,619,"shared with the retrained model. Subtract the second",16)
    label(583,641,"run’s overlap from the original model’s overlap.",16)
    label(583,685,"Both retraining runs exclude the same ratings and differ in",16)
    label(583,707,"initialization. Their disagreement shows why a single",16)
    label(583,729,"retrained list is an uncertain reference.",16)
    (EDIT/"WWW-Benchmark.svg").write_text(ET.tostring(root,encoding="unicode"))
    plate=next(child for child in root if child.get("id")=="01 Benchmark protocol")
    plate.set("id","01 Forget request")
    plate.remove(plate[0])
    plate.append(clean("forget-request"))
    for child in root:
        if child.text=="01    Benchmark protocol":
            child.text="01    A forget request on the Douban user–item graph"
        if child.text and child.text.startswith("Each draw uses"):
            child.text="We sample 5% of eligible users. Each requester deletes all book ratings from training and keeps every movie rating."
    (EDIT/"WWW-Forget-Request.svg").write_text(ET.tostring(root,encoding="unicode"))
benchmark_sheet()

from benchmark_illustration import draw as draw_protocol
draw_protocol(OUT)

"""Draw the benchmark at full size and at the ACM two-column width."""
from pathlib import Path
import math
import sys
import xml.etree.ElementTree as ET
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse, Rectangle, Polygon
from matplotlib.backends.backend_agg import FigureCanvasAgg

NAVY, BLUE, PALE = "#193554", "#2663AA", "#EAF2FC"
TEAL, FIRE, GRAY = "#00736E", "#B54123", "#8499B0"
INK, WHITE = "#122239", "#FFFFFF"
family = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
              if f in {e.name for e in font_manager.fontManager.ttflist})


class Drawing:
    """Keep editable text and a group for each logical part of the SVG."""
    def __init__(self, height):
        self.w, self.h = 510, height
        self.fig = Figure(figsize=(self.w/72, height/72), dpi=72)
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0,self.w), ylim=(height,0))
        self.ax.set_axis_off()
        self.ax.set_gid("Illustration")
        self.n = 0
        self.groups = {}
        self.group = "Frame"

    def mark(self, obj):
        self.n += 1
        code = "element-%03d" % self.n
        self.groups[code] = (self.group,obj)
        obj.set_gid(code)
        obj.set_zorder(2+self.n)
        obj.set_clip_on(False)

    def txt(self,x,y,t,size=10,b=True,c=INK,align="center"):
        self.mark(self.ax.text(x,y,t,va="center",ha=align,fontfamily=family,
                              fontsize=size,fontweight="bold" if b else "normal",color=c))

    def shape(self,patch):
        self.mark(self.ax.add_patch(patch))

    def rect(self,x,y,w,h,fill="none",stroke="none",lw=1):
        self.shape(Rectangle((x,y),w,h,fc=fill,ec=stroke,lw=lw))

    def poly(self,pts,c,ec="none",lw=1):
        self.shape(Polygon(pts,closed=True,fc=c,ec=ec,lw=lw,joinstyle="round"))

    def disc(self,x,y,r,c,ec="none",lw=.65):
        self.shape(Circle((x,y),r,fc=c,ec=ec,lw=lw))

    def line(self,pts,c=NAVY,w=1,dash=None):
        self.mark(self.ax.plot(*zip(*pts),color=c,lw=w,ls=dash or "-",
                               solid_capstyle="round",solid_joinstyle="round")[0])

    def arrow(self,x,y,x2,y2,c=BLUE,w=1.7,tip=5):
        a=math.atan2(y2-y,x2-x)
        dx,dy=tip*math.cos(a),tip*math.sin(a)
        self.line([(x,y),(x2-.8*dx,y2-.8*dy)],c,w)
        self.poly([(x2,y2),(x2-dx-.52*dy,y2-dy+.52*dx),
                   (x2-dx+.52*dy,y2-dy-.52*dx)],c)

    def db(self,x,y,r):
        for j,tone in enumerate([NAVY,"#415E83","#617FA6"]):
            top=y+(.27-.61*j)*r
            self.rect(x-r,top,r*2,.62*r,tone)
            self.shape(Ellipse((x,top+.6*r),r*2,r*.51,fc=tone,ec="none"))
        self.shape(Ellipse((x,top),2*r,r*.55,fc="#8DA7C7",ec="none"))

    def model(self,x,y,r,edited=False):
        pts=[(x-r*.9,y-r*.55),(x-r*.9,y+r*.55),(x,y-r*.92),(x,y),
             (x,y+r*.92),(x+r*.92,y-r*.51),(x+r*.92,y+r*.51)]
        c=BLUE if edited else NAVY
        for i in [0,1,5,6]:
            for j in [2,3,4]:
                if (i,j) in [(0,4),(1,2),(5,4),(6,2)]:continue
                self.line([pts[i],pts[j]],c,r*.103)
        for i,(a,b) in enumerate(pts):
            self.disc(a,b,r*.265,("#91BDE6" if edited else "#7994B3") if i in (0,4,5) else c,WHITE,.4)

    def matrix(self,x,y,u):
        for i in range(4):
            for j in range(4):
                color=BLUE if i in (1,2) else ["#B3C7DE","#D8E4F2","#91AAC6"][(i+j)%3]
                self.rect(x+(j-2)*u+.4,y+(i-2)*u+.4,u-.8,u-.8,color)

    def person(self,x,y,r,selected=False):
        c=FIRE if selected else NAVY
        self.disc(x,y,r,"#FDE8DF" if selected else PALE,c if selected else WHITE,.9)
        self.disc(x,y-r*.29,r*.31,c)
        self.poly([(x+r*a,y+r*b) for a,b in [(-.57,.53),(-.51,.23),(-.27,.10),
                  (.27,.10),(.51,.23),(.57,.53)]],c)

    def book(self,x,y,r):
        for s in [-1,1]:
            self.poly([(x+s*r*a,y+r*b) for a,b in [(0,-.58),(.37,-.79),(.92,-.79),
              (.92,.6),(.39,.6),(0,.81)]],BLUE,WHITE,.45)
            for k in [-.29,.06]:
                self.line([(x+s*r*.25,y+r*(k+.09)),(x+s*r*.43,y+k*r),(x+s*r*.69,y+k*r)],WHITE,.51)
    def film(self,x,y,r):
        self.rect(x-r,y-r*.72,2*r,r*1.44,TEAL)
        self.poly([(x-r*.29,y-r*.43),(x-r*.29,y+r*.43),(x+r*.4,y)],WHITE)
        for a in [-.78,.78]:
            for b in [-.45,0,.45]:self.disc(x+a*r,y+b*r,.098*r,WHITE)

    def cross(self,x,y,r):
        self.disc(x,y,1.47*r,WHITE)
        for s in [-1,1]:
            self.line([(x-r*.76,y+s*r*.76),(x+r*.76,y-s*r*.76)],FIRE,.54*r)

    def criterion(self,x,y,r,j):
        def path(seq,c=BLUE,w=.118):
            self.line([(x+r*a,y+r*b) for a,b in seq],c,r*w)
        if j==0:
            self.poly([(x+r*a,y+r*b) for a,b in [(0,-1),(.84,-.69),(.78,.14),
              (.56,.58),(0,1),(-.56,.58),(-.78,.14),(-.84,-.69)]],PALE,BLUE,r*.11)
            self.disc(x-.08*r,y-.14*r,.32*r,WHITE,BLUE,r*.11)
            path([(.16,.11),(.45,.4)],BLUE,.15)
        elif j==1:
            for a in [-.33,.33]:self.disc(x+r*a,y,r*.65,"none",BLUE,r*.12)
            self.poly([(x+r*a,y+r*b) for a,b in [(0,-.55),(.21,-.31),(.3,0),
                (.21,.31),(0,.55),(-.21,.31),(-.3,0),(-.21,-.31)]],BLUE)
        elif j==2:
            for i,k in enumerate([1,.67,.38]):
                self.disc(x-.81*r,y+(i-1)*r*.59,.137*r,BLUE)
                self.rect(x-.5*r,y+(i-1)*r*.59-.14*r,1.48*k*r,.28*r,BLUE)
        else:
            self.disc(x,y+.13*r,.8*r,PALE,BLUE,.12*r)
            path([(-.22,-.99),(.22,-.99)],BLUE,.19)
            path([(0,-.94),(0,-.72)])
            path([(.59,-.46),(.79,-.66)],BLUE,.15)
            path([(0,-.42),(0,.13),(.33,.36)])
            self.disc(x,y+.13*r,.12*r,BLUE)

    def save(self,out,stem):
        edit=out/'editable'
        edit.mkdir(parents=True,exist_ok=True)
        self.fig.savefig(out/(stem+'.pdf'),metadata={"Title":"Cross-domain recommendation unlearning",
                         "CreationDate":None})
        target=edit/(stem+'.svg')
        self.fig.savefig(target,metadata={"Date":None})
        root=ET.parse(target).getroot()
        layer=root.find('.//*[@id="Illustration"]')
        board=ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg",
             "width":str(self.w*4),"height":str(self.h*4),"viewBox":f"0 0 {self.w} {self.h}",
             "stroke-linejoin":"round","stroke-linecap":"butt"})
        ET.SubElement(board,"rect",{"width":str(self.w),"height":str(self.h),"fill":WHITE})
        last=None
        for item in layer:
            name,artist=self.groups[item.get("id")]
            if name!=last:
                parent=ET.SubElement(board,"g",{"id":name})
                last=name
            for el in item.iter():
                el.tag=el.tag.split('}')[-1]
                if el.tag=='text':
                    el.attrib.pop("transform",None)
                    el.attrib.pop("style",None)
                    assert artist.get_gid()==item.get("id")
                    size=artist.get_fontsize()
                    offset={"center":.5,"left":0,"right":1}[artist.get_ha()]
                    width=self.fig.canvas.get_renderer().get_text_width_height_descent(
                        artist.get_text(),artist.get_fontproperties(),False)[0]
                    el.set("x",str(float(el.get("x"))-width*offset))
                    el.set("fill",artist.get_color())
                    el.set("font-size",str(size))
                    el.set("font-family",family)
                    el.set("font-weight",artist.get_fontweight())
                else:
                    for rule in el.attrib.pop('style','').split(';'):
                        if ':' in rule:
                            k,v=map(str.strip,rule.split(':',1))
                            el.set(k,v)
            parent.append(item)
        target.write_text(ET.tostring(board,encoding="unicode"))

def render(out,compact=False):
    h=177 if compact else 354
    f=Drawing(h)
    a,b,c,d=(64,77,131,144) if compact else (106,132,254,280)
    rule=1 if compact else 1.65
    f.group="01 Request selection"
    f.rect(1,1,508,a-2,WHITE,NAVY,rule)
    f.line([(136,7),(136,a-7)],"#BECDDF",.86)
    if compact:
        f.txt(69,11,"Forget request",11)
        f.txt(69,23,"5% of eligible users",9,False)
        guide=[35,46,56]
    else:
        f.txt(69,16,"Forget request",14.4)
        f.txt(69,32,"5% of eligible users",11.7,False)
        guide=[52,72,91]
    size=8.4 if compact else 10.6
    f.person(19,guide[0],5 if compact else 7.8,True)
    f.line([(11,guide[1]),(27,guide[1])],FIRE,1.4,(0,(1.9,1.6)))
    f.cross(19,guide[1],2.4 if compact else 3.3)
    f.line([(11,guide[2]),(27,guide[2])],TEAL,1.85)
    for yy,msg,col in zip(guide,["Selected user","Delete book ratings","Keep movie ratings"],[INK,FIRE,TEAL]):
        f.txt(33,yy,msg,size,True,col,"left")
    # Two views of the same user-item graph. Only the selected user's source
    # edges are omitted from the retained training set.
    for after in (False,True):
        f.group="03 Retained graph" if after else "02 Original graph"
        x=429 if after else 213
        top=9 if compact else 13
        for dx,lab,col in [(-51,"Books",NAVY),(0,"Users",NAVY),(51,"Movies",TEAL)]:
            f.txt(x+dx,top,lab,8.9 if compact else 11.4,True,col)
        ys=(19,31,43,55) if compact else (29,51,73,95)
        us=(21,37,53) if compact else (33,62,91)
        for i,(u,source,target) in enumerate(zip(us,[(0,1),(1,2),(2,3)],[(0,1),(0,3),(2,3)])):
            for j in source:
                if i==1 and after:continue
                f.line([(x-51,ys[j]),(x,u)],FIRE if i==1 else GRAY,
                        (1.4 if compact else 2) if i==1 else (1 if compact else 1.35),
                        (0,(2,1.6)) if i==1 else None)
                if i==1:f.cross(x-31,ys[j]+(u-ys[j])*20/51,2.5 if compact else 3.5)
            for j in target:
                f.line([(x,u),(x+51,ys[j])],TEAL if i==1 else GRAY,
                       (1.7 if compact else 2.2) if i==1 else (1 if compact else 1.35))
        for y in ys:
            f.book(x-51,y,6 if compact else 8.8)
            f.film(x+51,y,6 if compact else 8.8)
        for i,y in enumerate(us):f.person(x,y,(6 if compact else 9.2)+(1 if i==1 else 0),i==1)
    f.group="04 Deletion"
    mid=35 if compact else 57
    f.txt(321,mid-(11 if compact else 17),"Remove",8.6 if compact else 11,True,FIRE)
    f.txt(321,mid+(11 if compact else 17),"source edges",8.6 if compact else 10.8,True,FIRE)
    f.arrow(293,mid,349,mid,FIRE,2 if compact else 3,6 if compact else 9)
    f.group="05 Benchmark stages"
    for y1,y2,words in [(a,b,("Unlearning","methods")),(c,d,("Evaluation","criteria"))]:
        y=(y1+y2)/2
        r=(y2-y1)*.43
        for s,label in zip([-1,1],words):
            f.txt(255+s*(r+4),y,label,9.3 if compact else 13,True,NAVY,"right" if s<0 else "left")
        f.poly([(255+r*i,y+r*j) for i,j in [(-.36,-.92),(.36,-.92),(.36,-.02),
               (.76,-.02),(0,.98),(-.76,-.02),(-.36,-.02)]],"#6499D0",NAVY,rule)
    f.rect(1,b+1,508,c-b-2,WHITE,NAVY,rule)
    f.line([(255,b+6),(255,c-(5 if compact else 28))],NAVY,rule,(0,(1.9,2.4)))
    f.group="06 Partitioned unlearning"
    if compact:
        f.txt(128,86,"Partitioned unlearning",10.45)
        f.txt(128,122.2,"Retrain affected shards and the aggregator",8.6,False)
        y,r,step=104,8,6.7
    else:
        f.txt(128,148,"Partitioned unlearning",13.1)
        f.txt(128,164,"RecEraser   ·   UltraRE",10.8,False)
        y,r,step=196,12.3,13.7
    f.db(29,y,r)
    for dy in (-step,step):
        f.arrow(32+r,y+dy*.14,82-r*.72,y+dy,NAVY,1.35 if compact else 1.9)
        f.db(85,y+dy,r*.64)
        f.arrow(89+r*.68,y+dy,139-r*.85,y+dy,BLUE,1.4 if compact else 2.1)
        f.model(142,y+dy,r*.65,True)
        f.arrow(146+r*.75,y+dy,210-r*1.15,y+dy*.22,BLUE,1.3 if compact else 2.1)
    f.model(214,y,r,True)
    f.group="07 Approximate unlearning"
    if compact:
        f.txt(382,86,"Approximate unlearning",10.45)
        f.txt(382,122.2,"Update embeddings with fixed encoders",8.6,False)
    else:
        f.txt(382,148,"Approximate unlearning",13.1)
        f.txt(382,164,"SCIF  ·  IFRU  ·  GSGCF-RU  ·  UnlearnRec  ·  Obliviate",9.85,False)
    f.db(282,y,r)
    f.arrow(286+r,y,343-r*1.28,y,NAVY,1.35 if compact else 1.9)
    f.model(346,y,r)
    f.arrow(351+r*1.2,y,413-r*1.23,y,BLUE,1.4 if compact else 2.1)
    f.matrix(415,y,r*.48)
    f.arrow(418+r,y,477-r*1.36,y,BLUE,1.4 if compact else 2.1)
    f.model(480,y,r,True)
    if not compact:
        f.group="08 Operation labels"
        for x,word in [(29,"Data"),(85,"Shards"),(142,"Retrain"),(214,"Aggregate"),
                       (282,"Data"),(346,"Original"),(415,"Edit vectors"),(480,"Updated")]:
            f.txt(x,226.5,word,9.45,False,NAVY)
        f.line([(8,235),(502,235)],"#B7C8DD",.7)
        f.arrow(19,244,44,244,NAVY,1.65)
        f.txt(52,244,"Training",10.3,True,INK,"left")
        f.arrow(115,244,140,244,BLUE,1.9)
        f.txt(148,244,"Unlearning",10.3,True,INK,"left")
        f.txt(375,244,"Backbones    DGCDR   ·   DCD-XRec",10.25,True,NAVY)
    for j,(label,metric) in enumerate([
        ("Source membership","Attack AUROC"),("Ranking agreement","Top-100 overlap"),
        ("Target utility","Recall and NDCG"),("Efficiency","Time and speedup")]):
        f.group=f"{9+j:02d} {label}"
        x=1+128.5*j
        f.rect(x,d+1,122.5,h-d-2,WHITE,NAVY,rule)
        if compact:
            f.criterion(x+15,d+16.5,9.25,j)
            f.txt(x+29,d+11.2,label,9.38,True,INK,"left")
            f.txt(x+29,d+22.1,metric,8.6,False,NAVY,"left")
        else:
            f.criterion(x+61.25,d+21,14.2,j)
            f.txt(x+61.25,d+46,label,11.75)
            f.txt(x+61.25,d+61,metric,10.7,False,NAVY)
    f.save(out,"protocol" if compact else "benchmark-illustration")


def draw(out):
    with mpl.rc_context({"svg.fonttype":"none","svg.hashsalt":"cdr-protocol","pdf.fonttype":42,
                         "text.hinting":"none"}):
        render(Path(out))
        render(Path(out),compact=True)


if __name__=="__main__":
    draw(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"figures")

"""Small offline Pillow chart renderer for report PNGs (no browser/plotting backend)."""
from __future__ import annotations
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BG="#0b121a"; GRID="#263642"; FG="#e4edf4"; MUTED="#91a4b2"
COLORS=["#00bdd2","#f3a340","#43cf94","#b48cff","#ff667a","#82a7c2"]

def _font(size=18,bold=False):
    candidates=[r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
                r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf"]
    for f in candidates:
        try: return ImageFont.truetype(f,size)
        except OSError: pass
    return ImageFont.load_default()

def _text_center(draw,xy,text,font,fill):
    box=draw.textbbox((0,0),str(text),font=font); draw.text((xy[0]-(box[2]-box[0])/2,xy[1]-(box[3]-box[1])/2),str(text),font=font,fill=fill)

def chart_grid(path: str|Path,title: str,panels: list[dict],size=(1500,980),columns=2):
    image=Image.new("RGB",size,BG); d=ImageDraw.Draw(image)
    titlefont=_font(32,True); labelfont=_font(18,True); tickfont=_font(14); legendfont=_font(15)
    _text_center(d,(size[0]/2,38),title,titlefont,FG)
    rows=math.ceil(len(panels)/columns); gapx,gapy=50,52
    top,left=88,82; pw=(size[0]-2*left-(columns-1)*gapx)//columns; ph=(size[1]-top-95-(rows-1)*gapy)//rows
    for pi,panel in enumerate(panels):
        col,row=pi%columns,pi//columns; x0=left+col*(pw+gapx); y0=top+row*(ph+gapy)
        plot=(x0+84,y0+46,x0+pw-22,y0+ph-67); px0,py0,px1,py1=plot
        d.rounded_rectangle((x0,y0,x0+pw,y0+ph),radius=10,fill="#101b26",outline="#253948",width=2)
        d.text((x0+16,y0+12),panel.get("title",""),font=labelfont,fill="#00c7dc")
        allx=[float(v) for s in panel.get("series",[]) for v in s.get("x",[]) if _finite(v)]
        ally=[float(v) for s in panel.get("series",[]) for v in s.get("y",[]) if _finite(v)]
        if not allx or not ally: continue
        xmin,xmax=panel.get("xlim",(min(allx),max(allx))); ymin,ymax=panel.get("ylim",(min(ally),max(ally)))
        if xmax<=xmin: xmax=xmin+1
        if ymax<=ymin: ymax=ymin+1
        pad=(ymax-ymin)*.08; ymin-=pad; ymax+=pad
        for i in range(5):
            frac=i/4; yy=py1-frac*(py1-py0); xx=px0+frac*(px1-px0)
            d.line((px0,yy,px1,yy),fill=GRID,width=1); d.line((xx,py0,xx,py1),fill=GRID,width=1)
            d.text((px0-62,yy-8),f"{ymin+frac*(ymax-ymin):.3g}",font=tickfont,fill=MUTED)
            ticklabels=panel.get("xticklabels")
            if ticklabels:
                label=ticklabels[round(frac*(len(ticklabels)-1))]
            else:
                label=f"{xmin+frac*(xmax-xmin):.3g}"
            _text_center(d,(xx,py1+18),label,tickfont,MUTED)
        d.rectangle(plot,outline="#657985",width=1)
        # Axis captions are kept horizontal for legibility in small tiled figures.
        _text_center(d,((px0+px1)/2,py1+45),panel.get("xlabel",""),tickfont,FG)
        d.text((x0+14,(py0+py1)/2),panel.get("ylabel",""),font=tickfont,fill=FG)
        for vi,(vx,label,color) in enumerate(panel.get("vlines",[])):
            if xmin<=vx<=xmax:
                xx=px0+(vx-xmin)/(xmax-xmin)*(px1-px0)
                for yy in range(py0,py1,14): d.line((xx,yy,xx,min(yy+7,py1)),fill=color,width=2)
                d.text((xx+4,py0+vi*20),label,font=tickfont,fill=color)
        legendx=px0; legendy=y0+ph-25
        for si,series in enumerate(panel.get("series",[])):
            color=series.get("color",COLORS[si%len(COLORS)]); points=[]; last=None
            for xv,yv in zip(series.get("x",[]),series.get("y",[])):
                if not _finite(xv) or not _finite(yv):
                    if len(points)>1: d.line(points,fill=color,width=3)
                    points=[]; continue
                xx=px0+(float(xv)-xmin)/(xmax-xmin)*(px1-px0); yy=py1-(float(yv)-ymin)/(ymax-ymin)*(py1-py0)
                points.append((xx,yy))
            if len(points)>1: d.line(points,fill=color,width=3)
            label=series.get("name",f"Series {si+1}")
            d.line((legendx,legendy,legendx+25,legendy),fill=color,width=4); d.text((legendx+31,legendy-9),label,font=legendfont,fill=FG)
            box=d.textbbox((0,0),label,font=legendfont); legendx+=40+(box[2]-box[0])
    image.save(path)
    return Path(path)

def _finite(value):
    try: return math.isfinite(float(value))
    except (TypeError,ValueError): return False

def heatmap(path: str|Path,title: str,xlabel: str,ylabel: str,xvalues:list,yvalues:list,values:list[list],colorbar_label:str):
    w,h=1500,900; im=Image.new("RGB",(w,h),BG); d=ImageDraw.Draw(im)
    _text_center(d,(w/2,42),title,_font(32,True),FG)
    x0,y0,x1,y1=150,120,1290,760
    finite=[v for row in values for v in row if _finite(v)]
    lo=min(finite) if finite else 0; hi=max(finite) if finite else 1
    if hi<=lo: hi=lo+1
    nr,nc=len(values),len(xvalues); cw=(x1-x0)/max(nc,1); ch=(y1-y0)/max(nr,1)
    for ri,row in enumerate(values):
        for ci,value in enumerate(row):
            if not _finite(value): color="#37414a"
            else:
                f=(float(value)-lo)/(hi-lo); r=int(30+210*f); g=int(92+100*(1-abs(f-.5)*2)); b=int(140-95*f); color=(r,g,b)
            yy=y1-(ri+1)*ch
            d.rectangle((x0+ci*cw,yy,x0+(ci+1)*cw,y1-ri*ch),fill=color,outline="#0c141b")
    d.rectangle((x0,y0,x1,y1),outline="#758894",width=2)
    for i in range(6):
        f=i/5; _text_center(d,(x0+f*(x1-x0),y1+24),f"{xvalues[round(f*(nc-1))]:.3g}",_font(15),MUTED)
        _text_center(d,(x0-58,y1-f*(y1-y0)),f"{yvalues[round(f*(nr-1))]:.3g}",_font(15),MUTED)
    _text_center(d,((x0+x1)/2,825),xlabel,_font(20,True),FG)
    _text_center(d,(58,(y0+y1)/2),ylabel,_font(18),FG)
    cbx,cby=1350,160
    d.text((cbx-15,cby-25),colorbar_label,font=_font(14,True),fill=FG)
    for i in range(150):
        f=i/149; color=(int(30+210*f),int(92+100*(1-abs(f-.5)*2)),int(140-95*f)); d.line((cbx,cby+i,cbx+24,cby+i),fill=color,width=1)
    d.text((cbx+34,cby-4),f"{hi:.3g}",font=_font(14),fill=FG); d.text((cbx+34,cby+138),f"{lo:.3g}",font=_font(14),fill=FG)
    d.text((x0,y1+48),"Gray cells indicate infeasible combinations.",font=_font(15),fill=MUTED)
    im.save(path); return Path(path)

"""Наложенные тектонические зоны по их собственным обозначениям в легенде."""

import cv2
import numpy as np


# В этих трёх легендах одна и та же пара прерывистых границ обрамляет
# треугольники дробления либо разнонаправленные штрихи катаклаза.
BELT_LEGENDS = {"appendix17", "appendix22", "appendix23"}
BRECCIA = "Зона дробления и брекчирования"
CATACLASIS = "Зона катаклаза"


def _dashes(gray):
    """Центры, направление и длина тёмных удлинённых штрихов."""
    mask = np.uint8(gray < 132)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    dashes = []
    for i, (x,y,w,h,area) in enumerate(stats[1:],1):
        size = max(w,h)
        if size<6 or size>100 or h<5 or w<2 or area<6:
            continue
        yy,xx=np.where(labels[y:y+h,x:x+w]==i)
        xy=np.column_stack((xx,yy))
        values, axes=np.linalg.eigh(np.cov(xy,rowvar=False))
        if values[1] < 16*max(.15,values[0]) or abs(axes[1,1])<.37:
            continue
        slope = axes[0,1]/axes[1,1]
        if abs(slope)<.075:
            continue
        dashes.append((*centers[i],slope,float(h)))
    return np.asarray(dashes,dtype=float).reshape(-1,4)


def _banks(dashes):
    """Сгруппировать коллинеарные штрихи. Разрыв линии не экстраполируем."""
    if len(dashes)<6:
        return []
    xs,ys,slopes,heights=dashes.T
    result={}
    for i,(x,y,slope,height) in enumerate(dashes):
        dy=ys-y
        neighbors=np.flatnonzero((dy>1.10*height)&(dy<6*height)
                                 &(np.abs(xs-x-slope*dy)<2.5+.10*dy)
                                 &(np.abs(slopes-slope)<.24)
                                 &(heights>.50*height)&(heights<1.9*height))
        for j in neighbors:
            inclination=(xs[j]-x)/(ys[j]-y)
            near=(np.abs(xs-x-inclination*dy)<max(1.7,.105*height))
            indices=np.flatnonzero(near&(np.abs(slopes-inclination)<.26)
                                   &(heights>.44*height)&(heights<2.1*height))
            indices=indices[np.argsort(ys[indices])]
            for block in np.split(indices,np.flatnonzero(np.diff(ys[indices])>6*height)+1):
                if len(block)<3 or i not in block or np.ptp(ys[block])<2.7*height:
                    continue
                key=tuple(block)
                if key in result:
                    continue
                m,b=np.polyfit(ys[block],xs[block],1)
                residual=np.abs(xs[block]-m*ys[block]-b)
                if residual.max()>max(2,.12*height):
                    continue
                stroke=float(np.median(heights[block]))
                result[key]=(float(m),float(b),float(ys[block[0]]-heights[block[0]]/2),
                             float(ys[block[-1]]+heights[block[-1]]/2),stroke,len(block))
    # Несколько пар штрихов могут обнаружить одну и ту же линию.
    banks=[]
    taken=set()
    for ids,bank in sorted(result.items(),key=lambda item:-len(item[0])):
        if len(set(ids)-taken)>=3:
            banks.append(bank)
            taken.update(ids)
    return banks


def _marks(gray, shift_x=0, shift_y=0, *, isolate_core=False):
    contrast=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((13,13),np.uint8))
    cutoff=np.clip(np.percentile(contrast,99.7)*.14,10,35)
    if isolate_core:
        # У малого полутонового треугольника внутреннее отверстие проявляется
        # в ядре штриха.
        cutoff=max(cutoff,min(65,np.percentile(contrast,99.7)*.40))
    _,labels,stats,centers=cv2.connectedComponentsWithStats(np.uint8(contrast>cutoff))
    marks=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        size=max(w,h)
        if size<3 or size>45 or min(w,h)<1 or x==0 or y==0 or x+w==gray.shape[1] or y+h==gray.shape[0]:
            continue
        binary=np.uint8(labels[y:y+h,x:x+w]==i)
        contours, hierarchy=cv2.findContours(binary,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        outer=max(contours,key=cv2.contourArea)
        closed=any(row[3]>=0 and cv2.contourArea(c)>=.08*w*h for c,row in zip(contours,hierarchy[0]))
        angle=None
        if closed and min(w,h)>=3:
            tri_area=cv2.minEnclosingTriangle(outer)[0]
            approx=cv2.approxPolyDP(outer,.11*cv2.arcLength(outer,True),True)
            if tri_area and cv2.contourArea(outer)>=.68*tri_area and len(approx)==3:
                kind="triangle"
            else:
                continue
        else:
            rect=cv2.minAreaRect(outer)
            major,minor=sorted(rect[1],reverse=True)
            if major<3 or major<3.4*max(.7,minor):
                continue
            kind="stroke"
            angle=np.deg2rad(rect[2]+(90 if rect[1][0]<rect[1][1] else 0))
        marks.append((float(centers[i,0]+shift_x),float(centers[i,1]+shift_y),kind,size,i,angle))
    return marks,labels


def _inside(x,y,lines):
    edges=[a*y+b for a,b in lines]
    return min(edges)<=x<=max(edges)


def _decoration(gray, banks, start, end):
    (m1,b1,*_), (m2,b2,*_) = banks
    limits=[m*y+b for m,b in ((m1,b1),(m2,b2)) for y in (start,end)]
    width=abs((m1-m2)*(start+end)/2+b1-b2)
    x0=max(0,int(min(limits)-width));x1=min(gray.shape[1],int(max(limits)+width+1))
    y0=max(0,int(start));y1=min(gray.shape[0],int(end+1))
    if y1-y0<6 or x1-x0<8:
        return None
    window=gray[y0:y1,x0:x1]
    marks,_=_marks(window,x0,y0)
    core_marks,_=_marks(window,x0,y0,isolate_core=True)
    # Один знак, замеченный на двух уровнях контраста, учитывается один раз.
    triangles=[(r[0],r[1]) for r in marks if r[2]=="triangle"]
    for mark in core_marks:
        x,y,kind=mark[:3]
        if kind=="triangle" and all((x-cx)**2+(y-cy)**2>=4 for cx,cy in triangles):
            marks.append(mark)
            triangles.append((x,y))
    stroke_length=(banks[0][4]+banks[1][4])/2
    groups={"triangle":[],"stroke":[]}
    outside={"triangle":0,"stroke":0}
    for x,y,kind,size,_,angle in marks:
        if size>max(5,stroke_length*1.1):
            continue
        left,right=sorted((m1*y+b1,m2*y+b2))
        margin=min(3,width*.1)
        if left+margin<x<right-margin:
            groups[kind].append((y,size,angle))
        elif left-width<x<left-margin or right+margin<x<right+width:
            outside[kind]+=1
    for kind,name,min_count in (("triangle",BRECCIA,3),("stroke",CATACLASIS,5)):
        group=groups[kind]
        if len(group)>=min_count and len(group)>.65*outside[kind] and np.ptp([row[0] for row in group])>=.2*(end-start):
            # Параллельные дефисы принадлежат обычному литологическому узору.
            if kind=="stroke" and abs(np.mean(np.exp(2j*np.array([r[2] for r in group]))))>.7:
                continue
            return name,kind,round(float(np.median([row[1] for row in group])),1),len(group)
    return None


def detect_tectonics(image, well, legend):
    """Пересечения ствола с полосами по паре штриховых бортов и внутренним знакам."""
    if legend not in BELT_LEGENDS:
        return []
    (mx,my),(bx,by)=well["mouth_px"],well["bottom_px"]
    if by<=my:
        return []
    pad=round(np.clip(.07*image.shape[1],65,370))
    x0=max(0,int(min(mx,bx))-pad);x1=min(image.shape[1],int(max(mx,bx))+pad+1)
    y0=max(0,int(my)-pad//2);y1=min(image.shape[0],int(by)+pad//2+1)
    if x1-x0<20 or y1-y0<20:
        return []
    patch=image[y0:y1,x0:x1]
    gray=patch.max(axis=2) if patch.ndim==3 else patch
    banks=_banks(_dashes(gray))
    wm=(bx-mx)/(by-my)
    wb=mx-x0-wm*(my-y0)
    candidates=[]
    for i,first in enumerate(banks):
        m1,b1,a,b,height1,n1=first
        for second in banks[i+1:]:
            m2,b2,c,d,height2,n2=second
            start,end=max(a,c),min(b,d)
            if end<=start or abs(m1-m2)>.12 or min(height1,height2)<.55*max(height1,height2):
                continue
            width=abs((m1-m2)*(start+end)/2+b1-b2)
            if not .65*min(height1,height2)<=width<=12*max(height1,height2) or end-start<2.7*min(height1,height2):
                continue
            # Не объединять дальние борта двух соседних субпараллельных зон.
            middle=(start+end)/2
            edges=sorted((m1*middle+b1,m2*middle+b2))
            if any(u<middle<v and abs(m-m1)<.12 and edges[0]+2<m*middle+q<edges[1]-2
                   for m,q,u,v,_,_ in banks):
                continue
            # Разрезаем диапазон только в точках пересечения оси со штриховыми бортами.
            low=max(my-y0,start); high=min(by-y0,end)
            if low>=high:
                continue
            crossings=[(wb-bi)/(mi-wm) for mi,bi in ((m1,b1),(m2,b2)) if abs(mi-wm)>1e-8]
            bounds=sorted([low,high,*[y for y in crossings if low<y<high]])
            for top,bottom in zip(bounds,bounds[1:]):
                mid=(top+bottom)/2
                if bottom-top<2 or not _inside(wm*mid+wb,mid,((m1,b1),(m2,b2))):
                    continue
                # Состав полосы оцениваем и рядом с осью при коротком пересечении.
                vicinity=max(width*1.5,4*height1)
                observed=_decoration(gray,(first,second),max(start,top-vicinity),min(end,bottom+vicinity))
                if not observed:
                    continue
                name,kind,scale,count=observed
                lines=[[round(m*start+b+x0,1),round(start+y0,1),round(m*end+b+x0,1),round(end+y0,1)]
                       for m,b in ((m1,b1),(m2,b2))]
                candidates.append(dict(kind="tectonic",name=name,top_y_px=round(top+y0,1),bottom_y_px=round(bottom+y0,1),
                                       source=f"Приложение {legend[8:]} · два прерывистых борта и повторяющиеся знаки ({count})",
                                       review=True,borders_px=lines,symbol=kind,symbol_size_px=scale,marks=count))
    result=[]
    for item in sorted(candidates,key=lambda row:-row["marks"]):
        if not any(r["name"]==item["name"] and min(item["bottom_y_px"],r["bottom_y_px"])-max(item["top_y_px"],r["top_y_px"])>.6*(item["bottom_y_px"]-item["top_y_px"]) for r in result):
            result.append(item)
    return sorted(result,key=lambda row:row["top_y_px"])


def _host_region(patch, available):
    """Непрерывная боковая часть того же интервала с повторяющейся штриховкой."""
    from section_legend_evidence import _pattern
    transitions = np.flatnonzero(np.diff(np.r_[False,available,False]))
    candidates = []
    for left,right in transitions.reshape(-1,2):
        flank = patch[:,left:right]
        if min(flank.shape[:2]) < 6:
            continue
        counts, _ = _pattern(flank,require_separation=True)
        if max(counts.values(),default=0)>=2:
            candidates.append((right-left,sum(counts.values()),int(left),int(right)))
    if candidates:
        _, _, left, right = max(candidates)
        return left,right
    return None


def clean_tectonic_patch(patch, box, intervals, *, return_box=False):
    """Выбрать неизменённый образец в том же слое снаружи полосы или очистить внутренние знаки."""
    x0,y0,x1,y1=box
    available=np.ones(patch.shape[1],dtype=bool)
    gray=patch.max(axis=2) if patch.ndim==3 else patch
    belts=[]
    for item in intervals:
        borders=item.get("borders_px")
        if item.get("kind")!="tectonic" or not borders or item.get("symbol") not in ("triangle","stroke"):
            continue
        top=max(line[1] for line in borders)
        bottom=min(line[3] for line in borders)
        if top>=bottom or bottom<y0 or top>=y1:
            continue
        lines=[]
        for a,b,c,d in borders:
            m=(c-a)/(d-b)
            lines.append((m,a-m*b))
        belts.append((item,top,bottom,lines))
        # За концом последних видимых штрихов не берём боковой образец на
        # продолжении полосы. Сам физический интервал остаётся ограниченным штрихами.
        limits = [m*y+b-x0 for m,b in lines for y in (y0,y1-1)]
        left=max(0,int(np.floor(min(limits)))-2)
        right=min(len(available),int(np.ceil(max(limits)))+3)
        if left<right:
            available[left:right]=False
    result, region = patch, list(box)
    if not available.all():
        host = _host_region(patch,available)
        if host is not None:
            left,right=host
            result,region=patch[:,left:right],[x0+left,y0,x0+right,y1]
        else:
            from section_legend_evidence import _pattern
            mask=np.zeros(patch.shape[:2],np.uint8)
            for item,top,bottom,lines in belts:
                for a,b,c,d in item["borders_px"]:
                    line_mask=np.zeros_like(mask)
                    cv2.line(line_mask,(round(a-x0),round(b-y0)),(round(c-x0),round(d-y0)),255,3)
                    mask[(line_mask>0)&(gray<180)]=255
            for core in (False,True):
                marks,labels=_marks(gray,x0,y0,isolate_core=core)
                for item,top,bottom,lines in belts:
                    remove=[idx for x,y,kind,size,idx,_ in marks if kind==item["symbol"] and top<=y<=bottom
                            and .55*item["symbol_size_px"]<=size<=1.65*item["symbol_size_px"] and _inside(x,y,lines)]
                    if remove:
                        mask[np.isin(labels,remove)]=255
            if mask.any():
                mask=cv2.dilate(mask,np.ones((3,3),np.uint8))
                result=cv2.inpaint(patch,mask,2,cv2.INPAINT_TELEA)
            # В полностью закрытом окне один обломок не подтверждает основную породу.
            counts, _ = _pattern(result,require_separation=True)
            if max(counts.values(),default=0)<2:
                result=np.full_like(result,255)
    return (result,region) if return_box else result

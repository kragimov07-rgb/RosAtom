"""Compare a pair of project JSONs and render evidence for newly recovered wells."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from axcore.wells import detect_trunks
from section_cv import inclined_candidates, label_candidates, overlaps
from section_source import read_sheet, source_path


def near_axis(line, mouth, foot):
    x, y = mouth
    u, v = foot
    a, b, c, d = line
    mid = (b+d)/2
    axis_x = x + (u-x)*(mid-y)/(v-y)
    return d > y and b < v and abs((a+c)/2-axis_x)<14


def draw_box(image, box, color):
    x,y,w,h = box
    cv2.rectangle(image, (x-2,y-2), (x+w+2,y+h+2), color, 2)


def write_png(path, image):
    success, data = cv2.imencode('.png',image)
    if not success:
        raise ValueError(f'Не удалось сохранить {path.name}.')
    path.write_bytes(data.tobytes())


def axis_pixels(crop, mouth, foot):
    x,y=mouth;u,v=foot
    rows=np.arange(y,v+1)
    centers=np.rint(x+(u-x)*(rows-y)/(v-y)).astype(int)
    cols=np.clip(centers[:,None]+np.arange(-3,4),0,crop.shape[1]-1)
    pixels=crop[rows[:,None],cols]
    neutral=((pixels.max(axis=2)<200)&(np.ptp(pixels,axis=2)<45)).any(axis=1)
    missing=np.flatnonzero(~neutral)
    gaps=np.split(missing,np.flatnonzero(np.diff(missing)>1)+1)
    return {'radius_px':3,'neutral_ink_rows':int(neutral.sum()),'total_rows':len(rows),
            'longest_gap_neutral_px':max(map(len,gaps),default=0),
            'rows_with_colored_ink':int((np.ptp(pixels,axis=2)>45).any(axis=1).sum())}


def compare(before_path, after_path, output):
    before=json.loads(before_path.read_text(encoding='utf-8-sig'))
    after=json.loads(after_path.read_text(encoding='utf-8-sig'))
    source=source_path(after_path,after).resolve()
    assert source_path(before_path,before).resolve()==source
    assert len(before['profiles'])==len(after['profiles'])
    for key in ('pdf_page','pdf_max_dim','image_size_px'):
        assert before.get(key)==after.get(key)
    image=read_sheet(source,after.get('pdf_page'),after.get('pdf_max_dim',4500))
    with source.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    page=after.get('pdf_page')
    result=dict(source=source.name,sha256=digest,page=page,raster=after['image_size_px'],wells=[])
    for old_profile, profile in zip(before['profiles'],after['profiles']):
        assert old_profile['bounds_px']==profile['bounds_px']
        l,t,r,b=profile['bounds_px'] or (0,0,image.shape[1],image.shape[0])
        crop=image[t:b,l:r]
        before_ids={well['number'] for well in old_profile['wells']}
        new=[well for well in profile['wells'] if well['number'] not in before_ids]
        if not new:
            continue
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        ink=cv2.inRange(gray,0,170)
        joined=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((3,8),np.uint8))
        contours,_=cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        words=list(map(cv2.boundingRect,contours))
        trunks=detect_trunks(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)),min_length_frac=.10)
        strict=[(h.x,h.top,h.x_at(h.bottom),h.bottom) for h in trunks]
        segments=inclined_candidates(crop)
        retained=[]
        for line in sorted(strict+segments,key=lambda n:n[3]-n[1],reverse=True):
            if not any(overlaps(line,previous) for previous in retained):
                retained.append(line)
        heads=[(gap,item) for gap in (8,13,22) for item in label_candidates(crop,[],gap)]
        for well in new:
            x,y=well['mouth_px']; u,v=well['bottom_px']
            mouth=x-l,y-t; foot=u-l,v-t
            geometry=[line for line in segments if near_axis(line,mouth,foot)]
            old_axes=sum(near_axis(line,mouth,foot) for line in strict)
            hits=[(gap,z) for gap,z in heads if abs(z[0]-mouth[0])<max(20,z[2]*.4)
                  and 0 < mouth[1]-z[1] < max(100,z[3]*3)]
            if not hits:
                raise ValueError(f'Нет пары строк у скважины {well["number"]}.')
            gap,head=min(hits,key=lambda entry:(entry[0],abs(entry[1][0]-mouth[0])))
            upper,lower=head[-2:]
            tx=max(0,upper[0]-110);ty=max(0,upper[1]-45)
            label_strip=crop[ty:min(crop.shape[0],mouth[1]+185),tx:min(crop.shape[1],upper[0]+upper[2]+110)]
            resolutions={}
            for factor in (.75,1.,1.25):
                scaled=cv2.resize(label_strip,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA if factor<=1 else cv2.INTER_CUBIC)
                cx=(lower[0]+lower[2]/2-tx)*factor;cy=(lower[1]+lower[3]/2-ty)*factor
                accepted=[g for g in (8,13,22) if any(abs(z[0]-cx)<9*factor and abs(z[1]-cy)<6*factor
                          for z in label_candidates(scaled,[],g))]
                resolutions[str(factor)]=accepted
            a,bottom,w,h=lower
            fragments=sorted([box for box in words if abs(box[1]-bottom)<4 and a-3<=box[0]<a+w and box[3]>=.6*h])
            left=max(0,min(mouth[0],foot[0],a)-110); right=min(crop.shape[1],max(mouth[0],foot[0],a+w)+110)
            top=max(0,upper[1]-25); bottom_y=min(crop.shape[0],foot[1]+80)
            safe_number=re.sub(r'[^\w-]','_',well['number'])
            prefix=f'p{page}_{safe_number}'
            window=np.s_[top:bottom_y,left:right]
            original=crop[window].copy()
            previous=original.copy(); updated=original.copy()
            def relative(box):
                return (box[0]-left,box[1]-top,*box[2:])
            for f in fragments:
                draw_box(previous,relative(f),(0,100,235))
            for a1,b1,c1,d1 in geometry:
                cv2.line(previous,(a1-left,b1-top),(c1-left,d1-top),(0,125,235),1)
            for box in (upper,lower):
                draw_box(updated,relative(box),(20,150,15))
            cv2.line(updated,(mouth[0]-left,mouth[1]-top),(foot[0]-left,foot[1]-top),(200,100,10),2)
            write_png(output/(prefix+'_source.png'),original)
            write_png(output/(prefix+'_before.png'),previous)
            write_png(output/(prefix+'_after.png'),updated)
            result['wells'].append(dict(number=well['number'],profile_bounds=profile['bounds_px'],
               crop_origin=[left+l,top+t],mouth=well['mouth_px'],bottom=well['bottom_px'],
               angle_from_vertical_deg=round(math.degrees(math.atan2(u-x,v-y)),3),strict_axes=int(old_axes),
               raw_hough_segments=len(geometry),retained_geometry_segments=sum(bool(near_axis(n,mouth,foot)) for n in retained),
               original_header_pairs=sum(g==8 for g,z in hits),matched_glyph_gaps_at_resampling=resolutions,
               original_elevation_fragment_widths_px=[f[2] for f in fragments],
               axis_pixel_support=axis_pixels(crop,mouth,foot),
               recovered_gap_px=gap,header_boxes=[[z[0]+l,z[1]+t,*z[2:]] for z in (upper,lower)],
               ocr_evidence=well.get('ocr_evidence',{}),ocr=well['ocr_text'],
               images={'source':prefix+'_source.png','before':prefix+'_before.png','after':prefix+'_after.png'}))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before',type=Path);parser.add_argument('after',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(2)
    data=compare(args.before,args.after,args.output)
    path=args.output/f'stems_p{data["page"]}.json'
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'{path}: {len(data["wells"])}')

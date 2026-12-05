"""Воспроизводимое демо проверки разреза 17905, стр. 11, через работающий Tkinter."""

import argparse
import csv
import hashlib
import json
import sys
import time
import tkinter as tk
from contextlib import ExitStack
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace
from unittest.mock import patch

import cv2
from onnxruntime import SessionOptions
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from PIL import Image, ImageGrab, ImageStat
from rapidocr_onnxruntime import utils

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import section_app as ui
from check_new_wells import AREA, check
from section_source import source_path


def thread_options():
    options=SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    for pool in ('intra_op','inter_op'):
        options.add_session_config_entry('session.'+pool+'.allow_spinning','0')
    return options


def button(root, text):
    for child in root.winfo_children():
        if isinstance(child,ttk.Button) and child.cget('text')==text:
            return child
        nested=button(child,text)
        if nested is not None:
            return nested


def click_image(app, x, y):
    canvas=app.canvas
    w,h=canvas.winfo_width(),canvas.winfo_height()
    for _ in range(24):
        if app.zoom>=1.10:
            break
        canvas.event_generate('<MouseWheel>',x=w//2,y=h//2,delta=120)
    if app.zoom<1.10:
        raise RuntimeError('Колесо мыши не увеличило масштаб окна Tk.')
    for _ in range(80):
        sx,sy=round(x*app.zoom+app.origin[0]),round(y*app.zoom+app.origin[1])
        if 2<=sx<w-2 and 2<=sy<h-2:
            canvas.event_generate('<Button-1>',x=sx,y=sy)
            return
        dx=min(w//3,max(-w//3,w//2-sx));dy=min(h//3,max(-h//3,h//2-sy))
        canvas.event_generate('<Button-3>',x=w//2,y=h//2)
        canvas.event_generate('<B3-Motion>',x=w//2+dx,y=h//2+dy)
    raise RuntimeError('Не удалось подвести точку чертежа к видимой части холста.')


def save_via(app, out, caption):
    with patch.object(ui.filedialog,'asksaveasfilename',return_value=str(out)):
        button(app.root,caption).invoke()
    assert out.is_file()


def open_via(app, path, caption):
    with patch.object(ui.filedialog,'askopenfilename',return_value=str(path)):
        button(app.root,caption).invoke()
    app.root.update()


def cells(path):
    book=load_workbook(path,read_only=True,data_only=True)
    result={}
    try:
        for sheet in book:
            for rn,row in enumerate(sheet.values,1):
                for cn,value in enumerate(row,1):
                    if value is not None:
                        result[(sheet.title,f'{get_column_letter(cn)}{rn}')]=value
    finally:
        book.close()
    return result


def choose_contact(profile, metrics):
    # Эталон используется только после завершения автоматического прогона и выгрузки.
    with (ROOT/'validation/new_geology_well_contacts.csv').open(encoding='utf-8',newline='') as stream:
        refs=list(csv.DictReader(stream))
    options=[]
    for ref,detail in zip(refs,metrics['contacts']):
        number=ref['number'];floor=int(ref['floor_y_px']);rock=ref['lithology']
        well=next(w for w in profile['wells'] if w['number']==number)
        index=min(range(len(well['contacts'])),key=lambda i:abs(well['contacts'][i]['y']-floor))
        old=well['contacts'][index]
        if abs(old['y']-floor)>4 or old['lithology']==rock:
            continue
        assigned=detail['automatic']['closest']
        measurable=detail['automatic']['matched_floor'] and assigned['layer']==index+1
        options.append((not measurable,abs(old['y']-floor),number,index,ref))
    if not options:
        raise ValueError('У размеченных подошв не воспроизвелась ошибка определения породы.')
    return min(options)[2:]


def render_replay(app, output, report):
    """Render the window itself from the original sheet and both saved review states."""
    def frame():
        app.root.update()
        screenshot=ImageGrab.grab(window=app.root.winfo_id()).convert('RGB')
        if min(screenshot.size)<350 or max(ImageStat.Stat(screenshot).stddev)<12:
            raise RuntimeError('Снимок окна Tk пуст.')
        return screenshot.convert('P',palette=Image.Palette.ADAPTIVE,colors=192)

    with patch.object(ui.simpledialog,'askinteger',return_value=11):
        open_via(app,ROOT/'17905.pdf','Открыть лист')
    frames=[frame()]
    for name in ('automatic','reviewed'):
        open_via(app,output/(name+'.json'),'Открыть JSON')
        well=next(i for i,w in enumerate(app.project['profiles'][0]['wells']) if w['number']==report['correction']['well'])
        app.tree.selection_set(f'0/{well}');app.select();app.focus_well();app.root.update()
        idx=report['correction']['layer']-1
        app.entries.selection_set(idx);app.entries.see(idx);app.entries.event_generate('<<ListboxSelect>>')
        frames.append(frame())
    frames[0].save(output/'review.gif',save_all=True,append_images=frames[1:],duration=[1600,2600,3200],loop=0,disposal=2)


def run(output):
    source=ROOT/'17905.pdf'
    output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    root=tk.Tk()
    root.attributes('-alpha',0.)
    try:
        app=ui.Workbench(root)
        root.update()
        with patch.object(ui.simpledialog,'askinteger',return_value=11):
            open_via(app,source,'Открыть лист')
        assert app.project['profiles']==[] and app.project['pdf_page']==11
        assert app.project['image_size_px']==[3909,2833] and app.selected_legend()=='appendix30'

        button(root,'Область профиля').invoke()
        click_image(app,AREA[0],AREA[1]);click_image(app,AREA[2]-1,AREA[3]-1)
        assert app.bounds==AREA
        button(root,'Весь лист').invoke()
        started=time.perf_counter()
        with patch.object(utils,'SessionOptions',thread_options):
            button(root,'Распознать').invoke()
            assert app.busy
            while app.busy:
                root.update()
                if time.perf_counter()-started>600:
                    raise TimeoutError('Проверка GUI ожидает окончания распознавания дольше 10 минут.')
                time.sleep(.025)
        elapsed=time.perf_counter()-started
        assert app.profile and {w['number'] for w in app.profile['wells']}=={'7941','7942'},app.status.get()
        auto_json=output/'automatic.json';auto_xlsx=output/'automatic.xlsx'
        save_via(app,auto_json,'Сохранить JSON');save_via(app,auto_xlsx,'Выгрузить Excel')
        before=check(app.project,auto_xlsx)

        number,index,ref=choose_contact(app.profile,before)
        well_index=next(i for i,w in enumerate(app.profile['wells']) if w['number']==number)
        iid=f'0/{well_index}'
        app.tree.see(iid);app.tree.selection_set(iid);root.update()
        ax,ay,aw,ah=app.tree.bbox(iid)
        app.focus_well(SimpleNamespace(y=ay+ah//2));root.update()
        app.entries.selection_set(index);app.entries.see(index)
        app.entries.event_generate('<<ListboxSelect>>');root.update()
        selected=[node for node in app.canvas.find_all() if app.canvas.type(node)=='oval'
                  and app.canvas.itemcget(node,'fill')=='#d53030']
        assert app.well['number']==number and len(selected)==1
        old=dict(app.well['contacts'][index]);sx,sy,ex,ey=app.canvas.coords(selected[0]);ox,oy=app.origin
        visible_pixel=[round(((sx+ex)/2-ox)/app.zoom,2),round(((sy+ey)/2-oy)/app.zoom,2)]
        assert abs(visible_pixel[1]-old['y'])<.01 and 0<(sy+ey)/2<app.canvas.winfo_height()
        x=int(ref['mouth_x_px'])
        y=int(ref['floor_y_px']);extent=(max(0,x-285),max(0,y-185),min(app.image.shape[1],x+285),y+105)
        a,b,c,d=extent
        patch_image=app.image[b:d,a:c].copy()
        cv2.drawMarker(patch_image,(x-a,y-b),(0,100,235),cv2.MARKER_CROSS,18,1)
        cv2.imencode('.png',patch_image)[1].tofile(output/'source_contact.png')
        # Геолог меняет только название, оставляя положение автоматической подошвы.
        started_edit=time.perf_counter()
        with ExitStack() as dialogs:
            dialogs.enter_context(patch.object(ui.simpledialog,'askstring',return_value=ref['lithology']))
            dialogs.enter_context(patch.object(ui.simpledialog,'askfloat',return_value=old['y']))
            app.edit_entry()
        edit_elapsed=time.perf_counter()-started_edit
        assert app.dirty and app.well['contacts'][index]['lithology']==ref['lithology']
        reviewed_json=output/'reviewed.json';reviewed_xlsx=output/'reviewed.xlsx'
        save_via(app,reviewed_json,'Сохранить JSON')
        open_via(app,reviewed_json,'Открыть JSON')
        assert source_path(reviewed_json,app.project).resolve()==source and not app.dirty
        assert app.project['profiles'][0]['wells'][well_index]['contacts'][index]['lithology']==ref['lithology']
        save_via(app,reviewed_xlsx,'Выгрузить Excel')
        reviewed=check(app.project,reviewed_xlsx)
        av,rv=cells(auto_xlsx),cells(reviewed_xlsx)
        changes=[{'sheet':k[0],'address':k[1],'before':av.get(k),'after':rv.get(k)}
                 for k in sorted(av.keys()|rv.keys()) if av.get(k)!=rv.get(k)]
        assert any(c['after']==ref['lithology'] for c in changes)
        assert all(c['after'] in (ref['lithology'],'Проверено пользователем') for c in changes),changes
        with source.open('rb') as stream:
            checksum=hashlib.file_digest(stream,'sha256').hexdigest()
        report={'source':source.name,'sha256':checksum,'page':11,'raster_px':[3909,2833],'legend':app.project['legend'],
                'profile_bounds_px':AREA,'tk_patchlevel':root.tk.call('info','patchlevel'),'engine':'RapidOCR, локальный ONNX, 2 потока',
                'recognition_seconds':round(elapsed,3),'automated_tk_interaction':True,'manual_decisions':1,
                'automated_edit_handler_seconds':round(edit_elapsed,4),'human_review_time_measured':False,
                'interaction':['Открыть лист','Область профиля: два клика','Распознать','Сохранить JSON','Выгрузить Excel',
                               'Выбрать скважину и приблизить на чертеже','Выбрать слой: проверить выделенную точку',
                               'Исправить название породы','Сохранить JSON','Открыть JSON','Выгрузить Excel'],
                'correction':{'well':number,'layer':index+1,'old':old,'revised':app.project['profiles'][0]['wells'][well_index]['contacts'][index],
                              'source_floor_px':[x,y],'selected_gui_point_px':visible_pixel,'source_crop_bounds_px':extent,
                              'source_key':'Обозначения пород из приложения 30 в этом же PDF; контрольные точки validation/new_geology_well_contacts.csv.'},
                'tolerance_m':before['tolerance_m'],'reference_contacts':before['reference_contacts'],
                'before_review':before['automatic'],'after_review':reviewed['automatic'],'cell_changes':changes,
                'with_manual_vertical_reference':{'before_review':before['manual_vertical_reference'],
                                                  'after_review':reviewed['manual_vertical_reference']},
                'artifacts':[p.name for p in (auto_json,auto_xlsx,reviewed_json,reviewed_xlsx,output/'source_contact.png',output/'review.gif')],
                'replay_note':'Три кадра собственного окна Tk из исходного PDF, сохранённой автоматической разметки и повторно открытого исправленного JSON.'}
        render_replay(app,output,report)
        (output/'review_flow.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({k:report[k] for k in ['recognition_seconds','before_review','after_review','cell_changes']},ensure_ascii=False),flush=True)
    finally:
        root.destroy()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,nargs='?',default=ROOT/'work/gui_demo')
    run(parser.parse_args().output.resolve())

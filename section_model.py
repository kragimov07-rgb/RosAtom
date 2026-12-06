"""Интерактивная ортографическая модель стволов, уровней воды и подошв."""

import math
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import simpledialog, ttk

from section_calibration import absolute_elevation_at
from section_export import measure_well


INK = "#203d45"
PAPER = "#f4f6f2"
TEAL = "#096c76"
WATER = "#1675b2"
CONTACT = "#913e70"
PALETTE = ("#d5a35b", "#9eb5a6", "#bb8b80", "#7d9ca9", "#c5b573", "#9689a4",
           "#90a979", "#bc8f55", "#86afb3", "#bb9aa4", "#878e74", "#ac9b77")

ORE = {">=0.01": "#c0392b", "<0.01": "#2e8b57", None: "#d9900f"}


@dataclass
class Column:
    source: dict
    number: str
    along: float
    plan: tuple | None
    head: float | None
    water: float | None
    bottom: float | None
    layers: list
    ore: list = field(default_factory=list)   # [(z_top, z_bottom, category, conflict)]

    def boundary(self, rock, occurrence):
        hits = [z for z,name in self.layers if name == rock]
        return hits[occurrence-1] if 1 <= occurrence <= len(hits) else None


def collect_columns(profile, scale):
    columns = []
    profile_scale = profile.get("vertical_m_per_px")
    for well in profile["wells"]:
        num, head, water, _, _, _, layers = measure_well(well, profile_scale)
        bottom = absolute_elevation_at(well, well["bottom_px"][1], profile_scale)
        plan = well.get("plan_px")
        xy = (plan[0]*scale,-plan[1]*scale) if plan is not None else None
        ore = []
        for oi in well.get("ore_intervals") or []:
            top_d, bot_d = oi.get("top_depth_m"), oi.get("bottom_depth_m")
            cat = oi.get("category") or oi.get("contour_category")
            conflict = bool(oi.get("review_issue"))
            if head is not None and top_d is not None and bot_d is not None and bot_d > top_d:
                ore.append((head-top_d, head-bot_d, cat, conflict))
        columns.append(Column(well,num,well["mouth_px"][0]*scale,xy,head,water,bottom,
                              [(z,name) for z,name,_,_ in layers if z is not None], ore))
    return sorted(columns,key=lambda c:c.along)


def coordinates(columns, use_plan):
    if not use_plan:
        return [(c.along-columns[0].along,0.) for c in columns]
    origin = next((c.plan for c in columns if c.plan is not None), None)
    if origin is None:
        return [None]*len(columns)
    return [(c.plan[0]-origin[0],c.plan[1]-origin[1]) if c.plan is not None else None for c in columns]


def connections(points):
    return [(a,b) for a,b in zip(points,points[1:]) if a is not None and b is not None]


def step_size(span, divisions):
    target = max(.001, span/divisions)
    base = 10**math.floor(math.log10(target))
    return next(factor*base for factor in (1,2,5,10) if factor*base >= target)


def ticks(low, high, step):
    return [i*step for i in range(math.ceil(low/step), math.floor(high/step)+1)]


def display(value):
    return "—" if value is None else f"{value:.2f}".rstrip("0").rstrip(".").replace(".",",") + " м"


def show_model(root, profile, on_select=None, selected_well=None):
    if not profile["wells"]:
        raise ValueError("Добавьте скважины в профиль.")
    scale = profile.get("horizontal_m_per_px")
    if not scale:
        scale = simpledialog.askfloat("Масштаб плана", "Горизонтальный масштаб листа, м/px",
                                      minvalue=.000001, parent=root)
    if scale is None:
        return
    columns = collect_columns(profile,scale)
    if not any(c.head is not None for c in columns):
        raise ValueError("Укажите отметку устья хотя бы одной скважины.")
    rocks = sorted({name for c in columns for _,name in c.layers if name})
    colors = {name:PALETTE[i%len(PALETTE)] for i,name in enumerate(rocks)}
    plan_count = sum(c.plan is not None and c.head is not None for c in columns)
    win = tk.Toplevel(root)
    win.title("Пространственная модель · "+profile["name"])
    width = min(1150,win.winfo_screenwidth()-40)
    height = min(740,win.winfo_screenheight()-90)
    win.geometry(f"{width}x{height}")
    win.minsize(min(760,width),min(465,height))
    win.configure(bg=PAPER)
    title = tk.Frame(win,bg=INK,padx=16,pady=10)
    title.pack(fill="x")
    tk.Label(title,text=profile["name"],font=("Segoe UI",15,"bold"),fg="white",bg=INK).pack(side="left")
    note = tk.StringVar(master=win)
    tk.Label(title,textvariable=note,fg="#d1e6e2",bg=INK,padx=12).pack(side="left")

    bar = ttk.Frame(win,padding=(11,6))
    bar.pack(fill="x")
    mode = tk.StringVar(win,value="По плану" if plan_count else "Вдоль профиля")
    ttk.Combobox(bar,textvariable=mode,state="readonly",width=14,
                 values=(["По плану","Вдоль профиля"] if plan_count else ["Вдоль профиля"])).pack(side="left")
    ttk.Label(bar,text="Вертикаль").pack(side="left",padx=(12,3))
    vertical = tk.StringVar(win,value="×1")
    ttk.Combobox(bar,textvariable=vertical,values=("×1","×2","×4"),state="readonly",width=3).pack(side="left")
    orbit = [22.,23.]
    camera = tk.StringVar(win)
    ttk.Label(bar,textvariable=camera).pack(side="right",padx=6)

    def set_view(yaw, pitch):
        orbit[:] = [yaw,pitch]
        redraw()

    for name,yaw,pitch in (("Разрез",0,0),("Объём",22,23),("План",0,90)):
        ttk.Button(bar,text=name,width=7,command=lambda a=yaw,b=pitch:set_view(a,b)).pack(side="left",padx=2)

    body = tk.PanedWindow(win,orient="horizontal",sashwidth=5,bg="#d3ddda",borderwidth=0)
    body.pack(fill="both",expand=True)
    view = tk.Canvas(body,bg=PAPER,highlightthickness=0,width=700)
    side = ttk.Frame(body,padding=10)
    body.add(view,stretch="always",minsize=270)
    body.add(side,stretch="never",width=300,minsize=235)
    label = lambda s: ttk.Label(side,text=s,font=("Segoe UI",10,"bold")).pack(anchor="w",pady=(5,3))
    label("Скважина")
    well_box = ttk.Combobox(side,state="readonly",values=[c.number for c in columns])
    well_box.pack(fill="x")
    initial = next((i for i,c in enumerate(columns) if c.number==str(selected_well)),0)
    well_box.current(initial)
    summary = tk.StringVar(win)
    ttk.Label(side,textvariable=summary,justify="left").pack(anchor="w",pady=(6,4))
    label("Подошва для сопоставления")
    # По умолчанию показывается порода, прослеживаемая у наибольшего числа соседних скважин.
    def connected_count(name):
        return len(connections([c.boundary(name,1) if c.head is not None and (not plan_count or c.plan is not None)
                                else None for c in columns]))
    rock = tk.StringVar(win,value=min(rocks,key=lambda n:(-connected_count(n),n)) if rocks else "")
    rock_box = ttk.Combobox(side,state="readonly",textvariable=rock,values=rocks)
    rock_box.pack(fill="x")
    sequence = ttk.Frame(side)
    sequence.pack(fill="x",pady=4)
    ttk.Label(sequence,text="Вхождение сверху").pack(side="left")
    occurrence = ttk.Combobox(sequence,state="readonly",width=4)
    occurrence.pack(side="left",padx=6)
    details = tk.StringVar(win)
    ttk.Label(side,textvariable=details,wraplength=270,justify="left",foreground=CONTACT).pack(anchor="w")
    label("Слои выбранной скважины")
    table_frame = ttk.Frame(side)
    table_frame.pack(fill="both",expand=True)
    table = ttk.Treeview(table_frame,columns=("z",),show="tree headings",height=5,selectmode="browse")
    table.heading("#0",text="Порода")
    table.heading("z",text="Подошва, м")
    table.column("#0",width=157,minwidth=60)
    table.column("z",width=76,minwidth=62,stretch=False,anchor="e")
    scroll = ttk.Scrollbar(table_frame,command=table.yview)
    table.configure(yscrollcommand=scroll.set)
    table.pack(side="left",fill="both",expand=True)
    scroll.pack(side="right",fill="y")
    chips = {}
    for name,color in colors.items():
        icon = tk.PhotoImage(master=win,width=11,height=11)
        icon.put(color,to=(0,0,11,11))
        chips[name] = icon
    footer = tk.Frame(win,bg="#e7eeea",padx=12,pady=6)
    footer.pack(fill="x")
    tk.Label(footer,text="●  Уровень воды",fg=WATER,bg="#e7eeea").pack(side="left")
    tk.Label(footer,text="◆  Выбранная подошва",fg=CONTACT,bg="#e7eeea",padx=12).pack(side="left")
    tk.Label(footer,text="Пунктир соединяет отметки соседних скважин",fg=INK,bg="#e7eeea").pack(side="left")
    ttk.Label(side,text="Перетащите чертёж для поворота. Щёлкните ствол или строку слоя для выбора.",
              wraplength=265,justify="left").pack(anchor="w",pady=(7,0))

    def redraw(*_):
        view.delete("all")
        w,h = view.winfo_width(),view.winfo_height()
        if w<60 or h<60:
            return
        plan = mode.get()=="По плану"
        xy = coordinates(columns,plan)
        visible = [i for i,c in enumerate(columns) if xy[i] is not None and c.head is not None]
        active = max(0,well_box.current())
        chosen = columns[active]
        nth = int(occurrence.get() or "1")
        name = rock.get()
        floor = chosen.boundary(name,nth)
        details.set(f"{name or 'Порода не указана'} · {display(floor)}")
        position = xy[active]
        where = f"X {display(position[0])}    Y {display(position[1])}" if position is not None else "Устье без привязки к плану"
        summary.set(f"Устье   {display(chosen.head)}     Вода   {display(chosen.water)}\nЗабой   {display(chosen.bottom)}\n{where}")
        if plan:
            note.set(f"Положение по плану · показано {len(visible)} из {len(columns)} скв.")
        else:
            note.set("Проекция вдоль профиля · поперечная координата принята равной нулю")
        if not visible:
            return
        exaggeration = int(vertical.get()[1:])
        yaw,pitch = map(math.radians,orbit)
        camera.set(f"Поворот {round(orbit[0])}° · наклон {round(orbit[1])}°")
        zs = [z for i in visible for z in [columns[i].head,columns[i].bottom,columns[i].water,
                                            *(v for v,_ in columns[i].layers)] if z is not None]
        z_step = step_size(max(1,max(zs)-min(zs)),4)
        z0,z1 = math.floor(min(zs)/z_step)*z_step, math.ceil(max(zs)/z_step)*z_step
        xs,ys = zip(*(xy[i] for i in visible))
        span = max(5,max(xs)-min(xs),max(ys)-min(ys))
        step = step_size(span,5)
        x0,x1 = min(xs)-step*.3,max(xs)+step*.3
        y0,y1 = min(ys)-step*.3,max(ys)+step*.3

        def project(x,y,z):
            return (x*math.cos(yaw)-y*math.sin(yaw),
                    (x*math.sin(yaw)+y*math.cos(yaw))*math.sin(pitch)-
                    (z-z0)*math.cos(pitch)*exaggeration)

        corners = [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
        extents = [project(x,y,z) for x,y in corners for z in (z0,z1)]
        us,vs = zip(*extents)
        factor = min(max(1,w-128)/max(1,max(us)-min(us)), max(1,h-110)/max(1,max(vs)-min(vs)))
        uc,vc=(max(us)+min(us))/2,(max(vs)+min(vs))/2

        def px(x,y,z):
            u,v=project(x,y,z)
            return w/2+(u-uc)*factor,h/2+(v-vc)*factor

        def flat(points):
            return [n for point in points for n in point]

        view.create_polygon(*flat([px(x,y,z0) for x,y in corners]),fill="#e1e9e3",outline="#b2c2b9")
        for x in ticks(x0,x1,step):
            view.create_line(*px(x,y0,z0),*px(x,y1,z0),fill="#bdcbc4")
        for y in ticks(y0,y1,step):
            view.create_line(*px(x0,y,z0),*px(x1,y,z0),fill="#bdcbc4")
        if orbit[1]<78:
            ax,ay = min(corners,key=lambda p:project(*p,z0)[0])
            view.create_line(*px(ax,ay,z0),*px(ax,ay,z1),fill="#869992")
            for z in ticks(z0,z1,z_step):
                u,v=px(ax,ay,z)
                view.create_line(u-4,v,u+2,v,fill="#869992")
                view.create_text(u-7,v,text=f"{z:g}",anchor="e",fill="#51685f")
            u,v=px(ax,ay,z1)
            view.create_text(u-4,v-14,text="Отм., м",anchor="e",fill="#51685f")
        # Масштабная черта дана по горизонтальному направлению, параллельному плоскости экрана.
        bar_step = step_size(65/factor,1)
        length = bar_step*factor
        view.create_line(16,h-19,16+length,h-19,width=2,fill=INK)
        for x in (16,16+length):
            view.create_line(x,h-22,x,h-16,fill=INK)
        view.create_text(16,h-24,text=f"{bar_step:g} м",anchor="sw",fill=INK)

        for field,color in (("water",WATER),("boundary",CONTACT)):
            levels = [c.water if field=="water" else c.boundary(name,nth) for c in columns]
            points = [px(*xy[i],z) if i in visible and z is not None else None for i,z in enumerate(levels)]
            for a,b in connections(points):
                view.create_line(*a,*b,fill=color,width=2,dash=(5,4))
        for i in sorted(visible,key=lambda i:xy[i][0]*math.sin(yaw)+xy[i][1]*math.cos(yaw)):
            c,tag = columns[i],f"well{i}"
            head = px(*xy[i],c.head)
            selected = i==active
            levels = [c.head, *(z for z,_ in c.layers)]
            if c.bottom is not None:
                levels.append(c.bottom)
            tip = px(*xy[i],min(levels))
            view.create_line(*head,*tip,fill=TEAL if selected else "#596c6a",width=13 if selected else 9,tags=tag)
            previous = c.head
            for z,material in c.layers:
                start,end = px(*xy[i],previous),px(*xy[i],z)
                view.create_line(*start,*end,fill=colors.get(material,"#bcc7c4"),width=9 if selected else 7,tags=tag)
                view.create_line(end[0]-5,end[1],end[0]+5,end[1],fill="#536666",tags=tag)
                previous = z
            u,v = head
            view.create_oval(u-5,v-5,u+5,v+5,fill=PAPER,outline=TEAL if selected else INK,width=2,tags=tag)
            view.create_text(u,v-11,text=c.number,anchor="s",fill=TEAL if selected else INK,
                             font=("Segoe UI",10,"bold"),tags=tag)
            if c.water is not None and orbit[1]<88:
                u,v=px(*xy[i],c.water)
                view.create_oval(u-4,v-4,u+4,v+4,fill=WATER,outline="white",tags=tag)
            z = c.boundary(name,nth)
            if z is not None and orbit[1]<88:
                u,v=px(*xy[i],z)
                view.create_polygon(u,v-6,u+6,v,u,v+6,u-6,v,fill=CONTACT,outline="white",tags=tag)

    def refresh_occurrence(number=1):
        count = max(1,max(sum(name==rock.get() for _,name in c.layers) for c in columns))
        occurrence.configure(values=list(range(1,count+1)))
        occurrence.set(str(min(number,count)))

    def select_well(index, notify=True):
        well_box.current(index)
        c=columns[index]
        table.delete(*table.get_children())
        for j,(z,name) in enumerate(c.layers):
            table.insert("","end",iid=str(j),text=name or "Состав не указан",image=chips.get(name,""),values=(f"{z:.2f}",))
        if notify and on_select:
            on_select(c.source)
        redraw()

    def select_layer(event):
        row=table.selection()
        if row:
            c=columns[well_box.current()]
            j=int(row[0])
            name=c.layers[j][1]
            if name:
                rock.set(name)
                refresh_occurrence(sum(material==name for _,material in c.layers[:j+1]))
                redraw()

    def choose_rock(event):
        refresh_occurrence()
        redraw()

    drag={}
    def press(event):
        tags=view.gettags("current")
        drag.update(x=event.x,y=event.y,initial=list(orbit),hit=next((t for t in tags if t.startswith("well")),None))

    def motion(event):
        if drag and abs(event.x-drag["x"])+abs(event.y-drag["y"])>4:
            orbit[0]=(drag["initial"][0]+(event.x-drag["x"])*.5+180)%360-180
            orbit[1]=max(0,min(90,drag["initial"][1]-(event.y-drag["y"])*.35))
            redraw()

    def release(event):
        if drag and abs(event.x-drag["x"])+abs(event.y-drag["y"])<=4 and drag["hit"]:
            select_well(int(drag["hit"][4:]))
        drag.clear()

    refresh_occurrence()
    select_well(initial,False)
    table.bind("<<TreeviewSelect>>",select_layer)
    well_box.bind("<<ComboboxSelected>>",lambda _:select_well(well_box.current()))
    rock_box.bind("<<ComboboxSelected>>",choose_rock)
    occurrence.bind("<<ComboboxSelected>>",redraw)
    mode.trace_add("write",redraw)
    vertical.trace_add("write",redraw)
    view.bind("<ButtonPress-1>",press)
    view.bind("<B1-Motion>",motion)
    view.bind("<ButtonRelease-1>",release)
    view.bind("<Configure>",redraw)
    return win

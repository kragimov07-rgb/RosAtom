"""Перенос названий из размеченных скважин одного учебного разреза."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from section_calibration import vertical_scale
from section_geology import interval_features, sample_features


MODEL_PATH = Path(__file__).resolve().parents[1] / "work/synthetic_rocks/sample_refit.npz"
# Веса для текстуры, каротажа, положения подошвы и близости скважин вдоль профиля.
# Режим выбирается во внутренней проверке с исключением целых скважин.
BLOCK_WEIGHTS = (
    (1., 1., 1., .15),
    (1., .35, .35, .1),
    (.35, 1., .35, .1),
    (.25, .25, 2., .45),
    (1., 1., .1, 0.),
)
CONFIGS = tuple((w,k,s) for w in range(len(BLOCK_WEIGHTS)) for k in (3,7) for s in (0.,.65))


def interval_vectors(image, well, floors, profile_scale=None):
    mouth_x, mouth_y = well["mouth_px"]
    _, bottom = well["bottom_px"]
    scale = vertical_scale(well,profile_scale) or 50/394*4859/image.shape[1]
    start = mouth_y
    result = []
    for i,end in enumerate(floors):
        middle = interval_features(image,well,start,end,scale)
        above,below = np.split(sample_features(image,well,start,end,profile_scale),2)
        texture = np.concatenate([v[:-19] for v in (middle,above,below)])
        logs = np.concatenate([v[-19:-3] for v in (middle,above,below)])
        # Отметка подошвы и глубина по разным стволам несут разную информацию.
        height = (well.get("elevation_m") or 0.)-(end-mouth_y)*scale
        location = [height,(end-mouth_y)*scale,(end-mouth_y)/(bottom-mouth_y),
                    np.log1p((end-start)*scale),np.log1p(i+1)]
        result.append(np.r_[texture,logs,location,mouth_x/image.shape[1]])
        start = end
    return np.asarray(result)


def component_distances(queries, samples, labels):
    # Масштаб признака и его вес оцениваются исключительно по обучающим скважинам.
    avg = samples.mean(axis=0)
    dev = np.maximum(samples.std(axis=0),.001)
    train = np.clip((samples-avg)/dev,-5,5)
    query = np.clip((queries-avg)/dev,-5,5)
    strength = np.zeros(samples.shape[1])
    for name in np.unique(labels):
        subset = train[labels==name]
        strength += len(subset)*subset.mean(axis=0)**2
    weights = .2 + strength/len(train)
    delta = (query[:,None]-train[None,:])**2
    groups = (slice(None,-54),slice(-54,-6),slice(-6,-1),slice(-1,None))
    return np.stack([np.average(delta[:,:,idx],axis=-1,weights=weights[idx]) for idx in groups])


def transition_scores(labels, wells, known, classes):
    prior = np.array([np.sum(labels[known]==name)+1 for name in classes],dtype=float)
    prior /= prior.sum()
    counts = np.broadcast_to(4*prior,(len(classes),len(classes))).copy()
    for well in np.unique(wells):
        ordered = np.searchsorted(classes,labels[known & (wells==well)])
        np.add.at(counts,(ordered[:-1],ordered[1:]),1)
    return np.log((counts/counts.sum(axis=1,keepdims=True))/prior)


def name_sequence(distances, labels, classes, transitions, config):
    weights,k,strength = CONFIGS[int(config)]
    distance = np.average(distances,axis=0,weights=BLOCK_WEIGHTS[weights])
    neighbors = np.argsort(distance,axis=1,kind="stable")[:,:k]
    affinity = 1/(.08+np.take_along_axis(distance,neighbors,axis=1))
    scores = (affinity[:,:,None]*(labels[neighbors,None]==classes)).sum(axis=1)
    emission = np.log(.025+scores/scores.sum(axis=1,keepdims=True))
    if strength == 0:
        return classes[np.argmax(emission,axis=1)]
    values = emission[0]
    back = []
    for row in emission[1:]:
        routes = values[:,None]+strength*transitions
        back.append(routes.argmax(axis=0))
        values = row+routes.max(axis=0)
    path = [values.argmax()]
    for step in reversed(back):
        path.append(step[path[-1]])
    return classes[path[::-1]]


@lru_cache(maxsize=1)
def sample_refit_model():
    with np.load(MODEL_PATH,allow_pickle=False) as archive:
        return {key:archive[key] for key in archive.files}


def train_forest(vectors, names):
    """Деревья со случайными порогами, выбор разреза по индексу Джини."""
    classes,labels = np.unique(names,return_inverse=True)
    rng = np.random.default_rng(120526)
    nodes, roots = [],[]
    indicators = np.eye(len(classes))[labels]
    feature_count = max(1,round(np.sqrt(vectors.shape[1])))

    def grow(rows,depth):
        i = len(nodes)
        total = indicators[rows].sum(axis=0)
        nodes.append([-1,0.,0,0,total.argmax()])
        if depth>=7 or np.count_nonzero(total)==1 or len(rows)<4:
            return i
        features = rng.choice(vectors.shape[1],size=feature_count,replace=False)
        x = vectors[np.ix_(rows,features)]
        cuts = rng.uniform(x.min(axis=0),x.max(axis=0))
        lower = x<=cuts
        sizes = lower.sum(axis=0)
        left_counts = lower.T @ indicators[rows]
        # Максимум чистоты дочерних узлов соответствует минимуму индекса Джини.
        score = (left_counts**2).sum(axis=1)/np.maximum(sizes,1)
        score += ((total-left_counts)**2).sum(axis=1)/np.maximum(len(rows)-sizes,1)
        allowed = (sizes>=2)&(len(rows)-sizes>=2)
        if allowed.any():
            j = np.argmax(np.where(allowed,score,-np.inf))
            left = grow(rows[lower[:,j]],depth+1)
            right = grow(rows[~lower[:,j]],depth+1)
            nodes[i][:4] = [features[j],cuts[j],left,right]
        return i

    for _ in range(200):
        roots.append(grow(rng.choice(len(labels),len(labels)),0))
    return np.asarray(nodes), np.asarray(roots)


def forest_predict(query, classes, nodes, roots):
    votes = np.zeros((len(query),len(classes)))
    rows = np.arange(len(query))
    for root in roots:
        active = np.full(len(query),root)
        for _ in range(7):
            current = nodes[active]
            feature = current[:,0].astype(int)
            left = query[rows,feature] <= current[:,1]
            active = np.where(feature<0,active,np.where(left,current[:,2],current[:,3])).astype(int)
        votes[rows,nodes[active,4].astype(int)] += 1
    return classes[np.argmax(votes,axis=1)]


def refit_contacts(image, well, floors, profile_scale=None, *, forest=False):
    number = str(well["number"])
    top, bottom = well["mouth_px"][1],well["bottom_px"][1]
    floors = sorted({y for y in floors if top < y <= bottom})
    if not floors:
        return []
    data = sample_refit_model()
    query = interval_vectors(image,well,floors,profile_scale)
    # Чтобы при открытии исходного примера воспроизводился контроль на скрытой скважине.
    train = data["numbers"]!=number
    fold = number if number in data["folds"] else ""
    config = data["settings"][data["folds"].tolist().index(fold)]
    labels = data["labels"][train]
    classes = np.unique(labels)
    if forest:
        key = "forest_"+fold
        predictions = forest_predict(query,classes,data[key+"_nodes"],data[key+"_roots"])
    else:
        distances = component_distances(query,data["vectors"][train],labels)
        trans = transition_scores(labels,data["numbers"][train],data["known"][train],classes)
        predictions = name_sequence(distances,labels,classes,trans,config)
    return [{"y":y,"lithology":str(rock),"source":"Модель по текстуре, каротажу и положению слоя · учебный разрез"}
            for y,rock in zip(floors,predictions)]
